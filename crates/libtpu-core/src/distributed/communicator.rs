//! Multi-rank [`CollectiveCommunicator`] and [`CrossHostTransferRegistry`] (`Phase 3.2`).
//!
//! Provides exact typed numeric element decoding/reduction/encoding across all PJRT numeric
//! element types (`F32`, `F64`, `Bf16`, `F16`, `S8`, `S16`, `S32`, `S64`, `U8`, `U16`, `U32`,
//! `U64`, `Pred`, and `FP8` formats) for `AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`,
//! and `CollectivePermute`, alongside a cross-host HBM transfer rendezvous registry pairing
//! `send_buffers` and `receive_buffers` by transfer key/tag.
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::TpuHal;
use crate::pjrt::{PjrtCoreBuffer, PjrtCoreEvent};
use crate::runtime_state::{SharedTpuRuntimeState, global_shared_runtime_state};
use crate::types::{CollectiveReductionOp, CommunicatorId, DeviceAddress, DeviceId, ElementType};
use parking_lot::Mutex;
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, OnceLock};

/// Callback invoked with `(buffer_index, serialized_descriptor)` during cross-host transfers.
pub type CrossHostDescriptorCallback<'a> = &'a mut dyn FnMut(usize, &[u8]);

/// Returns the exact scalar byte width for supported collective numeric [`ElementType`]s.
///
/// # Arguments
///
/// * `elem_type` - Target PJRT [`ElementType`].
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `elem_type` is non-numeric or composite.
pub fn numeric_element_byte_width(elem_type: ElementType) -> LibTpuResult<usize> {
    match elem_type {
        ElementType::Pred
        | ElementType::S8
        | ElementType::U8
        | ElementType::F8E5M2
        | ElementType::F8E4M3Fn
        | ElementType::F8E4M3B11Fnuz
        | ElementType::F8E5M2Fnuz
        | ElementType::F8E4M3Fnuz
        | ElementType::F8E8M0Fnu => Ok(1),
        ElementType::S16 | ElementType::U16 | ElementType::F16 | ElementType::Bf16 => Ok(2),
        ElementType::S32 | ElementType::U32 | ElementType::F32 => Ok(4),
        ElementType::S64 | ElementType::U64 | ElementType::F64 => Ok(8),
        _ => Err(LibTpuError::InvalidArgument {
            parameter: "op_type",
            reason: format!("Unsupported collective reduction element type: {elem_type}"),
        }),
    }
}

/// Combines two `i64` scalars according to `op`.
///
/// # Arguments
///
/// * `lhs` - Accumulator signed integer scalar.
/// * `rhs` - Incoming signed integer scalar.
/// * `op` - [`CollectiveReductionOp`] combiner.
pub(super) const fn combine_i64(lhs: i64, rhs: i64, op: CollectiveReductionOp) -> i64 {
    match op {
        CollectiveReductionOp::Sum => lhs.wrapping_add(rhs),
        CollectiveReductionOp::Product => lhs.wrapping_mul(rhs),
        CollectiveReductionOp::Min => {
            if lhs <= rhs {
                lhs
            } else {
                rhs
            }
        }
        CollectiveReductionOp::Max => {
            if lhs >= rhs {
                lhs
            } else {
                rhs
            }
        }
    }
}

/// Combines two `u64` scalars according to `op`.
///
/// # Arguments
///
/// * `lhs` - Accumulator unsigned integer scalar.
/// * `rhs` - Incoming unsigned integer scalar.
/// * `op` - [`CollectiveReductionOp`] combiner.
pub(super) const fn combine_u64(lhs: u64, rhs: u64, op: CollectiveReductionOp) -> u64 {
    match op {
        CollectiveReductionOp::Sum => lhs.wrapping_add(rhs),
        CollectiveReductionOp::Product => lhs.wrapping_mul(rhs),
        CollectiveReductionOp::Min => {
            if lhs <= rhs {
                lhs
            } else {
                rhs
            }
        }
        CollectiveReductionOp::Max => {
            if lhs >= rhs {
                lhs
            } else {
                rhs
            }
        }
    }
}

/// Reduces `buffers` element-by-element using exact native integer or IEEE-754 floating-point
/// arithmetic for `elem_type` and `op`.
///
/// # Arguments
///
/// * `buffers` - Non-empty slice of equal-length input tensor byte slices.
/// * `elem_type` - Numeric [`ElementType`] of the input tensors.
/// * `op` - [`CollectiveReductionOp`] combiner (`Sum`, `Product`, `Min`, or `Max`).
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `buffers` is empty, buffer sizes mismatch,
/// `elem_type` is non-numeric, or byte length is not a multiple of element width.
#[allow(clippy::too_many_lines)]
pub fn reduce_numeric_buffers(
    buffers: &[&[u8]],
    elem_type: ElementType,
    op: CollectiveReductionOp,
) -> LibTpuResult<Vec<u8>> {
    let elem_width = numeric_element_byte_width(elem_type)?;
    let Some(&first) = buffers.first() else {
        return Err(LibTpuError::InvalidArgument {
            parameter: "send_buffer",
            reason: String::from("Collective reduction requires at least one participant buffer"),
        });
    };
    let byte_len = first.len();
    if byte_len % elem_width != 0 {
        return Err(LibTpuError::InvalidArgument {
            parameter: "send_buffer",
            reason: format!(
                "Buffer byte length {byte_len} is not divisible by {elem_type} width ({elem_width}B)"
            ),
        });
    }
    for (idx, buf) in buffers.iter().enumerate().skip(1) {
        if buf.len() != byte_len {
            return Err(LibTpuError::InvalidArgument {
                parameter: "send_buffer",
                reason: format!(
                    "Rank {idx} buffer size ({}B) mismatches rank 0 size ({byte_len}B)",
                    buf.len()
                ),
            });
        }
    }
    if buffers.len() == 1 || byte_len == 0 {
        return Ok(first.to_vec());
    }

    match elem_type {
        ElementType::Pred => {
            let mut acc: Vec<bool> = first.iter().map(|&b| b != 0).collect();
            for buf in buffers.iter().skip(1) {
                for (dst, &b) in acc.iter_mut().zip(buf.iter()) {
                    let rhs = b != 0;
                    *dst = match op {
                        CollectiveReductionOp::Sum | CollectiveReductionOp::Max => *dst || rhs,
                        CollectiveReductionOp::Product | CollectiveReductionOp::Min => *dst && rhs,
                    };
                }
            }
            Ok(acc.into_iter().map(u8::from).collect())
        }
        ElementType::S8 => {
            #[allow(clippy::cast_possible_wrap)]
            let mut acc: Vec<i64> = first.iter().map(|&b| i64::from(b as i8)).collect();
            for buf in buffers.iter().skip(1) {
                for (dst, &b) in acc.iter_mut().zip(buf.iter()) {
                    #[allow(clippy::cast_possible_wrap)]
                    let rhs = i64::from(b as i8);
                    *dst = combine_i64(*dst, rhs, op);
                }
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            Ok(acc.into_iter().map(|v| (v as i8) as u8).collect())
        }
        ElementType::S16 => {
            let mut acc: Vec<i64> = first
                .chunks_exact(2)
                .map(|c| {
                    i64::from(i16::from_le_bytes(
                        <[u8; 2]>::try_from(c).unwrap_or_default(),
                    ))
                })
                .collect();
            for buf in buffers.iter().skip(1) {
                for (dst, c) in acc.iter_mut().zip(buf.chunks_exact(2)) {
                    let rhs = i64::from(i16::from_le_bytes(
                        <[u8; 2]>::try_from(c).unwrap_or_default(),
                    ));
                    *dst = combine_i64(*dst, rhs, op);
                }
            }
            let mut out = Vec::with_capacity(byte_len);
            for v in acc {
                #[allow(clippy::cast_possible_truncation)]
                out.extend_from_slice(&(v as i16).to_le_bytes());
            }
            Ok(out)
        }
        ElementType::S32 => {
            let mut acc: Vec<i64> = first
                .chunks_exact(4)
                .map(|c| {
                    i64::from(i32::from_le_bytes(
                        <[u8; 4]>::try_from(c).unwrap_or_default(),
                    ))
                })
                .collect();
            for buf in buffers.iter().skip(1) {
                for (dst, c) in acc.iter_mut().zip(buf.chunks_exact(4)) {
                    let rhs = i64::from(i32::from_le_bytes(
                        <[u8; 4]>::try_from(c).unwrap_or_default(),
                    ));
                    *dst = combine_i64(*dst, rhs, op);
                }
            }
            let mut out = Vec::with_capacity(byte_len);
            for v in acc {
                #[allow(clippy::cast_possible_truncation)]
                out.extend_from_slice(&(v as i32).to_le_bytes());
            }
            Ok(out)
        }
        ElementType::S64 => {
            let mut acc: Vec<i64> = first
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(<[u8; 8]>::try_from(c).unwrap_or_default()))
                .collect();
            for buf in buffers.iter().skip(1) {
                for (dst, c) in acc.iter_mut().zip(buf.chunks_exact(8)) {
                    let rhs = i64::from_le_bytes(<[u8; 8]>::try_from(c).unwrap_or_default());
                    *dst = combine_i64(*dst, rhs, op);
                }
            }
            let mut out = Vec::with_capacity(byte_len);
            for v in acc {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        ElementType::U8 => {
            let mut acc: Vec<u64> = first.iter().map(|&b| u64::from(b)).collect();
            for buf in buffers.iter().skip(1) {
                for (dst, &b) in acc.iter_mut().zip(buf.iter()) {
                    *dst = combine_u64(*dst, u64::from(b), op);
                }
            }
            #[allow(clippy::cast_possible_truncation)]
            Ok(acc.into_iter().map(|v| v as u8).collect())
        }
        ElementType::U16 => {
            let mut acc: Vec<u64> = first
                .chunks_exact(2)
                .map(|c| {
                    u64::from(u16::from_le_bytes(
                        <[u8; 2]>::try_from(c).unwrap_or_default(),
                    ))
                })
                .collect();
            for buf in buffers.iter().skip(1) {
                for (dst, c) in acc.iter_mut().zip(buf.chunks_exact(2)) {
                    let rhs = u64::from(u16::from_le_bytes(
                        <[u8; 2]>::try_from(c).unwrap_or_default(),
                    ));
                    *dst = combine_u64(*dst, rhs, op);
                }
            }
            let mut out = Vec::with_capacity(byte_len);
            for v in acc {
                #[allow(clippy::cast_possible_truncation)]
                out.extend_from_slice(&(v as u16).to_le_bytes());
            }
            Ok(out)
        }
        ElementType::U32 => {
            let mut acc: Vec<u64> = first
                .chunks_exact(4)
                .map(|c| {
                    u64::from(u32::from_le_bytes(
                        <[u8; 4]>::try_from(c).unwrap_or_default(),
                    ))
                })
                .collect();
            for buf in buffers.iter().skip(1) {
                for (dst, c) in acc.iter_mut().zip(buf.chunks_exact(4)) {
                    let rhs = u64::from(u32::from_le_bytes(
                        <[u8; 4]>::try_from(c).unwrap_or_default(),
                    ));
                    *dst = combine_u64(*dst, rhs, op);
                }
            }
            let mut out = Vec::with_capacity(byte_len);
            for v in acc {
                #[allow(clippy::cast_possible_truncation)]
                out.extend_from_slice(&(v as u32).to_le_bytes());
            }
            Ok(out)
        }
        ElementType::U64 => {
            let mut acc: Vec<u64> = first
                .chunks_exact(8)
                .map(|c| u64::from_le_bytes(<[u8; 8]>::try_from(c).unwrap_or_default()))
                .collect();
            for buf in buffers.iter().skip(1) {
                for (dst, c) in acc.iter_mut().zip(buf.chunks_exact(8)) {
                    let rhs = u64::from_le_bytes(<[u8; 8]>::try_from(c).unwrap_or_default());
                    *dst = combine_u64(*dst, rhs, op);
                }
            }
            let mut out = Vec::with_capacity(byte_len);
            for v in acc {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        _ => {
            let mut acc = elem_type.unpack_to_f64_vec(first);
            for buf in buffers.iter().skip(1) {
                let vals = elem_type.unpack_to_f64_vec(buf);
                for (dst, &rhs) in acc.iter_mut().zip(vals.iter()) {
                    *dst = match op {
                        CollectiveReductionOp::Sum => *dst + rhs,
                        CollectiveReductionOp::Product => *dst * rhs,
                        CollectiveReductionOp::Min => dst.min(rhs),
                        CollectiveReductionOp::Max => dst.max(rhs),
                    };
                }
            }
            Ok(elem_type.pack_from_f64_slice(&acc))
        }
    }
}

/// Multi-rank collective communicator backing `PJRT_Collectives_Communicator` (`Phase 3.2`).
#[derive(Debug, Clone)]
pub struct CollectiveCommunicator {
    /// Unique communicator identifier.
    pub comm_id: CommunicatorId,
    /// Participating logical TPU [`DeviceId`]s in rank order (`0..world_size`).
    pub devices: Vec<DeviceId>,
    /// Local participant rank index within `0..world_size`.
    pub rank: usize,
    /// Total number of participating ranks (`devices.len()`).
    pub world_size: usize,
    /// Shared per-rank staged payload map across peer communicators in the same replica group.
    pub(super) group_staging: Arc<Mutex<BTreeMap<usize, Vec<u8>>>>,
    /// Attached [`SharedTpuRuntimeState`] for ICI collective telemetry and `XSpace` spans.
    pub(super) runtime_state: Arc<SharedTpuRuntimeState>,
}

impl CollectiveCommunicator {
    /// Creates a new [`CollectiveCommunicator`] attached to [`global_shared_runtime_state`].
    ///
    /// # Arguments
    ///
    /// * `comm_id` - Unique [`CommunicatorId`].
    /// * `devices` - Non-empty ordered list of participating [`DeviceId`]s.
    /// * `rank` - Local rank within `0..devices.len()`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `devices` is empty or `rank >= devices.len()`.
    pub fn new(comm_id: CommunicatorId, devices: Vec<DeviceId>, rank: usize) -> LibTpuResult<Self> {
        Self::with_runtime_state(
            comm_id,
            devices,
            rank,
            Arc::clone(global_shared_runtime_state()),
        )
    }

    /// Creates a new [`CollectiveCommunicator`] bound to an explicit [`SharedTpuRuntimeState`].
    ///
    /// # Arguments
    ///
    /// * `comm_id` - Unique [`CommunicatorId`].
    /// * `devices` - Non-empty ordered list of participating [`DeviceId`]s.
    /// * `rank` - Local rank within `0..devices.len()`.
    /// * `runtime_state` - Shared telemetry and `XSpace` trace state.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `devices` is empty or `rank >= devices.len()`.
    pub fn with_runtime_state(
        comm_id: CommunicatorId,
        devices: Vec<DeviceId>,
        rank: usize,
        runtime_state: Arc<SharedTpuRuntimeState>,
    ) -> LibTpuResult<Self> {
        let world_size = devices.len();
        if world_size == 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "devices",
                reason: String::from("CollectiveCommunicator requires at least 1 device"),
            });
        }
        if rank >= world_size {
            return Err(LibTpuError::InvalidArgument {
                parameter: "rank",
                reason: format!(
                    "Communicator rank {rank} out of bounds for world_size {world_size}"
                ),
            });
        }
        Ok(Self {
            comm_id,
            devices,
            rank,
            world_size,
            group_staging: Arc::new(Mutex::new(BTreeMap::new())),
            runtime_state,
        })
    }

    /// Creates a full `world_size` group of peer [`CollectiveCommunicator`]s sharing a common
    /// multi-participant rendezvous staging buffer.
    ///
    /// # Arguments
    ///
    /// * `comm_id` - Unique [`CommunicatorId`].
    /// * `devices` - Non-empty ordered slice of participating [`DeviceId`]s.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `devices` is empty.
    pub fn create_group(comm_id: CommunicatorId, devices: &[DeviceId]) -> LibTpuResult<Vec<Self>> {
        let world_size = devices.len();
        if world_size == 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "devices",
                reason: String::from("CollectiveCommunicator group requires at least 1 device"),
            });
        }
        let shared_staging = Arc::new(Mutex::new(BTreeMap::new()));
        let rt = Arc::clone(global_shared_runtime_state());
        let mut group = Vec::with_capacity(world_size);
        for rank in 0..world_size {
            group.push(Self {
                comm_id,
                devices: devices.to_vec(),
                rank,
                world_size,
                group_staging: Arc::clone(&shared_staging),
                runtime_state: Arc::clone(&rt),
            });
        }
        Ok(group)
    }

    /// Stages `payload` for `rank` in the shared group rendezvous buffer.
    ///
    /// # Arguments
    ///
    /// * `rank` - Participant rank (`0..world_size`).
    /// * `payload` - Raw input tensor bytes contributed by `rank`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `rank >= self.world_size`.
    pub fn stage_rank_buffer(&self, rank: usize, payload: Vec<u8>) -> LibTpuResult<()> {
        if rank >= self.world_size {
            return Err(LibTpuError::InvalidArgument {
                parameter: "rank",
                reason: format!(
                    "Rank {rank} out of bounds for world_size {}",
                    self.world_size
                ),
            });
        }
        self.group_staging.lock().insert(rank, payload);
        Ok(())
    }

    /// Clears any previously staged rank buffers from the shared group rendezvous map.
    pub fn clear_staged_buffers(&self) {
        self.group_staging.lock().clear();
    }

    /// Formats a descriptive string representation (`PJRT_Communicator_ToString`).
    #[must_use]
    pub fn to_debug_string(&self) -> String {
        let dev_list = self
            .devices
            .iter()
            .map(|d| d.0.to_string())
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "TpuCollectiveCommunicator(id={}, rank={}, world_size={}, devices=[{dev_list}])",
            self.comm_id.0, self.rank, self.world_size
        )
    }

    /// Collects ordered rank payloads `(0..world_size)` combining `local_send` at `self.rank`
    /// with staged peer payloads (defaulting unpopulated peers to `default_peer`).
    ///
    /// # Arguments
    ///
    /// * `local_send` - Local rank's send buffer bytes.
    /// * `default_peer` - Fallback byte slice used for any unstaged peer rank.
    pub(super) fn materialize_world_buffers(
        &self,
        local_send: &[u8],
        default_peer: &[u8],
    ) -> Vec<Vec<u8>> {
        let staged_snapshot = self.group_staging.lock().clone();
        let mut world = Vec::with_capacity(self.world_size);
        for r in 0..self.world_size {
            if r == self.rank {
                world.push(local_send.to_vec());
            } else if let Some(staged) = staged_snapshot.get(&r) {
                world.push(staged.clone());
            } else {
                world.push(default_peer.to_vec());
            }
        }
        world
    }

    /// Executes `AllReduce` (`Sum`, `Product`, `Min`, or `Max`) across single-rank, 2-buffer,
    /// or N-device staged replica groups.
    ///
    /// # Arguments
    ///
    /// * `send_bytes` - Local rank input tensor bytes.
    /// * `peer_bytes` - Optional explicit peer/accumulator buffer when no group staging is present.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `op` - [`CollectiveReductionOp`] combiner.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] on invalid element type or mismatched buffer sizes.
    pub fn all_reduce(
        &self,
        send_bytes: &[u8],
        peer_bytes: Option<&[u8]>,
        elem_type: ElementType,
        op: CollectiveReductionOp,
    ) -> LibTpuResult<Vec<u8>> {
        let has_staged_peers = self.group_staging.lock().keys().any(|&r| r != self.rank);
        let result = if self.world_size > 1 && has_staged_peers {
            let owned = self.materialize_world_buffers(send_bytes, send_bytes);
            let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
            reduce_numeric_buffers(&refs, elem_type, op)?
        } else if let Some(peer) = peer_bytes.filter(|_| self.world_size > 1) {
            reduce_numeric_buffers(&[send_bytes, peer], elem_type, op)?
        } else {
            reduce_numeric_buffers(&[send_bytes], elem_type, op)?
        };
        self.runtime_state
            .record_collective("all_reduce", u64::try_from(result.len()).unwrap_or(0));
        Ok(result)
    }

    /// Executes an N-participant `AllReduce` directly across `replica_buffers`.
    ///
    /// # Arguments
    ///
    /// * `replica_buffers` - Slice of participant send buffers (`1..=N`).
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `op` - [`CollectiveReductionOp`] combiner.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `replica_buffers` is empty or sizes mismatch.
    pub fn all_reduce_group(
        replica_buffers: &[&[u8]],
        elem_type: ElementType,
        op: CollectiveReductionOp,
    ) -> LibTpuResult<Vec<u8>> {
        reduce_numeric_buffers(replica_buffers, elem_type, op)
    }

    /// Executes `ReduceScatter` on this communicator,
    ///
    /// reducing across `world_size` equal chunks and returning this communicator's `rank`-th chunk of size `send_bytes.len() / world_size`.
    ///
    /// # Arguments
    ///
    /// * `send_bytes` - Local rank input buffer (must be divisible by `world_size * elem_width`).
    /// * `recv_len` - Expected output buffer size in bytes (`send_bytes.len() / world_size`).
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `op` - [`CollectiveReductionOp`] combiner.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `send_bytes` is not divisible by `world_size`
    /// or `recv_len != send_bytes.len() / world_size`.
    pub fn reduce_scatter(
        &self,
        send_bytes: &[u8],
        recv_len: usize,
        elem_type: ElementType,
        op: CollectiveReductionOp,
    ) -> LibTpuResult<Vec<u8>> {
        let elem_width = numeric_element_byte_width(elem_type)?;
        let required_granule = self.world_size.saturating_mul(elem_width);
        if send_bytes.is_empty() || send_bytes.len() % required_granule != 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "send_buffer",
                reason: format!(
                    "ReduceScatter send_buffer ({}B) is not divisible by world_size ({}) * elem_width ({elem_width}B)",
                    send_bytes.len(),
                    self.world_size
                ),
            });
        }
        let expected_recv = send_bytes.len() / self.world_size;
        if recv_len != expected_recv {
            return Err(LibTpuError::InvalidArgument {
                parameter: "recv_buffer",
                reason: format!(
                    "ReduceScatter recv_buffer size ({recv_len}B) mismatches expected shard size ({expected_recv}B)"
                ),
            });
        }
        let has_staged_peers = self.group_staging.lock().keys().any(|&r| r != self.rank);
        let reduced = if self.world_size > 1 && has_staged_peers {
            let owned = self.materialize_world_buffers(send_bytes, send_bytes);
            let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
            reduce_numeric_buffers(&refs, elem_type, op)?
        } else {
            reduce_numeric_buffers(&[send_bytes], elem_type, op)?
        };
        let offset = self.rank * expected_recv;
        let shard = reduced
            .get(offset..offset + expected_recv)
            .unwrap_or(&[])
            .to_vec();
        self.runtime_state
            .record_collective("reduce_scatter", u64::try_from(shard.len()).unwrap_or(0));
        Ok(shard)
    }

    /// Executes an N-participant `ReduceScatter` across `replica_buffers`, returning one shard per rank.
    ///
    /// # Arguments
    ///
    /// * `replica_buffers` - Slice of `world_size` equal-sized input buffers.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `op` - [`CollectiveReductionOp`] combiner.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `replica_buffers` is empty or not divisible by `world_size`.
    pub fn reduce_scatter_group(
        replica_buffers: &[&[u8]],
        elem_type: ElementType,
        op: CollectiveReductionOp,
    ) -> LibTpuResult<Vec<Vec<u8>>> {
        let world_size = replica_buffers.len();
        let elem_width = numeric_element_byte_width(elem_type)?;
        let Some(&first) = replica_buffers.first() else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "replica_buffers",
                reason: String::from("ReduceScatter group requires at least 1 rank buffer"),
            });
        };
        if first.is_empty() || first.len() % (world_size * elem_width) != 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "send_buffer",
                reason: format!(
                    "ReduceScatter buffer ({}B) is not divisible by world_size ({world_size}) * {elem_width}B",
                    first.len()
                ),
            });
        }
        let full = reduce_numeric_buffers(replica_buffers, elem_type, op)?;
        let shard_bytes = full.len() / world_size;
        Ok(full.chunks_exact(shard_bytes).map(<[u8]>::to_vec).collect())
    }

    /// Executes `AllGather`, concatenating shard bytes from all `world_size` ranks in group order
    /// into an output buffer of size `send_bytes.len() * world_size`.
    ///
    /// # Arguments
    ///
    /// * `send_bytes` - Local rank input shard bytes.
    /// * `recv_len` - Expected output buffer size (`send_bytes.len() * world_size`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `recv_len != send_bytes.len() * world_size`
    /// or any staged peer shard has a mismatched byte length.
    pub fn all_gather(&self, send_bytes: &[u8], recv_len: usize) -> LibTpuResult<Vec<u8>> {
        let expected_recv = send_bytes.len().saturating_mul(self.world_size);
        if send_bytes.is_empty() || recv_len != expected_recv {
            return Err(LibTpuError::InvalidArgument {
                parameter: "recv_buffer",
                reason: format!(
                    "AllGather recv_buffer ({recv_len}B) mismatches send_buffer ({}B) * world_size ({})",
                    send_bytes.len(),
                    self.world_size
                ),
            });
        }
        let world = self.materialize_world_buffers(send_bytes, send_bytes);
        let refs: Vec<&[u8]> = world.iter().map(Vec::as_slice).collect();
        let out = Self::all_gather_group(&refs)?;
        self.runtime_state
            .record_collective("all_gather", u64::try_from(out.len()).unwrap_or(0));
        Ok(out)
    }

    /// Concatenates equal-sized `rank_shards` in rank order (`0..world_size`).
    ///
    /// # Arguments
    ///
    /// * `rank_shards` - Non-empty slice of equal-length per-rank byte shards.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `rank_shards` is empty or shard sizes mismatch.
    pub fn all_gather_group(rank_shards: &[&[u8]]) -> LibTpuResult<Vec<u8>> {
        let Some(&first) = rank_shards.first() else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "rank_shards",
                reason: String::from("AllGather group requires at least 1 rank shard"),
            });
        };
        let shard_len = first.len();
        let mut out = Vec::with_capacity(shard_len * rank_shards.len());
        for (idx, &shard) in rank_shards.iter().enumerate() {
            if shard.len() != shard_len {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "rank_shards",
                    reason: format!(
                        "AllGather rank {idx} shard ({}B) mismatches rank 0 shard ({shard_len}B)",
                        shard.len()
                    ),
                });
            }
            out.extend_from_slice(shard);
        }
        Ok(out)
    }

    /// Executes `AllToAll` on this communicator,
    ///
    /// splitting each rank's buffer into `world_size` equal blocks and transposing block `[src][self.rank]` into `[src]` of the local output.
    ///
    /// # Arguments
    ///
    /// * `send_bytes` - Local rank input buffer (must be divisible by `world_size`).
    /// * `recv_len` - Expected output buffer size (`send_bytes.len()`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `send_bytes` is not divisible by `world_size`
    /// or `recv_len != send_bytes.len()`.
    pub fn all_to_all(&self, send_bytes: &[u8], recv_len: usize) -> LibTpuResult<Vec<u8>> {
        if send_bytes.is_empty()
            || send_bytes.len() % self.world_size != 0
            || recv_len != send_bytes.len()
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "send_buffer",
                reason: format!(
                    "AllToAll requires non-empty send_buffer ({}B) divisible by world_size ({}) and matching recv_buffer ({recv_len}B)",
                    send_bytes.len(),
                    self.world_size
                ),
            });
        }
        let world = self.materialize_world_buffers(send_bytes, send_bytes);
        let refs: Vec<&[u8]> = world.iter().map(Vec::as_slice).collect();
        let mut all_outputs = Self::all_to_all_group(&refs)?;
        let out = all_outputs.swap_remove(self.rank);
        self.runtime_state
            .record_collective("all_to_all", u64::try_from(out.len()).unwrap_or(0));
        Ok(out)
    }

    /// Executes an N-participant `AllToAll` block transpose across `rank_buffers`.
    ///
    /// # Arguments
    ///
    /// * `rank_buffers` - Slice of `world_size` equal-length rank buffers.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `rank_buffers` is empty, sizes mismatch,
    /// or buffer byte length is not divisible by `rank_buffers.len()`.
    pub fn all_to_all_group(rank_buffers: &[&[u8]]) -> LibTpuResult<Vec<Vec<u8>>> {
        let world_size = rank_buffers.len();
        let Some(&first) = rank_buffers.first() else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "rank_buffers",
                reason: String::from("AllToAll group requires at least 1 rank buffer"),
            });
        };
        let buf_len = first.len();
        if buf_len == 0 || buf_len % world_size != 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "rank_buffers",
                reason: format!(
                    "AllToAll buffer ({buf_len}B) is not divisible by world_size ({world_size})"
                ),
            });
        }
        for (idx, &buf) in rank_buffers.iter().enumerate().skip(1) {
            if buf.len() != buf_len {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "rank_buffers",
                    reason: format!(
                        "AllToAll rank {idx} buffer ({}B) mismatches rank 0 ({buf_len}B)",
                        buf.len()
                    ),
                });
            }
        }
        let block_bytes = buf_len / world_size;
        let mut outputs = vec![Vec::with_capacity(buf_len); world_size];
        for src_buf in rank_buffers {
            for (dst_out, block) in outputs.iter_mut().zip(src_buf.chunks_exact(block_bytes)) {
                dst_out.extend_from_slice(block);
            }
        }
        Ok(outputs)
    }

    /// Executes `CollectivePermute` on this communicator according to explicit `(src_rank, dst_rank)`
    /// pairs, zero-filling unmapped destinations.
    ///
    /// # Arguments
    ///
    /// * `send_bytes` - Local rank input buffer bytes.
    /// * `recv_len` - Expected output buffer byte length (`send_bytes.len()`).
    /// * `src_dst_pairs` - Explicit `(source_rank, target_rank)` routing pairs.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `recv_len != send_bytes.len()` or any rank in
    /// `src_dst_pairs` exceeds `self.world_size`.
    pub fn collective_permute(
        &self,
        send_bytes: &[u8],
        recv_len: usize,
        src_dst_pairs: &[(usize, usize)],
    ) -> LibTpuResult<Vec<u8>> {
        if recv_len != send_bytes.len() {
            return Err(LibTpuError::InvalidArgument {
                parameter: "recv_buffer",
                reason: format!(
                    "CollectivePermute recv_buffer ({recv_len}B) mismatches send_buffer ({}B)",
                    send_bytes.len()
                ),
            });
        }
        let zeros = vec![0_u8; send_bytes.len()];
        let world = self.materialize_world_buffers(send_bytes, &zeros);
        let refs: Vec<&[u8]> = world.iter().map(Vec::as_slice).collect();
        let mut routed = Self::collective_permute_group(&refs, src_dst_pairs)?;
        let out = routed.swap_remove(self.rank);
        self.runtime_state
            .record_collective("collective_permute", u64::try_from(out.len()).unwrap_or(0));
        Ok(out)
    }

    /// Executes an N-participant `CollectivePermute` across `rank_buffers` using `src_dst_pairs`,
    /// zero-filling any unmapped destination ranks.
    ///
    /// # Arguments
    ///
    /// * `rank_buffers` - Slice of `world_size` equal-sized rank buffers.
    /// * `src_dst_pairs` - Slice of `(src_rank, dst_rank)` directed routing pairs.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `rank_buffers` is empty, sizes mismatch,
    /// or any `(src_rank, dst_rank)` index is `>= world_size`.
    pub fn collective_permute_group(
        rank_buffers: &[&[u8]],
        src_dst_pairs: &[(usize, usize)],
    ) -> LibTpuResult<Vec<Vec<u8>>> {
        let world_size = rank_buffers.len();
        let Some(&first) = rank_buffers.first() else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "rank_buffers",
                reason: String::from("CollectivePermute group requires at least 1 rank buffer"),
            });
        };
        let buf_len = first.len();
        for (idx, &buf) in rank_buffers.iter().enumerate().skip(1) {
            if buf.len() != buf_len {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "rank_buffers",
                    reason: format!(
                        "CollectivePermute rank {idx} buffer ({}B) mismatches rank 0 ({buf_len}B)",
                        buf.len()
                    ),
                });
            }
        }
        let mut outputs = vec![vec![0_u8; buf_len]; world_size];
        for &(src, dst) in src_dst_pairs {
            let (Some(src_slice), Some(dst_vec)) = (rank_buffers.get(src), outputs.get_mut(dst))
            else {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "source_target_pairs",
                    reason: format!(
                        "CollectivePermute pair ({src} -> {dst}) out of range for world_size {world_size}"
                    ),
                });
            };
            dst_vec.copy_from_slice(src_slice);
        }
        Ok(outputs)
    }

    /// Executes a `Rabenseifner` recursive-halving `ReduceScatter` (`log2(N)` distance-halving steps) followed by recursive-doubling `AllGather` (`log2(N)` distance-doubling
    ///
    /// steps) across `rank_buffers` (`Phase 4` §7.2).
    ///
    /// Automatically falls back to [`Self::all_reduce_group`] when `rank_buffers.len()` is not a
    /// power of two or when the element count is not evenly divisible by `world_size`.
    ///
    /// # Arguments
    ///
    /// * `rank_buffers` - Non-empty slice of equal-length rank input byte buffers.
    /// * `elem_type` - Numeric [`ElementType`] of the tensors.
    /// * `op` - [`CollectiveReductionOp`] combiner (`Sum`, `Product`, `Min`, `Max`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `rank_buffers` is empty, lengths mismatch, or
    /// `elem_type` is non-numeric / misaligned.
    #[allow(clippy::too_many_lines)]
    pub fn rabenseifner_all_reduce_group(
        rank_buffers: &[&[u8]],
        elem_type: ElementType,
        op: CollectiveReductionOp,
    ) -> LibTpuResult<(Vec<Vec<u8>>, u32)> {
        let world_size = rank_buffers.len();
        let elem_width = numeric_element_byte_width(elem_type)?;
        let Some(&first) = rank_buffers.first() else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "rank_buffers",
                reason: String::from("Rabenseifner AllReduce requires at least 1 rank buffer"),
            });
        };
        let buf_len = first.len();
        if buf_len % elem_width != 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "rank_buffers",
                reason: format!(
                    "Buffer byte length {buf_len} is not divisible by {elem_type} width ({elem_width}B)"
                ),
            });
        }
        for (idx, &buf) in rank_buffers.iter().enumerate().skip(1) {
            if buf.len() != buf_len {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "rank_buffers",
                    reason: format!(
                        "Rabenseifner rank {idx} buffer ({}B) mismatches rank 0 ({buf_len}B)",
                        buf.len()
                    ),
                });
            }
        }
        let elem_count = buf_len / elem_width;
        if world_size <= 1 || !world_size.is_power_of_two() || (elem_count % world_size) != 0 {
            let reduced = reduce_numeric_buffers(rank_buffers, elem_type, op)?;
            return Ok((vec![reduced; world_size], 0));
        }

        // Phase 1: Recursive-halving `ReduceScatter` (`log2(world_size)` steps)
        let mut working: Vec<Vec<u8>> = rank_buffers.iter().map(|b| (*b).to_vec()).collect();
        let mut active_offset = vec![0_usize; world_size];
        let mut active_bytes = buf_len;
        let mut step_dist = world_size / 2;
        let mut phases = 0_u32;
        while step_dist >= 1 {
            let half_bytes = active_bytes / 2;
            let mut next_working = working.clone();
            let mut next_offset = active_offset.clone();
            for (rank, (dst_vec, off_slot)) in next_working
                .iter_mut()
                .zip(next_offset.iter_mut())
                .enumerate()
            {
                let peer = rank ^ step_dist;
                let base = active_offset.get(rank).copied().unwrap_or(0);
                let keep_upper = (rank & step_dist) != 0;
                let keep_off = if keep_upper { base + half_bytes } else { base };
                let my_slice = working
                    .get(rank)
                    .and_then(|v| v.get(keep_off..keep_off + half_bytes))
                    .unwrap_or(&[]);
                let peer_slice = working
                    .get(peer)
                    .and_then(|v| v.get(keep_off..keep_off + half_bytes))
                    .unwrap_or(&[]);
                let combined = reduce_numeric_buffers(&[my_slice, peer_slice], elem_type, op)?;
                for (d, &s) in dst_vec.iter_mut().skip(keep_off).zip(&combined) {
                    *d = s;
                }
                *off_slot = keep_off;
            }
            working = next_working;
            active_offset = next_offset;
            active_bytes = half_bytes;
            step_dist /= 2;
            phases = phases.saturating_add(1);
        }

        // Phase 2: Recursive-doubling `AllGather` (`log2(world_size)` steps)
        let mut gather_dist = 1_usize;
        while gather_dist < world_size {
            let mut next_working = working.clone();
            let mut next_offset = active_offset.clone();
            for (rank, (dst_vec, off_slot)) in next_working
                .iter_mut()
                .zip(next_offset.iter_mut())
                .enumerate()
            {
                let peer = rank ^ gather_dist;
                let peer_off = active_offset.get(peer).copied().unwrap_or(0);
                let peer_slice = working
                    .get(peer)
                    .and_then(|v| v.get(peer_off..peer_off + active_bytes))
                    .unwrap_or(&[]);
                for (d, &s) in dst_vec.iter_mut().skip(peer_off).zip(peer_slice) {
                    *d = s;
                }
                let my_off = active_offset.get(rank).copied().unwrap_or(0);
                *off_slot = my_off.min(peer_off);
            }
            working = next_working;
            active_offset = next_offset;
            active_bytes = active_bytes.saturating_mul(2);
            gather_dist = gather_dist.saturating_mul(2);
            phases = phases.saturating_add(1);
        }

        Ok((working, phases))
    }
}

/// `CrossHostTransferRegistry` asynchronous cross-host P2P send/recv rendezvous engine.
///
mod cross_host_registry;
pub use self::cross_host_registry::*;

/// Unit tests for `DistributedCommunicator` and `CrossHostTransferRegistry`.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
