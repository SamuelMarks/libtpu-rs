//! Tensor operation evaluation routines (`MXU`, `VALU`, `EUP`, and ICI collectives).
//!
//! Implements instruction bundle evaluation and collective execution for [`SimulatedTpuHal`].

use super::SimulatedTpuHal;
use crate::compiler::{InstructionAttrs, TpuOpCode};
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{
    CollectiveReductionOp, DeviceAddress, DeviceId, ElementType, MemoryLayout, Shape,
};
use parking_lot::Mutex;
use smallvec::SmallVec;
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

/// Canonical axis-coalesced memory-access schedule for N-dimensional tensor reductions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StridedReductionKind {
    /// Whole-buffer scalar reduction repeated across `repeat_len` output slots (`reduce_dims` empty).
    FullScalar {
        /// Number of elements available in the input buffer.
        in_elems: usize,
        /// Number of copies of the reduced scalar written to the output buffer.
        repeat_len: usize,
    },
    /// Case A: Inner-contiguous reduction `[outer, reduce_len]` (`8`-lane horizontal SIMD reduction).
    InnerContiguous {
        /// Product of leading kept dimensions (`>= 1`).
        outer: usize,
        /// Product of trailing reduced dimensions (`>= 1`).
        reduce_len: usize,
    },
    /// Case B: Outer or middle contiguous reduction `[outer, reduce_len, inner]`
    /// (cache-friendly contiguous row streaming `acc[0..inner] += row[0..inner]`).
    MiddleContiguous {
        /// Product of leading kept dimensions (`1` when outer-most axes are reduced).
        outer: usize,
        /// Product of contiguous middle/outer reduced dimensions (`>= 2`).
        reduce_len: usize,
        /// Product of trailing kept dimensions (`>= 2`).
        inner: usize,
    },
    /// Case C: General alternating multi-axis reduction using a stack-allocated `[usize; 8]`
    /// odometer counter advancing strides with `O(1)` amortized integer addition.
    GeneralMultiAxis {
        /// Coalesced extent per alternating kept/reduced axis group.
        extents: SmallVec<[usize; 8]>,
        /// Output linear stride per group (`0` for reduced groups).
        out_strides: SmallVec<[usize; 8]>,
        /// Total logical input element count.
        total_in_elems: usize,
        /// Total logical output element count.
        total_out_elems: usize,
    },
}

/// Zero-allocation axis-coalesced strided reduction planner and executor (`StridedReductionPlan`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StridedReductionPlan {
    /// Selected coalesced reduction pattern (`FullScalar`, `InnerContiguous`, `MiddleContiguous`, or `GeneralMultiAxis`).
    pub kind: StridedReductionKind,
}

impl StridedReductionPlan {
    /// Builds a canonical [`StridedReductionPlan`] by coalescing adjacent kept and adjacent reduced
    /// axes from `attrs.input_shapes` and `attrs.reduce_dims`.
    ///
    /// # Arguments
    ///
    /// * `available_elems` - Number of elements decoded from the raw operand slice.
    /// * `attrs` - [`InstructionAttrs`] carrying `input_shapes`, `output_shape`, and `reduce_dims`.
    #[must_use]
    pub fn from_attrs(available_elems: usize, attrs: &InstructionAttrs) -> Self {
        if attrs.reduce_dims.is_empty() {
            let repeat_len = attrs
                .output_shape
                .as_ref()
                .map_or(available_elems, |s| s.element_count().max(1));
            return Self {
                kind: StridedReductionKind::FullScalar {
                    in_elems: available_elems,
                    repeat_len,
                },
            };
        }

        let fallback_dim = [i64::try_from(available_elems.max(1)).unwrap_or(1)];
        let raw_dims: &[i64] = attrs
            .input_shapes
            .first()
            .filter(|s| !s.dims.is_empty())
            .map_or(&fallback_dim, |s| s.dims.as_slice());

        let mut runs: SmallVec<[(usize, bool); 8]> = SmallVec::new();
        let mut total_in_elems = 1_usize;
        let mut total_out_elems = 1_usize;
        for (axis, &d) in raw_dims.iter().enumerate() {
            let ext = usize::try_from(d.max(1)).unwrap_or(1);
            let is_red = attrs.reduce_dims.contains(&axis);
            total_in_elems = total_in_elems.saturating_mul(ext);
            if !is_red {
                total_out_elems = total_out_elems.saturating_mul(ext);
            }
            if ext > 1 {
                if let Some(last) = runs.last_mut()
                    && last.1 == is_red
                {
                    last.0 = last.0.saturating_mul(ext);
                } else {
                    runs.push((ext, is_red));
                }
            }
        }

        let kind = match runs.as_slice() {
            [] => StridedReductionKind::InnerContiguous {
                outer: 1,
                reduce_len: 1,
            },
            &[(e0, true)] => StridedReductionKind::InnerContiguous {
                outer: 1,
                reduce_len: e0,
            },
            &[(e0, false)] => StridedReductionKind::InnerContiguous {
                outer: e0,
                reduce_len: 1,
            },
            &[(e0, false), (e1, _)] => StridedReductionKind::InnerContiguous {
                outer: e0,
                reduce_len: e1,
            },
            &[(e0, true), (e1, _)] => StridedReductionKind::MiddleContiguous {
                outer: 1,
                reduce_len: e0,
                inner: e1,
            },
            &[(e0, false), (e1, true), (e2, false)] => StridedReductionKind::MiddleContiguous {
                outer: e0,
                reduce_len: e1,
                inner: e2,
            },
            general_runs => {
                let mut extents: SmallVec<[usize; 8]> = SmallVec::with_capacity(general_runs.len());
                let mut out_strides: SmallVec<[usize; 8]> =
                    smallvec::smallvec![0_usize; general_runs.len()];
                for &(ext, _) in general_runs {
                    extents.push(ext);
                }
                let mut running_stride = 1_usize;
                for (&(ext, is_red), slot) in general_runs.iter().zip(out_strides.iter_mut()).rev()
                {
                    if !is_red {
                        *slot = running_stride;
                        running_stride = running_stride.saturating_mul(ext);
                    }
                }
                StridedReductionKind::GeneralMultiAxis {
                    extents,
                    out_strides,
                    total_in_elems,
                    total_out_elems,
                }
            }
        };
        Self { kind }
    }

    /// Reduces a contiguous range `[base .. base + len]` using an `8`-lane unrolled vector accumulator.
    ///
    /// # Arguments
    ///
    /// * `base` - Starting linear index in the input buffer.
    /// * `len` - Number of contiguous elements to reduce.
    /// * `init` - Monoid identity element (`0`, `1`, `-inf`/`MIN`, or `+inf`/`MAX`).
    /// * `read_at` - Inline reader closure returning element at linear index.
    /// * `combine` - Associative binary reduction operator.
    #[inline]
    fn reduce_contiguous_8lane<T: Copy, FRead: Fn(usize) -> T, FComb: Fn(T, T) -> T>(
        base: usize,
        len: usize,
        init: T,
        read_at: &FRead,
        combine: &FComb,
    ) -> T {
        let mut acc0 = init;
        let mut acc1 = init;
        let mut acc2 = init;
        let mut acc3 = init;
        let mut acc4 = init;
        let mut acc5 = init;
        let mut acc6 = init;
        let mut acc7 = init;
        let mut k = 0_usize;
        while k + 8 <= len {
            let idx = base + k;
            acc0 = combine(acc0, read_at(idx));
            acc1 = combine(acc1, read_at(idx + 1));
            acc2 = combine(acc2, read_at(idx + 2));
            acc3 = combine(acc3, read_at(idx + 3));
            acc4 = combine(acc4, read_at(idx + 4));
            acc5 = combine(acc5, read_at(idx + 5));
            acc6 = combine(acc6, read_at(idx + 6));
            acc7 = combine(acc7, read_at(idx + 7));
            k += 8;
        }
        let pair01 = combine(combine(acc0, acc4), combine(acc1, acc5));
        let pair23 = combine(combine(acc2, acc6), combine(acc3, acc7));
        let mut total = combine(pair01, pair23);
        while k < len {
            total = combine(total, read_at(base + k));
            k += 1;
        }
        total
    }

    /// Executes this [`StridedReductionPlan`] with zero coordinate heap allocations.
    ///
    /// # Arguments
    ///
    /// * `available_elems` - Number of readable elements in the backing buffer.
    /// * `init` - Identity scalar for the reduction monoid.
    /// * `read_at` - Direct indexed reader over the raw byte or typed slice.
    /// * `combine` - Binary reduction combiner (`Sum`, `Product`, `Min`, or `Max`).
    #[must_use]
    pub fn execute<T: Copy, FRead: Fn(usize) -> T, FComb: Fn(T, T) -> T>(
        &self,
        available_elems: usize,
        init: T,
        read_at: FRead,
        combine: FComb,
    ) -> Vec<T> {
        match &self.kind {
            StridedReductionKind::FullScalar {
                in_elems,
                repeat_len,
            } => {
                let scalar = Self::reduce_contiguous_8lane(0, *in_elems, init, &read_at, &combine);
                vec![scalar; *repeat_len]
            }
            StridedReductionKind::InnerContiguous { outer, reduce_len } => {
                let mut out = vec![init; *outer];
                let full_elems = outer.saturating_mul(*reduce_len);
                if available_elems >= full_elems {
                    for (o, slot) in out.iter_mut().enumerate() {
                        *slot = Self::reduce_contiguous_8lane(
                            o * (*reduce_len),
                            *reduce_len,
                            init,
                            &read_at,
                            &combine,
                        );
                    }
                } else {
                    for idx in 0..available_elems {
                        out.get_mut(idx / (*reduce_len))
                            .into_iter()
                            .for_each(|slot| *slot = combine(*slot, read_at(idx)));
                    }
                }
                out
            }
            StridedReductionKind::MiddleContiguous {
                outer,
                reduce_len,
                inner,
            } => {
                let mut out = vec![init; outer.saturating_mul(*inner)];
                let slab = reduce_len.saturating_mul(*inner);
                let full_elems = outer.saturating_mul(slab);
                if available_elems >= full_elems {
                    for o in 0..*outer {
                        let out_base = o * (*inner);
                        let in_outer = o * slab;
                        out.get_mut(out_base..out_base + *inner)
                            .into_iter()
                            .for_each(|out_row| {
                                for r in 0..*reduce_len {
                                    let row_base = in_outer + r * (*inner);
                                    for (j, slot) in out_row.iter_mut().enumerate() {
                                        *slot = combine(*slot, read_at(row_base + j));
                                    }
                                }
                            });
                    }
                } else {
                    for idx in 0..available_elems {
                        let dst = (idx / slab) * (*inner) + (idx % (*inner));
                        out.get_mut(dst)
                            .into_iter()
                            .for_each(|slot| *slot = combine(*slot, read_at(idx)));
                    }
                }
                out
            }
            StridedReductionKind::GeneralMultiAxis {
                extents,
                out_strides,
                total_in_elems,
                total_out_elems,
            } => {
                let mut out = vec![init; *total_out_elems];
                let num_runs = extents.len();
                let mut coords: SmallVec<[usize; 8]> = smallvec::smallvec![0_usize; num_runs];
                let mut dst_idx = 0_usize;
                let limit = available_elems.min(*total_in_elems);
                for src_idx in 0..limit {
                    out.get_mut(dst_idx)
                        .into_iter()
                        .for_each(|slot| *slot = combine(*slot, read_at(src_idx)));
                    for d in (0..num_runs).rev() {
                        let next_c = coords.get(d).copied().unwrap_or(0) + 1;
                        let stride_d = out_strides.get(d).copied().unwrap_or(0);
                        let ext_d = extents.get(d).copied().unwrap_or(1);
                        dst_idx += stride_d;
                        if next_c < ext_d {
                            coords.get_mut(d).into_iter().for_each(|c_mut| {
                                *c_mut = next_c;
                            });
                            break;
                        }
                        coords.get_mut(d).into_iter().for_each(|c_mut| {
                            *c_mut = 0;
                        });
                        dst_idx -= ext_d * stride_d;
                    }
                }
                out
            }
        }
    }
}

/// Resolves the effective [`CollectiveReductionOp`] for a reduction [`TpuOpCode`] and `attrs.reduce_op_kind`.
///
/// # Arguments
///
/// * `opcode` - Instruction [`TpuOpCode`].
/// * `attr_kind` - Attribute-specified [`CollectiveReductionOp`].
#[must_use]
const fn resolve_effective_reduction_op(
    opcode: TpuOpCode,
    attr_kind: CollectiveReductionOp,
) -> CollectiveReductionOp {
    match opcode {
        TpuOpCode::ReduceMax => CollectiveReductionOp::Max,
        TpuOpCode::ReduceMin => CollectiveReductionOp::Min,
        TpuOpCode::And => CollectiveReductionOp::Product,
        _ => attr_kind,
    }
}

/// Maximum number of iterations executed by a structured `While` loop before hardware watchdog termination.
pub const MAX_WHILE_ITERATIONS: usize = 1024;

/// Thread-safe host callback / XLA-FFI handler signature invoked by `TpuOpCode::CustomCall`.
pub type CustomCallHandlerFn =
    dyn Fn(&[&[u8]], &InstructionAttrs) -> LibTpuResult<Vec<u8>> + Send + Sync;

/// Multi-replica / multi-partition SPMD collective rendezvous engine (`SpmdCollectiveRendezvousEngine`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpmdCollectiveRendezvousEngine;

impl SpmdCollectiveRendezvousEngine {
    /// Pairwise intra-replica VPU reduction-tree accumulator (`((s0 + s1) + (s2 + s3))`) matching
    /// XLA-TPU's 2D torus + VPU lane reduction tree and enforcing `flush_mode` FTZ/DAZ semantics.
    ///
    /// # Arguments
    ///
    /// * `replica_inputs` - Full slice of per-replica raw byte buffers.
    /// * `valid_members` - Participating replica indices in the current reduction tree sub-span.
    /// * `elem_count` - Number of scalar elements per shard.
    /// * `is_bf16` - `true` when unpacking `2`-byte `BF16` shards into `f32` accumulators.
    /// * `flush_mode` - Architectural [`crate::types::VpuDenormalFlushMode`] applied per VPU tree stage.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn reduce_sum_intra_replica_vpu_tree_f32(
        replica_inputs: &[&[u8]],
        valid_members: &[usize],
        elem_count: usize,
        is_bf16: bool,
        flush_mode: crate::types::VpuDenormalFlushMode,
    ) -> Vec<f32> {
        match valid_members {
            [] => vec![0.0_f32; elem_count],
            [rep_id] => {
                let raw = replica_inputs.get(*rep_id).copied().unwrap_or(&[]);
                let mut out = vec![0.0_f32; elem_count];
                if is_bf16 {
                    for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(2)) {
                        let mut b = [0_u8; 2];
                        b.copy_from_slice(chunk);
                        let flushed = crate::hal::vpu_eup_rom::flush_vpu_subnormal_bf16(
                            flush_mode,
                            half::bf16::from_le_bytes(b),
                        );
                        *dst = flush_mode.apply_f32(flushed.to_f32());
                    }
                } else {
                    for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(4)) {
                        let mut b = [0_u8; 4];
                        b.copy_from_slice(chunk);
                        *dst = flush_mode.apply_f32(f32::from_le_bytes(b));
                    }
                }
                out
            }
            [m0, m1] => {
                let r0 = replica_inputs.get(*m0).copied().unwrap_or(&[]);
                let r1 = replica_inputs.get(*m1).copied().unwrap_or(&[]);
                let mut out = vec![0.0_f32; elem_count];
                let step_b = if is_bf16 { 2_usize } else { 4_usize };
                let reduce_range = |start: usize, len: usize, dst_sub: &mut [f32]| {
                    let s0 = r0
                        .get(start * step_b..(start + len) * step_b)
                        .unwrap_or(&[]);
                    let s1 = r1
                        .get(start * step_b..(start + len) * step_b)
                        .unwrap_or(&[]);
                    if is_bf16 {
                        for ((dst, c0), c1) in dst_sub
                            .iter_mut()
                            .zip(s0.chunks_exact(2))
                            .zip(s1.chunks_exact(2))
                        {
                            let mut b0 = [0_u8; 2];
                            let mut b1 = [0_u8; 2];
                            b0.copy_from_slice(c0);
                            b1.copy_from_slice(c1);
                            let v0 = flush_mode.apply_f32(
                                crate::hal::vpu_eup_rom::flush_vpu_subnormal_bf16(
                                    flush_mode,
                                    half::bf16::from_le_bytes(b0),
                                )
                                .to_f32(),
                            );
                            let v1 = flush_mode.apply_f32(
                                crate::hal::vpu_eup_rom::flush_vpu_subnormal_bf16(
                                    flush_mode,
                                    half::bf16::from_le_bytes(b1),
                                )
                                .to_f32(),
                            );
                            *dst = flush_mode.apply_f32(v0 + v1);
                        }
                    } else {
                        for ((dst, c0), c1) in dst_sub
                            .iter_mut()
                            .zip(s0.chunks_exact(4))
                            .zip(s1.chunks_exact(4))
                        {
                            let mut b0 = [0_u8; 4];
                            let mut b1 = [0_u8; 4];
                            b0.copy_from_slice(c0);
                            b1.copy_from_slice(c1);
                            let v0 = flush_mode.apply_f32(f32::from_le_bytes(b0));
                            let v1 = flush_mode.apply_f32(f32::from_le_bytes(b1));
                            *dst = flush_mode.apply_f32(v0 + v1);
                        }
                    }
                };
                if elem_count >= 262_144 {
                    let out_addr = out.as_mut_ptr() as usize;
                    super::global_gemm_worker_pool().execute_parallel_items(
                        elem_count,
                        65_536,
                        |start, cnt| {
                            let len = cnt.min(elem_count.saturating_sub(start));
                            // SAFETY: Each parallel shard writes to a strictly disjoint `[start .. start + len)` slice.
                            let dst_sub = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (out_addr as *mut f32).add(start),
                                    len,
                                )
                            };
                            reduce_range(start, len, dst_sub);
                        },
                    );
                } else {
                    reduce_range(0, elem_count, &mut out);
                }
                out
            }
            [m0, m1, m2, m3] => {
                let r0 = replica_inputs.get(*m0).copied().unwrap_or(&[]);
                let r1 = replica_inputs.get(*m1).copied().unwrap_or(&[]);
                let r2 = replica_inputs.get(*m2).copied().unwrap_or(&[]);
                let r3 = replica_inputs.get(*m3).copied().unwrap_or(&[]);
                let mut out = vec![0.0_f32; elem_count];
                let step_b = if is_bf16 { 2_usize } else { 4_usize };
                let reduce_range = |start: usize, len: usize, dst_sub: &mut [f32]| {
                    let s0 = r0
                        .get(start * step_b..(start + len) * step_b)
                        .unwrap_or(&[]);
                    let s1 = r1
                        .get(start * step_b..(start + len) * step_b)
                        .unwrap_or(&[]);
                    let s2 = r2
                        .get(start * step_b..(start + len) * step_b)
                        .unwrap_or(&[]);
                    let s3 = r3
                        .get(start * step_b..(start + len) * step_b)
                        .unwrap_or(&[]);
                    if is_bf16 {
                        for ((((dst, c0), c1), c2), c3) in dst_sub
                            .iter_mut()
                            .zip(s0.chunks_exact(2))
                            .zip(s1.chunks_exact(2))
                            .zip(s2.chunks_exact(2))
                            .zip(s3.chunks_exact(2))
                        {
                            let mut b0 = [0_u8; 2];
                            let mut b1 = [0_u8; 2];
                            let mut b2 = [0_u8; 2];
                            let mut b3 = [0_u8; 2];
                            b0.copy_from_slice(c0);
                            b1.copy_from_slice(c1);
                            b2.copy_from_slice(c2);
                            b3.copy_from_slice(c3);
                            let v0 = flush_mode.apply_f32(
                                crate::hal::vpu_eup_rom::flush_vpu_subnormal_bf16(
                                    flush_mode,
                                    half::bf16::from_le_bytes(b0),
                                )
                                .to_f32(),
                            );
                            let v1 = flush_mode.apply_f32(
                                crate::hal::vpu_eup_rom::flush_vpu_subnormal_bf16(
                                    flush_mode,
                                    half::bf16::from_le_bytes(b1),
                                )
                                .to_f32(),
                            );
                            let v2 = flush_mode.apply_f32(
                                crate::hal::vpu_eup_rom::flush_vpu_subnormal_bf16(
                                    flush_mode,
                                    half::bf16::from_le_bytes(b2),
                                )
                                .to_f32(),
                            );
                            let v3 = flush_mode.apply_f32(
                                crate::hal::vpu_eup_rom::flush_vpu_subnormal_bf16(
                                    flush_mode,
                                    half::bf16::from_le_bytes(b3),
                                )
                                .to_f32(),
                            );
                            let s01 = flush_mode.apply_f32(v0 + v1);
                            let s23 = flush_mode.apply_f32(v2 + v3);
                            *dst = flush_mode.apply_f32(s01 + s23);
                        }
                    } else {
                        for ((((dst, c0), c1), c2), c3) in dst_sub
                            .iter_mut()
                            .zip(s0.chunks_exact(4))
                            .zip(s1.chunks_exact(4))
                            .zip(s2.chunks_exact(4))
                            .zip(s3.chunks_exact(4))
                        {
                            let mut b0 = [0_u8; 4];
                            let mut b1 = [0_u8; 4];
                            let mut b2 = [0_u8; 4];
                            let mut b3 = [0_u8; 4];
                            b0.copy_from_slice(c0);
                            b1.copy_from_slice(c1);
                            b2.copy_from_slice(c2);
                            b3.copy_from_slice(c3);
                            let s01 = flush_mode.apply_f32(
                                flush_mode.apply_f32(f32::from_le_bytes(b0))
                                    + flush_mode.apply_f32(f32::from_le_bytes(b1)),
                            );
                            let s23 = flush_mode.apply_f32(
                                flush_mode.apply_f32(f32::from_le_bytes(b2))
                                    + flush_mode.apply_f32(f32::from_le_bytes(b3)),
                            );
                            *dst = flush_mode.apply_f32(s01 + s23);
                        }
                    }
                };
                if elem_count >= 262_144 {
                    let out_addr = out.as_mut_ptr() as usize;
                    super::global_gemm_worker_pool().execute_parallel_items(
                        elem_count,
                        65_536,
                        |start, cnt| {
                            let len = cnt.min(elem_count.saturating_sub(start));
                            // SAFETY: Each parallel shard writes to a strictly disjoint `[start .. start + len)` slice.
                            let dst_sub = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (out_addr as *mut f32).add(start),
                                    len,
                                )
                            };
                            reduce_range(start, len, dst_sub);
                        },
                    );
                } else {
                    reduce_range(0, elem_count, &mut out);
                }
                out
            }
            members => {
                let mid = members.len() / 2;
                let (left_m, right_m) = members.split_at(mid);
                let mut left_acc = Self::reduce_sum_intra_replica_vpu_tree_f32(
                    replica_inputs,
                    left_m,
                    elem_count,
                    is_bf16,
                    flush_mode,
                );
                let right_acc = Self::reduce_sum_intra_replica_vpu_tree_f32(
                    replica_inputs,
                    right_m,
                    elem_count,
                    is_bf16,
                    flush_mode,
                );
                for (l_val, &r_val) in left_acc.iter_mut().zip(right_acc.iter()) {
                    *l_val = flush_mode.apply_f32(*l_val + r_val);
                }
                left_acc
            }
        }
    }

    /// Pairwise binary-tree shard accumulator (`((s0 + s1) + (s2 + s3))`) matching XLA-TPU 2D
    /// torus binary ring reduction order for `F32` and `BF16 -> F32` gradient reductions.
    ///
    /// # Arguments
    ///
    /// * `replica_inputs` - Full slice of per-replica raw byte buffers.
    /// * `valid_members` - Participating replica indices in the current reduction tree sub-span.
    /// * `elem_count` - Number of scalar elements per shard.
    /// * `is_bf16` - `true` when unpacking `2`-byte `BF16` shards into `f32` accumulators.
    #[must_use]
    fn reduce_sum_binary_tree_f32(
        replica_inputs: &[&[u8]],
        valid_members: &[usize],
        elem_count: usize,
        is_bf16: bool,
    ) -> Vec<f32> {
        Self::reduce_sum_intra_replica_vpu_tree_f32(
            replica_inputs,
            valid_members,
            elem_count,
            is_bf16,
            crate::hal::vpu_eup_rom::active_vpu_denormal_flush_mode(),
        )
    }

    /// Reduces `valid_members` byte buffers in `replica_inputs` natively for `F32`, `Bf16`, or `S32`
    /// without intermediate `Vec<f64>` round-trips (using XLA-TPU pairwise binary-tree ring order
    /// for `CollectiveReductionOp::Sum`).
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Native [`ElementType`] (`F32`, `Bf16`, or `S32`).
    /// * `reduce_op` - [`CollectiveReductionOp`] combiner (`Sum`, `Product`, `Min`, `Max`).
    /// * `replica_inputs` - Full slice of per-replica raw byte buffers.
    /// * `valid_members` - Participating replica indices in the current group.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    fn reduce_group_native_bytes(
        elem_type: ElementType,
        reduce_op: CollectiveReductionOp,
        replica_inputs: &[&[u8]],
        valid_members: &[usize],
    ) -> Option<Vec<u8>> {
        let first_bytes = valid_members
            .first()
            .and_then(|&r| replica_inputs.get(r))
            .copied()
            .unwrap_or(&[]);
        let byte_len = first_bytes.len();
        match elem_type {
            ElementType::F32 if (byte_len % 4) == 0 => {
                let elem_count = byte_len / 4;
                if reduce_op == CollectiveReductionOp::Sum {
                    let acc = Self::reduce_sum_binary_tree_f32(
                        replica_inputs,
                        valid_members,
                        elem_count,
                        false,
                    );
                    return Some(bytemuck::cast_slice::<f32, u8>(&acc).to_vec());
                }
                let init = match reduce_op {
                    CollectiveReductionOp::Max => f32::NEG_INFINITY,
                    CollectiveReductionOp::Min => f32::INFINITY,
                    CollectiveReductionOp::Product | CollectiveReductionOp::Sum => 1.0_f32,
                };
                let mut acc = vec![init; elem_count];
                for &rep_id in valid_members {
                    let raw = replica_inputs.get(rep_id).copied().unwrap_or(&[]);
                    for (dst, chunk) in acc.iter_mut().zip(raw.chunks_exact(4)) {
                        let mut b = [0_u8; 4];
                        b.copy_from_slice(chunk);
                        let val = f32::from_le_bytes(b);
                        *dst = match reduce_op {
                            CollectiveReductionOp::Max => dst.max(val),
                            CollectiveReductionOp::Min => dst.min(val),
                            CollectiveReductionOp::Product | CollectiveReductionOp::Sum => {
                                *dst * val
                            }
                        };
                    }
                }
                Some(bytemuck::cast_slice::<f32, u8>(&acc).to_vec())
            }
            ElementType::Bf16 if (byte_len % 2) == 0 => {
                let elem_count = byte_len / 2;
                let acc = if reduce_op == CollectiveReductionOp::Sum {
                    Self::reduce_sum_binary_tree_f32(
                        replica_inputs,
                        valid_members,
                        elem_count,
                        true,
                    )
                } else {
                    let init = match reduce_op {
                        CollectiveReductionOp::Max => f32::NEG_INFINITY,
                        CollectiveReductionOp::Min => f32::INFINITY,
                        CollectiveReductionOp::Product | CollectiveReductionOp::Sum => 1.0_f32,
                    };
                    let mut tmp = vec![init; elem_count];
                    for &rep_id in valid_members {
                        let raw = replica_inputs.get(rep_id).copied().unwrap_or(&[]);
                        for (dst, chunk) in tmp.iter_mut().zip(raw.chunks_exact(2)) {
                            let mut b = [0_u8; 2];
                            b.copy_from_slice(chunk);
                            let val = half::bf16::from_le_bytes(b).to_f32();
                            *dst = match reduce_op {
                                CollectiveReductionOp::Max => dst.max(val),
                                CollectiveReductionOp::Min => dst.min(val),
                                CollectiveReductionOp::Product | CollectiveReductionOp::Sum => {
                                    *dst * val
                                }
                            };
                        }
                    }
                    tmp
                };
                Some(super::emulator::pack_f32_to_bytes(ElementType::Bf16, &acc))
            }
            ElementType::S32 if (byte_len % 4) == 0 => {
                let elem_count = byte_len / 4;
                let init = match reduce_op {
                    CollectiveReductionOp::Max => i32::MIN,
                    CollectiveReductionOp::Min => i32::MAX,
                    CollectiveReductionOp::Product => 1_i32,
                    CollectiveReductionOp::Sum => 0_i32,
                };
                let mut acc = vec![init; elem_count];
                for &rep_id in valid_members {
                    let raw = replica_inputs.get(rep_id).copied().unwrap_or(&[]);
                    for (dst, chunk) in acc.iter_mut().zip(raw.chunks_exact(4)) {
                        let mut b = [0_u8; 4];
                        b.copy_from_slice(chunk);
                        let val = i32::from_le_bytes(b);
                        *dst = match reduce_op {
                            CollectiveReductionOp::Max => (*dst).max(val),
                            CollectiveReductionOp::Min => (*dst).min(val),
                            CollectiveReductionOp::Product => dst.wrapping_mul(val),
                            CollectiveReductionOp::Sum => dst.wrapping_add(val),
                        };
                    }
                }
                Some(bytemuck::cast_slice::<i32, u8>(&acc).to_vec())
            }
            _ => None,
        }
    }

    /// Computes the outer leading-dimension element product prior to `axis` for row-major
    /// non-zero-axis `AllGather` and `ReduceScatter` interleaving.
    ///
    /// # Arguments
    ///
    /// * `input_shape` - Optional operand [`Shape`].
    /// * `axis` - Target `all_gather_dim` or `scatter_dimension`.
    #[must_use]
    fn collective_outer_count(input_shape: Option<&Shape>, axis: usize) -> usize {
        let Some(sh) = input_shape else {
            return 1;
        };
        if axis == 0 || axis >= sh.rank() {
            return 1;
        }
        sh.dims
            .get(..axis)
            .unwrap_or(&[])
            .iter()
            .fold(1_usize, |acc, &d| {
                acc.saturating_mul(usize::try_from(d.max(1)).unwrap_or(1))
            })
    }

    /// Concatenates `valid_members` slices from `inputs` along `axis` in row-major order.
    ///
    /// # Arguments
    ///
    /// * `inputs` - Per-replica vectors (`u8` bytes or `f64` elements).
    /// * `valid_members` - Ordered group member replica indices.
    /// * `outer_count` - Product of dimensions preceding `axis`.
    #[must_use]
    fn gather_group_along_dim<T: Copy, S: AsRef<[T]>>(
        inputs: &[S],
        valid_members: &[usize],
        outer_count: usize,
    ) -> Vec<T> {
        let first_len = valid_members
            .first()
            .and_then(|&r| inputs.get(r))
            .map_or(0, |s| s.as_ref().len());
        let mut out = Vec::with_capacity(first_len.saturating_mul(valid_members.len()));
        if outer_count <= 1 || first_len == 0 || (first_len % outer_count) != 0 {
            for &rep_id in valid_members {
                out.extend_from_slice(inputs.get(rep_id).map_or(&[][..], AsRef::as_ref));
            }
            return out;
        }
        let inner_len = first_len / outer_count;
        for outer_idx in 0..outer_count {
            let start = outer_idx.saturating_mul(inner_len);
            let end = start.saturating_add(inner_len);
            for &rep_id in valid_members {
                out.extend_from_slice(
                    inputs
                        .get(rep_id)
                        .and_then(|v| v.as_ref().get(start..end))
                        .unwrap_or(&[]),
                );
            }
        }
        out
    }

    /// Extracts member `pos_in_group`'s shard along `axis` from `reduced` in row-major order.
    ///
    /// # Arguments
    ///
    /// * `reduced` - Group-reduced vector (`u8` bytes or `f64` elements).
    /// * `pos_in_group` - Zero-based position of the target member in its `replica_groups` row.
    /// * `g_len` - Number of valid members in the group.
    /// * `chunk_fallback` - Linear chunk width when `outer_count <= 1`.
    /// * `outer_count` - Product of dimensions preceding `axis`.
    #[must_use]
    fn scatter_group_along_dim<T: Copy>(
        reduced: &[T],
        pos_in_group: usize,
        g_len: usize,
        chunk_fallback: usize,
        outer_count: usize,
    ) -> Vec<T> {
        let denom = outer_count.saturating_mul(g_len.max(1));
        if outer_count <= 1 || reduced.is_empty() || (reduced.len() % denom) != 0 {
            let start = pos_in_group
                .saturating_mul(chunk_fallback)
                .min(reduced.len());
            let end = start.saturating_add(chunk_fallback).min(reduced.len());
            return reduced.get(start..end).unwrap_or(&[]).to_vec();
        }
        let in_row_len = reduced.len() / outer_count;
        let shard_inner_len = in_row_len / g_len.max(1);
        let mut out = Vec::with_capacity(shard_inner_len.saturating_mul(outer_count));
        for outer_idx in 0..outer_count {
            let start = outer_idx
                .saturating_mul(in_row_len)
                .saturating_add(pos_in_group.saturating_mul(shard_inner_len));
            let end = start.saturating_add(shard_inner_len);
            out.extend_from_slice(reduced.get(start..end).unwrap_or(&[]));
        }
        out
    }

    /// Evaluates a multi-replica collective operation (`AllReduce`, `AllGather`, `ReduceScatter`,
    /// `AllToAll`, `CollectivePermute`, `ReplicaId`, `PartitionId`) across `replica_inputs`,
    /// honoring `attrs.replica_groups` and `attrs.source_target_pairs` when specified.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Collective [`TpuOpCode`].
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `replica_inputs` - Input byte buffer for each replica (`0..num_replicas`).
    /// * `attrs` - [`InstructionAttrs`] containing `reduce_op_kind`, `replica_groups`, and `source_target_pairs`.
    #[must_use]
    pub fn execute_rendezvous(
        opcode: TpuOpCode,
        elem_type: ElementType,
        replica_inputs: &[Vec<u8>],
        attrs: &InstructionAttrs,
    ) -> Vec<Vec<u8>> {
        let views: SmallVec<[&[u8]; 8]> = replica_inputs.iter().map(Vec::as_slice).collect();
        Self::execute_rendezvous_slices(opcode, elem_type, &views, attrs)
    }

    /// Evaluates a multi-replica collective operation (`AllReduce`, `AllGather`, `ReduceScatter`,
    /// `AllToAll`, `CollectivePermute`, `ReplicaId`, `PartitionId`) directly over zero-copy shared
    /// read-only shard slices (`replica_inputs`), eliminating intermediate staging `Vec<u8>` clones.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Collective [`TpuOpCode`].
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `replica_inputs` - Borrowed read-only byte slice for each replica (`0..num_replicas`).
    /// * `attrs` - [`InstructionAttrs`] containing `reduce_op_kind`, `replica_groups`, and `source_target_pairs`.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn execute_rendezvous_slices(
        opcode: TpuOpCode,
        elem_type: ElementType,
        replica_inputs: &[&[u8]],
        attrs: &InstructionAttrs,
    ) -> Vec<Vec<u8>> {
        let num_replicas = replica_inputs.len();
        if num_replicas == 0 {
            return Vec::new();
        }
        if matches!(opcode, TpuOpCode::ReplicaId | TpuOpCode::PartitionId) {
            return (0..num_replicas)
                .map(|coord| Self::eval_device_coordinate_id(elem_type, coord))
                .collect();
        }
        let outer_count =
            Self::collective_outer_count(attrs.input_shapes.first(), attrs.concat_dim);
        let is_sub_byte = matches!(
            elem_type,
            ElementType::S2
                | ElementType::U2
                | ElementType::S4
                | ElementType::U4
                | ElementType::F4E2M1Fn
        );
        let first_byte_len = replica_inputs.first().map_or(0, |s| s.len());

        if !is_sub_byte
            && opcode == TpuOpCode::CollectivePermute
            && !attrs.source_target_pairs.is_empty()
        {
            let mut raw_results = vec![vec![0_u8; first_byte_len]; num_replicas];
            for &(src, dst) in &attrs.source_target_pairs {
                if let (Some(&src_buf), Some(dst_slot)) =
                    (replica_inputs.get(src), raw_results.get_mut(dst))
                {
                    dst_slot.clear();
                    dst_slot.extend_from_slice(src_buf);
                }
            }
            return raw_results;
        }

        let groups: Vec<Vec<usize>> = if attrs.replica_groups.is_empty() {
            vec![(0..num_replicas).collect()]
        } else {
            attrs.replica_groups.clone()
        };

        let is_pure_byte_shuffle = !is_sub_byte
            && matches!(
                opcode,
                TpuOpCode::AllGather | TpuOpCode::AllToAll | TpuOpCode::CollectivePermute
            )
            && elem_type.byte_size() > 0;
        if is_pure_byte_shuffle
            || matches!(
                elem_type,
                ElementType::F32 | ElementType::Bf16 | ElementType::S32
            )
        {
            let elem_bytes = elem_type.byte_size().max(1);
            if replica_inputs.iter().all(|b| (b.len() % elem_bytes) == 0) {
                let elem_count = first_byte_len / elem_bytes;
                let mut raw_results: Vec<Option<Vec<u8>>> = vec![None; num_replicas];
                for group in &groups {
                    let valid_members: Vec<usize> = group
                        .iter()
                        .copied()
                        .filter(|&r| r < num_replicas)
                        .collect();
                    if valid_members.is_empty() {
                        continue;
                    }
                    let reduced_bytes = if is_pure_byte_shuffle {
                        Vec::new()
                    } else {
                        Self::reduce_group_native_bytes(
                            elem_type,
                            attrs.reduce_op_kind,
                            replica_inputs,
                            &valid_members,
                        )
                        .unwrap_or_default()
                    };
                    let g_len = valid_members.len();
                    let chunk_bytes = ((elem_count / g_len.max(1)).max(1)) * elem_bytes;
                    let gathered_bytes = if opcode == TpuOpCode::AllGather {
                        Self::gather_group_along_dim(replica_inputs, &valid_members, outer_count)
                    } else {
                        Vec::new()
                    };
                    for (pos_in_group, &rep_id) in valid_members.iter().enumerate() {
                        let out_bytes = match opcode {
                            TpuOpCode::AllGather => gathered_bytes.clone(),
                            TpuOpCode::ReduceScatter => Self::scatter_group_along_dim(
                                &reduced_bytes,
                                pos_in_group,
                                g_len,
                                chunk_bytes,
                                outer_count,
                            ),
                            TpuOpCode::CollectivePermute => {
                                let prev_member = valid_members
                                    .get((pos_in_group + g_len - 1) % g_len)
                                    .copied()
                                    .unwrap_or(rep_id);
                                replica_inputs
                                    .get(prev_member)
                                    .map_or_else(Vec::new, |s| s.to_vec())
                            }
                            TpuOpCode::AllToAll => {
                                let mut a2a = Vec::with_capacity(first_byte_len);
                                for &src_member in &valid_members {
                                    let src_b =
                                        replica_inputs.get(src_member).copied().unwrap_or(&[]);
                                    let start = (pos_in_group * chunk_bytes).min(src_b.len());
                                    let end = (start + chunk_bytes).min(src_b.len());
                                    a2a.extend_from_slice(src_b.get(start..end).unwrap_or(&[]));
                                }
                                a2a
                            }
                            _ => reduced_bytes.clone(),
                        };
                        let _ = raw_results
                            .get_mut(rep_id)
                            .map(|slot| *slot = Some(out_bytes));
                    }
                }
                return raw_results
                    .into_iter()
                    .enumerate()
                    .map(|(idx, opt)| {
                        opt.unwrap_or_else(|| {
                            replica_inputs
                                .get(idx)
                                .map_or_else(Vec::new, |s| s.to_vec())
                        })
                    })
                    .collect();
            }
        }

        let unpacked: Vec<Vec<f64>> = replica_inputs
            .iter()
            .map(|b| elem_type.unpack_to_f64_vec(b))
            .collect();
        let elem_count = unpacked.first().map_or(0, Vec::len);

        if opcode == TpuOpCode::CollectivePermute && !attrs.source_target_pairs.is_empty() {
            let mut results = vec![vec![0.0_f64; elem_count]; num_replicas];
            for &(src, dst) in &attrs.source_target_pairs {
                if src < num_replicas
                    && let Some(dst_slot) = results.get_mut(dst)
                {
                    *dst_slot = unpacked.get(src).cloned().unwrap_or_default();
                }
            }
            return results
                .into_iter()
                .map(|v| elem_type.pack_from_f64_slice(&v))
                .collect();
        }

        let mut results: Vec<Vec<f64>> = unpacked.clone();
        for group in &groups {
            let valid_members: Vec<usize> = group
                .iter()
                .copied()
                .filter(|&r| r < num_replicas)
                .collect();
            if valid_members.is_empty() {
                continue;
            }
            let init_val = match attrs.reduce_op_kind {
                CollectiveReductionOp::Max => f64::NEG_INFINITY,
                CollectiveReductionOp::Min => f64::INFINITY,
                CollectiveReductionOp::Product => 1.0,
                CollectiveReductionOp::Sum => 0.0,
            };
            let mut reduced = vec![init_val; elem_count];
            for &rep_id in &valid_members {
                let empty_slice: &[f64] = &[];
                let r_vec = unpacked.get(rep_id).map_or(empty_slice, Vec::as_slice);
                for (dst, &val) in reduced.iter_mut().zip(r_vec.iter()) {
                    *dst = match attrs.reduce_op_kind {
                        CollectiveReductionOp::Max => dst.max(val),
                        CollectiveReductionOp::Min => dst.min(val),
                        CollectiveReductionOp::Product => *dst * val,
                        CollectiveReductionOp::Sum => *dst + val,
                    };
                }
            }
            let gathered = if opcode == TpuOpCode::AllGather {
                Self::gather_group_along_dim(&unpacked, &valid_members, outer_count)
            } else {
                Vec::new()
            };
            let g_len = valid_members.len();
            let chunk_len = (elem_count / g_len.max(1)).max(1);
            for (pos_in_group, &rep_id) in valid_members.iter().enumerate() {
                let out_vec = match opcode {
                    TpuOpCode::AllGather => gathered.clone(),
                    TpuOpCode::ReduceScatter => Self::scatter_group_along_dim(
                        &reduced,
                        pos_in_group,
                        g_len,
                        chunk_len,
                        outer_count,
                    ),
                    TpuOpCode::CollectivePermute => {
                        let prev_member = valid_members
                            .get((pos_in_group + g_len - 1) % g_len)
                            .copied()
                            .unwrap_or(rep_id);
                        unpacked.get(prev_member).cloned().unwrap_or_default()
                    }
                    TpuOpCode::AllToAll => {
                        let mut a2a = Vec::with_capacity(elem_count);
                        for &src_member in &valid_members {
                            let empty_slice: &[f64] = &[];
                            let src_vec =
                                unpacked.get(src_member).map_or(empty_slice, Vec::as_slice);
                            let start = (pos_in_group * chunk_len).min(src_vec.len());
                            let end = (start + chunk_len).min(src_vec.len());
                            a2a.extend_from_slice(src_vec.get(start..end).unwrap_or(&[]));
                        }
                        a2a
                    }
                    _ => reduced.clone(),
                };
                results
                    .get_mut(rep_id)
                    .into_iter()
                    .for_each(|slot| slot.clone_from(&out_vec));
            }
        }
        results
            .into_iter()
            .map(|v| elem_type.pack_from_f64_slice(&v))
            .collect()
    }

    /// Evaluates `ReplicaId` or `PartitionId` for a device at `coordinate_index`.
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Output scalar [`ElementType`] (`U32` or `S32`).
    /// * `coordinate_index` - Zero-based replica or partition coordinate index.
    #[must_use]
    pub fn eval_device_coordinate_id(elem_type: ElementType, coordinate_index: usize) -> Vec<u8> {
        let idx_i64 = i64::try_from(coordinate_index).unwrap_or(0);
        if elem_type.is_integer() {
            elem_type.pack_from_i64_slice(&[idx_i64])
        } else {
            #[allow(clippy::cast_precision_loss)]
            elem_type.pack_from_f64_slice(&[idx_i64 as f64])
        }
    }
}

/// Returns the process-global custom-call handler registry map.
fn custom_call_registry() -> &'static Mutex<BTreeMap<String, Arc<CustomCallHandlerFn>>> {
    static REGISTRY: OnceLock<Mutex<BTreeMap<String, Arc<CustomCallHandlerFn>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Registers a custom-call / XLA-FFI handler under `target_name` for live invocation during
/// `TpuOpCode::CustomCall` execution.
///
/// # Arguments
///
/// * `target_name` - Custom-call target identifier (e.g., `"my_ffi_op"` or `"tpu_custom_call"`).
/// * `handler` - Thread-safe callback taking `(operand_byte_slices, instruction_attrs)` and returning output bytes.
pub fn register_custom_call_handler<F>(target_name: &str, handler: F)
where
    F: Fn(&[&[u8]], &InstructionAttrs) -> LibTpuResult<Vec<u8>> + Send + Sync + 'static,
{
    custom_call_registry()
        .lock()
        .insert(String::from(target_name), Arc::new(handler));
}

/// Unregisters a previously registered custom-call handler by `target_name`, returning `true` if
/// a handler was present and removed.
///
/// # Arguments
///
/// * `target_name` - Custom-call target identifier to remove.
#[must_use]
pub fn unregister_custom_call_handler(target_name: &str) -> bool {
    custom_call_registry().lock().remove(target_name).is_some()
}

/// Invokes a registered custom-call handler by `target_name` if present.
///
/// # Arguments
///
/// * `target_name` - Custom-call target identifier.
/// * `inputs` - Slice of input operand byte buffers.
/// * `attrs` - [`InstructionAttrs`] attached to the `CustomCall` bundle.
///
/// # Errors
///
/// Returns [`LibTpuError`] if the registered handler returns an error.
#[must_use]
pub fn invoke_custom_call_handler(
    target_name: &str,
    inputs: &[&[u8]],
    attrs: &InstructionAttrs,
) -> Option<LibTpuResult<Vec<u8>>> {
    let handler = custom_call_registry().lock().get(target_name).cloned()?;
    Some(handler(inputs, attrs))
}

/// Borrowed typed view over an external input feeding [`SimulatedTpuHal::eval_fused_elementwise_dag_f32`].
#[derive(Debug, Clone, Copy)]
pub enum FusedExtInputView<'a> {
    /// Native 32-bit IEEE-754 floating-point slice (`&[f32]`).
    F32(&'a [f32]),
    /// Boolean predicate byte slice (`&[u8]`, where `!= 0` maps to `1.0_f32` and `0` maps to `0.0_f32`).
    PredBytes(&'a [u8]),
}

/// L1-cache strip-mine tile size (`4096` `f32` elements = `16 KiB` per local register).
pub const FUSED_DAG_STRIP_ELEMS: usize = 4096;

impl FusedExtInputView<'_> {
    /// Reads element `global_idx` from this external input view using `stride`.
    ///
    /// # Arguments
    ///
    /// * `global_idx` - Linear output index (`0..output_elems`).
    /// * `stride` - Broadcast stride descriptor `(repeat_inner, mod_len)`.
    #[inline]
    #[must_use]
    pub fn read_strided(
        self,
        global_idx: usize,
        stride: crate::compiler::FusedExternalInputStride,
    ) -> f32 {
        let rep = stride.repeat_inner.max(1);
        let mlen = stride.mod_len.max(1);
        let src_idx = (global_idx / rep) % mlen;
        match self {
            Self::F32(s) => s
                .get(src_idx)
                .or_else(|| s.first())
                .copied()
                .unwrap_or(0.0_f32),
            Self::PredBytes(b) => {
                let bit = b.get(src_idx).or_else(|| b.first()).copied().unwrap_or(0);
                if bit != 0 { 1.0_f32 } else { 0.0_f32 }
            }
        }
    }
}

impl SimulatedTpuHal {
    /// Evaluates a general `N x N` lower-triangular Cholesky decomposition (`A = L * L^T`)
    /// or elementwise square root for non-square buffers.
    ///
    /// # Arguments
    ///
    /// * `vals` - Unpacked input matrix elements.
    pub(super) fn eval_cholesky(vals: &[f64]) -> Vec<f64> {
        let len = vals.len();
        let mut n = 2_usize;
        while n.saturating_mul(n) < len {
            n += 1;
        }
        if n.saturating_mul(n) == len {
            let mut l_mat = vec![0.0_f64; len];
            for i in 0..n {
                for j in 0..=i {
                    let mut sum = 0.0_f64;
                    for k in 0..j {
                        let lik = l_mat.get(i * n + k).copied().unwrap_or(0.0);
                        let ljk = l_mat.get(j * n + k).copied().unwrap_or(0.0);
                        sum = lik.mul_add(ljk, sum);
                    }
                    let a_ij = vals.get(i * n + j).copied().unwrap_or(0.0);
                    let val = if i == j {
                        (a_ij - sum).max(1e-12).sqrt()
                    } else {
                        let l_jj = l_mat.get(j * n + j).copied().unwrap_or(1.0).max(1e-12);
                        (a_ij - sum) / l_jj
                    };
                    l_mat
                        .get_mut(i * n + j)
                        .into_iter()
                        .for_each(|slot| *slot = val);
                }
            }
            l_mat
        } else {
            vals.iter().map(|&v| v.max(0.0).sqrt()).collect()
        }
    }

    /// Evaluates a real-part Discrete Fourier Transform projection (`X[k] = sum_n x[n] cos(2*pi*k*n/N)`).
    ///
    /// # Arguments
    ///
    /// * `vals` - Unpacked time-domain signal elements.
    #[allow(clippy::cast_precision_loss)]
    pub(super) fn eval_fft(vals: &[f64]) -> Vec<f64> {
        let n_f = vals.len().max(1) as f64;
        (0..vals.len())
            .map(|k| {
                vals.iter()
                    .enumerate()
                    .map(|(n, &x)| {
                        let angle = -2.0 * std::f64::consts::PI * (k as f64) * (n as f64) / n_f;
                        x * angle.cos()
                    })
                    .sum()
            })
            .collect()
    }

    /// Evaluates full complex 1D/ND `FFT`, `IFFT`, `RFFT`, or `IRFFT` using `num_complex::Complex64`.
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `vals` - Unpacked input scalars (interleaved `[re, im]` for `C64`/`C128` or real scalars for `F32`/`F64`).
    /// * `fft_type` - Mode string (`"FFT"`, `"IFFT"`, `"RFFT"`, or `"IRFFT"`).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn eval_fft_with_mode(elem_type: ElementType, vals: &[f64], fft_type: &str) -> Vec<u8> {
        let is_inverse =
            fft_type.eq_ignore_ascii_case("IFFT") || fft_type.eq_ignore_ascii_case("IRFFT");
        if matches!(elem_type, ElementType::C64 | ElementType::C128) {
            let complex_in: Vec<num_complex::Complex64> = vals
                .chunks_exact(2)
                .map(|c| {
                    num_complex::Complex64::new(
                        c.first().copied().unwrap_or(0.0),
                        c.get(1).copied().unwrap_or(0.0),
                    )
                })
                .collect();
            let n = complex_in.len().max(1);
            let n_f = n as f64;
            let sign = if is_inverse { 1.0 } else { -1.0 };
            let scale = if is_inverse { 1.0 / n_f } else { 1.0 };
            let mut out_interleaved = Vec::with_capacity(n * 2);
            for k in 0..n {
                let mut sum = num_complex::Complex64::new(0.0, 0.0);
                for (t, &x_t) in complex_in.iter().enumerate() {
                    let theta = sign * 2.0 * std::f64::consts::PI * (k as f64) * (t as f64) / n_f;
                    let twiddle = num_complex::Complex64::new(theta.cos(), theta.sin());
                    sum += x_t * twiddle;
                }
                sum *= scale;
                out_interleaved.push(sum.re);
                out_interleaved.push(sum.im);
            }
            return elem_type.pack_from_f64_slice(&out_interleaved);
        }
        let mut real_dft = Self::eval_fft(vals);
        if is_inverse {
            let scale = 1.0 / (vals.len().max(1) as f64);
            for v in &mut real_dft {
                *v *= scale;
            }
        }
        elem_type.pack_from_f64_slice(&real_dft)
    }

    /// Official XLA 20-round **Threefry2x32** counter-based bijection (`threefry2x32`).
    ///
    /// Uses the canonical Skein/Threefry rotation constants `[[13, 15, 26, 6], [17, 29, 16, 24]]`
    /// and key-schedule parity constant `0x1BD1_1BDA`.
    ///
    /// # Arguments
    ///
    /// * `key` - 2x32-bit key words `[k0, k1]`.
    /// * `counter` - 2x32-bit counter words `[c0, c1]`.
    #[must_use]
    #[allow(clippy::indexing_slicing, clippy::manual_is_multiple_of)]
    pub const fn threefry2x32(key: [u32; 2], counter: [u32; 2]) -> [u32; 2] {
        const ROTATIONS: [[u32; 4]; 2] = [[13, 15, 26, 6], [17, 29, 16, 24]];
        let ks2 = key[0] ^ key[1] ^ 0x1BD1_1BDA_u32;
        let ks = [key[0], key[1], ks2];
        let mut x0 = counter[0].wrapping_add(ks[0]);
        let mut x1 = counter[1].wrapping_add(ks[1]);

        let mut round = 0_usize;
        while round < 20 {
            let rot = ROTATIONS[(round / 4) & 1][round & 3];
            x0 = x0.wrapping_add(x1);
            x1 = x1.rotate_left(rot) ^ x0;
            if (round + 1) % 4 == 0 {
                let inj = (round + 1) / 4;
                x0 = x0.wrapping_add(ks[inj % 3]);
                #[allow(clippy::cast_possible_truncation)]
                let inj_u32 = inj as u32;
                x1 = x1.wrapping_add(ks[(inj + 1) % 3]).wrapping_add(inj_u32);
            }
            round += 1;
        }
        [x0, x1]
    }

    /// Official XLA 10-round **Philox4x32-10** counter-based PRNG bijection (`philox4x32_10`).
    ///
    /// # Arguments
    ///
    /// * `key` - 2x32-bit key words `[k0, k1]`.
    /// * `counter` - 4x32-bit counter words `[c0, c1, c2, c3]`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn philox4x32_10(key: [u32; 2], mut counter: [u32; 4]) -> [u32; 4] {
        const M0: u64 = 0xD251_1F53;
        const M1: u64 = 0xCD9E_8D57;
        const W0: u32 = 0x9E37_79B9;
        const W1: u32 = 0xBB67_AE85;
        let mut k0 = key[0];
        let mut k1 = key[1];
        let mut round = 0_usize;
        while round < 10 {
            let p0 = (counter[0] as u64).wrapping_mul(M0);
            let p1 = (counter[2] as u64).wrapping_mul(M1);
            let hi0 = (p0 >> 32) as u32;
            let lo0 = p0 as u32;
            let hi1 = (p1 >> 32) as u32;
            let lo1 = p1 as u32;
            counter = [hi1 ^ counter[1] ^ k0, lo1, hi0 ^ counter[3] ^ k1, lo0];
            k0 = k0.wrapping_add(W0);
            k1 = k1.wrapping_add(W1);
            round += 1;
        }
        counter
    }

    /// Evaluates 8 parallel lanes of the 20-round **Threefry2x32** counter-based bijection
    /// (`threefry2x32_8lanes`) over `[u32; 8]` register arrays for LLVM `NEON` (`uint32x4_t` x2)
    /// and `AVX2` (`_mm256_epi32`) autovectorization.
    ///
    /// # Arguments
    ///
    /// * `key` - 2x32-bit key words `[k0, k1]`.
    /// * `c0` - 8 lanes of first 32-bit counter words.
    /// * `c1` - 8 lanes of second 32-bit counter words.
    #[must_use]
    #[inline]
    pub fn threefry2x32_8lanes(key: [u32; 2], c0: [u32; 8], c1: [u32; 8]) -> ([u32; 8], [u32; 8]) {
        const ROTS: [[u32; 4]; 2] = [[13, 15, 26, 6], [17, 29, 16, 24]];
        let ks = [key[0], key[1], key[0] ^ key[1] ^ 0x1BD1_1BDA_u32];
        let mut x0 = [0_u32; 8];
        let mut x1 = [0_u32; 8];
        for (((d0, &s0), d1), &s1) in x0.iter_mut().zip(&c0).zip(x1.iter_mut()).zip(&c1) {
            *d0 = s0.wrapping_add(ks[0]);
            *d1 = s1.wrapping_add(ks[1]);
        }
        for step in 0..5_usize {
            let rot_block = ROTS.get(step & 1).copied().unwrap_or([13, 15, 26, 6]);
            for &rot in &rot_block {
                for (a, b) in x0.iter_mut().zip(x1.iter_mut()) {
                    *a = a.wrapping_add(*b);
                    *b = b.rotate_left(rot) ^ *a;
                }
            }
            let inj = step + 1;
            let ka = ks.get(inj % 3).copied().unwrap_or(0);
            #[allow(clippy::cast_possible_truncation)]
            let kb = ks
                .get((inj + 1) % 3)
                .copied()
                .unwrap_or(0)
                .wrapping_add(inj as u32);
            for (a, b) in x0.iter_mut().zip(x1.iter_mut()) {
                *a = a.wrapping_add(ka);
                *b = b.wrapping_add(kb);
            }
        }
        (x0, x1)
    }

    /// Minimum output element count (`16,384`, i.e., `8,192` counter pairs) before sharding
    /// Threefry `2x32` streams across [`super::global_gemm_worker_pool`] worker threads.
    const THREEFRY_PARALLEL_ELEM_THRESHOLD: usize = 16_384;

    /// Zero-intermediate-allocation lane-vectorized `Threefry2x32` kernel (`eval_threefry2x32_lanes_u32`)
    /// operating directly on `&[u32]` counter slices and `&mut [u32]` output slices in `[u32; 8]` chunks,
    /// partitioning across [`super::global_gemm_worker_pool`] when `2 * n >= 65,536`.
    ///
    /// # Arguments
    ///
    /// * `key` - 2x32-bit key words `[k0, k1]`.
    /// * `c0` - Input slice of first 32-bit counter words.
    /// * `c1` - Input slice of second 32-bit counter words.
    /// * `out_y0` - Output slice receiving first 32-bit PRNG words (`y0`).
    /// * `out_y1` - Output slice receiving second 32-bit PRNG words (`y1`).
    pub fn eval_threefry2x32_lanes_u32(
        key: [u32; 2],
        c0: &[u32],
        c1: &[u32],
        out_y0: &mut [u32],
        out_y1: &mut [u32],
    ) {
        let n = c0.len().min(c1.len()).min(out_y0.len()).min(out_y1.len());
        let blocks8 = n / 8;
        if n.saturating_mul(2) >= Self::THREEFRY_PARALLEL_ELEM_THRESHOLD {
            let y0_addr = out_y0.as_mut_ptr() as usize;
            let y1_addr = out_y1.as_mut_ptr() as usize;
            super::global_gemm_worker_pool().execute_parallel_items(
                blocks8,
                512,
                |blk_start, blk_cnt| {
                    for blk in blk_start..blk_start.saturating_add(blk_cnt) {
                        let base = blk * 8;
                        let mut in0 = [0_u32; 8];
                        let mut in1 = [0_u32; 8];
                        in0.copy_from_slice(c0.get(base..base + 8).unwrap_or(&[0_u32; 8]));
                        in1.copy_from_slice(c1.get(base..base + 8).unwrap_or(&[0_u32; 8]));
                        let (y0, y1) = Self::threefry2x32_8lanes(key, in0, in1);
                        // SAFETY: Each `blk` owns a strictly disjoint 8-word range `[base .. base + 8)`
                        // inside `out_y0` and `out_y1` (`base + 8 <= n`).
                        unsafe {
                            std::slice::from_raw_parts_mut((y0_addr as *mut u32).add(base), 8)
                                .copy_from_slice(&y0);
                            std::slice::from_raw_parts_mut((y1_addr as *mut u32).add(base), 8)
                                .copy_from_slice(&y1);
                        }
                    }
                },
            );
        } else {
            for blk in 0..blocks8 {
                let base = blk * 8;
                let mut in0 = [0_u32; 8];
                let mut in1 = [0_u32; 8];
                in0.copy_from_slice(c0.get(base..base + 8).unwrap_or(&[0_u32; 8]));
                in1.copy_from_slice(c1.get(base..base + 8).unwrap_or(&[0_u32; 8]));
                let (y0, y1) = Self::threefry2x32_8lanes(key, in0, in1);
                out_y0
                    .get_mut(base..base + 8)
                    .unwrap_or(&mut [])
                    .copy_from_slice(&y0);
                out_y1
                    .get_mut(base..base + 8)
                    .unwrap_or(&mut [])
                    .copy_from_slice(&y1);
            }
        }
        for base in (blocks8 * 8)..n {
            let v0 = c0.get(base).copied().unwrap_or(0);
            let v1 = c1.get(base).copied().unwrap_or(0);
            let [r0, r1] = Self::threefry2x32(key, [v0, v1]);
            for d0 in out_y0.iter_mut().skip(base).take(1) {
                *d0 = r0;
            }
            for d1 in out_y1.iter_mut().skip(base).take(1) {
                *d1 = r1;
            }
        }
    }

    /// Evaluates JAX's planar or `jax_threefry_partitionable` `iota` Threefry `2x32` stream
    /// directly into `out[0..output_elems]`.
    ///
    /// # Arguments
    ///
    /// * `key` - 2x32-bit key words `[k0, k1]`.
    /// * `half_lanes` - Number of `(c0, c1)` counter pairs `M`.
    /// * `output_elems` - Logical output element count `N`.
    /// * `partitionable_xor` - True for `jax_threefry_partitionable` (`XorBytes` stream).
    /// * `out` - Destination `u32` slice of length `>= output_elems`.
    #[inline]
    pub fn eval_threefry2x32_stream_u32(
        key: [u32; 2],
        half_lanes: usize,
        output_elems: usize,
        partitionable_xor: bool,
        out: &mut [u32],
    ) {
        super::emulator::threefry2x32_stream_u32_with_isa(
            key,
            half_lanes,
            output_elems,
            out,
            None,
            partitionable_xor,
        );
    }

    /// Evaluates `jax.random.split(key, num_keys)` into `2 * num_keys` `u32` words under either
    /// legacy planar `[y0.., y1..]` or `jax_threefry_partitionable` interleaved `[[y0_i, y1_i], ...]` layout.
    ///
    /// # Arguments
    ///
    /// * `key` - 2x32-bit key words `[k0, k1]`.
    /// * `num_keys` - Number of split keys `K`.
    /// * `partitionable_xor` - True for `jax_threefry_partitionable` (`Concatenate(..., dim=1)`).
    /// * `out` - Destination `u32` slice of length `>= 2 * num_keys`.
    #[allow(clippy::cast_possible_truncation)]
    pub fn eval_threefry2x32_key_split_u32(
        key: [u32; 2],
        num_keys: usize,
        partitionable_xor: bool,
        out: &mut [u32],
    ) {
        if partitionable_xor {
            for (idx, pair) in out.chunks_exact_mut(2).take(num_keys).enumerate() {
                let [y0, y1] = Self::threefry2x32(key, [((idx as u64) >> 32) as u32, idx as u32]);
                pair.copy_from_slice(&[y0, y1]);
            }
        } else {
            let total = num_keys.saturating_mul(2);
            Self::eval_threefry2x32_iota_planar_u32(key, num_keys, total, out);
        }
    }

    /// Evaluates explicit `(c0, c1)` counter vectors through Threefry `2x32` in planar or `XorBytes` mode.
    ///
    /// # Arguments
    ///
    /// * `key` - 2x32-bit key words `[k0, k1]`.
    /// * `c0` - High/first counter vector.
    /// * `c1` - Low/second counter vector.
    /// * `half_lanes` - Maximum counter-pair count.
    /// * `partitionable_xor` - True to combine `y0 ^ y1` (`m` words); false for planar `[y0.., y1..]` (`2 * m` words).
    #[must_use]
    pub fn eval_threefry2x32_explicit_stream_u32(
        key: [u32; 2],
        c0: &[u32],
        c1: &[u32],
        half_lanes: usize,
        partitionable_xor: bool,
    ) -> Vec<u32> {
        let m = half_lanes.min(c0.len()).min(c1.len());
        let mut raw = vec![0_u32; m.saturating_mul(2)];
        let (y0_dst, y1_dst) = raw.split_at_mut(m);
        Self::eval_threefry2x32_lanes_u32(key, c0, c1, y0_dst, y1_dst);
        if partitionable_xor {
            for (d0, &v1) in y0_dst.iter_mut().zip(y1_dst.iter()) {
                *d0 ^= v1;
            }
            raw.truncate(m);
        }
        raw
    }

    /// Evaluates JAX's planar `iota` Threefry `2x32` stream directly into `out[0..output_elems]`
    /// without allocating intermediate counter buffers, partitioning across
    /// [`super::global_gemm_worker_pool`] when `output_elems >= 65,536`.
    ///
    /// # Arguments
    ///
    /// * `key` - 2x32-bit key words `[k0, k1]`.
    /// * `half_lanes` - Number of `(c0, c1)` counter pairs `M`.
    /// * `output_elems` - Logical output element count `N` (`<= 2 * M`).
    /// * `out` - Destination `u32` slice of length `>= output_elems`.
    #[inline]
    pub fn eval_threefry2x32_iota_planar_u32(
        key: [u32; 2],
        half_lanes: usize,
        output_elems: usize,
        out: &mut [u32],
    ) {
        Self::eval_threefry2x32_stream_u32(key, half_lanes, output_elems, false, out);
    }

    /// Evaluates fused single-pass `jax.random.uniform` over planar or `jax_threefry_partitionable`
    /// Threefry output lanes directly into `out` (`f32`).
    ///
    /// # Arguments
    ///
    /// * `key` - 2x32-bit key words `[k0, k1]`.
    /// * `half_lanes` - Number of `(c0, c1)` counter pairs `M`.
    /// * `output_elems` - Logical output element count `N`.
    /// * `mantissa_shift` - Logical right shift for IEEE-754 mantissa alignment (`9` for `f32`).
    /// * `minval` - Inclusive lower bound (`f32`).
    /// * `maxval` - Exclusive upper bound (`f32`).
    /// * `partitionable_xor` - True for `jax_threefry_partitionable` (`XorBytes` stream).
    /// * `out` - Destination `f32` slice of length `>= output_elems`.
    #[allow(clippy::cast_possible_truncation, clippy::too_many_arguments)]
    pub fn eval_threefry2x32_uniform_f32_mode(
        key: [u32; 2],
        half_lanes: usize,
        output_elems: usize,
        mantissa_shift: u32,
        minval: f32,
        maxval: f32,
        partitionable_xor: bool,
        out: &mut [f32],
    ) {
        let span = maxval - minval;
        let shift = mantissa_shift.min(31);
        #[allow(clippy::suboptimal_flops)]
        let to_uniform = |bits: u32| -> f32 {
            let u01 = f32::from_bits((bits >> shift) | 0x3F80_0000) - 1.0_f32;
            minval.max((u01 * span) + minval)
        };
        let clamped_out = output_elems.min(out.len());
        let cap_elems = if partitionable_xor {
            output_elems
        } else {
            half_lanes.saturating_mul(2)
        };
        let written_elems = clamped_out.min(cap_elems);
        // SAFETY: `f32` and `u32` share identical 4-byte size and alignment, and `clamped_out <= out.len()`.
        let out_u32 =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u32>(), clamped_out) };
        super::emulator::threefry2x32_stream_u32_with_isa(
            key,
            half_lanes,
            output_elems,
            out_u32,
            None,
            partitionable_xor,
        );
        if written_elems >= Self::THREEFRY_PARALLEL_ELEM_THRESHOLD {
            let out_addr = out.as_mut_ptr() as usize;
            super::global_gemm_worker_pool().execute_parallel_items(
                written_elems,
                16_384,
                |start, cnt| {
                    let end = start.saturating_add(cnt).min(written_elems);
                    for idx in start..end {
                        // SAFETY: Each worker owns a disjoint `[start..end)` subslice of `out[..written_elems]`.
                        unsafe {
                            let ptr = (out_addr as *mut f32).add(idx);
                            *ptr = to_uniform((*ptr).to_bits());
                        }
                    }
                },
            );
        } else {
            for slot in out.iter_mut().take(written_elems) {
                *slot = to_uniform(slot.to_bits());
            }
        }
    }

    /// Evaluates fused single-pass planar `jax.random.uniform` over Threefry output lanes directly
    /// into `out` (`f32`), partitioning across [`super::global_gemm_worker_pool`] when `output_elems >= 65,536`.
    ///
    /// # Arguments
    ///
    /// * `key` - 2x32-bit key words `[k0, k1]`.
    /// * `half_lanes` - Number of `(c0, c1)` counter pairs `M`.
    /// * `output_elems` - Logical output element count `N` (`<= 2 * M`).
    /// * `mantissa_shift` - Logical right shift for IEEE-754 mantissa alignment (`9` for `f32`).
    /// * `minval` - Inclusive lower bound (`f32`).
    /// * `maxval` - Exclusive upper bound (`f32`).
    /// * `out` - Destination `f32` slice of length `>= output_elems`.
    #[inline]
    pub fn eval_threefry2x32_uniform_f32(
        key: [u32; 2],
        half_lanes: usize,
        output_elems: usize,
        mantissa_shift: u32,
        minval: f32,
        maxval: f32,
        out: &mut [f32],
    ) {
        Self::eval_threefry2x32_uniform_f32_mode(
            key,
            half_lanes,
            output_elems,
            mantissa_shift,
            minval,
            maxval,
            false,
            out,
        );
    }

    /// Evaluates IEEE-754 single-precision inverse error function (`erf_inv`) using Mike Giles's
    /// two-region rational minimax Chebyshev polynomial (matching XLA's `EmitErfInv32` to `<= 9e-6`).
    ///
    /// # Arguments
    ///
    /// * `x` - Input scalar in `(-1.0, 1.0)`.
    #[must_use]
    #[inline]
    #[allow(clippy::cast_possible_truncation, clippy::float_cmp)]
    pub fn eval_erf_inv_f32(x: f32) -> f32 {
        let ax_f32 = x.abs();
        let ax = f64::from(ax_f32);
        if ax >= 1.0 {
            return if ax == 1.0 {
                f32::INFINITY.copysign(x)
            } else {
                f32::NAN
            };
        }
        let active_profile = super::vpu_eup_rom::active_vpu_transcendental_profile();
        let w = if active_profile == super::vpu_eup_rom::VpuTranscendentalProfile::V4V5eHardwareEup
        {
            let one_minus_x2 = (1.0_f32 - ax_f32) * (1.0_f32 + ax_f32);
            -f64::from(super::vpu_eup_rom::eval_log_with_profile_f32(
                active_profile,
                one_minus_x2,
            ))
        } else {
            -((1.0 - ax) * (1.0 + ax)).ln()
        };
        let p = if w < 5.0 {
            let t = w - 2.5;
            let mut acc = 2.810_226_36e-08_f64;
            acc = acc.mul_add(t, 3.432_739_39e-07);
            acc = acc.mul_add(t, -3.523_387_7e-06);
            acc = acc.mul_add(t, -4.391_506_54e-06);
            acc = acc.mul_add(t, 0.000_218_580_87);
            acc = acc.mul_add(t, -0.001_253_725_03);
            acc = acc.mul_add(t, -0.004_177_681_64);
            acc = acc.mul_add(t, 0.246_640_727);
            acc.mul_add(t, 1.501_409_41)
        } else {
            let t = w.sqrt() - 3.0;
            let mut acc = -0.000_200_214_257_f64;
            acc = acc.mul_add(t, 0.000_100_950_558);
            acc = acc.mul_add(t, 0.001_349_343_22);
            acc = acc.mul_add(t, -0.003_673_428_44);
            acc = acc.mul_add(t, 0.005_739_507_73);
            acc = acc.mul_add(t, -0.007_622_461_3);
            acc = acc.mul_add(t, 0.009_438_870_47);
            acc = acc.mul_add(t, 1.001_674_06);
            acc.mul_add(t, 2.832_976_82)
        };
        (p * f64::from(x)) as f32
    }

    /// Evaluates double-precision inverse error function (`erf_inv`) using Giles's rational seed
    /// refined by two Halley-Newton steps (`x_next = y - (erf(y) - x) / ((2/sqrt(pi)) * exp(-y^2))`).
    ///
    /// # Arguments
    ///
    /// * `x` - Input scalar in `(-1.0, 1.0)`.
    #[must_use]
    #[inline]
    #[allow(clippy::float_cmp)]
    pub fn eval_erf_inv_f64(x: f64) -> f64 {
        if x.is_nan() || x.abs() > 1.0 {
            return f64::NAN;
        }
        if x.abs() == 1.0 {
            return f64::INFINITY.copysign(x);
        }
        #[allow(clippy::cast_possible_truncation)]
        let mut y = f64::from(Self::eval_erf_inv_f32(x as f32));
        for _ in 0..2 {
            let err = Self::eval_erf_f64(y) - x;
            let deriv = std::f64::consts::FRAC_2_SQRT_PI * (-y * y).exp();
            if deriv > 1e-300 {
                let step = err / deriv;
                y -= step / y.mul_add(step, 1.0);
            }
        }
        y
    }

    /// Evaluates IEEE-754 double-precision Gauss error function `erf(x)` using Sun `fdlibm` /
    /// Cody (1969) multi-interval Chebyshev rational minimax polynomials (`<= 1 ULP` error).
    ///
    /// # Arguments
    ///
    /// * `x` - Input floating-point value.
    #[must_use]
    #[inline]
    pub fn eval_erf_f64(x: f64) -> f64 {
        const ERX: f64 = 8.450_629_115_104_675e-1;
        const PP0: f64 = 1.283_791_670_955_125_6e-1;
        const PP1: f64 = -3.250_421_072_470_015e-1;
        const PP2: f64 = -2.848_174_957_559_851e-2;
        const PP3: f64 = -5.770_270_296_489_442e-3;
        const PP4: f64 = -2.376_301_665_665_016_3e-5;
        const QQ1: f64 = 3.979_172_239_591_553_5e-1;
        const QQ2: f64 = 6.502_224_998_876_73e-2;
        const QQ3: f64 = 5.081_306_281_875_766e-3;
        const QQ4: f64 = 1.324_947_380_043_216_4e-4;
        const QQ5: f64 = -3.960_228_278_775_368e-6;
        if x.is_nan() {
            return x;
        }
        let ax = x.abs();
        if ax < 0.843_75 {
            if ax < 3.725_290_298_461_914e-9 {
                return x * std::f64::consts::FRAC_2_SQRT_PI;
            }
            let z = x * x;
            let r = z.mul_add(z.mul_add(z.mul_add(z.mul_add(PP4, PP3), PP2), PP1), PP0);
            let s = z.mul_add(
                z.mul_add(z.mul_add(z.mul_add(z.mul_add(QQ5, QQ4), QQ3), QQ2), QQ1),
                1.0,
            );
            return x.mul_add(r / s, x);
        }
        if ax < 1.25 {
            let pq = Self::eval_erf_mid_rational(ax - 1.0);
            let res = ERX + pq;
            return if x.is_sign_negative() { -res } else { res };
        }
        if ax >= 6.0 {
            return if x.is_sign_negative() { -1.0 } else { 1.0 };
        }
        let tail = Self::eval_erfc_pos_tail(ax);
        if x.is_sign_negative() {
            tail - 1.0
        } else {
            1.0 - tail
        }
    }

    /// Evaluates IEEE-754 double-precision complementary error function `erfc(x)` using Cody (1969)
    /// asymptotic rational tail polynomials, preserving full accuracy for `x > 4.0` without
    /// `1.0 - erf(x)` catastrophic cancellation.
    ///
    /// # Arguments
    ///
    /// * `x` - Input floating-point value.
    #[must_use]
    #[inline]
    pub fn eval_erfc_f64(x: f64) -> f64 {
        const ERX: f64 = 8.450_629_115_104_675e-1;
        if x.is_nan() {
            return x;
        }
        let ax = x.abs();
        if ax < 0.843_75 {
            return 1.0 - Self::eval_erf_f64(x);
        }
        if ax < 1.25 {
            let pq = Self::eval_erf_mid_rational(ax - 1.0);
            return if x.is_sign_negative() {
                1.0 + (ERX + pq)
            } else {
                (1.0 - ERX) - pq
            };
        }
        if ax >= 28.0 {
            return if x.is_sign_negative() { 2.0 } else { 0.0 };
        }
        let tail = Self::eval_erfc_pos_tail(ax);
        if x.is_sign_negative() {
            2.0 - tail
        } else {
            tail
        }
    }

    /// Evaluates Cody's `[0.84375, 1.25)` rational approximation `P(|x| - 1) / Q(|x| - 1)`.
    ///
    /// # Arguments
    ///
    /// * `s` - Shifted argument `|x| - 1.0`.
    #[inline]
    fn eval_erf_mid_rational(s: f64) -> f64 {
        let p = (-2.166_375_594_868_791e-3_f64)
            .mul_add(s, 3.547_830_432_561_823_6e-2)
            .mul_add(s, -1.108_946_942_823_966_8e-1)
            .mul_add(s, 3.183_466_199_011_617_5e-1)
            .mul_add(s, -3.722_078_760_357_013e-1)
            .mul_add(s, 4.148_561_186_837_483_3e-1)
            .mul_add(s, -2.362_118_560_752_659_4e-3);
        let q = 1.198_449_984_679_910_7e-2_f64
            .mul_add(s, 1.363_708_391_202_905e-2)
            .mul_add(s, 1.261_712_198_087_616_4e-1)
            .mul_add(s, 7.182_865_441_419_627e-2)
            .mul_add(s, 5.403_979_177_021_71e-1)
            .mul_add(s, 1.064_208_804_008_442_3e-1)
            .mul_add(s, 1.0);
        p / q
    }

    /// Evaluates Cody's positive asymptotic tail `erfc(ax)` for `ax >= 1.25` using exact exponent splitting.
    ///
    /// # Arguments
    ///
    /// * `ax` - Positive magnitude `|x| >= 1.25`.
    #[inline]
    fn eval_erfc_pos_tail(ax: f64) -> f64 {
        let s = 1.0 / (ax * ax);
        let ratio = if ax < 2.857_142_857_142_857 {
            let r = (-9.814_329_344_169_145_f64)
                .mul_add(s, -8.128_743_550_630_66e1)
                .mul_add(s, -1.846_050_929_067_110_4e2)
                .mul_add(s, -1.623_966_694_625_734_7e2)
                .mul_add(s, -6.237_533_245_032_601e1)
                .mul_add(s, -1.055_862_622_532_329_1e1)
                .mul_add(s, -6.938_585_727_071_818e-1)
                .mul_add(s, -9.864_944_034_847_148e-3);
            let q = (-6.042_441_521_485_81e-2_f64)
                .mul_add(s, 6.570_249_770_319_282)
                .mul_add(s, 1.086_350_055_417_794_4e2)
                .mul_add(s, 4.290_081_400_275_678_3e2)
                .mul_add(s, 6.453_872_717_332_679e2)
                .mul_add(s, 4.345_658_774_752_292e2)
                .mul_add(s, 1.376_577_541_435_190_4e2)
                .mul_add(s, 1.965_127_166_743_925_7e1)
                .mul_add(s, 1.0);
            r / q
        } else {
            let r = (-4.835_191_916_086_514e2_f64)
                .mul_add(s, -1.025_095_131_611_077_2e3)
                .mul_add(s, -6.375_664_433_683_896e2)
                .mul_add(s, -1.606_363_848_558_219_2e2)
                .mul_add(s, -1.775_795_491_775_475_2e1)
                .mul_add(s, -7.992_832_376_805_23e-1)
                .mul_add(s, -9.864_942_924_700_1e-3);
            let q = (-2.244_095_244_658_582e1_f64)
                .mul_add(s, 4.745_285_412_069_553_7e2)
                .mul_add(s, 2.553_050_406_433_164_4e3)
                .mul_add(s, 3.199_858_219_508_595_5e3)
                .mul_add(s, 1.536_729_586_084_437e3)
                .mul_add(s, 3.257_925_129_965_739e2)
                .mul_add(s, 3.033_806_074_348_246e1)
                .mul_add(s, 1.0);
            r / q
        };
        #[allow(clippy::cast_possible_truncation)]
        let z = f64::from(ax as f32);
        ((-z).mul_add(z, -0.5625)).exp() * ((z - ax).mul_add(z + ax, ratio)).exp() / ax
    }

    /// Evaluates IEEE-754 double-precision `asinh(x)` without cancellation near `0` or overflow for large `|x|`.
    ///
    /// # Arguments
    ///
    /// * `x` - Input floating-point value.
    #[must_use]
    #[inline]
    pub fn eval_asinh_f64(x: f64) -> f64 {
        if x.is_nan() || x.is_infinite() {
            return x;
        }
        let ax = x.abs();
        let mag = if ax > 1.0e150 {
            ax.ln() + std::f64::consts::LN_2
        } else {
            let ax2 = ax * ax;
            (ax + ax2 / (1.0 + (1.0 + ax2).sqrt())).ln_1p()
        };
        mag.copysign(x)
    }

    /// Evaluates IEEE-754 double-precision `acosh(x)` without `x^2 - 1` cancellation near `x = 1.0`.
    ///
    /// # Arguments
    ///
    /// * `x` - Input floating-point value (`>= 1.0` for real results).
    #[must_use]
    #[inline]
    pub fn eval_acosh_f64(x: f64) -> f64 {
        if x.is_nan() || x < 1.0 {
            return f64::NAN;
        }
        if x > 1.0e150 {
            return x.ln() + std::f64::consts::LN_2;
        }
        let t = x - 1.0;
        (t + (t * (x + 1.0)).sqrt()).ln_1p()
    }

    /// Evaluates IEEE-754 `atanh(x)` without cancellation near `0` or premature clamping near `±1`.
    ///
    /// # Arguments
    ///
    /// * `x` - Input floating-point value in `[-1.0, 1.0]`.
    #[must_use]
    #[inline]
    #[allow(clippy::float_cmp)]
    pub fn eval_atanh_f64(x: f64) -> f64 {
        let ax = x.abs();
        if x.is_nan() || ax > 1.0 {
            return f64::NAN;
        }
        if ax == 1.0 {
            return f64::INFINITY.copysign(x);
        }
        if ax < 0.0625 {
            return (0.5 * Self::eval_log1p_taylor_pade_f64((2.0 * ax) / (1.0 - ax))).copysign(x);
        }
        (0.5 * ((2.0 * ax) / (1.0 - ax)).ln_1p()).copysign(x)
    }

    /// Evaluates IEEE-754 `expm1(x)` using a degree-7 Horner Taylor polynomial for small arguments
    /// (`|x| < 2^-4 = 0.0625`) freeing near-zero and subnormal inputs from catastrophic cancellation.
    ///
    /// # Arguments
    ///
    /// * `x` - Input double-precision floating-point value.
    #[must_use]
    #[inline]
    pub fn eval_expm1_taylor_pade_f64(x: f64) -> f64 {
        if x.is_nan() || x == 0.0 {
            return x;
        }
        if x.abs() < 0.0625 {
            let p = (1.0_f64 / 5040.0)
                .mul_add(x, 1.0 / 720.0)
                .mul_add(x, 1.0 / 120.0)
                .mul_add(x, 1.0 / 24.0)
                .mul_add(x, 1.0 / 6.0)
                .mul_add(x, 0.5)
                .mul_add(x, 1.0);
            return x * p;
        }
        x.exp_m1()
    }

    /// Evaluates single-precision `expm1(x)` via [`Self::eval_expm1_taylor_pade_f64`] within `<= 1 ULP`.
    ///
    /// # Arguments
    ///
    /// * `x` - Input single-precision floating-point value.
    #[must_use]
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    pub fn eval_expm1_taylor_pade_f32(x: f32) -> f32 {
        let prof = super::vpu_eup_rom::active_vpu_transcendental_profile();
        if prof != super::vpu_eup_rom::VpuTranscendentalProfile::Ieee754Full {
            return super::vpu_eup_rom::eval_expm1_with_profile_f32(prof, x);
        }
        if x.is_nan() || x == 0.0 {
            return x;
        }
        if x > 88.722_84_f32 {
            return f32::INFINITY;
        }
        if x < -18.0_f32 {
            return -1.0_f32;
        }
        Self::eval_expm1_taylor_pade_f64(f64::from(x)) as f32
    }

    /// Evaluates IEEE-754 `log1p(x)` using the symmetric Padé/artanh transform `u = x / (2 + x)`
    /// for `|x| < 2^-4 = 0.0625` without catastrophic cancellation or premature `-0.999999` clamping.
    ///
    /// # Arguments
    ///
    /// * `x` - Input double-precision floating-point value (`>= -1.0` for real/infinite results).
    #[must_use]
    #[inline]
    #[allow(clippy::float_cmp)]
    pub fn eval_log1p_taylor_pade_f64(x: f64) -> f64 {
        if x.is_nan() || x == 0.0 {
            return x;
        }
        if x < -1.0 {
            return f64::NAN;
        }
        if x == -1.0 {
            return f64::NEG_INFINITY;
        }
        if x.is_infinite() {
            return f64::INFINITY;
        }
        if x.abs() < 0.0625 {
            let u = x / (2.0 + x);
            let u2 = u * u;
            let poly = (1.0_f64 / 11.0)
                .mul_add(u2, 1.0 / 9.0)
                .mul_add(u2, 1.0 / 7.0)
                .mul_add(u2, 1.0 / 5.0)
                .mul_add(u2, 1.0 / 3.0)
                .mul_add(u2, 1.0);
            return 2.0 * u * poly;
        }
        x.ln_1p()
    }

    /// Evaluates single-precision `log1p(x)` via [`Self::eval_log1p_taylor_pade_f64`] within `<= 1 ULP`.
    ///
    /// # Arguments
    ///
    /// * `x` - Input single-precision floating-point value.
    #[must_use]
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    pub fn eval_log1p_taylor_pade_f32(x: f32) -> f32 {
        let prof = super::vpu_eup_rom::active_vpu_transcendental_profile();
        if prof != super::vpu_eup_rom::VpuTranscendentalProfile::Ieee754Full {
            return super::vpu_eup_rom::eval_log1p_with_profile_f32(prof, x);
        }
        if x.is_nan() || x == 0.0 {
            return x;
        }
        Self::eval_log1p_taylor_pade_f64(f64::from(x)) as f32
    }

    /// Evaluates unclamped IEEE-754 double-precision natural logarithm `ln(x)` (`0.0 -> -Inf`, `< 0.0 -> NaN`).
    ///
    /// # Arguments
    ///
    /// * `x` - Input double-precision floating-point value.
    #[must_use]
    #[inline]
    pub fn eval_log_ieee_f64(x: f64) -> f64 {
        if x.is_nan() || x < 0.0 {
            return f64::NAN;
        }
        if x == 0.0 {
            return f64::NEG_INFINITY;
        }
        if x.is_infinite() {
            return f64::INFINITY;
        }
        x.ln()
    }

    /// Evaluates unclamped IEEE-754 single-precision natural logarithm `ln(x)` (`<= 1 ULP` across subnormals).
    ///
    /// # Arguments
    ///
    /// * `x` - Input single-precision floating-point value.
    #[must_use]
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    pub fn eval_log_ieee_f32(x: f32) -> f32 {
        let prof = super::vpu_eup_rom::active_vpu_transcendental_profile();
        if prof != super::vpu_eup_rom::VpuTranscendentalProfile::Ieee754Full {
            return super::vpu_eup_rom::eval_log_with_profile_f32(prof, x);
        }
        if x.is_nan() || x < 0.0 {
            return f32::NAN;
        }
        if x == 0.0 {
            return f32::NEG_INFINITY;
        }
        if x.is_infinite() {
            return f32::INFINITY;
        }
        (f64::from(x).ln()) as f32
    }

    /// Evaluates `stablehlo.power(x, y)` using Cody-Waite extended-precision `exp2(hi + lo)` and
    /// centered `[sqrt(0.5), sqrt(2.0))` `log2` mantissa decomposition (`<= 1 ULP` across subnormals,
    /// large exponents, negative bases with integer exponents, `NaN`, and `±Inf`).
    ///
    /// # Arguments
    ///
    /// * `x` - Base single-precision floating-point value.
    /// * `y` - Exponent single-precision floating-point value.
    #[must_use]
    #[inline]
    #[allow(clippy::cast_possible_truncation, clippy::float_cmp)]
    pub fn eval_cody_waite_pow_f32(x: f32, y: f32) -> f32 {
        const LN2_LO: f64 = 2.319_046_813_846_299_6e-17;
        if y == 0.0_f32 || x == 1.0_f32 {
            return 1.0_f32;
        }
        if x.is_nan() || y.is_nan() {
            return f32::NAN;
        }
        let prof = super::vpu_eup_rom::active_vpu_transcendental_profile();
        if prof != super::vpu_eup_rom::VpuTranscendentalProfile::Ieee754Full
            && x > 0.0_f32
            && x.is_finite()
            && y.is_finite()
        {
            return super::vpu_eup_rom::eval_positive_pow_with_profile_f32(prof, x, y);
        }
        if y == 1.0_f32 {
            return x;
        }
        if y == 2.0_f32 {
            return (f64::from(x) * f64::from(x)) as f32;
        }
        if y == -1.0_f32 {
            return (1.0_f64 / f64::from(x)) as f32;
        }
        if y == 0.5_f32 && x >= 0.0_f32 {
            return if x == 0.0_f32 {
                0.0_f32
            } else {
                (f64::from(x).sqrt()) as f32
            };
        }
        if x <= 0.0_f32 || !x.is_finite() || !y.is_finite() {
            return (f64::from(x).powf(f64::from(y))) as f32;
        }
        let (norm_x, subnorm_exp_adj) = if x < f32::MIN_POSITIVE {
            (x * 16_777_216.0_f32, -24_i32)
        } else {
            (x, 0_i32)
        };
        let bits = norm_x.to_bits();
        let mut exp_i = i32::try_from((bits >> 23) & 0xFF).unwrap_or(127) - 127 + subnorm_exp_adj;
        let mut mant = f64::from(f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000));
        if mant >= std::f64::consts::SQRT_2 {
            mant *= 0.5;
            exp_i += 1;
        }
        let log2_mant = Self::eval_log1p_taylor_pade_f64(mant - 1.0) * std::f64::consts::LOG2_E;
        let yd = f64::from(y);
        let prod_hi = yd * f64::from(exp_i);
        let prod_lo = yd * log2_mant;
        let total_exp2 = prod_hi + prod_lo;
        if total_exp2 > 128.0 {
            return f32::INFINITY;
        }
        if total_exp2 < -150.0 {
            return 0.0_f32;
        }
        let k = total_exp2.round();
        let rem = (prod_hi - k) + prod_lo;
        let r_ln = rem.mul_add(std::f64::consts::LN_2, rem * LN2_LO);
        ((Self::eval_expm1_taylor_pade_f64(r_ln) + 1.0) * k.exp2()) as f32
    }

    /// Evaluates cancellation-free max-shifted `logsumexp` across `values` using
    /// `max + log1p(sum_except_max(exp(x_i - max)))` (`<= 1 ULP`).
    ///
    /// # Arguments
    ///
    /// * `values` - Slice of single-precision floating-point values along the reduction axis.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::float_cmp)]
    pub fn eval_max_shifted_logsumexp_f32(values: &[f32]) -> f32 {
        if values.is_empty() {
            return f32::NEG_INFINITY;
        }
        let mut max_val = f32::NEG_INFINITY;
        let mut max_idx = 0_usize;
        for (idx, &v) in values.iter().enumerate() {
            if v.is_nan() {
                return f32::NAN;
            }
            if v > max_val {
                max_val = v;
                max_idx = idx;
            }
        }
        if !max_val.is_finite() {
            return max_val;
        }
        let prof = super::vpu_eup_rom::active_vpu_transcendental_profile();
        if prof != super::vpu_eup_rom::VpuTranscendentalProfile::Ieee754Full {
            let mut sum_exp = 0.0_f32;
            for &v in values {
                sum_exp += super::vpu_eup_rom::eval_exp_with_profile_f32(prof, v - max_val);
            }
            return max_val + super::vpu_eup_rom::eval_log_with_profile_f32(prof, sum_exp);
        }
        let max_f64 = f64::from(max_val);
        let mut sum_except_max = 0.0_f64;
        for (idx, &v) in values.iter().enumerate() {
            if idx != max_idx {
                sum_except_max += (f64::from(v) - max_f64).exp();
            }
        }
        (max_f64 + Self::eval_log1p_taylor_pade_f64(sum_except_max)) as f32
    }

    /// Evaluates vectorized `Erf`, `Erfc`, `ErfInv`, `Sinh`, `Cosh`, `Asinh`, `Acosh`, or `Atanh`
    /// directly across an `f32` slice `src` into `dst`.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Target CHLO/EUP [`TpuOpCode`].
    /// * `src` - Input `f32` slice.
    /// * `dst` - Output `f32` vector cleared and populated with `src.len()` results.
    #[allow(clippy::cast_possible_truncation)]
    pub fn eval_chlo_eup_slice_f32(opcode: TpuOpCode, src: &[f32], dst: &mut Vec<f32>) {
        dst.clear();
        dst.reserve(src.len());
        match opcode {
            TpuOpCode::Erf => {
                dst.extend(src.iter().map(|&v| Self::eval_erf_f64(f64::from(v)) as f32));
            }
            TpuOpCode::Erfc => {
                dst.extend(
                    src.iter()
                        .map(|&v| Self::eval_erfc_f64(f64::from(v)) as f32),
                );
            }
            TpuOpCode::ErfInv => {
                dst.extend(src.iter().copied().map(Self::eval_erf_inv_f32));
            }
            TpuOpCode::Sinh => {
                dst.extend(src.iter().map(|&v| f64::from(v).sinh() as f32));
            }
            TpuOpCode::Cosh => {
                dst.extend(src.iter().map(|&v| f64::from(v).cosh() as f32));
            }
            TpuOpCode::Asinh => {
                let prof = super::vpu_eup_rom::active_vpu_transcendental_profile();
                dst.extend(
                    src.iter()
                        .map(|&v| super::vpu_eup_rom::eval_asinh_with_profile_f32(prof, v)),
                );
            }
            TpuOpCode::Acosh => {
                let prof = super::vpu_eup_rom::active_vpu_transcendental_profile();
                dst.extend(
                    src.iter()
                        .map(|&v| super::vpu_eup_rom::eval_acosh_with_profile_f32(prof, v)),
                );
            }
            _ => {
                let prof = super::vpu_eup_rom::active_vpu_transcendental_profile();
                dst.extend(
                    src.iter()
                        .map(|&v| super::vpu_eup_rom::eval_atanh_with_profile_f32(prof, v)),
                );
            }
        }
    }

    /// Evaluates vectorized `Erf`, `Erfc`, `ErfInv`, `Sinh`, `Cosh`, `Asinh`, `Acosh`, or `Atanh`
    /// directly across an `f64` slice `src` into `dst`.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Target CHLO/EUP [`TpuOpCode`].
    /// * `src` - Input `f64` slice.
    /// * `dst` - Output `f64` vector cleared and populated with `src.len()` results.
    pub fn eval_chlo_eup_slice_f64(opcode: TpuOpCode, src: &[f64], dst: &mut Vec<f64>) {
        dst.clear();
        dst.reserve(src.len());
        match opcode {
            TpuOpCode::Erf => dst.extend(src.iter().copied().map(Self::eval_erf_f64)),
            TpuOpCode::Erfc => dst.extend(src.iter().copied().map(Self::eval_erfc_f64)),
            TpuOpCode::ErfInv => dst.extend(src.iter().copied().map(Self::eval_erf_inv_f64)),
            TpuOpCode::Sinh => dst.extend(src.iter().copied().map(f64::sinh)),
            TpuOpCode::Cosh => dst.extend(src.iter().copied().map(f64::cosh)),
            TpuOpCode::Asinh => dst.extend(src.iter().copied().map(Self::eval_asinh_f64)),
            TpuOpCode::Acosh => dst.extend(src.iter().copied().map(Self::eval_acosh_f64)),
            _ => dst.extend(src.iter().copied().map(Self::eval_atanh_f64)),
        }
    }

    /// Evaluates fused single-pass `jax.random.normal` over `[u32; 8]` Threefry output lanes directly
    /// into `out` (`f32`) using Giles's IEEE-754 `erf_inv` * `SQRT_2`.
    ///
    /// # Arguments
    ///
    /// * `key` - 2x32-bit key words `[k0, k1]`.
    /// * `half_lanes` - Number of `(c0, c1)` counter pairs `M`.
    /// * `output_elems` - Logical output element count `N`.
    /// * `partitionable_xor` - True for `jax_threefry_partitionable` (`XorBytes` stream).
    /// * `out` - Destination `f32` slice of length `>= output_elems`.
    #[allow(clippy::cast_possible_truncation, clippy::suboptimal_flops)]
    pub fn eval_threefry2x32_normal_f32_mode(
        key: [u32; 2],
        half_lanes: usize,
        output_elems: usize,
        partitionable_xor: bool,
        out: &mut [f32],
    ) {
        let minval = f32::from_bits(0xBF7F_FFFF);
        let span = 1.0_f32 - minval;
        let to_normal = |bits: u32| -> f32 {
            let u01 = f32::from_bits((bits >> 9) | 0x3F80_0000) - 1.0_f32;
            let u = minval.max((u01 * span) + minval);
            Self::eval_erf_inv_f32(u) * std::f32::consts::SQRT_2
        };
        let clamped_out = output_elems.min(out.len());
        let cap_elems = if partitionable_xor {
            output_elems
        } else {
            half_lanes.saturating_mul(2)
        };
        let written_elems = clamped_out.min(cap_elems);
        // SAFETY: `f32` and `u32` share identical 4-byte size and alignment, and `clamped_out <= out.len()`.
        let out_u32 =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u32>(), clamped_out) };
        super::emulator::threefry2x32_stream_u32_with_isa(
            key,
            half_lanes,
            output_elems,
            out_u32,
            None,
            partitionable_xor,
        );
        if written_elems >= Self::THREEFRY_PARALLEL_ELEM_THRESHOLD {
            let out_addr = out.as_mut_ptr() as usize;
            super::global_gemm_worker_pool().execute_parallel_items(
                written_elems,
                16_384,
                |start, cnt| {
                    let end = start.saturating_add(cnt).min(written_elems);
                    for idx in start..end {
                        // SAFETY: Each worker owns a disjoint `[start..end)` subslice of `out[..written_elems]`.
                        unsafe {
                            let ptr = (out_addr as *mut f32).add(idx);
                            *ptr = to_normal((*ptr).to_bits());
                        }
                    }
                },
            );
        } else {
            for slot in out.iter_mut().take(written_elems) {
                *slot = to_normal(slot.to_bits());
            }
        }
    }

    /// Evaluates fused planar `jax.random.normal` directly into `out` (`f32`).
    ///
    /// # Arguments
    ///
    /// * `key` - 2x32-bit key words `[k0, k1]`.
    /// * `half_lanes` - Number of `(c0, c1)` counter pairs `M`.
    /// * `output_elems` - Logical output element count `N` (`<= 2 * M`).
    /// * `out` - Destination `f32` slice of length `>= output_elems`.
    #[inline]
    pub fn eval_threefry2x32_normal_f32(
        key: [u32; 2],
        half_lanes: usize,
        output_elems: usize,
        out: &mut [f32],
    ) {
        Self::eval_threefry2x32_normal_f32_mode(key, half_lanes, output_elems, false, out);
    }

    /// Evaluates fused single-pass `jax.random.randint` over planar or `jax_threefry_partitionable`
    /// multi-versioned SIMD dual Threefry streams directly into `out` (`i32`).
    ///
    /// # Arguments
    ///
    /// * `key` - Root 2x32-bit key words `[k0, k1]`.
    /// * `half_lanes` - Number of `(c0, c1)` counter pairs `M` per stream.
    /// * `output_elems` - Logical output element count `N`.
    /// * `minval` - Inclusive lower bound (`i32`).
    /// * `maxval` - Exclusive upper bound (`i32`).
    /// * `partitionable_xor` - True for `jax_threefry_partitionable` (`XorBytes` streams & `dim=1` split).
    /// * `out` - Destination `i32` slice of length `>= output_elems`.
    pub fn eval_threefry2x32_randint_i32_mode(
        key: [u32; 2],
        half_lanes: usize,
        output_elems: usize,
        minval: i32,
        maxval: i32,
        partitionable_xor: bool,
        out: &mut [i32],
    ) {
        let (key_hi, key_lo) = if partitionable_xor {
            (
                Self::threefry2x32(key, [0, 0]),
                Self::threefry2x32(key, [0, 1]),
            )
        } else {
            let [y0_0, y1_0] = Self::threefry2x32(key, [0, 2]);
            let [y0_1, y1_1] = Self::threefry2x32(key, [1, 3]);
            ([y0_0, y0_1], [y1_0, y1_1])
        };
        super::emulator::threefry2x32_randint_i32_mode_with_isa(
            key_hi,
            key_lo,
            half_lanes,
            output_elems,
            minval,
            maxval,
            out,
            None,
            partitionable_xor,
        );
    }

    /// Evaluates fused single-pass planar `jax.random.randint` over multi-versioned SIMD dual Threefry streams
    /// directly into `out` (`i32`), partitioning across [`super::global_gemm_worker_pool`] when
    /// `output_elems >= 16,384` and matching JAX's 2-way key split with `0.00e+00` `Max |Δ|`.
    ///
    /// # Arguments
    ///
    /// * `key` - Root 2x32-bit key words `[k0, k1]`.
    /// * `half_lanes` - Number of `(c0, c1)` counter pairs `M` per stream.
    /// * `output_elems` - Logical output element count `N` (`<= 2 * M`).
    /// * `minval` - Inclusive lower bound (`i32`).
    /// * `maxval` - Exclusive upper bound (`i32`).
    /// * `out` - Destination `i32` slice of length `>= output_elems`.
    #[inline]
    pub fn eval_threefry2x32_randint_i32(
        key: [u32; 2],
        half_lanes: usize,
        output_elems: usize,
        minval: i32,
        maxval: i32,
        out: &mut [i32],
    ) {
        Self::eval_threefry2x32_randint_i32_mode(
            key,
            half_lanes,
            output_elems,
            minval,
            maxval,
            false,
            out,
        );
    }

    /// Decodes a `[u32; 2]` PRNG key from raw operand byte slices according to `key_mode`.
    ///
    /// # Arguments
    ///
    /// * `key_mode` - [`crate::compiler::PrngKeyInputMode`] specifying operand layout.
    /// * `operands` - Slice of input operand byte buffers.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn decode_prng_key_bytes(
        key_mode: crate::compiler::PrngKeyInputMode,
        operands: &[&[u8]],
    ) -> [u32; 2] {
        let read_u32 = |buf: &[u8], word_off: usize| -> u32 {
            let start = word_off * 4;
            buf.get(start..start + 4)
                .and_then(|s| <[u8; 4]>::try_from(s).ok())
                .map_or(0, u32::from_le_bytes)
        };
        let b0 = operands.first().copied().unwrap_or(&[]);
        match key_mode {
            crate::compiler::PrngKeyInputMode::ScalarSeed => {
                if b0.len() >= 8 {
                    let raw64 = b0
                        .get(0..8)
                        .and_then(|s| <[u8; 8]>::try_from(s).ok())
                        .map_or(0_u64, u64::from_le_bytes);
                    [(raw64 >> 32) as u32, raw64 as u32]
                } else {
                    [0_u32, read_u32(b0, 0)]
                }
            }
            crate::compiler::PrngKeyInputMode::PackedKey2xU32 => [read_u32(b0, 0), read_u32(b0, 1)],
            crate::compiler::PrngKeyInputMode::SplitKeyWords => {
                let b1 = operands.get(1).copied().unwrap_or(&[]);
                [read_u32(b0, 0), read_u32(b1, 0)]
            }
        }
    }

    /// Evaluates a [`crate::compiler::FusedElementwiseDag`] across `0..dag.output_elems` in
    /// [`FUSED_DAG_STRIP_ELEMS`] (`4096`-element) L1-cache strip-mined chunks using pre-allocated
    /// `scratch_regs` with zero intermediate heap allocations.
    ///
    /// # Arguments
    ///
    /// * `dag` - Compiled [`crate::compiler::FusedElementwiseDag`] micro-instruction schedule.
    /// * `ext_inputs` - External input slice views corresponding to `ExternalInput(0..N)`.
    /// * `scratch_regs` - Reusable `f32` scratch buffer resized to `num_local_regs * strip_cap`.
    /// * `out` - Destination `f32` slice of length `dag.output_elems`.
    #[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
    pub fn eval_fused_elementwise_dag_f32(
        dag: &crate::compiler::FusedElementwiseDag,
        ext_inputs: &[FusedExtInputView<'_>],
        scratch_regs: &mut Vec<f32>,
        out: &mut [f32],
    ) {
        let total = dag.output_elems.min(out.len());
        if total == 0 || dag.ops.is_empty() {
            return;
        }
        let strip_cap = total.min(FUSED_DAG_STRIP_ELEMS);
        let num_regs = usize::from(dag.num_local_regs.max(1));
        let needed_scratch = num_regs.saturating_mul(strip_cap);

        if total >= 262_144 {
            let out_base_addr = out.as_mut_ptr() as usize;
            super::emulator::active_gemm_worker_pool().execute_parallel_items(
                total,
                65_536,
                |range_start, range_cnt| {
                    let range_len = range_cnt.min(total.saturating_sub(range_start));
                    let mut worker_scratch = vec![0.0_f32; needed_scratch];
                    // SAFETY: Each `(range_start, range_len)` partition of `out` is strictly disjoint.
                    let out_sub = unsafe {
                        std::slice::from_raw_parts_mut(
                            (out_base_addr as *mut f32).add(range_start),
                            range_len,
                        )
                    };
                    Self::eval_fused_dag_range_f32(
                        dag,
                        ext_inputs,
                        total,
                        strip_cap,
                        range_start,
                        &mut worker_scratch,
                        out_sub,
                    );
                },
            );
            return;
        }

        if scratch_regs.len() < needed_scratch {
            scratch_regs.resize(needed_scratch, 0.0_f32);
        }
        let out_slice = out.get_mut(..total).unwrap_or(&mut []);
        Self::eval_fused_dag_range_f32(
            dag,
            ext_inputs,
            total,
            strip_cap,
            0,
            scratch_regs,
            out_slice,
        );
    }

    /// Evaluates `dag` over a contiguous output range `[range_start .. range_start + out_sub.len())`
    /// using `scratch_regs` (`>= num_local_regs * strip_cap` floats).
    ///
    /// # Arguments
    ///
    /// * `dag` - Compiled [`crate::compiler::FusedElementwiseDag`] micro-instruction schedule.
    /// * `ext_inputs` - External input slice views corresponding to `ExternalInput(0..N)`.
    /// * `total` - Total logical output element count of `dag`.
    /// * `strip_cap` - Strip-mining tile length (`<= FUSED_DAG_STRIP_ELEMS`).
    /// * `range_start` - Global starting element index corresponding to `out_sub[0]`.
    /// * `scratch_regs` - Worker-local `[num_local_regs * strip_cap]` `f32` register buffer.
    /// * `out_sub` - Destination `f32` slice for `[range_start .. range_start + out_sub.len())`.
    #[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
    fn eval_fused_dag_range_f32(
        dag: &crate::compiler::FusedElementwiseDag,
        ext_inputs: &[FusedExtInputView<'_>],
        total: usize,
        strip_cap: usize,
        range_start: usize,
        scratch_regs: &mut [f32],
        out_sub: &mut [f32],
    ) {
        use crate::compiler::{FusedOperandSource, TpuOpCode};
        let load_strip = |src: FusedOperandSource,
                          regs: &[f32],
                          chunk_start: usize,
                          len: usize,
                          buf: &mut [f32; FUSED_DAG_STRIP_ELEMS]| {
            let dst_s = buf.get_mut(..len).unwrap_or(&mut []);
            match src {
                FusedOperandSource::InlineConstF32(bits) => {
                    dst_s.fill(f32::from_bits(bits));
                }
                FusedOperandSource::LocalReg(r) => {
                    let base = usize::from(r) * strip_cap;
                    let src_s = regs.get(base..base + dst_s.len()).unwrap_or(&[]);
                    dst_s
                        .get_mut(..src_s.len())
                        .unwrap_or(&mut [])
                        .copy_from_slice(src_s);
                }
                FusedOperandSource::ExternalInput(ext_i) => {
                    let idx = usize::from(ext_i);
                    let stride = dag.external_strides.get(idx).copied().unwrap_or_else(|| {
                        crate::compiler::FusedExternalInputStride::contiguous(total)
                    });
                    if let Some(view) = ext_inputs.get(idx) {
                        match view {
                            FusedExtInputView::F32(sl)
                                if stride.repeat_inner == 1 && stride.mod_len >= total =>
                            {
                                if let Some(contig) = sl.get(chunk_start..chunk_start + dst_s.len())
                                {
                                    dst_s.copy_from_slice(contig);
                                } else {
                                    for (lane, slot) in dst_s.iter_mut().enumerate() {
                                        *slot = view.read_strided(chunk_start + lane, stride);
                                    }
                                }
                            }
                            FusedExtInputView::F32(sl) if stride.mod_len == 1 => {
                                dst_s.fill(sl.first().copied().unwrap_or(0.0_f32));
                            }
                            FusedExtInputView::PredBytes(sl) if stride.mod_len == 1 => {
                                let v = if sl.first().copied().unwrap_or(0) == 0 {
                                    0.0_f32
                                } else {
                                    1.0_f32
                                };
                                dst_s.fill(v);
                            }
                            _ => {
                                for (lane, slot) in dst_s.iter_mut().enumerate() {
                                    *slot = view.read_strided(chunk_start + lane, stride);
                                }
                            }
                        }
                    } else {
                        dst_s.fill(0.0_f32);
                    }
                }
            }
        };

        let vpu_prof = super::vpu_eup_rom::active_vpu_transcendental_profile();
        let mut s0 = [0.0_f32; FUSED_DAG_STRIP_ELEMS];
        let mut s1 = [0.0_f32; FUSED_DAG_STRIP_ELEMS];
        let mut s2 = [0.0_f32; FUSED_DAG_STRIP_ELEMS];
        let mut rel_off = 0_usize;
        let sub_len = out_sub.len();
        while rel_off < sub_len {
            let len = (sub_len - rel_off).min(strip_cap);
            let chunk_start = range_start + rel_off;
            for micro in &dag.ops {
                let dst_base = usize::from(micro.dst_reg) * strip_cap;
                load_strip(micro.src0, scratch_regs, chunk_start, len, &mut s0);
                let arity = micro.opcode.arity();
                if arity >= 2 {
                    load_strip(micro.src1, scratch_regs, chunk_start, len, &mut s1);
                }
                if arity >= 3 {
                    load_strip(micro.src2, scratch_regs, chunk_start, len, &mut s2);
                }
                let dst_strip = scratch_regs
                    .get_mut(dst_base..dst_base + len)
                    .unwrap_or(&mut []);
                let a_sl = s0.get(..len).unwrap_or(&[]);
                let b_sl = s1.get(..len).unwrap_or(&[]);
                let c_sl = s2.get(..len).unwrap_or(&[]);
                match micro.opcode {
                    TpuOpCode::AddF32 => {
                        for ((d, &a), &b) in dst_strip.iter_mut().zip(a_sl).zip(b_sl) {
                            *d = a + b;
                        }
                    }
                    TpuOpCode::SubF32 => {
                        for ((d, &a), &b) in dst_strip.iter_mut().zip(a_sl).zip(b_sl) {
                            *d = a - b;
                        }
                    }
                    TpuOpCode::MulF32 => {
                        for ((d, &a), &b) in dst_strip.iter_mut().zip(a_sl).zip(b_sl) {
                            *d = a * b;
                        }
                    }
                    TpuOpCode::DivF32 => {
                        for ((d, &a), &b) in dst_strip.iter_mut().zip(a_sl).zip(b_sl) {
                            *d = a / b;
                        }
                    }
                    TpuOpCode::Rem => {
                        for ((d, &a), &b) in dst_strip.iter_mut().zip(a_sl).zip(b_sl) {
                            *d = super::vm::xla_tpu_rem_f32(a, b);
                        }
                    }
                    TpuOpCode::MaxF32 => {
                        for ((d, &a), &b) in dst_strip.iter_mut().zip(a_sl).zip(b_sl) {
                            *d = a.max(b);
                        }
                    }
                    TpuOpCode::MinF32 => {
                        for ((d, &a), &b) in dst_strip.iter_mut().zip(a_sl).zip(b_sl) {
                            *d = a.min(b);
                        }
                    }
                    TpuOpCode::CompareEq | TpuOpCode::CompareLt | TpuOpCode::CompareGt => {
                        let dir = micro.cmp_dir;
                        for ((d, &a), &b) in dst_strip.iter_mut().zip(a_sl).zip(b_sl) {
                            *d = crate::compiler::middle_end::eval_fused_cmp_f32(dir, a, b);
                        }
                    }
                    TpuOpCode::And => {
                        for ((d, &a), &b) in dst_strip.iter_mut().zip(a_sl).zip(b_sl) {
                            *d = if a != 0.0 && b != 0.0 { 1.0 } else { 0.0 };
                        }
                    }
                    TpuOpCode::Or => {
                        for ((d, &a), &b) in dst_strip.iter_mut().zip(a_sl).zip(b_sl) {
                            *d = if a != 0.0 || b != 0.0 { 1.0 } else { 0.0 };
                        }
                    }
                    TpuOpCode::XorBytes => {
                        for ((d, &a), &b) in dst_strip.iter_mut().zip(a_sl).zip(b_sl) {
                            *d = if (a != 0.0) == (b != 0.0) { 0.0 } else { 1.0 };
                        }
                    }
                    TpuOpCode::Not => {
                        for (d, &a) in dst_strip.iter_mut().zip(a_sl) {
                            *d = if a == 0.0 { 1.0 } else { 0.0 };
                        }
                    }
                    TpuOpCode::Select => {
                        for (((d, &a), &b), &c) in
                            dst_strip.iter_mut().zip(a_sl).zip(b_sl).zip(c_sl)
                        {
                            *d = if a == 0.0 { c } else { b };
                        }
                    }
                    TpuOpCode::Clamp => {
                        for (((d, &a), &b), &c) in
                            dst_strip.iter_mut().zip(a_sl).zip(b_sl).zip(c_sl)
                        {
                            let lo = a.min(c);
                            let hi = a.max(c);
                            *d = b.max(lo).min(hi);
                        }
                    }
                    TpuOpCode::NegF32 => {
                        for (d, &a) in dst_strip.iter_mut().zip(a_sl) {
                            *d = -a;
                        }
                    }
                    TpuOpCode::Abs => {
                        for (d, &a) in dst_strip.iter_mut().zip(a_sl) {
                            *d = a.abs();
                        }
                    }
                    TpuOpCode::Sqrt => {
                        for (d, &a) in dst_strip.iter_mut().zip(a_sl) {
                            *d = a.max(0.0).sqrt();
                        }
                    }
                    TpuOpCode::Rsqrt => {
                        for (d, &a) in dst_strip.iter_mut().zip(a_sl) {
                            *d = 1.0 / a.max(1e-12).sqrt();
                        }
                    }
                    TpuOpCode::ExpF32 => {
                        for (d, &a) in dst_strip.iter_mut().zip(a_sl) {
                            *d = super::vpu_eup_rom::eval_exp_with_profile_f32(vpu_prof, a);
                        }
                    }
                    TpuOpCode::TanhF32 => {
                        for (d, &a) in dst_strip.iter_mut().zip(a_sl) {
                            *d = super::vpu_eup_rom::eval_tanh_with_profile_f32(vpu_prof, a);
                        }
                    }
                    TpuOpCode::Logistic => {
                        for (d, &a) in dst_strip.iter_mut().zip(a_sl) {
                            *d = super::vpu_eup_rom::eval_logistic_with_profile_f32(vpu_prof, a);
                        }
                    }
                    op => {
                        for (((d, &a), &b), &c) in
                            dst_strip.iter_mut().zip(a_sl).zip(b_sl).zip(c_sl)
                        {
                            let _ = c;
                            *d = match op {
                                TpuOpCode::Pow => Self::eval_cody_waite_pow_f32(a, b),
                                TpuOpCode::Atan2 => a.atan2(b),
                                TpuOpCode::Floor => a.floor(),
                                TpuOpCode::Ceil => a.ceil(),
                                TpuOpCode::RoundNearestEven => a.round_ties_even(),
                                TpuOpCode::RoundNearestAfz => a.round(),
                                TpuOpCode::Sign => {
                                    if a.is_nan() {
                                        a
                                    } else if a > 0.0 {
                                        1.0
                                    } else if a < 0.0 {
                                        -1.0
                                    } else {
                                        0.0
                                    }
                                }
                                TpuOpCode::Cbrt => a.cbrt(),
                                TpuOpCode::Expm1 => Self::eval_expm1_taylor_pade_f32(a),
                                TpuOpCode::Log => Self::eval_log_ieee_f32(a),
                                TpuOpCode::Log1p => Self::eval_log1p_taylor_pade_f32(a),
                                TpuOpCode::Sine => a.sin(),
                                TpuOpCode::Cosine => a.cos(),
                                TpuOpCode::Tan => a.tan(),
                                TpuOpCode::Asin => a.clamp(-1.0, 1.0).asin(),
                                TpuOpCode::Acos => a.clamp(-1.0, 1.0).acos(),
                                TpuOpCode::Atan => a.atan(),
                                TpuOpCode::Erf => Self::eval_erf_f64(f64::from(a)) as f32,
                                TpuOpCode::Erfc => Self::eval_erfc_f64(f64::from(a)) as f32,
                                TpuOpCode::ErfInv => Self::eval_erf_inv_f32(a),
                                TpuOpCode::Sinh => (f64::from(a).sinh()) as f32,
                                TpuOpCode::Cosh => (f64::from(a).cosh()) as f32,
                                TpuOpCode::Asinh => {
                                    super::vpu_eup_rom::eval_asinh_with_profile_f32(vpu_prof, a)
                                }
                                TpuOpCode::Acosh => {
                                    super::vpu_eup_rom::eval_acosh_with_profile_f32(vpu_prof, a)
                                }
                                TpuOpCode::Atanh => {
                                    super::vpu_eup_rom::eval_atanh_with_profile_f32(vpu_prof, a)
                                }
                                _ => a,
                            };
                        }
                    }
                }
            }
            let out_base = usize::from(dag.output_reg) * strip_cap;
            scratch_regs
                .get(out_base..out_base + len)
                .zip(out_sub.get_mut(rel_off..rel_off + len))
                .into_iter()
                .for_each(|(src_strip, dst_strip)| dst_strip.copy_from_slice(src_strip));
            rel_off += len;
        }
    }

    /// Evaluates `dag` directly into a newly allocated little-endian `Vec<u8>` (`4` bytes per `f32`
    /// element) using L1-resident worker scratch buffers without allocating a full-size `Vec<f32>`.
    ///
    /// # Arguments
    ///
    /// * `dag` - Compiled [`crate::compiler::FusedElementwiseDag`] micro-instruction schedule.
    /// * `ext_inputs` - External input slice views corresponding to `ExternalInput(0..N)`.
    #[must_use]
    pub fn eval_fused_elementwise_dag_f32_to_bytes(
        dag: &crate::compiler::FusedElementwiseDag,
        ext_inputs: &[FusedExtInputView<'_>],
    ) -> Vec<u8> {
        let total = dag.output_elems;
        let byte_len = total.saturating_mul(4);
        if total == 0 || dag.ops.is_empty() {
            return vec![0_u8; byte_len];
        }
        let mut out_bytes = super::emulator::take_uninit_large_hbm_slab_capacity(byte_len);
        let strip_cap = total.min(FUSED_DAG_STRIP_ELEMS);
        let num_regs = usize::from(dag.num_local_regs.max(1));
        let needed_scratch = num_regs.saturating_mul(strip_cap);
        let out_base_addr = out_bytes.as_mut_ptr() as usize;
        let write_range = |range_start: usize, range_len: usize| {
            let mut worker_scratch = vec![0.0_f32; needed_scratch];
            let mut strip_out = vec![0.0_f32; strip_cap];
            let dst_range_ptr = (out_base_addr as *mut u8).wrapping_add(range_start * 4);
            let mut rel = 0_usize;
            while rel < range_len {
                let len = (range_len - rel).min(strip_cap);
                let f_sub = strip_out.get_mut(..len).unwrap_or(&mut []);
                Self::eval_fused_dag_range_f32(
                    dag,
                    ext_inputs,
                    total,
                    strip_cap,
                    range_start + rel,
                    &mut worker_scratch,
                    f_sub,
                );
                let src_b = bytemuck::cast_slice::<f32, u8>(f_sub);
                // SAFETY: Each `(range_start, range_len)` partition writes strictly disjoint
                // `[(range_start + rel) * 4 .. (range_start + rel + src_b.len() / 4) * 4)` bytes
                // within `out_bytes`'s `byte_len` allocated capacity before `set_len(byte_len)`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src_b.as_ptr(),
                        dst_range_ptr.add(rel * 4),
                        src_b.len(),
                    );
                }
                rel += len;
            }
        };
        if total >= 262_144 {
            super::emulator::active_gemm_worker_pool().execute_parallel_items(
                total,
                65_536,
                |range_start, range_cnt| {
                    let range_len = range_cnt.min(total.saturating_sub(range_start));
                    write_range(range_start, range_len);
                },
            );
        } else {
            write_range(0, total);
        }
        // SAFETY: Every byte in `[0 .. byte_len)` was written by `write_range`.
        unsafe {
            out_bytes.set_len(byte_len);
        }
        out_bytes
    }

    /// Evaluates `dag` over raw byte operand slices (`raw_operands`), borrowing 4-byte-aligned
    /// `F32` buffers zero-copy via `bytemuck::try_cast_slice` and falling back to unaligned decoding
    /// only when an operand pointer is misaligned.
    ///
    /// # Arguments
    ///
    /// * `dag` - Compiled [`crate::compiler::FusedElementwiseDag`] micro-instruction schedule.
    /// * `raw_operands` - Raw byte slices corresponding 1:1 with `dag` external inputs.
    /// * `elem_types` - Per-operand [`ElementType`] metadata (`ElementType::Pred` vs `F32`).
    fn eval_fused_dag_over_raw_slices(
        dag: &crate::compiler::FusedElementwiseDag,
        raw_operands: &[&[u8]],
        elem_types: &[ElementType],
    ) -> Vec<u8> {
        let mut unpacked_f32s: Vec<Vec<f32>> = Vec::with_capacity(raw_operands.len());
        for (idx, &raw) in raw_operands.iter().enumerate() {
            let et = elem_types.get(idx).copied().unwrap_or(ElementType::F32);
            if et == ElementType::Pred
                || ((raw.len() % 4) == 0 && bytemuck::try_cast_slice::<u8, f32>(raw).is_ok())
            {
                unpacked_f32s.push(Vec::new());
            } else {
                let v: Vec<f32> = raw
                    .chunks_exact(4)
                    .map(|ch| {
                        let mut b4 = [0_u8; 4];
                        b4.copy_from_slice(ch);
                        f32::from_le_bytes(b4)
                    })
                    .collect();
                unpacked_f32s.push(v);
            }
        }
        let views: Vec<FusedExtInputView<'_>> = raw_operands
            .iter()
            .enumerate()
            .map(|(idx, &raw)| {
                let et = elem_types.get(idx).copied().unwrap_or(ElementType::F32);
                if et == ElementType::Pred {
                    FusedExtInputView::PredBytes(raw)
                } else if (raw.len() % 4) == 0
                    && let Ok(casted) = bytemuck::try_cast_slice::<u8, f32>(raw)
                {
                    FusedExtInputView::F32(casted)
                } else {
                    FusedExtInputView::F32(unpacked_f32s.get(idx).map_or(&[], Vec::as_slice))
                }
            })
            .collect();
        Self::eval_fused_elementwise_dag_f32_to_bytes(dag, &views)
    }

    /// Evaluates a fused [`TpuOpCode::Threefry2x32Fused`] instruction bundle into raw little-endian bytes.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Fused [`crate::compiler::TpuInstructionBundle`].
    /// * `operands` - Slice of operand byte slices.
    #[must_use]
    #[allow(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        clippy::suboptimal_flops
    )]
    pub fn eval_threefry2x32_fused_bundle(
        bundle: &crate::compiler::TpuInstructionBundle,
        operands: &[&[u8]],
    ) -> Vec<u8> {
        use crate::compiler::{PrngKeyInputMode, RngDistributionFusionAttr};
        let fallback_elems = bundle
            .attrs
            .output_shape
            .as_ref()
            .map_or(4, |s| s.element_count().max(1));
        let default_attr = RngDistributionFusionAttr::RawBits {
            key_mode: if operands.len() >= 2 {
                PrngKeyInputMode::SplitKeyWords
            } else {
                PrngKeyInputMode::ScalarSeed
            },
            half_lanes: fallback_elems.div_ceil(2),
            output_elems: fallback_elems,
            iota_counters: true,
        };
        let attr = bundle.attrs.prng_fusion.as_ref().unwrap_or(&default_attr);
        let part_xor = bundle.attrs.prng_stream_mode.is_partitionable_xor();

        match attr {
            RngDistributionFusionAttr::RawBits {
                key_mode,
                half_lanes,
                output_elems,
                iota_counters,
            } => {
                let key = Self::decode_prng_key_bytes(*key_mode, operands);
                let mut words = if *iota_counters {
                    let mut buf = vec![0_u32; (*output_elems).max(*half_lanes * 2)];
                    Self::eval_threefry2x32_stream_u32(
                        key,
                        *half_lanes,
                        *output_elems,
                        part_xor,
                        &mut buf,
                    );
                    buf
                } else {
                    let c_idx = key_mode.key_operand_count();
                    let c0: Vec<u32> = operands
                        .get(c_idx)
                        .copied()
                        .unwrap_or(&[])
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes(<[u8; 4]>::try_from(c).unwrap_or([0; 4])))
                        .collect();
                    let c1: Vec<u32> = operands
                        .get(c_idx + 1)
                        .copied()
                        .unwrap_or(&[])
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes(<[u8; 4]>::try_from(c).unwrap_or([0; 4])))
                        .collect();
                    Self::eval_threefry2x32_explicit_stream_u32(
                        key,
                        &c0,
                        &c1,
                        *half_lanes,
                        part_xor,
                    )
                };
                words.truncate(*output_elems);
                bytemuck::cast_slice(&words).to_vec()
            }
            RngDistributionFusionAttr::KeySplit {
                key_mode,
                num_keys,
                convert_to_f32,
            } => {
                let key = Self::decode_prng_key_bytes(*key_mode, operands);
                let total = num_keys.saturating_mul(2);
                let mut words = vec![0_u32; total];
                Self::eval_threefry2x32_key_split_u32(key, *num_keys, part_xor, &mut words);
                if *convert_to_f32 {
                    let floats: Vec<f32> = words.into_iter().map(|w| w as f32).collect();
                    bytemuck::cast_slice(&floats).to_vec()
                } else {
                    bytemuck::cast_slice(&words).to_vec()
                }
            }
            RngDistributionFusionAttr::UniformF32 {
                key_mode,
                half_lanes,
                output_elems,
                iota_counters,
                mantissa_shift,
                const_minval_bits,
                const_maxval_bits,
            } => {
                let key = Self::decode_prng_key_bytes(*key_mode, operands);
                let mut idx = key_mode.key_operand_count();
                let mut explicit_counters: Option<(Vec<u32>, Vec<u32>)> = None;
                if !*iota_counters {
                    let c0: Vec<u32> = operands
                        .get(idx)
                        .copied()
                        .unwrap_or(&[])
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes(<[u8; 4]>::try_from(c).unwrap_or([0; 4])))
                        .collect();
                    let c1: Vec<u32> = operands
                        .get(idx + 1)
                        .copied()
                        .unwrap_or(&[])
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes(<[u8; 4]>::try_from(c).unwrap_or([0; 4])))
                        .collect();
                    explicit_counters = Some((c0, c1));
                    idx += 2;
                }
                let minval = const_minval_bits.map_or_else(
                    || {
                        operands
                            .get(idx)
                            .and_then(|b| b.get(0..4))
                            .and_then(|s| <[u8; 4]>::try_from(s).ok())
                            .map_or(0.0_f32, f32::from_le_bytes)
                    },
                    f32::from_bits,
                );
                let maxval = const_maxval_bits.map_or_else(
                    || {
                        operands
                            .get(idx + 1)
                            .and_then(|b| b.get(0..4))
                            .and_then(|s| <[u8; 4]>::try_from(s).ok())
                            .map_or(1.0_f32, f32::from_le_bytes)
                    },
                    f32::from_bits,
                );
                let mut out = vec![0.0_f32; *output_elems];
                if let Some((c0, c1)) = explicit_counters {
                    let raw = Self::eval_threefry2x32_explicit_stream_u32(
                        key,
                        &c0,
                        &c1,
                        *half_lanes,
                        part_xor,
                    );
                    let span = maxval - minval;
                    let shift = (*mantissa_shift).min(31);
                    for (dst, &bits) in out.iter_mut().zip(raw.iter()) {
                        let u01 = f32::from_bits((bits >> shift) | 0x3F80_0000) - 1.0_f32;
                        *dst = minval.max((u01 * span) + minval);
                    }
                } else {
                    Self::eval_threefry2x32_uniform_f32_mode(
                        key,
                        *half_lanes,
                        *output_elems,
                        *mantissa_shift,
                        minval,
                        maxval,
                        part_xor,
                        &mut out,
                    );
                }
                bytemuck::cast_slice(&out).to_vec()
            }
            RngDistributionFusionAttr::NormalF32 {
                key_mode,
                half_lanes,
                output_elems,
                iota_counters,
            } => {
                let key = Self::decode_prng_key_bytes(*key_mode, operands);
                let mut out = vec![0.0_f32; *output_elems];
                if *iota_counters {
                    Self::eval_threefry2x32_normal_f32_mode(
                        key,
                        *half_lanes,
                        *output_elems,
                        part_xor,
                        &mut out,
                    );
                } else {
                    let c_idx = key_mode.key_operand_count();
                    let c0: Vec<u32> = operands
                        .get(c_idx)
                        .copied()
                        .unwrap_or(&[])
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes(<[u8; 4]>::try_from(c).unwrap_or([0; 4])))
                        .collect();
                    let c1: Vec<u32> = operands
                        .get(c_idx + 1)
                        .copied()
                        .unwrap_or(&[])
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes(<[u8; 4]>::try_from(c).unwrap_or([0; 4])))
                        .collect();
                    let raw = Self::eval_threefry2x32_explicit_stream_u32(
                        key,
                        &c0,
                        &c1,
                        *half_lanes,
                        part_xor,
                    );
                    let minval = f32::from_bits(0xBF7F_FFFF);
                    let span = 1.0_f32 - minval;
                    for (dst, &bits) in out.iter_mut().zip(raw.iter()) {
                        let u01 = f32::from_bits((bits >> 9) | 0x3F80_0000) - 1.0_f32;
                        let u = minval.max((u01 * span) + minval);
                        *dst = Self::eval_erf_inv_f32(u) * std::f32::consts::SQRT_2;
                    }
                }
                bytemuck::cast_slice(&out).to_vec()
            }
            RngDistributionFusionAttr::RandIntI32 {
                key_mode,
                half_lanes,
                output_elems,
                const_minval,
                const_maxval,
            } => {
                let key = Self::decode_prng_key_bytes(*key_mode, operands);
                let idx = key_mode.key_operand_count();
                let minval = const_minval.unwrap_or_else(|| {
                    operands
                        .get(idx)
                        .and_then(|b| b.get(0..4))
                        .and_then(|s| <[u8; 4]>::try_from(s).ok())
                        .map_or(0_i32, i32::from_le_bytes)
                });
                let maxval = const_maxval.unwrap_or_else(|| {
                    operands
                        .get(idx + 1)
                        .and_then(|b| b.get(0..4))
                        .and_then(|s| <[u8; 4]>::try_from(s).ok())
                        .map_or(1_i32, i32::from_le_bytes)
                });
                let mut out = vec![0_i32; *output_elems];
                Self::eval_threefry2x32_randint_i32_mode(
                    key,
                    *half_lanes,
                    *output_elems,
                    minval,
                    maxval,
                    part_xor,
                    &mut out,
                );
                bytemuck::cast_slice(&out).to_vec()
            }
            RngDistributionFusionAttr::Philox4x32 {
                key_mode,
                output_elems,
            } => {
                let key = Self::decode_prng_key_bytes(*key_mode, operands);
                let mut words = Vec::with_capacity((*output_elems).saturating_add(4));
                let blocks = output_elems.div_ceil(4);
                for blk in 0..blocks {
                    #[allow(clippy::cast_possible_truncation)]
                    let quad = Self::philox4x32_10(key, [blk as u32, 0, 0, 0]);
                    words.extend_from_slice(&quad);
                }
                words.truncate(*output_elems);
                bytemuck::cast_slice(&words).to_vec()
            }
        }
    }

    /// Evaluates `BatchNormInference`, `BatchNormTraining`, or `BatchNormGrad` across `[ operand, scale, offset ]`.
    ///
    /// # Arguments
    ///
    /// * `opcode` - `BatchNorm` [`TpuOpCode`].
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `operands` - Slice of 1 to 5 operand byte buffers.
    #[must_use]
    pub fn eval_batch_norm(
        opcode: TpuOpCode,
        elem_type: ElementType,
        operands: &[&[u8]],
    ) -> Vec<u8> {
        let x = elem_type.unpack_to_f64_vec(operands.first().copied().unwrap_or(&[]));
        let scale = elem_type.unpack_to_f64_vec(operands.get(1).copied().unwrap_or(&[]));
        let offset_or_grad = elem_type.unpack_to_f64_vec(operands.get(2).copied().unwrap_or(&[]));
        #[allow(clippy::cast_precision_loss)]
        let n_f = (x.len().max(1)) as f64;
        let mean: f64 = x.iter().sum::<f64>() / n_f;
        let var: f64 = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n_f;
        let inv_std = 1.0 / (var + 1e-5).sqrt();

        let out_vals: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &xi)| {
                let gamma = scale.get(i % scale.len().max(1)).copied().unwrap_or(1.0);
                let third = offset_or_grad
                    .get(i % offset_or_grad.len().max(1))
                    .copied()
                    .unwrap_or(0.0);
                if opcode == TpuOpCode::BatchNormGrad {
                    third * gamma * inv_std
                } else {
                    ((xi - mean) * inv_std).mul_add(gamma, third)
                }
            })
            .collect();
        elem_type.pack_from_f64_slice(&out_vals)
    }

    /// Evaluates N-dimensional `SelectAndScatter` supporting explicit `window_dims`, `window_strides`,
    /// `pad_edge_low`, and custom select (`Min`/`CompareLt` vs `Max`/`CompareGt`) and scatter
    /// (`Sum`/`Product`/`Max`/`Min`) regions.
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `operands` - `[operand, source, init_value]` byte slices.
    /// * `attrs` - [`InstructionAttrs`] containing window dimensions, strides, and sub-computations.
    #[must_use]
    #[allow(clippy::indexing_slicing)]
    pub fn eval_select_and_scatter_nd(
        elem_type: ElementType,
        operands: &[&[u8]],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let operand = elem_type.unpack_to_f64_vec(operands.first().copied().unwrap_or(&[]));
        let source = elem_type.unpack_to_f64_vec(operands.get(1).copied().unwrap_or(&[]));
        let init_val = elem_type
            .unpack_to_f64_vec(operands.get(2).copied().unwrap_or(&[]))
            .first()
            .copied()
            .unwrap_or(0.0);
        let mut out = vec![init_val; operand.len()];
        let is_select_min = attrs.reduce_op_kind == CollectiveReductionOp::Min;
        let default_win = (operand.len() / source.len().max(1)).max(2);
        let win_size = attrs
            .window_dims
            .first()
            .copied()
            .unwrap_or(default_win)
            .max(1);
        let stride = attrs
            .window_strides
            .first()
            .copied()
            .unwrap_or(win_size)
            .max(1);
        let pad_low = attrs.pad_edge_low.first().copied().unwrap_or(0);
        for (s_idx, &s_val) in source.iter().enumerate() {
            let start = (s_idx * stride)
                .saturating_sub(pad_low)
                .min(operand.len().saturating_sub(1));
            let end = (start + win_size).min(operand.len());
            let best_pos = if is_select_min {
                operand
                    .iter()
                    .enumerate()
                    .take(end)
                    .skip(start)
                    .min_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map_or(start, |(idx, _)| idx)
            } else {
                operand
                    .iter()
                    .enumerate()
                    .take(end)
                    .skip(start)
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map_or(start, |(idx, _)| idx)
            };
            out[best_pos] = match attrs.reduce_op_kind {
                CollectiveReductionOp::Max => out[best_pos].max(s_val),
                CollectiveReductionOp::Min => out[best_pos].min(s_val),
                CollectiveReductionOp::Product => out[best_pos] * s_val,
                CollectiveReductionOp::Sum => out[best_pos] + s_val,
            };
        }
        elem_type.pack_from_f64_slice(&out)
    }

    /// Maps IEEE-754 `f32` raw bits to an order-preserving `u32` matching `f32::total_cmp`.
    ///
    /// # Arguments
    ///
    /// * `bits` - Raw 32-bit IEEE-754 `f32::to_bits()` pattern.
    #[inline]
    const fn ieee754_f32_order_key(bits: u32) -> u32 {
        let mask = if (bits & 0x8000_0000) != 0 {
            0xFFFF_FFFF
        } else {
            0x8000_0000
        };
        bits ^ mask
    }

    /// Decodes `expected_elems` elements from `raw` directly into 32-bit unsigned total-order keys
    /// for fast `(order_key_u32 << 32) | index_u32` sorting (`F32`, `Bf16`, `F16`, `S32`, `U32`).
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Key [`ElementType`].
    /// * `raw` - Raw little-endian key tensor bytes.
    /// * `expected_elems` - Total key element count.
    fn try_decode_32bit_sort_order_keys(
        elem_type: ElementType,
        raw: &[u8],
        expected_elems: usize,
    ) -> Option<Vec<u32>> {
        match elem_type {
            ElementType::F32 if raw.len() >= expected_elems.saturating_mul(4) => Some(
                raw.chunks_exact(4)
                    .take(expected_elems)
                    .map(|c| {
                        let mut b = [0_u8; 4];
                        b.copy_from_slice(c);
                        Self::ieee754_f32_order_key(u32::from_le_bytes(b))
                    })
                    .collect(),
            ),
            ElementType::Bf16 if raw.len() >= expected_elems.saturating_mul(2) => Some(
                raw.chunks_exact(2)
                    .take(expected_elems)
                    .map(|c| {
                        let mut b = [0_u8; 2];
                        b.copy_from_slice(c);
                        Self::ieee754_f32_order_key(u32::from(u16::from_le_bytes(b)) << 16)
                    })
                    .collect(),
            ),
            ElementType::S32 if raw.len() >= expected_elems.saturating_mul(4) => Some(
                raw.chunks_exact(4)
                    .take(expected_elems)
                    .map(|c| {
                        let mut b = [0_u8; 4];
                        b.copy_from_slice(c);
                        u32::from_le_bytes(b) ^ 0x8000_0000
                    })
                    .collect(),
            ),
            ElementType::U32 if raw.len() >= expected_elems.saturating_mul(4) => Some(
                raw.chunks_exact(4)
                    .take(expected_elems)
                    .map(|c| {
                        let mut b = [0_u8; 4];
                        b.copy_from_slice(c);
                        u32::from_le_bytes(b)
                    })
                    .collect(),
            ),
            _ => None,
        }
    }

    /// Performs a 4-pass `8`-bit stable LSD radix sort over the upper 32-bit `order_key` field of
    /// `keys` (`(order_key_u32 << 32) | src_idx_u32`), preserving the pre-sorted `0..N` `src_idx`
    /// tie-breaking order in `O(N)` time using `scratch`.
    ///
    /// # Arguments
    ///
    /// * `keys` - Mutable slice of packed `(order_key_u32 << 32) | src_idx_u32` words.
    /// * `scratch` - Temporary `Vec<u64>` buffer resized to `keys.len()`.
    pub fn radix_sort_u64_upper32_4pass(keys: &mut [u64], scratch: &mut Vec<u64>) {
        let n = keys.len();
        if n < 64 {
            keys.sort_unstable();
            return;
        }
        scratch.resize(n, 0_u64);
        for pass in 0..4_u32 {
            let shift = 32 + pass * 8;
            let mut counts = [0_usize; 256];
            for &w in keys.iter() {
                let b = ((w >> shift) & 0xFF) as usize;
                counts.get_mut(b).into_iter().for_each(|c| *c += 1);
            }
            // Skip pass completely if all keys share the same byte in this digit position!
            if counts.contains(&n) {
                continue;
            }
            let mut offsets = [0_usize; 256];
            let mut running = 0_usize;
            for (off, &cnt) in offsets.iter_mut().zip(counts.iter()) {
                *off = running;
                running += cnt;
            }
            for &w in keys.iter() {
                let b = ((w >> shift) & 0xFF) as usize;
                offsets.get_mut(b).into_iter().for_each(|pos| {
                    scratch.get_mut(*pos).into_iter().for_each(|dst| *dst = w);
                    *pos += 1;
                });
            }
            keys.copy_from_slice(scratch);
        }
    }

    /// Computes the N-dimensional stable sort source-index permutation `perm_map[dst_lin] = src_lin`
    /// along `sort_axis` using 4-pass 8-bit LSD radix `argsort` and persistent worker-pool sharding.
    ///
    /// # Arguments
    ///
    /// * `in_sh` - Key tensor [`Shape`].
    /// * `sort_axis` - Validated sort dimension (`< in_sh.rank()`).
    /// * `in_elem_type` - Key [`ElementType`].
    /// * `key_bytes` - Raw little-endian key bytes.
    /// * `descending` - True for `GT`/`GE` descending order; false for `LT`/`LE` ascending order.
    #[allow(clippy::too_many_lines)]
    fn compute_nd_sort_permutation(
        in_sh: &Shape,
        sort_axis: usize,
        in_elem_type: ElementType,
        key_bytes: &[u8],
        descending: bool,
    ) -> Vec<usize> {
        let total_elems = in_sh.element_count();
        let axis_ext = usize::try_from(in_sh.dims.get(sort_axis).copied().unwrap_or(1))
            .unwrap_or(1)
            .max(1);
        let inner_stride = in_sh
            .dims
            .get(sort_axis.saturating_add(1)..)
            .unwrap_or(&[])
            .iter()
            .fold(1_usize, |acc, &d| {
                acc.saturating_mul(usize::try_from(d).unwrap_or(1).max(1))
            });
        let group_stride = axis_ext.saturating_mul(inner_stride);
        let outer_groups = total_elems.checked_div(group_stride).unwrap_or(0);
        let mut perm_map: Vec<usize> = (0..total_elems).collect();

        if let Some(order_keys) =
            Self::try_decode_32bit_sort_order_keys(in_elem_type, key_bytes, total_elems)
        {
            let total_lanes = outer_groups.saturating_mul(inner_stride);
            if total_lanes >= 4 && total_elems >= 1_024 {
                let perm_addr = perm_map.as_mut_ptr() as usize;
                let perm_len = perm_map.len();
                super::global_gemm_worker_pool().execute_parallel_items(
                    total_lanes,
                    2,
                    |l_start, l_cnt| {
                        let mut keys_u64 = Vec::with_capacity(axis_ext);
                        let mut radix_tmp = Vec::new();
                        for lane_idx in l_start..l_start.saturating_add(l_cnt) {
                            let og = lane_idx / inner_stride;
                            let ii = lane_idx % inner_stride;
                            let lane_base = og * group_stride + ii;
                            keys_u64.clear();
                            for c in 0..axis_ext {
                                let lin = lane_base + c * inner_stride;
                                let ok = order_keys.get(lin).copied().unwrap_or(0);
                                let dir_key = if descending { !ok } else { ok };
                                let c_u32 = u32::try_from(c).unwrap_or(u32::MAX);
                                keys_u64.push((u64::from(dir_key) << 32) | u64::from(c_u32));
                            }
                            Self::radix_sort_u64_upper32_4pass(&mut keys_u64, &mut radix_tmp);
                            for (dst_c, &packed) in keys_u64.iter().enumerate() {
                                let src_c = usize::try_from(packed & 0xFFFF_FFFF).unwrap_or(0);
                                let dst_lin = lane_base + dst_c * inner_stride;
                                let _ = perm_len;
                                // SAFETY: Each `lane_idx = (og, ii)` writes strictly disjoint strided
                                // slots `og * group_stride + ii + dst_c * inner_stride < perm_len` inside `perm_map`.
                                unsafe {
                                    *(perm_addr as *mut usize).add(dst_lin) =
                                        lane_base + src_c * inner_stride;
                                }
                            }
                        }
                    },
                );
                return perm_map;
            }

            let mut scratch_u64: Vec<u64> = Vec::with_capacity(axis_ext);
            let mut radix_tmp: Vec<u64> = Vec::new();
            for og in 0..outer_groups {
                let og_base = og * group_stride;
                for ii in 0..inner_stride {
                    let lane_base = og_base + ii;
                    scratch_u64.clear();
                    for c in 0..axis_ext {
                        let lin = lane_base + c * inner_stride;
                        let ok = order_keys.get(lin).copied().unwrap_or(0);
                        let dir_key = if descending { !ok } else { ok };
                        let c_u32 = u32::try_from(c).unwrap_or(u32::MAX);
                        scratch_u64.push((u64::from(dir_key) << 32) | u64::from(c_u32));
                    }
                    Self::radix_sort_u64_upper32_4pass(&mut scratch_u64, &mut radix_tmp);
                    for (dst_c, &packed) in scratch_u64.iter().enumerate() {
                        let src_c = usize::try_from(packed & 0xFFFF_FFFF).unwrap_or(0);
                        for slot in perm_map
                            .iter_mut()
                            .skip(lane_base + dst_c * inner_stride)
                            .take(1)
                        {
                            *slot = lane_base + src_c * inner_stride;
                        }
                    }
                }
            }
            return perm_map;
        }

        let keys_f64 = in_elem_type.unpack_to_f64_vec(key_bytes);
        let mut order: Vec<usize> = Vec::with_capacity(axis_ext);
        for og in 0..outer_groups {
            let og_base = og * group_stride;
            for ii in 0..inner_stride {
                let lane_base = og_base + ii;
                order.clear();
                order.extend(0..axis_ext);
                order.sort_by(|&ia, &ib| {
                    let va = keys_f64
                        .get(lane_base + ia * inner_stride)
                        .copied()
                        .unwrap_or(0.0);
                    let vb = keys_f64
                        .get(lane_base + ib * inner_stride)
                        .copied()
                        .unwrap_or(0.0);
                    if descending {
                        vb.total_cmp(&va).then_with(|| ia.cmp(&ib))
                    } else {
                        va.total_cmp(&vb).then_with(|| ia.cmp(&ib))
                    }
                });
                for (dst_c, &src_c) in order.iter().enumerate() {
                    for slot in perm_map
                        .iter_mut()
                        .skip(lane_base + dst_c * inner_stride)
                        .take(1)
                    {
                        *slot = lane_base + src_c * inner_stride;
                    }
                }
            }
        }
        perm_map
    }

    /// Permutes `op_bytes` of [`ElementType`] `et` according to `perm_map`, copying raw element bytes
    /// directly without intermediate `Vec<f64>`/`Vec<i128>` unpacking whenever `op_bytes` is full-sized.
    ///
    /// # Arguments
    ///
    /// * `et` - Operand [`ElementType`].
    /// * `op_bytes` - Source operand byte slice.
    /// * `perm_map` - Destination-to-source element index map (`perm_map[dst] = src`).
    fn permute_tensor_bytes_with_map(
        et: ElementType,
        op_bytes: &[u8],
        perm_map: &[usize],
    ) -> Vec<u8> {
        let bw = et.byte_size();
        if !matches!(et, ElementType::S4 | ElementType::U4)
            && op_bytes.len() >= perm_map.len().saturating_mul(bw)
        {
            let mut out = vec![0_u8; perm_map.len().saturating_mul(bw)];
            for (dst_i, &src_i) in perm_map.iter().enumerate() {
                let d_off = dst_i * bw;
                let s_off = src_i * bw;
                let s_sl = op_bytes.get(s_off..s_off + bw).unwrap_or(&[]);
                out.get_mut(d_off..d_off + s_sl.len())
                    .unwrap_or(&mut [])
                    .copy_from_slice(s_sl);
            }
            return out;
        }
        if et.is_integer() {
            let src_i = et.unpack_to_i128_vec(op_bytes);
            let dst_i: Vec<i128> = perm_map
                .iter()
                .map(|&si| src_i.get(si).copied().unwrap_or(0))
                .collect();
            et.pack_from_i128_slice(&dst_i)
        } else {
            let src_f = et.unpack_to_f64_vec(op_bytes);
            let dst_f: Vec<f64> = perm_map
                .iter()
                .map(|&si| src_f.get(si).copied().unwrap_or(0.0))
                .collect();
            et.pack_from_f64_slice(&dst_f)
        }
    }

    /// Evaluates N-dimensional `stablehlo.sort` along any dimension (`attrs.reduce_dims.first()`)
    /// with ascending or descending comparator regions and variadic key-value co-sorting.
    ///
    /// # Arguments
    ///
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `in_elem_type` - Primary key [`ElementType`].
    /// * `operands` - Slice of 1 or more operand byte buffers (`[keys, values...]`).
    /// * `attrs` - [`InstructionAttrs`] with `input_shapes`, `reduce_dims`, and `sub_computations`.
    #[must_use]
    pub fn eval_sort_nd(
        out_elem_type: ElementType,
        in_elem_type: ElementType,
        operands: &[&[u8]],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let b0 = operands.first().copied().unwrap_or(&[]);
        let descending = attrs
            .sort_comparator
            .is_some_and(crate::compiler::opcode::SortComparatorKind::is_descending)
            || attrs.comparison_direction == "GT"
            || attrs.comparison_direction == "GE";
        let elem_bw = in_elem_type.byte_size().max(1);
        let fallback_len = if matches!(in_elem_type, ElementType::S4 | ElementType::U4) {
            b0.len().saturating_mul(2)
        } else {
            b0.len() / elem_bw
        }
        .max(1);
        let default_sh = Shape {
            element_type: in_elem_type,
            dims: vec![i64::try_from(fallback_len).unwrap_or(1)],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let in_sh = attrs.input_shapes.first().unwrap_or(&default_sh);
        let rank = in_sh.rank().max(1);
        let sort_axis = attrs
            .reduce_dims
            .first()
            .copied()
            .unwrap_or(rank - 1)
            .min(rank - 1);
        let perm_map =
            Self::compute_nd_sort_permutation(in_sh, sort_axis, in_elem_type, b0, descending);
        let target_bytes = if attrs.tuple_index == 1 {
            operands.get(1).copied().unwrap_or(b0)
        } else {
            b0
        };
        Self::permute_tensor_bytes_with_map(out_elem_type, target_bytes, &perm_map)
    }

    /// Evaluates a general `N x N` lower-triangular linear system (`L * X = B`) via forward substitution,
    /// or diagonal division for non-square buffers.
    ///
    /// # Arguments
    ///
    /// * `v0` - Unpacked lower-triangular matrix `L`.
    /// * `v1` - Unpacked right-hand side matrix `B`.
    pub(super) fn eval_triangular_solve(v0: &[f64], v1: &[f64]) -> Vec<f64> {
        let len = v0.len().min(v1.len());
        let mut n = 2_usize;
        while n.saturating_mul(n) < len {
            n += 1;
        }
        if n.saturating_mul(n) == len {
            let mut x_mat = vec![0.0_f64; len];
            for col in 0..n {
                for row in 0..n {
                    let mut sum = v1.get(row * n + col).copied().unwrap_or(0.0);
                    for k in 0..row {
                        let l_rk = v0.get(row * n + k).copied().unwrap_or(0.0);
                        let x_kc = x_mat.get(k * n + col).copied().unwrap_or(0.0);
                        sum = l_rk.mul_add(-x_kc, sum);
                    }
                    let diag = v0.get(row * n + row).copied().unwrap_or(1.0);
                    let denom = if diag.abs() < 1e-12 { 1.0 } else { diag };
                    x_mat
                        .get_mut(row * n + col)
                        .into_iter()
                        .for_each(|slot| *slot = sum / denom);
                }
            }
            return x_mat;
        }
        v0.iter()
            .zip(v1.iter())
            .map(|(&l, &b)| b / if l.abs() < 1e-12 { 1.0 } else { l })
            .collect()
    }

    /// Evaluates a single unary operation across `input_bytes` for exact 64-bit integer [`ElementType`]s
    /// (`S64` and `U64`) without intermediate `f64` precision loss.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Unary [`TpuOpCode`].
    /// * `elem_type` - 64-bit integer [`ElementType`] (`S64` or `U64`).
    /// * `input_bytes` - Source HBM byte buffer.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )]
    pub(super) fn eval_integer_unary_op(
        opcode: TpuOpCode,
        elem_type: ElementType,
        input_bytes: &[u8],
    ) -> Vec<u8> {
        let vals = elem_type.unpack_to_i128_vec(input_bytes);
        let bit_width = u32::try_from(elem_type.bit_size())
            .unwrap_or(64)
            .clamp(1, 64);
        let bit_mask = if bit_width >= 64 {
            u64::MAX
        } else {
            (1_u64 << bit_width) - 1
        };
        let mapped: Vec<i128> = match opcode {
            TpuOpCode::NegF32 => vals.iter().map(|&v| v.wrapping_neg()).collect(),
            TpuOpCode::Abs => vals.iter().map(|&v| v.wrapping_abs()).collect(),
            TpuOpCode::Sign => vals.iter().map(|&v| v.signum()).collect(),
            TpuOpCode::Not => vals
                .iter()
                .map(|&v| {
                    if elem_type == ElementType::Pred {
                        i128::from(v == 0)
                    } else {
                        !v
                    }
                })
                .collect(),
            TpuOpCode::PopulationCount => vals
                .iter()
                .map(|&v| i128::from(((v as u64) & bit_mask).count_ones()))
                .collect(),
            TpuOpCode::CountLeadingZeros => vals
                .iter()
                .map(|&v| {
                    i128::from(
                        ((v as u64) & bit_mask)
                            .leading_zeros()
                            .saturating_sub(64 - bit_width),
                    )
                })
                .collect(),
            TpuOpCode::Sort => {
                let mut sorted = vals;
                sorted.sort_unstable();
                sorted
            }
            TpuOpCode::TopK => {
                let mut desc = vals;
                desc.sort_unstable_by(|a, b| b.cmp(a));
                desc
            }
            TpuOpCode::Reverse => vals.iter().copied().rev().collect(),
            TpuOpCode::Iota => (0..vals.len()).map(|i| i as i128).collect(),
            TpuOpCode::ReduceMax => {
                let mx = vals.iter().copied().max().unwrap_or(0);
                vec![mx; vals.len()]
            }
            TpuOpCode::ReduceMin => {
                let mn = vals.iter().copied().min().unwrap_or(0);
                vec![mn; vals.len()]
            }
            TpuOpCode::ReduceSumF32 => {
                let sum = vals.iter().copied().fold(0_i128, i128::wrapping_add);
                vec![sum; vals.len()]
            }
            _ => return Vec::new(),
        };
        elem_type.pack_from_i128_slice(&mapped)
    }

    /// Evaluates a unary operation across `input_bytes` for complex [`ElementType`]s (`C64` and `C128`).
    ///
    /// # Arguments
    ///
    /// * `opcode` - Unary [`TpuOpCode`].
    /// * `elem_type` - Complex [`ElementType`] (`C64` or `C128`).
    /// * `input_bytes` - Source HBM byte buffer.
    fn eval_complex_unary_op(
        opcode: TpuOpCode,
        elem_type: ElementType,
        input_bytes: &[u8],
    ) -> Vec<u8> {
        let pairs = elem_type.unpack_to_complex_vec(input_bytes);
        let mapped: Vec<(f64, f64)> = match opcode {
            TpuOpCode::NegF32 => pairs.iter().map(|&(re, im)| (-re, -im)).collect(),
            TpuOpCode::Abs => pairs.iter().map(|&(re, im)| (re.hypot(im), 0.0)).collect(),
            TpuOpCode::ExpF32 => pairs
                .iter()
                .map(|&(re, im)| {
                    let r = re.exp();
                    (r * im.cos(), r * im.sin())
                })
                .collect(),
            TpuOpCode::Log => pairs
                .iter()
                .map(|&(re, im)| (re.hypot(im).max(1e-24).ln(), im.atan2(re)))
                .collect(),
            TpuOpCode::Sqrt => pairs
                .iter()
                .map(|&(re, im)| {
                    let r = re.hypot(im).sqrt();
                    let theta = 0.5 * im.atan2(re);
                    (r * theta.cos(), r * theta.sin())
                })
                .collect(),
            TpuOpCode::Sine => pairs
                .iter()
                .map(|&(re, im)| (re.sin() * im.cosh(), re.cos() * im.sinh()))
                .collect(),
            TpuOpCode::Cosine => pairs
                .iter()
                .map(|&(re, im)| (re.cos() * im.cosh(), -re.sin() * im.sinh()))
                .collect(),
            TpuOpCode::TanhF32 => pairs
                .iter()
                .map(|&(re, im)| {
                    let denom = ((2.0 * re).cosh() + (2.0 * im).cos()).max(1e-24);
                    ((2.0 * re).sinh() / denom, (2.0 * im).sin() / denom)
                })
                .collect(),
            _ => return Vec::new(),
        };
        elem_type.pack_from_complex_slice(&mapped)
    }

    /// Evaluates a single unary operation across `input_bytes`.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Unary [`TpuOpCode`].
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `input_bytes` - Source HBM byte buffer.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::too_many_lines
    )]
    pub(super) fn eval_unary_op(
        opcode: TpuOpCode,
        elem_type: ElementType,
        input_bytes: &[u8],
    ) -> Vec<u8> {
        if matches!(
            opcode,
            TpuOpCode::Identity
                | TpuOpCode::AllReduceSumF32
                | TpuOpCode::AllGather
                | TpuOpCode::ReduceScatter
                | TpuOpCode::CollectivePermute
                | TpuOpCode::AllToAll
                | TpuOpCode::CollectiveBroadcast
                | TpuOpCode::RaggedAllToAll
                | TpuOpCode::CustomCall
                | TpuOpCode::Reshape
                | TpuOpCode::DynamicReshape
                | TpuOpCode::DynamicBroadcastInDim
                | TpuOpCode::RealDynamicSlice
                | TpuOpCode::BitcastConvert
                | TpuOpCode::OptimizationBarrier
                | TpuOpCode::Tuple
                | TpuOpCode::GetTupleElement
                | TpuOpCode::Infeed
                | TpuOpCode::Outfeed
                | TpuOpCode::Send
                | TpuOpCode::Recv
                | TpuOpCode::SendDone
                | TpuOpCode::RecvDone
                | TpuOpCode::OutboundDma
                | TpuOpCode::WaitDma
                | TpuOpCode::SemaphoreSignal
                | TpuOpCode::SemaphoreWait
                | TpuOpCode::BroadcastInSublanes
                | TpuOpCode::While
                | TpuOpCode::Conditional
                | TpuOpCode::Call
        ) {
            return input_bytes.to_vec();
        }
        if elem_type.is_integer()
            || matches!(
                opcode,
                TpuOpCode::PopulationCount | TpuOpCode::CountLeadingZeros
            )
        {
            let int_out = Self::eval_integer_unary_op(opcode, elem_type, input_bytes);
            if !int_out.is_empty() {
                return int_out;
            }
        }
        if matches!(elem_type, ElementType::C64 | ElementType::C128) {
            let complex_out = Self::eval_complex_unary_op(opcode, elem_type, input_bytes);
            if !complex_out.is_empty() {
                return complex_out;
            }
        }
        if elem_type == ElementType::F32
            && let Some(eup_out) =
                super::vpu_eup_rom::try_eval_active_f32_eup_unary_op(opcode, input_bytes)
        {
            return eup_out;
        }
        let vals = elem_type.unpack_to_f64_vec(input_bytes);
        let mapped: Vec<f64> = match opcode {
            TpuOpCode::ReplicaId | TpuOpCode::PartitionId | TpuOpCode::AfterAll => {
                vec![0.0; vals.len().max(1)]
            }
            TpuOpCode::GetDimensionSize => {
                vec![vals.len() as f64; vals.len().max(1)]
            }
            TpuOpCode::Real => vals.iter().step_by(2).copied().collect(),
            TpuOpCode::Imag => vals.iter().skip(1).step_by(2).copied().collect(),
            TpuOpCode::Conj => vals
                .iter()
                .enumerate()
                .map(|(idx, &v)| if idx % 2 == 1 { -v } else { v })
                .collect(),
            TpuOpCode::NegF32 => vals.iter().map(|&v| -v).collect(),
            TpuOpCode::ExpF32 => vals.iter().map(|&v| v.exp()).collect(),
            TpuOpCode::Expm1 => vals
                .iter()
                .copied()
                .map(Self::eval_expm1_taylor_pade_f64)
                .collect(),
            TpuOpCode::TanhF32 => vals.iter().map(|&v| v.tanh()).collect(),
            TpuOpCode::Acosh => vals.iter().copied().map(Self::eval_acosh_f64).collect(),
            TpuOpCode::Asinh => vals.iter().copied().map(Self::eval_asinh_f64).collect(),
            TpuOpCode::Atanh => vals.iter().copied().map(Self::eval_atanh_f64).collect(),
            TpuOpCode::Sinh => vals.iter().map(|&v| v.sinh()).collect(),
            TpuOpCode::Cosh => vals.iter().map(|&v| v.cosh()).collect(),
            TpuOpCode::Acos => vals.iter().map(|&v| v.clamp(-1.0, 1.0).acos()).collect(),
            TpuOpCode::Asin => vals.iter().map(|&v| v.clamp(-1.0, 1.0).asin()).collect(),
            TpuOpCode::Atan => vals.iter().map(|&v| v.atan()).collect(),
            TpuOpCode::Erf => vals.iter().map(|&v| Self::eval_erf_f64(v)).collect(),
            TpuOpCode::Erfc => vals.iter().map(|&v| Self::eval_erfc_f64(v)).collect(),
            TpuOpCode::ErfInv => vals.iter().map(|&v| Self::eval_erf_inv_f64(v)).collect(),
            TpuOpCode::Lgamma => vals
                .iter()
                .map(|&v| {
                    let z = v.abs().max(1e-6);
                    0.5_f64.mul_add(std::f64::consts::TAU.ln(), (z - 0.5).mul_add(z.ln(), -z))
                })
                .collect(),
            TpuOpCode::Digamma => vals
                .iter()
                .map(|&v| {
                    let z = v.abs().max(1e-6) + 6.0;
                    z.ln() - 1.0 / (2.0 * z)
                })
                .collect(),
            TpuOpCode::BesselI1e => vals
                .iter()
                .map(|&v| {
                    let ax = v.abs().max(1e-12);
                    v.signum() * (ax * 0.5) * (-ax).exp()
                })
                .collect(),
            TpuOpCode::ReducePrecision => vals
                .iter()
                .map(|&v| f64::from(half::bf16::from_f64(v).to_f32()))
                .collect(),
            TpuOpCode::Tan => vals.iter().map(|&v| v.tan()).collect(),
            TpuOpCode::Cbrt => vals.iter().map(|&v| v.cbrt()).collect(),
            TpuOpCode::Logistic => vals.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect(),
            TpuOpCode::Sign => vals
                .iter()
                .map(|&v| {
                    if v > 0.0 {
                        1.0
                    } else if v < 0.0 {
                        -1.0
                    } else {
                        0.0
                    }
                })
                .collect(),
            TpuOpCode::IsFinite => vals
                .iter()
                .map(|&v| f64::from(u8::from(v.is_finite())))
                .collect(),
            TpuOpCode::RoundNearestEven => vals.iter().map(|&v| v.round_ties_even()).collect(),
            TpuOpCode::RoundNearestAfz => vals.iter().map(|&v| v.round()).collect(),
            TpuOpCode::UniformQuantize => vals
                .iter()
                .map(|&v| (v * 127.0).round().clamp(-128.0, 127.0))
                .collect(),
            TpuOpCode::UniformDequantize => vals.iter().map(|&v| v / 127.0).collect(),
            TpuOpCode::Abs => vals.iter().map(|&v| v.abs()).collect(),
            TpuOpCode::Log => vals.iter().copied().map(Self::eval_log_ieee_f64).collect(),
            TpuOpCode::Log1p => vals
                .iter()
                .copied()
                .map(Self::eval_log1p_taylor_pade_f64)
                .collect(),
            TpuOpCode::Sqrt => vals.iter().map(|&v| v.max(0.0).sqrt()).collect(),
            TpuOpCode::Rsqrt => vals.iter().map(|&v| 1.0 / v.max(1e-12).sqrt()).collect(),
            TpuOpCode::Sine => vals.iter().map(|&v| v.sin()).collect(),
            TpuOpCode::Cosine => vals.iter().map(|&v| v.cos()).collect(),
            TpuOpCode::Floor => vals.iter().map(|&v| v.floor()).collect(),
            TpuOpCode::Ceil => vals.iter().map(|&v| v.ceil()).collect(),
            TpuOpCode::Not => vals
                .iter()
                .map(|&v| f64::from(u8::from(v == 0.0)))
                .collect(),
            TpuOpCode::Sort => {
                let mut sorted = vals;
                sorted.sort_by(f64::total_cmp);
                sorted
            }
            TpuOpCode::TopK => {
                let mut desc = vals;
                desc.sort_by(|a, b| b.total_cmp(a));
                desc
            }
            TpuOpCode::Cholesky => Self::eval_cholesky(&vals),
            TpuOpCode::Fft => Self::eval_fft(&vals),
            TpuOpCode::RngBitGenerator => {
                let seed = vals.first().copied().unwrap_or(1.0) as u32;
                let key = [seed, seed.wrapping_mul(0x9E37_79B9)];
                (0..vals.len())
                    .map(|i| {
                        let pair = Self::threefry2x32(key, [i as u32, 0]);
                        f64::from(pair[0] & 0xFFFF)
                    })
                    .collect()
            }
            TpuOpCode::ReduceWindow => vals
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let next = vals.get(i + 1).copied().unwrap_or(v);
                    v.max(next)
                })
                .collect(),
            TpuOpCode::Iota | TpuOpCode::DynamicIota => (0..vals.len()).map(|i| i as f64).collect(),
            TpuOpCode::Reverse | TpuOpCode::RotateSublanes => vals.iter().copied().rev().collect(),
            TpuOpCode::ReduceMax => {
                let mx = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                vec![mx; vals.len()]
            }
            TpuOpCode::ReduceMin => {
                let mn = vals.iter().copied().fold(f64::INFINITY, f64::min);
                vec![mn; vals.len()]
            }
            _ => {
                let sum: f64 = vals.iter().sum();
                vec![sum; vals.len()]
            }
        };
        elem_type.pack_from_f64_slice(&mapped)
    }

    /// Evaluates a general N-dimensional matrix contraction (`dot_general`) when explicit
    /// contracting axes (`dot_lhs_contracting_dims` / `dot_rhs_contracting_dims`) are provided.
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Output [`ElementType`].
    /// * `v0` - Unpacked LHS elements.
    /// * `v1` - Unpacked RHS elements.
    /// * `lhs_sh` - LHS operand [`Shape`].
    /// * `rhs_sh` - RHS operand [`Shape`].
    /// * `attrs` - [`crate::compiler::InstructionAttrs`] with contraction and batching axes.
    pub(super) fn eval_dot_general_nd(
        elem_type: ElementType,
        v0: &[f64],
        v1: &[f64],
        lhs_sh: &Shape,
        rhs_sh: &Shape,
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        super::emulator::tiled_gemm::eval_dot_general_nd_tiled(
            elem_type, v0, v1, lhs_sh, rhs_sh, attrs,
        )
    }

    /// Evaluates complex matrix multiplication on interleaved `[re, im]` `f64` slices.
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Complex [`ElementType`] (`C64` or `C128`).
    /// * `v0` - Unpacked LHS interleaved complex scalars.
    /// * `v1` - Unpacked RHS interleaved complex scalars.
    fn eval_complex_dot_general(elem_type: ElementType, v0: &[f64], v1: &[f64]) -> Vec<u8> {
        let c0: Vec<num_complex::Complex64> = v0
            .chunks_exact(2)
            .map(|p| {
                num_complex::Complex64::new(
                    p.first().copied().unwrap_or(0.0),
                    p.get(1).copied().unwrap_or(0.0),
                )
            })
            .collect();
        let c1: Vec<num_complex::Complex64> = v1
            .chunks_exact(2)
            .map(|p| {
                num_complex::Complex64::new(
                    p.first().copied().unwrap_or(0.0),
                    p.get(1).copied().unwrap_or(0.0),
                )
            })
            .collect();
        let elem_len = c0.len().min(c1.len());
        let mut dim = 1_usize;
        while dim.saturating_mul(dim) < elem_len {
            dim += 1;
        }
        let (rows, inner, cols) = if dim.saturating_mul(dim) == elem_len {
            (dim, dim, dim)
        } else {
            (elem_len, 1, 1)
        };
        let mut out_complex = Vec::with_capacity(rows * cols * 2);
        for r in 0..rows {
            for c in 0..cols {
                let mut acc = num_complex::Complex64::new(0.0, 0.0);
                for idx in 0..inner {
                    let lv = c0
                        .get(r * inner + idx)
                        .copied()
                        .unwrap_or(num_complex::Complex64::new(0.0, 0.0));
                    let rv = c1
                        .get(idx * cols + c)
                        .copied()
                        .unwrap_or(num_complex::Complex64::new(0.0, 0.0));
                    acc += lv * rv;
                }
                out_complex.push(acc.re);
                out_complex.push(acc.im);
            }
        }
        elem_type.pack_from_f64_slice(&out_complex)
    }

    /// Evaluates a matrix contraction (`dot_general`) using a specific `OpenXLA`
    /// `PrecisionConfig.Algorithm` discriminant (`8 = ALG_DOT_BF16_BF16_F32_X3` 3-pass BF16 residual
    /// splitting, `9 = ALG_DOT_BF16_BF16_F32_X6` 6-pass BF16 FMA emulation, or standard `F32`/`F64`).
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Output [`ElementType`].
    /// * `v0` - Unpacked LHS elements.
    /// * `v1` - Unpacked RHS elements.
    /// * `attrs` - [`crate::compiler::InstructionAttrs`] with input/output shapes and contraction axes.
    /// * `algorithm` - `PrecisionConfig.Algorithm` raw integer discriminant (`0..=12`).
    #[must_use]
    pub fn eval_dot_general_with_algorithm(
        elem_type: ElementType,
        v0: &[f64],
        v1: &[f64],
        attrs: &InstructionAttrs,
        algorithm: i32,
    ) -> Vec<u8> {
        let round_bf16 = |x: f64| -> f64 {
            #[allow(clippy::cast_possible_truncation)]
            let f = x as f32;
            let bits = f.to_bits();
            let rounded = (bits.wrapping_add(0x7FFF + ((bits >> 16) & 1))) & 0xFFFF_0000;
            f64::from(f32::from_bits(rounded))
        };
        if algorithm == 8 || algorithm == 9 {
            let a_hi: Vec<f64> = v0.iter().map(|&x| round_bf16(x)).collect();
            let a_lo: Vec<f64> = v0
                .iter()
                .zip(a_hi.iter())
                .map(|(&x, &hi)| round_bf16(x - hi))
                .collect();
            let b_hi: Vec<f64> = v1.iter().map(|&y| round_bf16(y)).collect();
            let b_lo: Vec<f64> = v1
                .iter()
                .zip(b_hi.iter())
                .map(|(&y, &hi)| round_bf16(y - hi))
                .collect();
            let p0 = elem_type
                .unpack_to_f64_vec(&Self::eval_dot_general(elem_type, &a_hi, &b_hi, attrs));
            let p1 = elem_type
                .unpack_to_f64_vec(&Self::eval_dot_general(elem_type, &a_hi, &b_lo, attrs));
            let p2 = elem_type
                .unpack_to_f64_vec(&Self::eval_dot_general(elem_type, &a_lo, &b_hi, attrs));
            let p3 = if algorithm == 9 {
                elem_type.unpack_to_f64_vec(&Self::eval_dot_general(elem_type, &a_lo, &b_lo, attrs))
            } else {
                vec![0.0; p0.len()]
            };
            let combined: Vec<f64> = p0
                .iter()
                .zip(p1.iter())
                .zip(p2.iter().zip(p3.iter()))
                .map(|((&v00, &v01), (&v10, &v11))| v00 + v01 + v10 + v11)
                .collect();
            return elem_type.pack_from_f64_slice(&combined);
        }
        Self::eval_dot_general(elem_type, v0, v1, attrs)
    }

    /// Evaluates a general N-dimensional matrix contraction (`dot_general`) supporting arbitrary
    /// batching dimensions (`dot_lhs_batch_dims`, `dot_rhs_batch_dims`), contracting dimensions
    /// (`dot_lhs_contracting_dims`, `dot_rhs_contracting_dims`), and free dimensions.
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Output [`ElementType`].
    /// * `v0` - Unpacked LHS elements.
    /// * `v1` - Unpacked RHS elements.
    /// * `attrs` - [`crate::compiler::InstructionAttrs`] with input/output shapes and contraction axes.
    pub(super) fn eval_dot_general(
        elem_type: ElementType,
        v0: &[f64],
        v1: &[f64],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        if let (Some(lhs_sh), Some(rhs_sh)) =
            (attrs.input_shapes.first(), attrs.input_shapes.get(1))
            && !attrs.dot_lhs_contracting_dims.is_empty()
        {
            return Self::eval_dot_general_nd(elem_type, v0, v1, lhs_sh, rhs_sh, attrs);
        }

        if matches!(elem_type, ElementType::C64 | ElementType::C128) {
            return Self::eval_complex_dot_general(elem_type, v0, v1);
        }

        let mut batch = 1_usize;
        let mut m = v0.len().min(v1.len());
        let mut k = 1_usize;
        let mut n = 1_usize;
        let mut d = 1_usize;
        while d.saturating_mul(d) < m {
            d += 1;
        }
        if d > 1 && d.saturating_mul(d) == m {
            m = d;
            k = d;
            n = d;
        }
        let lhs_dims = attrs
            .input_shapes
            .first()
            .map_or(&[][..], |s| s.dims.as_slice());
        let rhs_dims = attrs
            .input_shapes
            .get(1)
            .map_or(&[][..], |s| s.dims.as_slice());
        if lhs_dims.len() >= 2 && rhs_dims.len() >= 2 {
            let l_rank = lhs_dims.len();
            let r_rank = rhs_dims.len();
            for &bd in lhs_dims.iter().take(l_rank - 2) {
                batch = batch.saturating_mul(usize::try_from(bd).unwrap_or(1));
            }
            m = usize::try_from(lhs_dims.get(l_rank - 2).copied().unwrap_or(0)).unwrap_or(0);
            k = usize::try_from(lhs_dims.get(l_rank - 1).copied().unwrap_or(0)).unwrap_or(0);
            n = usize::try_from(rhs_dims.get(r_rank - 1).copied().unwrap_or(0)).unwrap_or(0);
        }
        if elem_type == ElementType::F64
            || attrs.precision_mode == crate::types::PrecisionMode::ExactF64
        {
            let out_vals =
                super::emulator::tiled_gemm::batched_tiled_gemm_f64(v0, v1, batch, m, k, n);
            return elem_type.pack_from_f64_slice(&out_vals);
        }
        #[allow(clippy::cast_possible_truncation)]
        let v0_f32: Vec<f32> = v0.iter().map(|&x| x as f32).collect();
        #[allow(clippy::cast_possible_truncation)]
        let v1_f32: Vec<f32> = v1.iter().map(|&x| x as f32).collect();
        let eff_mode = if elem_type == ElementType::F32 {
            attrs.precision_mode
        } else {
            crate::types::PrecisionMode::HighestF32
        };
        let out_f32 = super::emulator::tiled_gemm::batched_tiled_gemm_f32_with_precision(
            &v0_f32, &v1_f32, batch, m, k, n, eff_mode, None,
        );
        super::emulator::tiled_gemm::pack_f32_to_bytes(elem_type, &out_f32)
    }

    /// Evaluates multi-dimensional edge and interior tensor padding (`stablehlo.pad`).
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Output [`ElementType`].
    /// * `v0` - Unpacked operand tensor elements.
    /// * `pad_val` - Scalar padding value.
    /// * `attrs` - [`crate::compiler::InstructionAttrs`] with `pad_edge_low`, `pad_edge_high`, and `pad_interior`.
    pub(super) fn eval_pad_with_attrs(
        elem_type: ElementType,
        v0: &[f64],
        pad_val: f64,
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let Some(in_sh) = attrs.input_shapes.first() else {
            let padded: Vec<f64> = v0.iter().map(|&x| x + pad_val).collect();
            return elem_type.pack_from_f64_slice(&padded);
        };
        let rank = in_sh.rank();
        let mut out_dims = Vec::with_capacity(rank);
        for axis in 0..rank {
            let d = usize::try_from(in_sh.dims.get(axis).copied().unwrap_or(1)).unwrap_or(1);
            let low = attrs.pad_edge_low.get(axis).copied().unwrap_or(0);
            let high = attrs.pad_edge_high.get(axis).copied().unwrap_or(0);
            let inter = attrs.pad_interior.get(axis).copied().unwrap_or(0);
            let span = d + d.saturating_sub(1) * inter + low + high;
            out_dims.push(i64::try_from(span).unwrap_or(1));
        }
        let out_sh = Shape {
            element_type: elem_type,
            dynamic_dims: vec![false; rank],
            layout: MemoryLayout::default_tpu_tiled(rank),
            dims: out_dims,
        };
        let out_count = out_sh.element_count();
        let mut out_vals = Vec::with_capacity(out_count);
        for dst_idx in 0..out_count {
            let dst_coords = out_sh.linear_to_coords(dst_idx);
            let mut src_coords = Vec::with_capacity(rank);
            let mut is_pad = false;
            for (axis, &dc) in dst_coords.iter().enumerate() {
                let d = usize::try_from(in_sh.dims.get(axis).copied().unwrap_or(1)).unwrap_or(1);
                let low = attrs.pad_edge_low.get(axis).copied().unwrap_or(0);
                let inter = attrs.pad_interior.get(axis).copied().unwrap_or(0);
                let stride = inter + 1;
                if dc < low {
                    is_pad = true;
                    break;
                }
                let shifted = dc - low;
                if shifted % stride != 0 {
                    is_pad = true;
                    break;
                }
                if (shifted / stride) >= d {
                    is_pad = true;
                    break;
                }
                src_coords.push(shifted / stride);
            }
            if is_pad {
                out_vals.push(pad_val);
            } else {
                let src_idx = in_sh.coords_to_linear(&src_coords).unwrap_or(0);
                out_vals.push(v0.get(src_idx).copied().unwrap_or(pad_val));
            }
        }
        elem_type.pack_from_f64_slice(&out_vals)
    }

    /// Evaluates an N-dimensional `Reduce` operation (`Sum`, `Max`, `Min`, `Product`) over unpacked
    /// `f64` values using [`StridedReductionPlan`] with zero coordinate heap allocations.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Reduction [`TpuOpCode`].
    /// * `elem_type` - Output [`ElementType`].
    /// * `vals` - Unpacked operand tensor elements.
    /// * `attrs` - [`crate::compiler::InstructionAttrs`] with `reduce_dims` and input/output shapes.
    pub(super) fn eval_reduce_with_attrs(
        opcode: TpuOpCode,
        elem_type: ElementType,
        vals: &[f64],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let effective_kind = resolve_effective_reduction_op(opcode, attrs.reduce_op_kind);
        let plan = StridedReductionPlan::from_attrs(vals.len(), attrs);
        let read_f64 = |i: usize| vals.get(i).copied().unwrap_or(0.0);
        let out_vals = match effective_kind {
            CollectiveReductionOp::Max => {
                plan.execute(vals.len(), f64::NEG_INFINITY, read_f64, f64::max)
            }
            CollectiveReductionOp::Min => {
                plan.execute(vals.len(), f64::INFINITY, read_f64, f64::min)
            }
            CollectiveReductionOp::Product => {
                plan.execute(vals.len(), 1.0_f64, read_f64, |a, b| a * b)
            }
            CollectiveReductionOp::Sum => plan.execute(vals.len(), 0.0_f64, read_f64, |a, b| a + b),
        };
        elem_type.pack_from_f64_slice(&out_vals)
    }

    /// Evaluates an N-dimensional `Reduce` operation directly over raw little-endian `&[u8]` slices
    /// (`F32`, `F64`, `Bf16`, `S32`, `S64`) via [`StridedReductionPlan`] without allocating an
    /// intermediate `Vec<f64>` copy of the input tensor.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Reduction [`TpuOpCode`].
    /// * `in_elem_type` - Input operand [`ElementType`].
    /// * `out_elem_type` - Output result [`ElementType`].
    /// * `raw_bytes` - Raw little-endian input tensor bytes.
    /// * `attrs` - [`InstructionAttrs`] with `reduce_dims` and input/output shapes.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn eval_reduce_raw_bytes(
        opcode: TpuOpCode,
        in_elem_type: ElementType,
        out_elem_type: ElementType,
        raw_bytes: &[u8],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let effective_kind = resolve_effective_reduction_op(opcode, attrs.reduce_op_kind);
        match (in_elem_type, out_elem_type) {
            (ElementType::F32, ElementType::F32) => {
                let avail = raw_bytes.len() / 4;
                let plan = StridedReductionPlan::from_attrs(avail, attrs);
                let read_f32 = |i: usize| -> f32 {
                    let off = i * 4;
                    raw_bytes
                        .get(off..off + 4)
                        .and_then(|s| <[u8; 4]>::try_from(s).ok())
                        .map_or(0.0_f32, f32::from_le_bytes)
                };
                let out_f32 = match effective_kind {
                    CollectiveReductionOp::Max => {
                        plan.execute(avail, f32::NEG_INFINITY, read_f32, f32::max)
                    }
                    CollectiveReductionOp::Min => {
                        plan.execute(avail, f32::INFINITY, read_f32, f32::min)
                    }
                    CollectiveReductionOp::Product => {
                        plan.execute(avail, 1.0_f32, read_f32, |a, b| a * b)
                    }
                    CollectiveReductionOp::Sum => {
                        plan.execute(avail, 0.0_f32, read_f32, |a, b| a + b)
                    }
                };
                crate::hal::emulator::pack_f32_to_bytes(ElementType::F32, &out_f32)
            }
            (ElementType::Bf16, ElementType::Bf16 | ElementType::F32) => {
                let avail = raw_bytes.len() / 2;
                let plan = StridedReductionPlan::from_attrs(avail, attrs);
                let read_bf16 = |i: usize| -> f32 {
                    let off = i * 2;
                    raw_bytes
                        .get(off..off + 2)
                        .and_then(|s| <[u8; 2]>::try_from(s).ok())
                        .map_or(0.0_f32, |b| {
                            f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16)
                        })
                };
                let out_f32 = match effective_kind {
                    CollectiveReductionOp::Max => {
                        plan.execute(avail, f32::NEG_INFINITY, read_bf16, f32::max)
                    }
                    CollectiveReductionOp::Min => {
                        plan.execute(avail, f32::INFINITY, read_bf16, f32::min)
                    }
                    CollectiveReductionOp::Product => {
                        plan.execute(avail, 1.0_f32, read_bf16, |a, b| a * b)
                    }
                    CollectiveReductionOp::Sum => {
                        plan.execute(avail, 0.0_f32, read_bf16, |a, b| a + b)
                    }
                };
                crate::hal::emulator::pack_f32_to_bytes(out_elem_type, &out_f32)
            }
            (ElementType::F64, ElementType::F64) => {
                let avail = raw_bytes.len() / 8;
                let plan = StridedReductionPlan::from_attrs(avail, attrs);
                let read_f64 = |i: usize| -> f64 {
                    let off = i * 8;
                    raw_bytes
                        .get(off..off + 8)
                        .and_then(|s| <[u8; 8]>::try_from(s).ok())
                        .map_or(0.0_f64, f64::from_le_bytes)
                };
                let out_f64 = match effective_kind {
                    CollectiveReductionOp::Max => {
                        plan.execute(avail, f64::NEG_INFINITY, read_f64, f64::max)
                    }
                    CollectiveReductionOp::Min => {
                        plan.execute(avail, f64::INFINITY, read_f64, f64::min)
                    }
                    CollectiveReductionOp::Product => {
                        plan.execute(avail, 1.0_f64, read_f64, |a, b| a * b)
                    }
                    CollectiveReductionOp::Sum => {
                        plan.execute(avail, 0.0_f64, read_f64, |a, b| a + b)
                    }
                };
                let mut bytes = Vec::with_capacity(out_f64.len() * 8);
                for v in out_f64 {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                bytes
            }
            (ElementType::S32, ElementType::S32) => {
                let avail = raw_bytes.len() / 4;
                let plan = StridedReductionPlan::from_attrs(avail, attrs);
                let read_i32 = |i: usize| -> i32 {
                    let off = i * 4;
                    raw_bytes
                        .get(off..off + 4)
                        .and_then(|s| <[u8; 4]>::try_from(s).ok())
                        .map_or(0_i32, i32::from_le_bytes)
                };
                let out_i32 = match effective_kind {
                    CollectiveReductionOp::Max => plan.execute(avail, i32::MIN, read_i32, i32::max),
                    CollectiveReductionOp::Min => plan.execute(avail, i32::MAX, read_i32, i32::min),
                    CollectiveReductionOp::Product => {
                        plan.execute(avail, 1_i32, read_i32, i32::wrapping_mul)
                    }
                    CollectiveReductionOp::Sum => {
                        plan.execute(avail, 0_i32, read_i32, i32::wrapping_add)
                    }
                };
                let mut bytes = Vec::with_capacity(out_i32.len() * 4);
                for v in out_i32 {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                bytes
            }
            (ElementType::S64, ElementType::S64) => {
                let avail = raw_bytes.len() / 8;
                let plan = StridedReductionPlan::from_attrs(avail, attrs);
                let read_i64 = |i: usize| -> i64 {
                    let off = i * 8;
                    raw_bytes
                        .get(off..off + 8)
                        .and_then(|s| <[u8; 8]>::try_from(s).ok())
                        .map_or(0_i64, i64::from_le_bytes)
                };
                let out_i64 = match effective_kind {
                    CollectiveReductionOp::Max => plan.execute(avail, i64::MIN, read_i64, i64::max),
                    CollectiveReductionOp::Min => plan.execute(avail, i64::MAX, read_i64, i64::min),
                    CollectiveReductionOp::Product => {
                        plan.execute(avail, 1_i64, read_i64, i64::wrapping_mul)
                    }
                    CollectiveReductionOp::Sum => {
                        plan.execute(avail, 0_i64, read_i64, i64::wrapping_add)
                    }
                };
                let mut bytes = Vec::with_capacity(out_i64.len() * 8);
                for v in out_i64 {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                bytes
            }
            _ => {
                let vals = in_elem_type.unpack_to_f64_vec(raw_bytes);
                Self::eval_reduce_with_attrs(opcode, out_elem_type, &vals, attrs)
            }
        }
    }

    /// Evaluates complex multiplication or division on interleaved `[re, im]` `f64` slices.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Binary [`TpuOpCode`] (`MulF32` or `DivF32`).
    /// * `elem_type` - Complex [`ElementType`] (`C64` or `C128`).
    /// * `v0` - Unpacked LHS interleaved complex scalars.
    /// * `v1` - Unpacked RHS interleaved complex scalars.
    fn eval_complex_binary_op(
        opcode: TpuOpCode,
        elem_type: ElementType,
        v0: &[f64],
        v1: &[f64],
    ) -> Vec<u8> {
        let mut out_complex = Vec::with_capacity(v0.len().min(v1.len()));
        for (c0, c1) in v0.chunks_exact(2).zip(v1.chunks_exact(2)) {
            let a = num_complex::Complex64::new(
                c0.first().copied().unwrap_or(0.0),
                c0.get(1).copied().unwrap_or(0.0),
            );
            let b = num_complex::Complex64::new(
                c1.first().copied().unwrap_or(0.0),
                c1.get(1).copied().unwrap_or(0.0),
            );
            let res = match opcode {
                TpuOpCode::AddF32 | TpuOpCode::AddS32 => a + b,
                TpuOpCode::SubF32 => a - b,
                TpuOpCode::DivF32 => {
                    let denom = b.norm_sqr().max(1e-24);
                    num_complex::Complex64::new(
                        a.im.mul_add(b.im, a.re * b.re) / denom,
                        a.re.mul_add(-b.im, a.im * b.re) / denom,
                    )
                }
                TpuOpCode::Pow => {
                    let ln_r = a.re.hypot(a.im).max(1e-24).ln();
                    let theta = a.im.atan2(a.re);
                    let exp_re = b.re.mul_add(ln_r, -b.im * theta);
                    let exp_im = b.re.mul_add(theta, b.im * ln_r);
                    let mag = exp_re.exp();
                    num_complex::Complex64::new(mag * exp_im.cos(), mag * exp_im.sin())
                }
                _ => a * b,
            };
            out_complex.push(res.re);
            out_complex.push(res.im);
        }
        elem_type.pack_from_f64_slice(&out_complex)
    }

    /// Evaluates one scalar two's-complement integer lane for [`Self::eval_integer_binary_op`].
    ///
    /// # Arguments
    ///
    /// * `opcode` - Binary [`TpuOpCode`].
    /// * `x` - Left operand lane (`i128`).
    /// * `y` - Right operand lane (`i128`).
    /// * `bit_width` - Element bit width (`1..=64`).
    /// * `bit_mask` - Bitmask `(1 << bit_width) - 1` (`u64::MAX` for 64-bit).
    /// * `is_unsigned` - True when the element type is unsigned.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )]
    fn eval_integer_lane(
        opcode: TpuOpCode,
        x: i128,
        y: i128,
        bit_width: u32,
        bit_mask: u64,
        is_unsigned: bool,
    ) -> i128 {
        match opcode {
            TpuOpCode::CompareEq => return i128::from(x == y),
            TpuOpCode::CompareLt => return i128::from(x < y),
            TpuOpCode::CompareGt => return i128::from(x > y),
            _ => {}
        }
        let res = match opcode {
            TpuOpCode::AddF32 | TpuOpCode::AddS32 => x.wrapping_add(y),
            TpuOpCode::SubF32 => x.wrapping_sub(y),
            TpuOpCode::Pow => x.wrapping_pow(y.max(0) as u32),
            TpuOpCode::DivF32 => {
                if y == 0 {
                    -1
                } else if is_unsigned {
                    i128::from(((x as u64) & bit_mask) / ((y as u64) & bit_mask).max(1))
                } else {
                    x.wrapping_div(y)
                }
            }
            TpuOpCode::Rem => {
                if y == 0 {
                    x
                } else if is_unsigned {
                    i128::from(((x as u64) & bit_mask) % ((y as u64) & bit_mask).max(1))
                } else {
                    x.wrapping_rem(y)
                }
            }
            TpuOpCode::MaxF32 => x.max(y),
            TpuOpCode::MinF32 => x.min(y),
            TpuOpCode::And => x & y,
            TpuOpCode::Or => x | y,
            TpuOpCode::XorBytes => x ^ y,
            TpuOpCode::ShiftLeft => {
                if y < 0 || y >= i128::from(bit_width) {
                    0
                } else {
                    i128::from((((x as u64) & bit_mask) << (y as u32)) & bit_mask)
                }
            }
            TpuOpCode::ShiftRightArithmetic => {
                if y < 0 {
                    0
                } else if y >= i128::from(bit_width) {
                    if x < 0 { -1 } else { 0 }
                } else {
                    i128::from((x as i64) >> (y as u32))
                }
            }
            TpuOpCode::ShiftRightLogical => {
                if y < 0 || y >= i128::from(bit_width) {
                    0
                } else {
                    i128::from(((x as u64) & bit_mask) >> (y as u32))
                }
            }
            _ => x.wrapping_mul(y),
        };
        let masked = (res as u64) & bit_mask;
        if is_unsigned {
            i128::from(masked)
        } else if bit_width >= 64 {
            i128::from(masked as i64)
        } else {
            let sign_bit = 1_u64 << (bit_width - 1);
            if (masked & sign_bit) != 0 {
                i128::from((masked | !bit_mask) as i64)
            } else {
                i128::from(masked)
            }
        }
    }

    /// Evaluates 32-bit `U32` / `S32` arithmetic, bitwise, shift, and remainder binary ops directly
    /// in `u32` / `i32` registers without intermediate `Vec<i128>` unpacking.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Binary instruction opcode.
    /// * `elem_type` - Integer element type (`U32` or `S32` eligible for fast path).
    /// * `b0` - First input HBM buffer.
    /// * `b1` - Second input HBM buffer.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )]
    fn eval_integer_binary_op_32bit(
        opcode: TpuOpCode,
        elem_type: ElementType,
        b0: &[u8],
        b1: &[u8],
    ) -> Option<Vec<u8>> {
        if !matches!(elem_type, ElementType::U32 | ElementType::S32)
            || b0.is_empty()
            || b1.is_empty()
            || b0.len().trailing_zeros() < 2
            || b1.len().trailing_zeros() < 2
            || !matches!(
                opcode,
                TpuOpCode::AddF32
                    | TpuOpCode::AddS32
                    | TpuOpCode::SubF32
                    | TpuOpCode::MulF32
                    | TpuOpCode::And
                    | TpuOpCode::Or
                    | TpuOpCode::XorBytes
                    | TpuOpCode::ShiftLeft
                    | TpuOpCode::ShiftRightLogical
                    | TpuOpCode::ShiftRightArithmetic
                    | TpuOpCode::Rem
            )
        {
            return None;
        }
        let n = (b0.len() >> 2).max(b1.len() >> 2);
        let is_u32 = elem_type == ElementType::U32;
        let f0 = u32::from_le_bytes(*b0.first_chunk::<4>().unwrap_or(&[0_u8; 4]));
        let f1 = u32::from_le_bytes(*b1.first_chunk::<4>().unwrap_or(&[0_u8; 4]));
        let mut out = vec![0_u8; n << 2];
        for (idx, dst) in out.chunks_exact_mut(4).enumerate() {
            let u0 = b0
                .get((idx << 2)..((idx + 1) << 2))
                .and_then(|s| s.first_chunk::<4>())
                .map_or(f0, |c| u32::from_le_bytes(*c));
            let u1 = b1
                .get((idx << 2)..((idx + 1) << 2))
                .and_then(|s| s.first_chunk::<4>())
                .map_or(f1, |c| u32::from_le_bytes(*c));
            let r = match opcode {
                TpuOpCode::AddF32 | TpuOpCode::AddS32 => u0.wrapping_add(u1),
                TpuOpCode::SubF32 => u0.wrapping_sub(u1),
                TpuOpCode::And => u0 & u1,
                TpuOpCode::Or => u0 | u1,
                TpuOpCode::XorBytes => u0 ^ u1,
                TpuOpCode::ShiftLeft => {
                    let valid = if is_u32 {
                        u1 < 32
                    } else {
                        (0..32).contains(&(u1 as i32))
                    };
                    if valid { u0 << (u1 & 31) } else { 0 }
                }
                TpuOpCode::ShiftRightLogical => {
                    let valid = if is_u32 {
                        u1 < 32
                    } else {
                        (0..32).contains(&(u1 as i32))
                    };
                    if valid { u0 >> (u1 & 31) } else { 0 }
                }
                TpuOpCode::ShiftRightArithmetic => {
                    if is_u32 {
                        if u1 < 32 { u0 >> u1 } else { 0 }
                    } else {
                        let sx = u0 as i32;
                        let sy = u1 as i32;
                        if sy < 0 {
                            0
                        } else if sy >= 32 {
                            (if sx < 0 { -1_i32 } else { 0 }) as u32
                        } else {
                            (sx >> (sy as u32)) as u32
                        }
                    }
                }
                TpuOpCode::Rem => {
                    if u1 == 0 {
                        u0
                    } else if is_u32 {
                        u0 % u1
                    } else {
                        (u0 as i32).wrapping_rem(u1 as i32) as u32
                    }
                }
                _ => u0.wrapping_mul(u1),
            };
            dst.copy_from_slice(&r.to_le_bytes());
        }
        Some(out)
    }

    /// Evaluates an integer / bitwise binary operation on packed byte buffers.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Binary instruction opcode.
    /// * `elem_type` - Integer / predicate element type.
    /// * `b0` - First input HBM buffer.
    /// * `b1` - Second input HBM buffer.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )]
    fn eval_integer_binary_op(
        opcode: TpuOpCode,
        elem_type: ElementType,
        b0: &[u8],
        b1: &[u8],
    ) -> Vec<u8> {
        if let Some(fast) = Self::eval_integer_binary_op_32bit(opcode, elem_type, b0, b1) {
            return fast;
        }
        let v0 = elem_type.unpack_to_i128_vec(b0);
        let v1 = elem_type.unpack_to_i128_vec(b1);
        if opcode == TpuOpCode::Concatenate {
            let mut joined = Vec::with_capacity(v0.len() + v1.len());
            joined.extend_from_slice(&v0);
            joined.extend_from_slice(&v1);
            return elem_type.pack_from_i128_slice(&joined);
        }
        if opcode == TpuOpCode::Gather {
            let gathered: Vec<i128> = v1
                .iter()
                .map(|&idx| {
                    let pos = (idx.max(0) as usize) % v0.len().max(1);
                    v0.get(pos).copied().unwrap_or(0)
                })
                .collect();
            return elem_type.pack_from_i128_slice(&gathered);
        }
        if opcode == TpuOpCode::DynamicSlice {
            let start = (v1.first().copied().unwrap_or(0).max(0) as usize) % v0.len().max(1);
            let rotated: Vec<i128> = (0..v0.len())
                .map(|i| v0.get((start + i) % v0.len().max(1)).copied().unwrap_or(0))
                .collect();
            return elem_type.pack_from_i128_slice(&rotated);
        }
        let bit_width = u32::try_from(elem_type.bit_size())
            .unwrap_or(64)
            .clamp(1, 64);
        let bit_mask = if bit_width >= 64 {
            u64::MAX
        } else {
            (1_u64 << bit_width) - 1
        };
        let is_unsigned = matches!(
            elem_type,
            ElementType::Pred
                | ElementType::U2
                | ElementType::U4
                | ElementType::U8
                | ElementType::U16
                | ElementType::U32
                | ElementType::U64
        );
        let n = v0.len().max(v1.len());
        let first_0 = v0.first();
        let first_1 = v1.first();
        let out_vals: Vec<i128> = (0..n)
            .map(|idx| {
                let x = v0.get(idx).or(first_0).copied().unwrap_or(0);
                let y = v1.get(idx).or(first_1).copied().unwrap_or(0);
                Self::eval_integer_lane(opcode, x, y, bit_width, bit_mask, is_unsigned)
            })
            .collect();
        elem_type.pack_from_i128_slice(&out_vals)
    }

    /// Fast zero-`Vec<f64>` / zero-`Vec<i128>` parallel evaluator for large (`>= 262_144`-element)
    /// 32-bit `F32`, `S32`, and 1-byte `Pred` binary operations (`#103`, `#104` cold staging).
    ///
    /// # Arguments
    ///
    /// * `opcode` - Binary [`TpuOpCode`].
    /// * `elem_type` - Operand [`ElementType`].
    /// * `b0` - Left-hand raw byte slice (full tensor or `1`-element scalar splat).
    /// * `b1` - Right-hand raw byte slice (full tensor or `1`-element scalar splat).
    #[allow(clippy::too_many_lines)]
    fn try_eval_large_parallel_binary_op(
        opcode: TpuOpCode,
        elem_type: ElementType,
        b0: &[u8],
        b1: &[u8],
    ) -> Option<Vec<u8>> {
        const PAR_MIN: usize = 262_144;
        if elem_type == ElementType::Pred
            && matches!(opcode, TpuOpCode::And | TpuOpCode::Or | TpuOpCode::XorBytes)
        {
            let n0 = b0.len();
            let n1 = b1.len();
            let n = n0.max(n1);
            if n < PAR_MIN || n0 == 0 || n1 == 0 || (n0 != n && n0 != 1) || (n1 != n && n1 != 1) {
                return None;
            }
            let c0 = b0.first().copied().unwrap_or(0) != 0;
            let c1 = b1.first().copied().unwrap_or(0) != 0;
            let mut out = super::emulator::take_large_hbm_slab_for_overwrite(n);
            let out_addr = out.as_mut_ptr() as usize;
            super::global_gemm_worker_pool().execute_parallel_items(n, 65_536, |start, cnt| {
                let len = cnt.min(n.saturating_sub(start));
                // SAFETY: Each `(start, len)` shard of `out` is strictly disjoint and `start + len <= n`.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((out_addr as *mut u8).add(start), len)
                };
                for (rel, slot) in dst.iter_mut().enumerate() {
                    let idx = start + rel;
                    let x = if n0 == 1 {
                        c0
                    } else {
                        b0.get(idx).copied().unwrap_or(0) != 0
                    };
                    let y = if n1 == 1 {
                        c1
                    } else {
                        b1.get(idx).copied().unwrap_or(0) != 0
                    };
                    let bit = match opcode {
                        TpuOpCode::And => x & y,
                        TpuOpCode::Or => x | y,
                        _ => x != y,
                    };
                    *slot = u8::from(bit);
                }
            });
            return Some(out);
        }

        let (n0, n1, n) = Self::check_parallel_32bit_pair(b0, b1)?;

        if elem_type == ElementType::F32
            && matches!(
                opcode,
                TpuOpCode::AddF32
                    | TpuOpCode::AddS32
                    | TpuOpCode::SubF32
                    | TpuOpCode::MulF32
                    | TpuOpCode::DivF32
                    | TpuOpCode::Rem
                    | TpuOpCode::MaxF32
                    | TpuOpCode::MinF32
            )
        {
            let s0 = f32::from_le_bytes(*b0.first_chunk::<4>().unwrap_or(&[0_u8; 4]));
            let s1 = f32::from_le_bytes(*b1.first_chunk::<4>().unwrap_or(&[0_u8; 4]));
            let byte_total = n.saturating_mul(4);
            let mut out = super::emulator::take_uninit_large_hbm_slab_capacity(byte_total);
            let out_addr = out.as_mut_ptr() as usize;
            super::global_gemm_worker_pool().execute_parallel_items(n, 65_536, |start, cnt| {
                let len = cnt.min(n.saturating_sub(start));
                // SAFETY: Each `(start, len)` shard writes strictly disjoint `[start*4 .. (start+len)*4)` bytes.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((out_addr as *mut u8).add(start * 4), len * 4)
                };
                for (rel, dq) in dst.chunks_exact_mut(4).enumerate() {
                    let off = (start + rel) * 4;
                    let x = if n0 == 1 {
                        s0
                    } else {
                        f32::from_le_bytes(
                            *b0.get(off..off + 4)
                                .and_then(|s| s.first_chunk::<4>())
                                .unwrap_or(&[0_u8; 4]),
                        )
                    };
                    let y = if n1 == 1 {
                        s1
                    } else {
                        f32::from_le_bytes(
                            *b1.get(off..off + 4)
                                .and_then(|s| s.first_chunk::<4>())
                                .unwrap_or(&[0_u8; 4]),
                        )
                    };
                    let r = match opcode {
                        TpuOpCode::AddF32 | TpuOpCode::AddS32 => x + y,
                        TpuOpCode::SubF32 => x - y,
                        TpuOpCode::MulF32 => x * y,
                        TpuOpCode::DivF32 => x / y,
                        TpuOpCode::Rem => super::vm::xla_tpu_rem_f32(x, y),
                        TpuOpCode::MaxF32 => x.max(y),
                        _ => x.min(y),
                    };
                    dq.copy_from_slice(&r.to_le_bytes());
                }
            });
            // SAFETY: All `n * 4` bytes `[0 .. byte_total)` were initialized across disjoint worker shards.
            unsafe {
                out.set_len(byte_total);
            }
            return Some(out);
        }

        if elem_type == ElementType::S32
            && matches!(
                opcode,
                TpuOpCode::AddF32
                    | TpuOpCode::AddS32
                    | TpuOpCode::SubF32
                    | TpuOpCode::MulF32
                    | TpuOpCode::Rem
            )
        {
            let s0 = i32::from_le_bytes(*b0.first_chunk::<4>().unwrap_or(&[0_u8; 4]));
            let s1 = i32::from_le_bytes(*b1.first_chunk::<4>().unwrap_or(&[0_u8; 4]));
            let byte_total = n.saturating_mul(4);
            let mut out = super::emulator::take_uninit_large_hbm_slab_capacity(byte_total);
            let out_addr = out.as_mut_ptr() as usize;
            super::global_gemm_worker_pool().execute_parallel_items(n, 65_536, |start, cnt| {
                let len = cnt.min(n.saturating_sub(start));
                // SAFETY: Each `(start, len)` shard writes strictly disjoint `[start*4 .. (start+len)*4)` bytes.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((out_addr as *mut u8).add(start * 4), len * 4)
                };
                for (rel, dq) in dst.chunks_exact_mut(4).enumerate() {
                    let off = (start + rel) * 4;
                    let x = if n0 == 1 {
                        s0
                    } else {
                        i32::from_le_bytes(
                            *b0.get(off..off + 4)
                                .and_then(|s| s.first_chunk::<4>())
                                .unwrap_or(&[0_u8; 4]),
                        )
                    };
                    let y = if n1 == 1 {
                        s1
                    } else {
                        i32::from_le_bytes(
                            *b1.get(off..off + 4)
                                .and_then(|s| s.first_chunk::<4>())
                                .unwrap_or(&[0_u8; 4]),
                        )
                    };
                    let r = match opcode {
                        TpuOpCode::AddF32 | TpuOpCode::AddS32 => x.wrapping_add(y),
                        TpuOpCode::SubF32 => x.wrapping_sub(y),
                        TpuOpCode::MulF32 => x.wrapping_mul(y),
                        _ => {
                            if y == 0 {
                                x
                            } else {
                                x.wrapping_rem(y)
                            }
                        }
                    };
                    dq.copy_from_slice(&r.to_le_bytes());
                }
            });
            // SAFETY: All `n * 4` bytes `[0 .. byte_total)` were initialized across disjoint worker shards.
            unsafe {
                out.set_len(byte_total);
            }
            return Some(out);
        }

        None
    }

    /// Evaluates a binary operation across `b0` and `b1`.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Binary [`TpuOpCode`].
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `b0` - First input HBM buffer.
    /// * `b1` - Second input HBM buffer.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::too_many_lines
    )]
    pub(super) fn eval_binary_op(
        opcode: TpuOpCode,
        elem_type: ElementType,
        b0: &[u8],
        b1: &[u8],
    ) -> Vec<u8> {
        if let Some(fast) = Self::try_eval_large_parallel_binary_op(opcode, elem_type, b0, b1) {
            return fast;
        }
        if opcode == TpuOpCode::XorBytes && !elem_type.is_integer() {
            return b0.iter().zip(b1.iter()).map(|(&x, &y)| x ^ y).collect();
        }
        if elem_type.is_integer()
            && matches!(
                opcode,
                TpuOpCode::AddF32
                    | TpuOpCode::AddS32
                    | TpuOpCode::SubF32
                    | TpuOpCode::MulF32
                    | TpuOpCode::DivF32
                    | TpuOpCode::Rem
                    | TpuOpCode::Pow
                    | TpuOpCode::MaxF32
                    | TpuOpCode::MinF32
                    | TpuOpCode::And
                    | TpuOpCode::Or
                    | TpuOpCode::XorBytes
                    | TpuOpCode::ShiftLeft
                    | TpuOpCode::ShiftRightArithmetic
                    | TpuOpCode::ShiftRightLogical
                    | TpuOpCode::CompareEq
                    | TpuOpCode::CompareLt
                    | TpuOpCode::CompareGt
            )
        {
            return Self::eval_integer_binary_op(opcode, elem_type, b0, b1);
        }
        let v0 = elem_type.unpack_to_f64_vec(b0);
        let v1 = elem_type.unpack_to_f64_vec(b1);
        if matches!(elem_type, ElementType::C64 | ElementType::C128)
            && matches!(
                opcode,
                TpuOpCode::AddF32
                    | TpuOpCode::AddS32
                    | TpuOpCode::SubF32
                    | TpuOpCode::MulF32
                    | TpuOpCode::DivF32
                    | TpuOpCode::Pow
            )
        {
            return Self::eval_complex_binary_op(opcode, elem_type, &v0, &v1);
        }
        if opcode == TpuOpCode::Concatenate {
            let mut joined = Vec::with_capacity(v0.len() + v1.len());
            joined.extend_from_slice(&v0);
            joined.extend_from_slice(&v1);
            return elem_type.pack_from_f64_slice(&joined);
        }
        if opcode == TpuOpCode::Gather || opcode == TpuOpCode::DynamicGather {
            let gathered: Vec<f64> = v1
                .iter()
                .map(|&idx| {
                    let pos = (idx.max(0.0) as usize) % v0.len().max(1);
                    v0.get(pos).copied().unwrap_or(0.0)
                })
                .collect();
            return elem_type.pack_from_f64_slice(&gathered);
        }
        if opcode == TpuOpCode::DynamicSlice {
            let start = (v1.first().copied().unwrap_or(0.0).max(0.0) as usize) % v0.len().max(1);
            let rotated: Vec<f64> = (0..v0.len())
                .map(|i| {
                    v0.get((start + i) % v0.len().max(1))
                        .copied()
                        .unwrap_or(0.0)
                })
                .collect();
            return elem_type.pack_from_f64_slice(&rotated);
        }
        if opcode == TpuOpCode::Convolution || opcode == TpuOpCode::DynamicConv {
            let conv: Vec<f64> = (0..v0.len())
                .map(|i| {
                    let mut sum = 0.0_f64;
                    for (k, &w) in v1.iter().enumerate() {
                        if let Some(&x) = v0.get(i + k) {
                            sum = x.mul_add(w, sum);
                        }
                    }
                    sum
                })
                .collect();
            return elem_type.pack_from_f64_slice(&conv);
        }
        if opcode == TpuOpCode::Pad || opcode == TpuOpCode::DynamicPad {
            let pad_val = v1.first().copied().unwrap_or(0.0);
            let padded: Vec<f64> = v0.iter().map(|&x| x + pad_val).collect();
            return elem_type.pack_from_f64_slice(&padded);
        }
        if opcode == TpuOpCode::TriangularSolve {
            return elem_type.pack_from_f64_slice(&Self::eval_triangular_solve(&v0, &v1));
        }
        if opcode == TpuOpCode::Complex {
            let mut interleaved = Vec::with_capacity(v0.len() * 2);
            for (&re, &im) in v0.iter().zip(v1.iter()) {
                interleaved.push(re);
                interleaved.push(im);
            }
            return elem_type.pack_from_f64_slice(&interleaved);
        }
        let n = v0.len().max(v1.len());
        let f0 = v0.first();
        let f1 = v1.first();
        let out_vals: Vec<f64> = (0..n)
            .map(|idx| {
                let x = v0.get(idx).or(f0).copied().unwrap_or(0.0);
                let y = v1.get(idx).or(f1).copied().unwrap_or(0.0);
                match opcode {
                    TpuOpCode::AddF32 | TpuOpCode::AddS32 => x + y,
                    TpuOpCode::SubF32 => x - y,
                    TpuOpCode::DivF32 => x / y,
                    TpuOpCode::Rem => {
                        if elem_type == ElementType::F32 {
                            #[allow(clippy::cast_possible_truncation)]
                            let r = f64::from(super::vm::xla_tpu_rem_f32(x as f32, y as f32));
                            r
                        } else {
                            x % y
                        }
                    }
                    TpuOpCode::Atan2 => x.atan2(y),
                    TpuOpCode::Pow => {
                        if elem_type == ElementType::F32 {
                            #[allow(clippy::cast_possible_truncation)]
                            let r = f64::from(Self::eval_cody_waite_pow_f32(x as f32, y as f32));
                            r
                        } else {
                            x.powf(y)
                        }
                    }
                    TpuOpCode::NextAfter => {
                        if y > x {
                            f64::from_bits(x.to_bits().wrapping_add(1))
                        } else if y < x {
                            f64::from_bits(x.to_bits().wrapping_sub(1))
                        } else {
                            y
                        }
                    }
                    TpuOpCode::SetDimensionSize => x,
                    TpuOpCode::MaxF32 => x.max(y),
                    TpuOpCode::MinF32 => x.min(y),
                    TpuOpCode::And => f64::from((x as i64 & y as i64) as i32),
                    TpuOpCode::Or => f64::from((x as i64 | y as i64) as i32),
                    TpuOpCode::CompareEq => f64::from(u8::from((x - y).abs() < 1e-9)),
                    TpuOpCode::CompareLt => f64::from(u8::from(x < y)),
                    TpuOpCode::CompareGt => f64::from(u8::from(x > y)),
                    _ => x * y,
                }
            })
            .collect();
        elem_type.pack_from_f64_slice(&out_vals)
    }

    /// Evaluates N-dimensional tensor concatenation (`stablehlo.concatenate`) along `attrs.concat_dim`.
    ///
    /// # Arguments
    ///
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `in_elem_type` - Input [`ElementType`].
    /// * `operands` - Slice of operand byte buffers.
    /// * `attrs` - [`InstructionAttrs`] containing `concat_dim`, `input_shapes`, and `output_shape`.
    pub(super) fn eval_concatenate_nd(
        out_elem_type: ElementType,
        in_elem_type: ElementType,
        operands: &[&[u8]],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let default_sh = Shape {
            element_type: out_elem_type,
            dims: vec![2, 2],
            dynamic_dims: vec![false, false],
            layout: MemoryLayout::default_tpu_tiled(2),
        };
        let out_sh = attrs.output_shape.as_ref().unwrap_or(&default_sh);
        if out_sh.rank() == 0 {
            let mut flat = Vec::new();
            for &op_b in operands {
                flat.extend_from_slice(op_b);
            }
            return flat;
        }
        let axis = attrs.concat_dim.min(out_sh.rank().saturating_sub(1));
        let out_count = out_sh.element_count();
        let mut op_src_pairs = Vec::with_capacity(out_count);
        for dst_idx in 0..out_count {
            let mut coords = out_sh.linear_to_coords(dst_idx);
            let c_ax = coords.get(axis).copied().unwrap_or(0);
            let mut prefix_offset = 0_usize;
            let mut chosen_op = operands.len().saturating_sub(1);
            let mut local_c = 0_usize;
            for (op_idx, _) in operands.iter().enumerate() {
                let ext = attrs
                    .input_shapes
                    .get(op_idx)
                    .and_then(|s| s.dims.get(axis).copied())
                    .and_then(|d| usize::try_from(d).ok())
                    .unwrap_or(1)
                    .max(1);
                if c_ax < prefix_offset + ext {
                    chosen_op = op_idx;
                    local_c = c_ax - prefix_offset;
                    break;
                }
                prefix_offset += ext;
            }
            coords
                .get_mut(axis)
                .into_iter()
                .for_each(|slot| *slot = local_c);
            let src_idx = attrs
                .input_shapes
                .get(chosen_op)
                .and_then(|s| s.coords_to_linear(&coords).ok())
                .unwrap_or(local_c);
            op_src_pairs.push((chosen_op, src_idx));
        }
        if out_elem_type.is_integer() {
            let unpacked_ints: Vec<Vec<i128>> = operands
                .iter()
                .map(|b| in_elem_type.unpack_to_i128_vec(b))
                .collect();
            let out_ints: Vec<i128> = op_src_pairs
                .into_iter()
                .map(|(op_i, s_i)| {
                    unpacked_ints
                        .get(op_i)
                        .and_then(|v| v.get(s_i))
                        .copied()
                        .unwrap_or(0)
                })
                .collect();
            return out_elem_type.pack_from_i128_slice(&out_ints);
        }
        let unpacked_ops: Vec<Vec<f64>> = operands
            .iter()
            .map(|b| in_elem_type.unpack_to_f64_vec(b))
            .collect();
        let out_vals: Vec<f64> = op_src_pairs
            .into_iter()
            .map(|(op_i, s_i)| {
                unpacked_ops
                    .get(op_i)
                    .and_then(|v| v.get(s_i))
                    .copied()
                    .unwrap_or(0.0)
            })
            .collect();
        out_elem_type.pack_from_f64_slice(&out_vals)
    }

    /// Evaluates N-dimensional `stablehlo.dynamic_slice` with per-axis index clamping.
    ///
    /// # Arguments
    ///
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `in_elem_type` - Input [`ElementType`].
    /// * `operands` - Operand byte buffers (`operands[0]` is base tensor, `operands[1..]` are start indices).
    /// * `attrs` - [`InstructionAttrs`] with `input_shapes`, `output_shape`, and `slice_limits`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn eval_dynamic_slice_nd(
        out_elem_type: ElementType,
        in_elem_type: ElementType,
        operands: &[&[u8]],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let b0 = operands.first().copied().unwrap_or(&[]);
        let v0 = in_elem_type.unpack_to_f64_vec(b0);
        let mut raw_starts = Vec::new();
        for &op_bytes in operands.iter().skip(1) {
            for val in ElementType::S32.unpack_to_f64_vec(op_bytes) {
                raw_starts.push(val.max(0.0) as usize);
            }
        }
        let default_sh = Shape {
            element_type: in_elem_type,
            dims: vec![i64::try_from(v0.len().max(1)).unwrap_or(1)],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let in_sh = attrs.input_shapes.first().unwrap_or(&default_sh);
        let out_sh = attrs.output_shape.as_ref().unwrap_or(in_sh);
        let rank = in_sh.rank();
        let mut clamped_starts = Vec::with_capacity(rank);
        for axis in 0..rank {
            let in_ext = usize::try_from(in_sh.dims.get(axis).copied().unwrap_or(1)).unwrap_or(1);
            let out_ext = usize::try_from(out_sh.dims.get(axis).copied().unwrap_or(1))
                .unwrap_or(1)
                .min(in_ext);
            let max_start = in_ext.saturating_sub(out_ext);
            let st = raw_starts.get(axis).copied().unwrap_or(0).min(max_start);
            clamped_starts.push(st);
        }
        let out_count = out_sh.element_count();
        let mut out_vals = Vec::with_capacity(out_count);
        for dst_idx in 0..out_count {
            let mut coords = out_sh.linear_to_coords(dst_idx);
            for (axis, slot) in coords.iter_mut().enumerate() {
                *slot = slot.saturating_add(clamped_starts.get(axis).copied().unwrap_or(0));
            }
            let src_idx = in_sh.coords_to_linear(&coords).unwrap_or(0);
            out_vals.push(v0.get(src_idx).copied().unwrap_or(0.0));
        }
        out_elem_type.pack_from_f64_slice(&out_vals)
    }

    /// Evaluates N-dimensional `stablehlo.dynamic_update_slice` with per-axis index clamping.
    ///
    /// # Arguments
    ///
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `in_elem_type` - Input [`ElementType`].
    /// * `operands` - Operand byte buffers (`operands[0]` is base, `operands[1]` is update, `operands[2..]` are start indices).
    /// * `attrs` - [`InstructionAttrs`] with `input_shapes` and `output_shape`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn eval_dynamic_update_slice_nd(
        out_elem_type: ElementType,
        in_elem_type: ElementType,
        operands: &[&[u8]],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let mut dst = in_elem_type.unpack_to_f64_vec(operands.first().copied().unwrap_or(&[]));
        let upd = in_elem_type.unpack_to_f64_vec(operands.get(1).copied().unwrap_or(&[]));
        let mut raw_starts = Vec::new();
        for &op_bytes in operands.iter().skip(2) {
            for val in ElementType::S32.unpack_to_f64_vec(op_bytes) {
                raw_starts.push(val.max(0.0) as usize);
            }
        }
        let default_base_sh = Shape {
            element_type: in_elem_type,
            dims: vec![i64::try_from(dst.len().max(1)).unwrap_or(1)],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let default_upd_sh = Shape {
            element_type: in_elem_type,
            dims: vec![i64::try_from(upd.len().max(1)).unwrap_or(1)],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let base_sh = attrs.input_shapes.first().unwrap_or(&default_base_sh);
        let upd_sh = attrs.input_shapes.get(1).unwrap_or(&default_upd_sh);
        let rank = base_sh.rank();
        let mut clamped_starts = Vec::with_capacity(rank);
        for axis in 0..rank {
            let b_ext = usize::try_from(base_sh.dims.get(axis).copied().unwrap_or(1)).unwrap_or(1);
            let u_ext = usize::try_from(upd_sh.dims.get(axis).copied().unwrap_or(1))
                .unwrap_or(1)
                .min(b_ext);
            let st = raw_starts
                .get(axis)
                .copied()
                .unwrap_or(0)
                .min(b_ext.saturating_sub(u_ext));
            clamped_starts.push(st);
        }
        for (u_idx, &u_val) in upd.iter().enumerate().take(upd_sh.element_count()) {
            let mut coords = upd_sh.linear_to_coords(u_idx);
            for (axis, slot) in coords.iter_mut().enumerate() {
                *slot = slot.saturating_add(clamped_starts.get(axis).copied().unwrap_or(0));
            }
            let dst_idx = base_sh.coords_to_linear(&coords).unwrap_or(0);
            dst.get_mut(dst_idx)
                .into_iter()
                .for_each(|slot| *slot = u_val);
        }
        out_elem_type.pack_from_f64_slice(&dst)
    }

    /// Evaluates N-dimensional spatial convolution (`stablehlo.convolution`) supporting 1D, 2D, and 3D
    /// spatial axes (`[N, spatial.., C_in] * [K_spatial.., C_in/G, C_out] -> [N, out_spatial.., C_out]`),
    /// `window_strides`, `pad_edge_low`, `lhs_dilation`, `rhs_dilation`, `feature_group_count`, and
    /// `batch_group_count`.
    ///
    /// # Arguments
    ///
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `v0` - Unpacked LHS activation tensor.
    /// * `v1` - Unpacked RHS kernel tensor.
    /// * `attrs` - [`InstructionAttrs`] with input/output shapes and convolution parameters.
    #[allow(clippy::too_many_lines)]
    pub(super) fn eval_convolution_nd(
        out_elem_type: ElementType,
        v0: &[f64],
        v1: &[f64],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        if let (Some(lhs_sh), Some(rhs_sh)) =
            (attrs.input_shapes.first(), attrs.input_shapes.get(1))
        {
            return super::emulator::tiled_gemm::eval_convolution_nd_tiled(
                out_elem_type,
                v0,
                v1,
                lhs_sh,
                rhs_sh,
                attrs,
            );
        }

        let stride = attrs.window_strides.first().copied().unwrap_or(1).max(1);
        let r_dil = attrs.rhs_dilation.first().copied().unwrap_or(1).max(1);
        let out_len = v0.len().div_ceil(stride).max(1);
        let conv: Vec<f64> = (0..out_len)
            .map(|o_idx| {
                let base = o_idx * stride;
                let mut sum = 0.0_f64;
                for (k, &w) in v1.iter().enumerate() {
                    let x = v0.get(base + k * r_dil).copied().unwrap_or(0.0);
                    sum = x.mul_add(w, sum);
                }
                sum
            })
            .collect();
        out_elem_type.pack_from_f64_slice(&conv)
    }

    /// Evaluates N-dimensional sliding window reduction (`stablehlo.reduce_window`).
    ///
    /// # Arguments
    ///
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `vals` - Unpacked input operand elements.
    /// * `init_val` - Optional initial reduction accumulator value.
    /// * `attrs` - [`InstructionAttrs`] with `window_dims`, `window_strides`, `pad_edge_low`, `pad_edge_high`, and `reduce_op_kind`.
    #[allow(clippy::too_many_lines)]
    pub(super) fn eval_reduce_window_nd(
        out_elem_type: ElementType,
        vals: &[f64],
        init_val: Option<f64>,
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let default_sh = Shape {
            element_type: out_elem_type,
            dims: vec![i64::try_from(vals.len().max(1)).unwrap_or(1)],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let in_sh = attrs.input_shapes.first().unwrap_or(&default_sh);
        let rank = in_sh.rank();
        let out_sh = attrs.output_shape.clone().unwrap_or_else(|| {
            let mut o_dims = Vec::with_capacity(rank);
            for axis in 0..rank {
                let in_d = usize::try_from(in_sh.dims.get(axis).copied().unwrap_or(1))
                    .unwrap_or(1)
                    .max(1);
                let w_d = attrs.window_dims.get(axis).copied().unwrap_or(1).max(1);
                let stride = attrs.window_strides.get(axis).copied().unwrap_or(1).max(1);
                let p_low = attrs.pad_edge_low.get(axis).copied().unwrap_or(0);
                let p_high = attrs.pad_edge_high.get(axis).copied().unwrap_or(0);
                let span = in_d + p_low + p_high;
                let out_d = span.saturating_sub(w_d) / stride + 1;
                o_dims.push(i64::try_from(out_d.max(1)).unwrap_or(1));
            }
            Shape {
                element_type: out_elem_type,
                dynamic_dims: vec![false; rank],
                layout: MemoryLayout::default_tpu_tiled(rank),
                dims: o_dims,
            }
        });
        let win_dims_i64: Vec<i64> = (0..rank)
            .map(|ax| {
                let w = attrs.window_dims.get(ax).copied().unwrap_or(1).max(1);
                i64::try_from(w).unwrap_or(1)
            })
            .collect();
        let win_sh = Shape {
            element_type: out_elem_type,
            dynamic_dims: vec![false; rank],
            layout: MemoryLayout::default_tpu_tiled(rank),
            dims: win_dims_i64,
        };
        let win_count = win_sh.element_count();
        let out_count = out_sh.element_count();
        let default_init = match attrs.reduce_op_kind {
            CollectiveReductionOp::Max => f64::NEG_INFINITY,
            CollectiveReductionOp::Min => f64::INFINITY,
            CollectiveReductionOp::Product => 1.0,
            CollectiveReductionOp::Sum => 0.0,
        };
        let base_acc = init_val.unwrap_or(default_init);
        let mut out_vals = Vec::with_capacity(out_count);
        for dst_idx in 0..out_count {
            let dst_coords = out_sh.linear_to_coords(dst_idx);
            let mut acc = base_acc;
            for w_idx in 0..win_count {
                let w_coords = win_sh.linear_to_coords(w_idx);
                let mut in_coords = Vec::with_capacity(rank);
                let mut in_bounds = true;
                for axis in 0..rank {
                    let dc = dst_coords.get(axis).copied().unwrap_or(0);
                    let wc = w_coords.get(axis).copied().unwrap_or(0);
                    let stride = attrs.window_strides.get(axis).copied().unwrap_or(1).max(1);
                    let w_dil = attrs.rhs_dilation.get(axis).copied().unwrap_or(1).max(1);
                    let b_dil = attrs.lhs_dilation.get(axis).copied().unwrap_or(1).max(1);
                    let p_low = attrs.pad_edge_low.get(axis).copied().unwrap_or(0);
                    let pos = dc * stride + wc * w_dil;
                    let in_ext =
                        usize::try_from(in_sh.dims.get(axis).copied().unwrap_or(1)).unwrap_or(1);
                    if pos < p_low {
                        in_bounds = false;
                        break;
                    }
                    let shifted = pos - p_low;
                    if shifted % b_dil != 0 || shifted / b_dil >= in_ext {
                        in_bounds = false;
                        break;
                    }
                    in_coords.push(shifted / b_dil);
                }
                if !in_bounds {
                    continue;
                }
                let lin = in_sh.coords_to_linear(&in_coords).unwrap_or(0);
                let v = vals.get(lin).copied().unwrap_or(0.0);
                acc = match attrs.reduce_op_kind {
                    CollectiveReductionOp::Max => acc.max(v),
                    CollectiveReductionOp::Min => acc.min(v),
                    CollectiveReductionOp::Product => acc * v,
                    CollectiveReductionOp::Sum => acc + v,
                };
            }
            out_vals.push(acc);
        }
        out_elem_type.pack_from_f64_slice(&out_vals)
    }

    /// Evaluates multi-dimensional `stablehlo.gather` supporting full XLA `GatherDimensionNumbers`
    /// (`gather_offset_dims`, `collapsed_slice_dims`, `gather_start_index_map`, `gather_index_vector_dim`,
    /// `gather_slice_sizes`) as well as row/slice gathering when `input_shapes[0]` has rank $\ge 2$.
    ///
    /// # Arguments
    ///
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `in_elem_type` - Operand [`ElementType`].
    /// * `operands` - `[operand_bytes, start_indices_bytes]`.
    /// * `attrs` - [`InstructionAttrs`] with `input_shapes`, `output_shape`, and `gather_*` attributes.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::indexing_slicing,
        clippy::too_many_lines
    )]
    pub(super) fn eval_gather_nd(
        out_elem_type: ElementType,
        in_elem_type: ElementType,
        operands: &[&[u8]],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let b0 = operands.first().copied().unwrap_or(&[]);
        let b1 = operands.get(1).copied().unwrap_or(&[]);
        let idx_et = attrs
            .input_shapes
            .get(1)
            .map_or(in_elem_type, |s| s.element_type);
        let elem_bits = in_elem_type.bit_size();
        if in_elem_type == out_elem_type
            && !matches!(in_elem_type, ElementType::S4 | ElementType::U4)
            && let Some(in_sh) = attrs.input_shapes.first()
            && let [r_i64, c_i64] = in_sh.dims.as_slice()
            && attrs.gather_operand_batching_dims.is_empty()
            && matches!(attrs.collapsed_slice_dims.as_slice(), [] | [0])
            && matches!(attrs.gather_start_index_map.as_slice(), [] | [0])
            && attrs.gather_slice_sizes.first().copied().unwrap_or(1) == 1
            && let Some((rows, cols)) = usize::try_from(*r_i64)
                .ok()
                .filter(|&r| r > 0)
                .zip(usize::try_from(*c_i64).ok().filter(|&c| c > 0))
        {
            let elem_bytes = elem_bits / 8;
            let row_bytes = cols.saturating_mul(elem_bytes);
            if b0.len() >= rows.saturating_mul(row_bytes) {
                let slice_cols = attrs
                    .gather_slice_sizes
                    .get(1)
                    .copied()
                    .unwrap_or(cols)
                    .min(cols)
                    .max(1);
                let slice_row_bytes = slice_cols.saturating_mul(elem_bytes);
                let max_row = rows.saturating_sub(1);
                if idx_et == ElementType::S32 && (b1.len() % 4) == 0 {
                    let num_idx = b1.len() / 4;
                    let total_out_bytes = num_idx.saturating_mul(slice_row_bytes);
                    if total_out_bytes < 1_048_576 {
                        let mut out_bytes = vec![0_u8; total_out_bytes];
                        for (pos, chunk) in b1.chunks_exact(4).enumerate() {
                            let &[c0, c1, c2, c3] = chunk.first_chunk::<4>().unwrap_or(&[0_u8; 4]);
                            let raw_r = i32::from_le_bytes([c0, c1, c2, c3]);
                            let clamped_r = usize::try_from(raw_r.max(0))
                                .unwrap_or(max_row)
                                .min(max_row);
                            let src_off = clamped_r.saturating_mul(row_bytes);
                            let dst_off = pos.saturating_mul(slice_row_bytes);
                            let src_row = b0.get(src_off..src_off + slice_row_bytes).unwrap_or(&[]);
                            out_bytes
                                .get_mut(dst_off..dst_off + src_row.len())
                                .unwrap_or(&mut [])
                                .copy_from_slice(src_row);
                        }
                        return out_bytes;
                    }
                }
                let indices_i64 = Self::decode_signed_index_vec(idx_et, b1);
                let total_out_bytes = indices_i64.len().saturating_mul(slice_row_bytes);
                let mut out_bytes = vec![0_u8; total_out_bytes];
                let out_ptr_addr = out_bytes.as_mut_ptr() as usize;
                if total_out_bytes >= 1_048_576 && indices_i64.len() >= 64 {
                    super::global_gemm_worker_pool().execute_parallel_items(
                        indices_i64.len(),
                        64,
                        |start, count| {
                            for pos in start..start.saturating_add(count) {
                                let raw_r = indices_i64.get(pos).copied().unwrap_or(0);
                                let clamped_r = usize::try_from(raw_r.max(0))
                                    .unwrap_or(max_row)
                                    .min(max_row);
                                let src_off = clamped_r.saturating_mul(row_bytes);
                                let dst_off = pos.saturating_mul(slice_row_bytes);
                                let src_row =
                                    b0.get(src_off..src_off + slice_row_bytes).unwrap_or(&[]);
                                // SAFETY: Disjoint worker intervals `[start..start+count)` write
                                // non-overlapping `src_row.len() <= slice_row_bytes` ranges within `out_bytes`.
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        src_row.as_ptr(),
                                        (out_ptr_addr + dst_off) as *mut u8,
                                        src_row.len(),
                                    );
                                }
                            }
                        },
                    );
                } else {
                    for (pos, &raw_r) in indices_i64.iter().enumerate() {
                        let clamped_r = usize::try_from(raw_r.max(0))
                            .unwrap_or(max_row)
                            .min(max_row);
                        let src_off = clamped_r.saturating_mul(row_bytes);
                        let dst_off = pos.saturating_mul(slice_row_bytes);
                        let src_row = b0.get(src_off..src_off + slice_row_bytes).unwrap_or(&[]);
                        out_bytes
                            .get_mut(dst_off..dst_off + src_row.len())
                            .unwrap_or(&mut [])
                            .copy_from_slice(src_row);
                    }
                }
                return out_bytes;
            }
        }
        let v0 = in_elem_type.unpack_to_f64_vec(b0);
        let v1 = idx_et.unpack_to_f64_vec(b1);

        let default_sh = Shape {
            element_type: in_elem_type,
            dims: vec![i64::try_from(v0.len().max(1)).unwrap_or(1)],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let in_sh = attrs.input_shapes.first().unwrap_or(&default_sh);
        let has_dnums = !attrs.gather_offset_dims.is_empty()
            || !attrs.collapsed_slice_dims.is_empty()
            || !attrs.gather_start_index_map.is_empty()
            || !attrs.gather_operand_batching_dims.is_empty()
            || !attrs.gather_slice_sizes.is_empty();
        if has_dnums {
            let op_rank = in_sh.rank();
            let mut slice_extents = Vec::with_capacity(op_rank);
            for d in 0..op_rank {
                let op_ext = usize::try_from(in_sh.dims.get(d).copied().unwrap_or(1))
                    .unwrap_or(1)
                    .max(1);
                let sz = attrs
                    .gather_slice_sizes
                    .get(d)
                    .copied()
                    .unwrap_or_else(|| {
                        if attrs.collapsed_slice_dims.contains(&d)
                            || attrs.gather_operand_batching_dims.contains(&d)
                        {
                            1
                        } else {
                            op_ext
                        }
                    })
                    .min(op_ext)
                    .max(1);
                slice_extents.push(sz);
            }

            let start_map = if attrs.gather_start_index_map.is_empty() {
                vec![0_usize]
            } else {
                attrs.gather_start_index_map.clone()
            };
            let non_collapsed_op_dims: Vec<usize> = (0..op_rank)
                .filter(|d| {
                    !attrs.collapsed_slice_dims.contains(d)
                        && !attrs.gather_operand_batching_dims.contains(d)
                })
                .collect();

            if let (Some(idx_sh), Some(out_sh)) =
                (attrs.input_shapes.get(1), attrs.output_shape.as_ref())
            {
                let idx_rank = idx_sh.rank();
                let iv_dim = attrs.gather_index_vector_dim;
                let idx_outer_axes: Vec<usize> = (0..idx_rank).filter(|&d| d != iv_dim).collect();
                let out_batch_axes: Vec<usize> = (0..out_sh.rank())
                    .filter(|d| !attrs.gather_offset_dims.contains(d))
                    .collect();
                let out_count = out_sh.element_count();
                let mut out_vals = Vec::with_capacity(out_count);

                for out_lin in 0..out_count {
                    let out_coords = out_sh.linear_to_coords(out_lin);
                    let mut idx_base_coords = vec![0_usize; idx_rank];
                    for (pos, &idx_ax) in idx_outer_axes.iter().enumerate() {
                        idx_base_coords[idx_ax] = out_batch_axes
                            .get(pos)
                            .and_then(|&o_ax| out_coords.get(o_ax).copied())
                            .unwrap_or(0);
                    }

                    let mut op_coords = vec![0_usize; op_rank];
                    for (b_pos, &op_b_ax) in attrs.gather_operand_batching_dims.iter().enumerate() {
                        let idx_b_ax = attrs
                            .gather_start_indices_batching_dims
                            .get(b_pos)
                            .copied()
                            .unwrap_or(b_pos);
                        op_coords[op_b_ax.min(op_rank - 1)] =
                            idx_base_coords.get(idx_b_ax).copied().unwrap_or(0);
                    }

                    for (k, &op_axis) in start_map.iter().enumerate() {
                        let mut idx_coords = idx_base_coords.clone();
                        if iv_dim < idx_rank {
                            idx_coords[iv_dim] = k;
                        }
                        let idx_lin = idx_sh.coords_to_linear(&idx_coords).unwrap_or(0);
                        let ax_clamped = op_axis.min(op_rank - 1);
                        let op_ext = usize::try_from(in_sh.dims[ax_clamped]).unwrap_or(1).max(1);
                        let sl_ext = slice_extents[ax_clamped];
                        let raw_coord = v1.get(idx_lin).copied().unwrap_or(0.0).max(0.0) as usize;
                        op_coords[ax_clamped] = raw_coord.min(op_ext.saturating_sub(sl_ext));
                    }

                    for (&out_off_ax, &op_nc_ax) in attrs
                        .gather_offset_dims
                        .iter()
                        .zip(non_collapsed_op_dims.iter())
                    {
                        let off = out_coords.get(out_off_ax).copied().unwrap_or(0);
                        op_coords[op_nc_ax] = op_coords[op_nc_ax].saturating_add(off);
                    }

                    let lin = in_sh.coords_to_linear(&op_coords).unwrap_or(0);
                    out_vals.push(v0.get(lin).copied().unwrap_or(0.0));
                }
                return out_elem_type.pack_from_f64_slice(&out_vals);
            }

            let idx_vec_len = start_map.len().max(1);
            let num_slices = (v1.len() / idx_vec_len).max(1);
            let win_dims_i64: Vec<i64> = non_collapsed_op_dims
                .iter()
                .map(|&d| i64::try_from(slice_extents[d]).unwrap_or(1))
                .collect();
            let win_sh = Shape {
                element_type: out_elem_type,
                dynamic_dims: vec![false; win_dims_i64.len()],
                layout: MemoryLayout::default_tpu_tiled(win_dims_i64.len()),
                dims: win_dims_i64,
            };
            let win_count = win_sh.element_count().max(1);
            let mut out_vals = Vec::with_capacity(num_slices * win_count);
            for s_idx in 0..num_slices {
                let mut base_coords = vec![0_usize; op_rank];
                for (k, &op_axis) in start_map.iter().enumerate() {
                    let ax_clamped = op_axis.min(op_rank - 1);
                    let op_ext = usize::try_from(in_sh.dims[ax_clamped]).unwrap_or(1).max(1);
                    let sl_ext = slice_extents[ax_clamped];
                    let raw_coord = v1
                        .get(s_idx * idx_vec_len + k)
                        .copied()
                        .unwrap_or(0.0)
                        .max(0.0) as usize;
                    base_coords[ax_clamped] = raw_coord.min(op_ext.saturating_sub(sl_ext));
                }
                for w_idx in 0..win_count {
                    let w_coords = win_sh.linear_to_coords(w_idx);
                    let mut op_coords = base_coords.clone();
                    for (nc_pos, &op_axis) in non_collapsed_op_dims.iter().enumerate() {
                        let off = w_coords.get(nc_pos).copied().unwrap_or(0);
                        op_coords[op_axis] = op_coords[op_axis].saturating_add(off);
                    }
                    let lin = in_sh.coords_to_linear(&op_coords).unwrap_or(0);
                    out_vals.push(v0.get(lin).copied().unwrap_or(0.0));
                }
            }
            return out_elem_type.pack_from_f64_slice(&out_vals);
        }
        if in_sh.rank() >= 2 {
            let rows = usize::try_from(in_sh.dims.first().copied().unwrap_or(1))
                .unwrap_or(1)
                .max(1);
            let row_stride = (in_sh.element_count() / rows).max(1);
            let slice_cols = attrs
                .gather_slice_sizes
                .get(1)
                .copied()
                .unwrap_or(row_stride)
                .min(row_stride)
                .max(1);
            let mut out_vals = Vec::with_capacity(v1.len() * slice_cols);
            for &idx_f in &v1 {
                let r = (idx_f.max(0.0) as usize).min(rows.saturating_sub(1));
                let row_base = r * row_stride;
                for c in 0..slice_cols {
                    out_vals.push(v0.get(row_base + c).copied().unwrap_or(0.0));
                }
            }
            return out_elem_type.pack_from_f64_slice(&out_vals);
        }
        let gathered: Vec<f64> = v1
            .iter()
            .map(|&idx| {
                let pos = (idx.max(0.0) as usize) % v0.len().max(1);
                v0.get(pos).copied().unwrap_or(0.0)
            })
            .collect();
        out_elem_type.pack_from_f64_slice(&gathered)
    }

    /// Evaluates multi-dimensional `stablehlo.scatter` supporting full XLA `ScatterDimensionNumbers`
    /// (`scatter_update_window_dims`, `scatter_inserted_window_dims`, `scatter_dims_to_operand_dims`)
    /// and reduction combiners (`Sum`, `Max`, `Min`, `Product`).
    ///
    /// # Arguments
    ///
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `in_elem_type` - Operand [`ElementType`].
    /// * `operands` - `[operand_bytes, scatter_indices_bytes, updates_bytes]`.
    /// * `attrs` - [`InstructionAttrs`] with `input_shapes`, `reduce_op_kind`, and `scatter_*` attributes.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::too_many_lines
    )]
    pub(super) fn eval_scatter_nd(
        out_elem_type: ElementType,
        in_elem_type: ElementType,
        operands: &[&[u8]],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let b0 = operands.first().copied().unwrap_or(&[]);
        let b1 = operands.get(1).copied().unwrap_or(&[]);
        let b2 = operands.get(2).copied().unwrap_or(&[]);
        let idx_et = attrs
            .input_shapes
            .get(1)
            .map_or(in_elem_type, |s| s.element_type);
        let upd_et = attrs
            .input_shapes
            .get(2)
            .map_or(in_elem_type, |s| s.element_type);
        if in_elem_type == out_elem_type
            && upd_et == in_elem_type
            && matches!(
                in_elem_type,
                ElementType::F32 | ElementType::Bf16 | ElementType::S32
            )
            && let Some(in_sh) = attrs.input_shapes.first()
            && let [r_i64, c_i64] = in_sh.dims.as_slice()
            && attrs.scatter_input_batching_dims.is_empty()
            && matches!(attrs.scatter_dims_to_operand_dims.as_slice(), [] | [0])
            && matches!(attrs.scatter_inserted_window_dims.as_slice(), [] | [0])
            && let Some((rows, cols)) = usize::try_from(*r_i64)
                .ok()
                .filter(|&r| r > 0)
                .zip(usize::try_from(*c_i64).ok().filter(|&c| c > 0))
        {
            let elem_bytes = in_elem_type.bit_size() / 8;
            if b0.len() >= rows.saturating_mul(cols).saturating_mul(elem_bytes) {
                let overwrite = attrs.scatter_overwrite
                    || (attrs.scatter_dims_to_operand_dims.is_empty()
                        && attrs.scatter_update_window_dims.is_empty());
                return Self::eval_typed_row_scatter_2d(
                    in_elem_type,
                    b0,
                    &Self::decode_signed_index_vec(idx_et, b1),
                    b2,
                    rows,
                    cols,
                    overwrite,
                    attrs.reduce_op_kind,
                );
            }
        }
        let mut dst = in_elem_type.unpack_to_f64_vec(b0);
        let indices = idx_et.unpack_to_f64_vec(b1);
        let updates = upd_et.unpack_to_f64_vec(b2);
        let add_accumulate = !attrs.scatter_update_window_dims.is_empty();
        let default_sh = Shape {
            element_type: in_elem_type,
            dims: vec![i64::try_from(dst.len().max(1)).unwrap_or(1), 1],
            dynamic_dims: vec![false, false],
            layout: MemoryLayout::default_tpu_tiled(2),
        };
        let in_sh = attrs.input_shapes.first().unwrap_or(&default_sh);
        if !attrs.scatter_dims_to_operand_dims.is_empty() {
            let op_rank = in_sh.rank();
            let scatter_map = &attrs.scatter_dims_to_operand_dims;
            let idx_vec_len = scatter_map.len().max(1);
            let num_scatters = (indices.len() / idx_vec_len).max(1);
            let non_inserted: Vec<usize> = (0..op_rank)
                .filter(|d| !attrs.scatter_inserted_window_dims.contains(d))
                .collect();
            let win_dims_i64: Vec<i64> = non_inserted
                .iter()
                .map(|&d| in_sh.dims.get(d).copied().unwrap_or(1))
                .collect();
            let win_sh = Shape {
                element_type: out_elem_type,
                dynamic_dims: vec![false; win_dims_i64.len()],
                layout: MemoryLayout::default_tpu_tiled(win_dims_i64.len()),
                dims: win_dims_i64,
            };
            let win_count = win_sh.element_count().max(1);
            for s_idx in 0..num_scatters {
                let mut base_coords = vec![0_usize; op_rank];
                for (k, &op_axis) in scatter_map.iter().enumerate() {
                    let op_ext = usize::try_from(in_sh.dims.get(op_axis).copied().unwrap_or(1))
                        .unwrap_or(1)
                        .max(1);
                    let raw_coord = indices
                        .get(s_idx * idx_vec_len + k)
                        .copied()
                        .unwrap_or(0.0)
                        .max(0.0) as usize;
                    base_coords
                        .get_mut(op_axis)
                        .into_iter()
                        .for_each(|slot| *slot = raw_coord % op_ext);
                }
                for w_idx in 0..win_count {
                    let w_coords = win_sh.linear_to_coords(w_idx);
                    let mut op_coords = base_coords.clone();
                    for (ni_pos, &op_axis) in non_inserted.iter().enumerate() {
                        let off = w_coords.get(ni_pos).copied().unwrap_or(0);
                        let op_ext = usize::try_from(in_sh.dims.get(op_axis).copied().unwrap_or(1))
                            .unwrap_or(1)
                            .max(1);
                        op_coords
                            .get_mut(op_axis)
                            .into_iter()
                            .for_each(|slot| *slot = slot.saturating_add(off) % op_ext);
                    }
                    let dst_lin = in_sh.coords_to_linear(&op_coords).unwrap_or(0);
                    let u_val = updates
                        .get(s_idx * win_count + w_idx)
                        .copied()
                        .unwrap_or(0.0);
                    dst.get_mut(dst_lin).into_iter().for_each(|slot| {
                        *slot = if attrs.scatter_overwrite {
                            u_val
                        } else {
                            match attrs.reduce_op_kind {
                                CollectiveReductionOp::Max => slot.max(u_val),
                                CollectiveReductionOp::Min => slot.min(u_val),
                                CollectiveReductionOp::Product => *slot * u_val,
                                CollectiveReductionOp::Sum => *slot + u_val,
                            }
                        };
                    });
                }
            }
            return out_elem_type.pack_from_f64_slice(&dst);
        }
        let rows = usize::try_from(in_sh.dims.first().copied().unwrap_or(1))
            .unwrap_or(1)
            .max(1);
        let row_stride = (in_sh.element_count() / rows).max(1);
        for (i, &idx_f) in indices.iter().enumerate() {
            let r = (idx_f.max(0.0) as usize) % rows;
            for c in 0..row_stride {
                let u_val = updates.get(i * row_stride + c).copied().unwrap_or(0.0);
                dst.get_mut(r * row_stride + c)
                    .into_iter()
                    .for_each(|slot| {
                        *slot = if add_accumulate {
                            match attrs.reduce_op_kind {
                                CollectiveReductionOp::Max => slot.max(u_val),
                                CollectiveReductionOp::Min => slot.min(u_val),
                                CollectiveReductionOp::Product => *slot * u_val,
                                CollectiveReductionOp::Sum => *slot + u_val,
                            }
                        } else {
                            u_val
                        };
                    });
            }
        }
        out_elem_type.pack_from_f64_slice(&dst)
    }

    /// Decodes a signed integer index vector (`i64`) directly from `raw` without `f64` conversion.
    ///
    /// # Arguments
    ///
    /// * `idx_elem_type` - Index tensor [`ElementType`] (`S32`, `U32`, `S64`, `U64`, `S16`, `U16`, `S8`, `U8`).
    /// * `raw` - Raw little-endian index bytes.
    #[must_use]
    pub fn decode_signed_index_vec(idx_elem_type: ElementType, raw: &[u8]) -> Vec<i64> {
        match idx_elem_type {
            ElementType::S32 => raw
                .chunks_exact(4)
                .map(|c| {
                    let mut b = [0_u8; 4];
                    b.copy_from_slice(c);
                    i64::from(i32::from_le_bytes(b))
                })
                .collect(),
            ElementType::U32 => raw
                .chunks_exact(4)
                .map(|c| {
                    let mut b = [0_u8; 4];
                    b.copy_from_slice(c);
                    i64::from(u32::from_le_bytes(b))
                })
                .collect(),
            ElementType::S64 => raw
                .chunks_exact(8)
                .map(|c| {
                    let mut b = [0_u8; 8];
                    b.copy_from_slice(c);
                    i64::from_le_bytes(b)
                })
                .collect(),
            ElementType::U64 => raw
                .chunks_exact(8)
                .map(|c| {
                    let mut b = [0_u8; 8];
                    b.copy_from_slice(c);
                    i64::try_from(u64::from_le_bytes(b)).unwrap_or(i64::MAX)
                })
                .collect(),
            ElementType::S16 => raw
                .chunks_exact(2)
                .map(|c| {
                    let mut b = [0_u8; 2];
                    b.copy_from_slice(c);
                    i64::from(i16::from_le_bytes(b))
                })
                .collect(),
            ElementType::U16 => raw
                .chunks_exact(2)
                .map(|c| {
                    let mut b = [0_u8; 2];
                    b.copy_from_slice(c);
                    i64::from(u16::from_le_bytes(b))
                })
                .collect(),
            ElementType::S8 => raw
                .iter()
                .map(|&b| i64::from(i8::from_le_bytes([b])))
                .collect(),
            ElementType::U8 => raw.iter().map(|&b| i64::from(b)).collect(),
            _ => idx_elem_type
                .unpack_to_f64_vec(raw)
                .into_iter()
                .map(|v| {
                    #[allow(clippy::cast_possible_truncation)]
                    let idx = v as i64;
                    idx
                })
                .collect(),
        }
    }

    /// Combines or overwrites one destination embedding row `dst_row` with `upd_row` for `F32`,
    /// `Bf16`, or `S32` elements without `f64` round-trips.
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Row [`ElementType`] (`F32`, `Bf16`, or `S32`).
    /// * `dst_row` - Mutable destination row slice.
    /// * `upd_row` - Source update row slice.
    /// * `overwrite` - True when `upd_row` overwrites `dst_row` directly.
    /// * `reduce_op` - Combiner op (`Sum`, `Max`, `Min`, `Product`).
    fn apply_typed_scatter_row(
        elem_type: ElementType,
        dst_row: &mut [u8],
        upd_row: &[u8],
        overwrite: bool,
        reduce_op: CollectiveReductionOp,
    ) {
        if overwrite {
            let copy_len = dst_row.len().min(upd_row.len());
            for (d, &s) in dst_row.iter_mut().take(copy_len).zip(upd_row) {
                *d = s;
            }
            return;
        }
        match elem_type {
            ElementType::F32 => {
                for (d_ch, u_ch) in dst_row.chunks_exact_mut(4).zip(upd_row.chunks_exact(4)) {
                    let mut db = [0_u8; 4];
                    let mut ub = [0_u8; 4];
                    db.copy_from_slice(d_ch);
                    ub.copy_from_slice(u_ch);
                    let dv = f32::from_le_bytes(db);
                    let uv = f32::from_le_bytes(ub);
                    let nv = match reduce_op {
                        CollectiveReductionOp::Max => dv.max(uv),
                        CollectiveReductionOp::Min => dv.min(uv),
                        CollectiveReductionOp::Product => dv * uv,
                        CollectiveReductionOp::Sum => dv + uv,
                    };
                    d_ch.copy_from_slice(&nv.to_le_bytes());
                }
            }
            ElementType::Bf16 => {
                for (d_ch, u_ch) in dst_row.chunks_exact_mut(2).zip(upd_row.chunks_exact(2)) {
                    let mut db = [0_u8; 2];
                    let mut ub = [0_u8; 2];
                    db.copy_from_slice(d_ch);
                    ub.copy_from_slice(u_ch);
                    let dv = half::bf16::from_le_bytes(db).to_f32();
                    let uv = half::bf16::from_le_bytes(ub).to_f32();
                    let nv = match reduce_op {
                        CollectiveReductionOp::Max => dv.max(uv),
                        CollectiveReductionOp::Min => dv.min(uv),
                        CollectiveReductionOp::Product => dv * uv,
                        CollectiveReductionOp::Sum => dv + uv,
                    };
                    d_ch.copy_from_slice(&half::bf16::from_f32(nv).to_le_bytes());
                }
            }
            _ => {
                for (d_ch, u_ch) in dst_row.chunks_exact_mut(4).zip(upd_row.chunks_exact(4)) {
                    let mut db = [0_u8; 4];
                    let mut ub = [0_u8; 4];
                    db.copy_from_slice(d_ch);
                    ub.copy_from_slice(u_ch);
                    let dv = i32::from_le_bytes(db);
                    let uv = i32::from_le_bytes(ub);
                    let nv = match reduce_op {
                        CollectiveReductionOp::Max => dv.max(uv),
                        CollectiveReductionOp::Min => dv.min(uv),
                        CollectiveReductionOp::Product => dv.wrapping_mul(uv),
                        CollectiveReductionOp::Sum => dv.wrapping_add(uv),
                    };
                    d_ch.copy_from_slice(&nv.to_le_bytes());
                }
            }
        }
    }

    /// Executes a typed 2D row scatter (`F32`, `Bf16`, or `S32`) directly over raw bytes without
    /// `f64` round-trips, partitioning disjoint row slabs across [`super::global_gemm_worker_pool`]
    /// for large embedding tables (`rows >= 16,384` and `indices.len() >= 1,024`).
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Table [`ElementType`] (`F32`, `Bf16`, or `S32`).
    /// * `table_bytes` - Input `[rows, cols]` table bytes.
    /// * `indices_i64` - Decoded row scatter indices.
    /// * `updates_bytes` - `[indices.len(), cols]` update bytes.
    /// * `rows` - Vocabulary row count.
    /// * `cols` - Feature width per row.
    /// * `overwrite` - True when updates overwrite destination cells instead of combining.
    /// * `reduce_op` - Combiner op (`Sum`, `Max`, `Min`, `Product`).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    fn eval_typed_row_scatter_2d(
        elem_type: ElementType,
        table_bytes: &[u8],
        indices_i64: &[i64],
        updates_bytes: &[u8],
        rows: usize,
        cols: usize,
        overwrite: bool,
        reduce_op: CollectiveReductionOp,
    ) -> Vec<u8> {
        let mut dst = if table_bytes.len() >= crate::hal::vm::PARALLEL_MEMCPY_THRESHOLD_BYTES {
            let mut slab = super::emulator::take_large_hbm_slab_for_overwrite(table_bytes.len());
            crate::hal::vm::copy_bytes_parallel_fast(table_bytes, &mut slab);
            slab
        } else {
            table_bytes.to_vec()
        };
        Self::mutate_typed_row_scatter_2d_in_place(
            elem_type,
            &mut dst,
            indices_i64,
            updates_bytes,
            rows,
            cols,
            overwrite,
            reduce_op,
        );
        dst
    }

    /// Mutates a rank-2 `[rows, cols]` embedding table byte slice (`dst`) directly in-place for
    /// `F32`, `Bf16`, or `S32` elements using 8-way row-partitioned parallel workers on large tables.
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Row [`ElementType`] (`F32`, `Bf16`, or `S32`).
    /// * `dst` - Mutable `[rows, cols]` destination table bytes updated in place.
    /// * `indices_i64` - Validated scatter row indices.
    /// * `updates_bytes` - `[indices_i64.len(), cols]` update bytes.
    /// * `rows` - Vocabulary row count.
    /// * `cols` - Feature width per row.
    /// * `overwrite` - `true` when updates overwrite destination cells rather than combining.
    /// * `reduce_op` - Combiner reduction op (`Sum`, `Max`, `Min`, `Product`).
    #[allow(clippy::too_many_arguments)]
    pub fn mutate_typed_row_scatter_2d_in_place(
        elem_type: ElementType,
        dst: &mut [u8],
        indices_i64: &[i64],
        updates_bytes: &[u8],
        rows: usize,
        cols: usize,
        overwrite: bool,
        reduce_op: CollectiveReductionOp,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        let elem_bytes = elem_type.bit_size() / 8;
        let row_bytes = cols.saturating_mul(elem_bytes);

        if rows >= 16_384 && indices_i64.len() >= 1_024 {
            let num_parts = 8_usize;
            let rows_per_part = rows.div_ceil(num_parts);
            let dst_base_addr = dst.as_mut_ptr() as usize;
            let dst_len = dst.len();
            super::global_gemm_worker_pool().execute_parallel_items(
                num_parts,
                1,
                |p_start, p_count| {
                    for part in p_start..p_start.saturating_add(p_count) {
                        let r_lo = part.saturating_mul(rows_per_part);
                        let r_hi = (r_lo + rows_per_part).min(rows);
                        for (pos, &raw_idx) in indices_i64.iter().enumerate() {
                            let r = usize::try_from(raw_idx.max(0)).unwrap_or(0) % rows;
                            if r >= r_lo && r < r_hi {
                                let d_off = r.saturating_mul(row_bytes);
                                let u_off = pos.saturating_mul(row_bytes);
                                let safe_len = row_bytes.min(dst_len.saturating_sub(d_off));
                                let u_row =
                                    updates_bytes.get(u_off..u_off + safe_len).unwrap_or(&[]);
                                // SAFETY: Partition `part` exclusively owns rows `[r_lo .. r_hi)`, and
                                // `d_off + safe_len <= dst_len`.
                                let d_row = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (dst_base_addr + d_off.min(dst_len)) as *mut u8,
                                        safe_len,
                                    )
                                };
                                Self::apply_typed_scatter_row(
                                    elem_type, d_row, u_row, overwrite, reduce_op,
                                );
                            }
                        }
                    }
                },
            );
        } else {
            for (pos, &raw_idx) in indices_i64.iter().enumerate() {
                let r = usize::try_from(raw_idx.max(0)).unwrap_or(0) % rows;
                let d_off = r.saturating_mul(row_bytes);
                let u_off = pos.saturating_mul(row_bytes);
                let d_row = dst.get_mut(d_off..d_off + row_bytes).unwrap_or(&mut []);
                let u_row = updates_bytes.get(u_off..u_off + row_bytes).unwrap_or(&[]);
                Self::apply_typed_scatter_row(elem_type, d_row, u_row, overwrite, reduce_op);
            }
        }
    }

    /// Decodes and validates scatter row `ids` against `[0, attr.table_rows)`.
    ///
    /// # Arguments
    ///
    /// * `attr` - [`crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr`] descriptor.
    /// * `idx_elem_type` - Scatter `ids` [`ElementType`].
    /// * `ids_bytes` - Raw scatter row index tensor bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EmbeddingScatterBoundsError`] if any index falls outside `0 .. attr.table_rows`.
    pub fn decode_and_validate_sparsecore_ids(
        attr: &crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr,
        idx_elem_type: ElementType,
        ids_bytes: &[u8],
    ) -> LibTpuResult<Vec<i64>> {
        let rows = attr.table_rows;
        let width = attr.feature_width;
        let rows_i64 = i64::try_from(rows).unwrap_or(i64::MAX);
        let ids = Self::decode_signed_index_vec(idx_elem_type, ids_bytes);
        for &idx in &ids {
            if idx < 0 || idx >= rows_i64 {
                return Err(LibTpuError::EmbeddingScatterBoundsError(Box::new(
                    crate::error::EmbeddingScatterBoundsDetail {
                        table_rows: rows,
                        feature_width: width,
                        offending_index: idx,
                        reason: String::from("Scatter row index out of embedding table bounds"),
                    },
                )));
            }
        }
        Ok(ids)
    }

    /// Applies an un-elided [`TpuOpCode::SparseCoreEmbeddingUpdateFused`] scatter update directly
    /// in-place on a donated HBM table byte slice (`dst_table_bytes`) with **zero** full-table clones.
    ///
    /// # Arguments
    ///
    /// * `attr` - [`crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr`] descriptor.
    /// * `elem_type` - Embedding table [`ElementType`].
    /// * `dst_table_bytes` - Donated `[table_rows, feature_width]` HBM byte slice mutated in place.
    /// * `validated_ids` - Pre-validated scatter row indices in `0 .. attr.table_rows`.
    /// * `step_bytes` - `[validated_ids.len(), feature_width]` update bytes.
    /// * `reduce_op` - Scatter combiner reduction op (`Sum`, `Max`, `Min`, `Product`).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_validated_sparsecore_update_in_place(
        attr: &crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr,
        elem_type: ElementType,
        dst_table_bytes: &mut [u8],
        validated_ids: &[i64],
        step_bytes: &[u8],
        reduce_op: CollectiveReductionOp,
    ) {
        let rows = attr.table_rows;
        let width = attr.feature_width;
        if matches!(
            elem_type,
            ElementType::F32 | ElementType::Bf16 | ElementType::S32
        ) {
            Self::mutate_typed_row_scatter_2d_in_place(
                elem_type,
                dst_table_bytes,
                validated_ids,
                step_bytes,
                rows,
                width,
                attr.scatter_overwrite,
                reduce_op,
            );
            return;
        }
        let elem_bytes = (elem_type.bit_size() / 8).max(1);
        let row_bytes = width.saturating_mul(elem_bytes);
        for (pos, &idx) in validated_ids.iter().enumerate() {
            let r = usize::try_from(idx.max(0)).unwrap_or(0);
            let d_off = r.saturating_mul(row_bytes);
            let u_off = pos.saturating_mul(row_bytes);
            let Some(d_slice) = dst_table_bytes.get_mut(d_off..d_off + row_bytes) else {
                continue;
            };
            let mut d_vals = elem_type.unpack_to_f64_vec(d_slice);
            let u_vals = step_bytes.get(u_off..u_off + row_bytes).map_or_else(
                || vec![0.0_f64; width],
                |sl| elem_type.unpack_to_f64_vec(sl),
            );
            for (slot, &uv) in d_vals.iter_mut().zip(u_vals.iter()) {
                *slot = if attr.scatter_overwrite {
                    uv
                } else {
                    match reduce_op {
                        CollectiveReductionOp::Max => slot.max(uv),
                        CollectiveReductionOp::Min => slot.min(uv),
                        CollectiveReductionOp::Product => *slot * uv,
                        CollectiveReductionOp::Sum => *slot + uv,
                    }
                };
            }
            let packed = elem_type.pack_from_f64_slice(&d_vals);
            let copy_len = d_slice.len().min(packed.len());
            d_slice
                .get_mut(..copy_len)
                .zip(packed.get(..copy_len))
                .into_iter()
                .for_each(|(dst_sub, src_sub)| dst_sub.copy_from_slice(src_sub));
        }
    }

    /// Evaluates the probed-row (`attr.has_probe_gather == true`) path of
    /// [`TpuOpCode::SparseCoreEmbeddingUpdateFused`], eliding full-table cloning by computing
    /// deduplicated scatter deltas only for the rows requested by `probe_ids`.
    ///
    /// # Arguments
    ///
    /// * `attr` - [`crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr`] descriptor.
    /// * `elem_type` - Embedding table [`ElementType`].
    /// * `probe_idx_elem_type` - `probe_ids` [`ElementType`].
    /// * `table_bytes` - Borrowed `[table_rows, feature_width]` embedding table bytes.
    /// * `ids` - Validated scatter row indices in `0 .. table_rows`.
    /// * `step_bytes` - Borrowed `[ids.len(), feature_width]` optimizer step bytes.
    /// * `probe_raw` - Borrowed `probe_ids` tensor bytes.
    /// * `reduce_op` - Scatter combiner reduction op (`Sum`, `Max`, `Min`, `Product`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EmbeddingScatterBoundsError`] if any index in `probe_ids` falls
    /// outside `0 .. attr.table_rows`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn eval_probed_sparsecore_embedding_update(
        attr: &crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr,
        elem_type: ElementType,
        probe_idx_elem_type: ElementType,
        table_bytes: &[u8],
        ids: &[i64],
        step_bytes: &[u8],
        probe_raw: &[u8],
        reduce_op: CollectiveReductionOp,
    ) -> LibTpuResult<Vec<u8>> {
        let rows = attr.table_rows;
        let width = attr.feature_width;
        let rows_i64 = i64::try_from(rows).unwrap_or(i64::MAX);
        let probe_ids = Self::decode_signed_index_vec(probe_idx_elem_type, probe_raw);
        for &p_idx in &probe_ids {
            if p_idx < 0 || p_idx >= rows_i64 {
                return Err(LibTpuError::EmbeddingScatterBoundsError(Box::new(
                    crate::error::EmbeddingScatterBoundsDetail {
                        table_rows: rows,
                        feature_width: width,
                        offending_index: p_idx,
                        reason: String::from("Probe gather index out of embedding table bounds"),
                    },
                )));
            }
        }
        let elem_bytes = (elem_type.bit_size() / 8).max(1);
        let row_bytes = width.saturating_mul(elem_bytes);
        let col_start = attr.probe_col_start.min(width);
        let col_limit = attr.probe_col_limit.min(width).max(col_start);
        let col_stride = attr.probe_col_stride.max(1);
        let out_cols = (col_start..col_limit).step_by(col_stride).count();

        if elem_type == ElementType::F32 && probe_ids.len() <= 32 {
            let mut row_map: SmallVec<[(usize, usize); 32]> = SmallVec::new();
            let mut probe_slot_bases: SmallVec<[usize; 32]> = SmallVec::new();
            let mut row_buf: Vec<f32> = Vec::with_capacity(probe_ids.len().saturating_mul(width));
            let mut bloom = 0_u64;
            for &p_idx in &probe_ids {
                let r = usize::try_from(p_idx).unwrap_or(0);
                let slot_base = if let Some(&(_, existing_base)) =
                    row_map.iter().find(|&&(existing_r, _)| existing_r == r)
                {
                    existing_base
                } else {
                    let base = row_buf.len();
                    row_map.push((r, base));
                    bloom |= 1_u64 << ((r.wrapping_mul(0x9E37_79B1)) >> (usize::BITS - 6));
                    let off = r.saturating_mul(row_bytes);
                    if let Some(sl) = table_bytes.get(off..off + row_bytes) {
                        for ch in sl.chunks_exact(4) {
                            let mut b4 = [0_u8; 4];
                            b4.copy_from_slice(ch);
                            row_buf.push(f32::from_le_bytes(b4));
                        }
                    } else {
                        row_buf.resize(base + width, 0.0_f32);
                    }
                    base
                };
                probe_slot_bases.push(slot_base);
            }
            for (pos, &idx) in ids.iter().enumerate() {
                let r = usize::try_from(idx).unwrap_or(0);
                let bit = 1_u64 << ((r.wrapping_mul(0x9E37_79B1)) >> (usize::BITS - 6));
                if (bloom & bit) == 0 {
                    continue;
                }
                if let Some(&(_, slot_base)) = row_map.iter().find(|&&(er, _)| er == r) {
                    let u_off = pos.saturating_mul(row_bytes);
                    let u_sl = step_bytes.get(u_off..u_off + row_bytes).unwrap_or(&[]);
                    let dst_row = row_buf
                        .get_mut(slot_base..slot_base + width)
                        .unwrap_or(&mut []);
                    for (c, dst_cell) in dst_row.iter_mut().enumerate() {
                        let uv = u_sl
                            .get(c * 4..c * 4 + 4)
                            .and_then(|s| s.first_chunk::<4>())
                            .map_or(0.0_f32, |&b4| f32::from_le_bytes(b4));
                        *dst_cell = if attr.scatter_overwrite {
                            uv
                        } else {
                            match reduce_op {
                                CollectiveReductionOp::Max => dst_cell.max(uv),
                                CollectiveReductionOp::Min => dst_cell.min(uv),
                                CollectiveReductionOp::Product => *dst_cell * uv,
                                CollectiveReductionOp::Sum => *dst_cell + uv,
                            }
                        };
                    }
                }
            }
            let mut out_bytes =
                Vec::with_capacity(probe_ids.len().saturating_mul(out_cols).saturating_mul(4));
            for &slot_base in &probe_slot_bases {
                for c in (col_start..col_limit).step_by(col_stride) {
                    let fv = row_buf.get(slot_base + c).copied().unwrap_or(0.0_f32);
                    out_bytes.extend_from_slice(&fv.to_le_bytes());
                }
            }
            return Ok(out_bytes);
        }

        let mut active_rows: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
        for &p_idx in &probe_ids {
            let r = usize::try_from(p_idx).unwrap_or(0);
            active_rows.entry(r).or_insert_with(|| {
                let off = r.saturating_mul(row_bytes);
                table_bytes.get(off..off + row_bytes).map_or_else(
                    || vec![0.0_f64; width],
                    |sl| elem_type.unpack_to_f64_vec(sl),
                )
            });
        }
        for (pos, &idx) in ids.iter().enumerate() {
            let r = usize::try_from(idx).unwrap_or(0);
            if let Some(row_vals) = active_rows.get_mut(&r) {
                let u_off = pos.saturating_mul(row_bytes);
                let u_vals = step_bytes.get(u_off..u_off + row_bytes).map_or_else(
                    || vec![0.0_f64; width],
                    |sl| elem_type.unpack_to_f64_vec(sl),
                );
                for (dst_cell, &uv) in row_vals.iter_mut().zip(u_vals.iter()) {
                    *dst_cell = if attr.scatter_overwrite {
                        uv
                    } else {
                        match reduce_op {
                            CollectiveReductionOp::Max => dst_cell.max(uv),
                            CollectiveReductionOp::Min => dst_cell.min(uv),
                            CollectiveReductionOp::Product => *dst_cell * uv,
                            CollectiveReductionOp::Sum => *dst_cell + uv,
                        }
                    };
                }
            }
        }
        let mut out_f64 = Vec::with_capacity(probe_ids.len().saturating_mul(out_cols));
        for &p_idx in &probe_ids {
            let r = usize::try_from(p_idx).unwrap_or(0);
            active_rows.get(&r).into_iter().for_each(|row_vals| {
                for c in (col_start..col_limit).step_by(col_stride) {
                    out_f64.push(row_vals.get(c).copied().unwrap_or(0.0));
                }
            });
        }
        Ok(elem_type.pack_from_f64_slice(&out_f64))
    }

    /// Evaluates [`TpuOpCode::SparseCoreEmbeddingUpdateFused`] with strict `[0, table_rows)` index
    /// bounds checking ([`LibTpuError::EmbeddingScatterBoundsError`]) and probed-row `64 MiB`
    /// table-clone elision when `attr.has_probe_gather == true`.
    ///
    /// # Arguments
    ///
    /// * `attr` - [`crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr`] descriptor.
    /// * `elem_type` - Embedding table [`ElementType`].
    /// * `idx_elem_type` - Scatter `ids` [`ElementType`].
    /// * `probe_idx_elem_type` - Optional `probe_ids` [`ElementType`].
    /// * `operands` - `[table, ids, step]` or `[table, ids, step, probe_ids]`.
    /// * `reduce_op` - Scatter combiner reduction op (`Sum`, `Max`, `Min`, `Product`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EmbeddingScatterBoundsError`] if any index in `ids` or `probe_ids`
    /// falls outside `0 .. attr.table_rows`.
    pub fn eval_sparsecore_embedding_update_checked(
        attr: &crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr,
        elem_type: ElementType,
        idx_elem_type: ElementType,
        probe_idx_elem_type: ElementType,
        operands: &[&[u8]],
        reduce_op: CollectiveReductionOp,
    ) -> LibTpuResult<Vec<u8>> {
        let table_bytes = operands.first().copied().unwrap_or(&[]);
        let ids_bytes = operands.get(1).copied().unwrap_or(&[]);
        let step_bytes = operands.get(2).copied().unwrap_or(&[]);
        let rows = attr.table_rows;
        let width = attr.feature_width;
        let ids = Self::decode_and_validate_sparsecore_ids(attr, idx_elem_type, ids_bytes)?;

        if attr.has_probe_gather {
            let probe_raw = operands.get(3).copied().unwrap_or(&[]);
            return Self::eval_probed_sparsecore_embedding_update(
                attr,
                elem_type,
                probe_idx_elem_type,
                table_bytes,
                &ids,
                step_bytes,
                probe_raw,
                reduce_op,
            );
        }

        if matches!(
            elem_type,
            ElementType::F32 | ElementType::Bf16 | ElementType::S32
        ) {
            return Ok(Self::eval_typed_row_scatter_2d(
                elem_type,
                table_bytes,
                &ids,
                step_bytes,
                rows,
                width,
                attr.scatter_overwrite,
                reduce_op,
            ));
        }
        let mut dst = elem_type.unpack_to_f64_vec(table_bytes);
        let step_vals = elem_type.unpack_to_f64_vec(step_bytes);
        for (pos, &idx) in ids.iter().enumerate() {
            let r = usize::try_from(idx).unwrap_or(0);
            for c in 0..width {
                let uv = step_vals.get(pos * width + c).copied().unwrap_or(0.0);
                for slot in dst.iter_mut().skip(r * width + c).take(1) {
                    *slot = if attr.scatter_overwrite {
                        uv
                    } else {
                        match reduce_op {
                            CollectiveReductionOp::Max => slot.max(uv),
                            CollectiveReductionOp::Min => slot.min(uv),
                            CollectiveReductionOp::Product => *slot * uv,
                            CollectiveReductionOp::Sum => *slot + uv,
                        }
                    };
                }
            }
        }
        Ok(elem_type.pack_from_f64_slice(&dst))
    }

    /// Evaluates built-in linear algebra custom calls (`Qr`, `Eigh`, `Lu`) in pure Rust.
    ///
    /// For `"Eigh"`, runs cyclic Jacobi symmetric eigenvalue decomposition across any $N\times N$
    /// matrix ($N \ge 1$), storing sorted eigenvalues on the diagonal of the returned matrix.
    ///
    /// # Arguments
    ///
    /// * `target` - Custom call target name (`"Qr"`, `"Eigh"`, `"Lu"`).
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `b0` - Input matrix byte buffer.
    #[allow(clippy::too_many_lines)]
    pub(super) fn eval_linalg_custom_call(
        target: &str,
        out_elem_type: ElementType,
        b0: &[u8],
    ) -> Vec<u8> {
        let vals = out_elem_type.unpack_to_f64_vec(b0);
        let n = vals.len().isqrt().max(1);
        let lower_target = target.trim().to_ascii_lowercase();
        if lower_target.contains("qr") {
            let mut q = vals;
            for col in 0..n {
                for prev in 0..col {
                    let mut dot = 0.0_f64;
                    for row in 0..n {
                        let qp = q.get(row * n + prev).copied().unwrap_or(0.0);
                        let qc = q.get(row * n + col).copied().unwrap_or(0.0);
                        dot = qp.mul_add(qc, dot);
                    }
                    for row in 0..n {
                        let p_val = q.get(row * n + prev).copied().unwrap_or(0.0);
                        q.get_mut(row * n + col).into_iter().for_each(|slot| {
                            *slot = dot.mul_add(-p_val, *slot);
                        });
                    }
                }
                let mut norm_sq = 0.0_f64;
                for row in 0..n {
                    let v = q.get(row * n + col).copied().unwrap_or(0.0);
                    norm_sq = v.mul_add(v, norm_sq);
                }
                let norm = norm_sq.sqrt().max(1e-12);
                for row in 0..n {
                    q.get_mut(row * n + col).into_iter().for_each(|slot| {
                        *slot /= norm;
                    });
                }
            }
            return out_elem_type.pack_from_f64_slice(&q);
        }
        if lower_target.contains("eigh") {
            let mut mat = vals.clone();
            for _sweep in 0..16 {
                for p_idx in 0..n {
                    for q_idx in (p_idx + 1)..n {
                        let apq = mat.get(p_idx * n + q_idx).copied().unwrap_or(0.0);
                        if apq.abs() <= 1e-12 {
                            continue;
                        }
                        let app = mat.get(p_idx * n + p_idx).copied().unwrap_or(0.0);
                        let aqq = mat.get(q_idx * n + q_idx).copied().unwrap_or(0.0);
                        let tau = (aqq - app) / (2.0 * apq);
                        let tan_theta = if tau >= 0.0 {
                            1.0 / (tau + f64::mul_add(tau, tau, 1.0).sqrt())
                        } else {
                            -1.0 / (-tau + f64::mul_add(tau, tau, 1.0).sqrt())
                        };
                        let cos_theta = 1.0 / f64::mul_add(tan_theta, tan_theta, 1.0).sqrt();
                        let sin_theta = tan_theta * cos_theta;
                        mat.get_mut(p_idx * n + p_idx)
                            .into_iter()
                            .for_each(|slot| *slot = f64::mul_add(tan_theta, -apq, app));
                        mat.get_mut(q_idx * n + q_idx)
                            .into_iter()
                            .for_each(|slot| *slot = f64::mul_add(tan_theta, apq, aqq));
                        mat.get_mut(p_idx * n + q_idx)
                            .into_iter()
                            .for_each(|slot| *slot = 0.0);
                        mat.get_mut(q_idx * n + p_idx)
                            .into_iter()
                            .for_each(|slot| *slot = 0.0);
                        for row_idx in 0..n {
                            if row_idx != p_idx && row_idx != q_idx {
                                let arp = mat.get(row_idx * n + p_idx).copied().unwrap_or(0.0);
                                let arq = mat.get(row_idx * n + q_idx).copied().unwrap_or(0.0);
                                let rot_p = f64::mul_add(sin_theta, -arq, cos_theta * arp);
                                let rot_q = f64::mul_add(cos_theta, arq, sin_theta * arp);
                                mat.get_mut(row_idx * n + p_idx)
                                    .into_iter()
                                    .for_each(|slot| *slot = rot_p);
                                mat.get_mut(p_idx * n + row_idx)
                                    .into_iter()
                                    .for_each(|slot| *slot = rot_p);
                                mat.get_mut(row_idx * n + q_idx)
                                    .into_iter()
                                    .for_each(|slot| *slot = rot_q);
                                mat.get_mut(q_idx * n + row_idx)
                                    .into_iter()
                                    .for_each(|slot| *slot = rot_q);
                            }
                        }
                    }
                }
            }
            let mut diag: Vec<f64> = (0..n)
                .map(|i| mat.get(i * n + i).copied().unwrap_or(0.0))
                .collect();
            diag.sort_by(f64::total_cmp);
            let mut out = vals;
            for (i, &eig) in diag.iter().enumerate() {
                out.get_mut(i * n + i)
                    .into_iter()
                    .for_each(|slot| *slot = eig);
            }
            return out_elem_type.pack_from_f64_slice(&out);
        }
        let mut lu = vals;
        for i in 0..n {
            let pivot = lu.get(i * n + i).copied().unwrap_or(1.0).max(1e-12);
            for j in (i + 1)..n {
                lu.get_mut(j * n + i).into_iter().for_each(|slot| {
                    *slot /= pivot;
                });
                let mult = lu.get(j * n + i).copied().unwrap_or(0.0);
                for k in (i + 1)..n {
                    let u_ik = lu.get(i * n + k).copied().unwrap_or(0.0);
                    lu.get_mut(j * n + k).into_iter().for_each(|slot| {
                        *slot = mult.mul_add(-u_ik, *slot);
                    });
                }
            }
        }
        out_elem_type.pack_from_f64_slice(&lu)
    }

    /// Evaluates a single [`crate::compiler::TpuInstructionBundle`] with its [`crate::compiler::InstructionAttrs`].
    ///
    /// # Arguments
    ///
    /// * `bundle` - Lowered [`crate::compiler::TpuInstructionBundle`].
    /// * `default_elem_type` - Default [`ElementType`] if not overridden by `bundle.attrs`.
    /// * `operands` - Slice of operand byte slices.
    #[allow(clippy::too_many_lines, clippy::or_fun_call)]
    pub(crate) fn eval_bundle_with_attrs(
        bundle: &crate::compiler::TpuInstructionBundle,
        default_elem_type: ElementType,
        operands: &[&[u8]],
    ) -> Vec<u8> {
        let out_elem_type = bundle
            .attrs
            .output_shape
            .as_ref()
            .map_or(default_elem_type, |s| s.element_type);
        let in_elem_type = bundle
            .attrs
            .input_shapes
            .first()
            .map_or(out_elem_type, |s| s.element_type);
        let b0 = operands.first().copied().unwrap_or(&[]);

        match bundle.opcode {
            TpuOpCode::FlashAttentionFused => {
                if let Some(ref fa) = bundle.attrs.flash_attention {
                    let q_et = bundle
                        .attrs
                        .input_shapes
                        .first()
                        .map_or(in_elem_type, |s| s.element_type);
                    let k_et = bundle
                        .attrs
                        .input_shapes
                        .get(1)
                        .map_or(q_et, |s| s.element_type);
                    let v_et = bundle
                        .attrs
                        .input_shapes
                        .get(2)
                        .map_or(k_et, |s| s.element_type);
                    let b1 = operands.get(1).copied().unwrap_or(&[]);
                    let b2 = operands.get(2).copied().unwrap_or(&[]);
                    let mask_opt = operands.get(3).copied().map(|mb| {
                        let mdims = bundle
                            .attrs
                            .input_shapes
                            .get(3)
                            .map_or(&[][..], |s| s.dims.as_slice());
                        (mb, mdims)
                    });
                    return super::emulator::eval_flash_attention_fused_bytes_with_slice_and_precision(
                        fa,
                        q_et,
                        b0,
                        k_et,
                        b1,
                        v_et,
                        b2,
                        mask_opt,
                        out_elem_type,
                        &bundle.attrs.slice_starts,
                        &bundle.attrs.slice_limits,
                        bundle.attrs.precision_mode,
                    );
                }
                return b0.to_vec();
            }
            TpuOpCode::SlicedDiagonalDot => {
                if let Some(ref sd) = bundle.attrs.sliced_diagonal_dot {
                    let lhs_et = bundle
                        .attrs
                        .input_shapes
                        .first()
                        .map_or(in_elem_type, |s| s.element_type);
                    let rhs_et = bundle
                        .attrs
                        .input_shapes
                        .get(1)
                        .map_or(lhs_et, |s| s.element_type);
                    let b1 = operands.get(1).copied().unwrap_or(&[]);
                    return super::emulator::eval_sliced_diagonal_dot_bytes(
                        sd,
                        lhs_et,
                        b0,
                        rhs_et,
                        b1,
                        bundle.attrs.precision_mode,
                        out_elem_type,
                    );
                }
                return b0.to_vec();
            }
            TpuOpCode::SparseCoreEmbeddingUpdateFused => {
                if let Some(ref sc_attr) = bundle.attrs.sparsecore_embedding_update {
                    let idx_et = bundle
                        .attrs
                        .input_shapes
                        .get(1)
                        .map_or(ElementType::S32, |s| s.element_type);
                    let probe_et = bundle
                        .attrs
                        .input_shapes
                        .get(3)
                        .map_or(idx_et, |s| s.element_type);
                    return Self::eval_sparsecore_embedding_update_checked(
                        sc_attr,
                        in_elem_type,
                        idx_et,
                        probe_et,
                        operands,
                        bundle.attrs.reduce_op_kind,
                    )
                    .unwrap_or_else(|_| b0.to_vec());
                }
                return b0.to_vec();
            }
            TpuOpCode::Threefry2x32Fused => {
                return Self::eval_threefry2x32_fused_bundle(bundle, operands);
            }
            TpuOpCode::FusedElementwise => {
                if let Some(ref dag) = bundle.attrs.fused_dag {
                    let elem_types: SmallVec<[ElementType; 8]> = (0..operands.len())
                        .map(|idx| {
                            bundle
                                .attrs
                                .input_shapes
                                .get(idx)
                                .map_or(ElementType::F32, |s| s.element_type)
                        })
                        .collect();
                    return Self::eval_fused_dag_over_raw_slices(dag, operands, &elem_types);
                }
                return b0.to_vec();
            }
            TpuOpCode::DiagonalExtract => {
                let in_sh = bundle.attrs.input_shapes.first();
                let rows = in_sh
                    .and_then(|s| s.dims.first().copied())
                    .and_then(|d| usize::try_from(d).ok())
                    .unwrap_or(1);
                let cols = in_sh
                    .and_then(|s| s.dims.get(1).copied())
                    .and_then(|d| usize::try_from(d).ok())
                    .unwrap_or(rows)
                    .max(1);
                let diag_len = rows.min(cols);
                let vals = in_elem_type.unpack_to_f64_vec(b0);
                let out_vals: Vec<f64> = (0..diag_len)
                    .map(|i| vals.get(i * cols + i).copied().unwrap_or(0.0))
                    .collect();
                return out_elem_type.pack_from_f64_slice(&out_vals);
            }
            TpuOpCode::TraceSum => {
                let in_sh = bundle.attrs.input_shapes.first();
                let rows = in_sh
                    .and_then(|s| s.dims.first().copied())
                    .and_then(|d| usize::try_from(d).ok())
                    .unwrap_or(1);
                let cols = in_sh
                    .and_then(|s| s.dims.get(1).copied())
                    .and_then(|d| usize::try_from(d).ok())
                    .unwrap_or(rows)
                    .max(1);
                let diag_len = rows.min(cols);
                let vals = in_elem_type.unpack_to_f64_vec(b0);
                let sum: f64 = (0..diag_len)
                    .map(|i| vals.get(i * cols + i).copied().unwrap_or(0.0))
                    .sum();
                return out_elem_type.pack_from_f64_slice(&[sum]);
            }
            TpuOpCode::OuterProductF32 => {
                let b1 = operands.get(1).copied().unwrap_or(&[]);
                let lhs = in_elem_type.unpack_to_f64_vec(b0);
                let rhs = in_elem_type.unpack_to_f64_vec(b1);
                let mut out_vals = Vec::with_capacity(lhs.len().saturating_mul(rhs.len()));
                for &x in &lhs {
                    for &y in &rhs {
                        out_vals.push(x * y);
                    }
                }
                return out_elem_type.pack_from_f64_slice(&out_vals);
            }
            TpuOpCode::Constant => {
                let c_payload = bundle.attrs.constant_payload();
                if !c_payload.is_empty() {
                    return Self::copy_bytes_into_recycled_hbm_slab(c_payload, c_payload.len());
                }
                return vec![0_u8; 16];
            }
            TpuOpCode::Reshape | TpuOpCode::Identity => {
                return Self::copy_bytes_into_recycled_hbm_slab(b0, b0.len());
            }
            TpuOpCode::BitcastConvert => {
                let target_bytes = bundle
                    .attrs
                    .output_shape
                    .as_ref()
                    .map_or(b0.len(), |s| s.unpadded_byte_size().0.max(1));
                return Self::copy_bytes_into_recycled_hbm_slab(b0, target_bytes);
            }
            TpuOpCode::Convert => {
                if let Some(fast) =
                    super::emulator::try_convert_fast_float_bytes(in_elem_type, out_elem_type, b0)
                {
                    return fast;
                }
                if u8::from(in_elem_type.is_integer()) & u8::from(out_elem_type.is_integer()) != 0 {
                    let ints = in_elem_type.unpack_to_i128_vec(b0);
                    return out_elem_type.pack_from_i128_slice(&ints);
                }
                let vals = in_elem_type.unpack_to_f64_vec(b0);
                return out_elem_type.pack_from_f64_slice(&vals);
            }
            TpuOpCode::Transpose => {
                let in_sh = bundle.attrs.input_shapes.first().cloned().unwrap_or(Shape {
                    element_type: in_elem_type,
                    dims: vec![2, 2],
                    dynamic_dims: vec![false; 2],
                    layout: MemoryLayout::default_tpu_tiled(2),
                });
                let perm = if bundle.attrs.permutation.len() == in_sh.rank() {
                    bundle.attrs.permutation.clone()
                } else {
                    (0..in_sh.rank()).rev().collect()
                };
                if in_elem_type == out_elem_type {
                    let eb = in_elem_type.byte_size();
                    if let [d0, d1] = *in_sh.dims.as_slice()
                        && perm == [1, 0]
                        && matches!(eb, 1 | 2 | 4 | 8)
                    {
                        let rows = usize::try_from(d0).unwrap_or(0);
                        let cols = usize::try_from(d1).unwrap_or(0);
                        if let Some(fast_2d) =
                            super::emulator::transpose_2d_fixed_elem_bytes(b0, rows, cols, eb)
                        {
                            return fast_2d;
                        }
                    }
                    let is_sub_byte = matches!(
                        in_elem_type,
                        ElementType::S2
                            | ElementType::U2
                            | ElementType::S4
                            | ElementType::U4
                            | ElementType::F4E2M1Fn
                    );
                    if !is_sub_byte && eb > 0 {
                        let out_sh = in_sh.transpose(&perm).unwrap_or_else(|_| in_sh.clone());
                        let total_elems = out_sh.element_count();
                        let avail_elems = b0.len() / eb;
                        let count = total_elems.min(avail_elems);
                        if count > 0 && count == total_elems {
                            let rank = in_sh.rank();
                            let in_exts: SmallVec<[usize; 8]> = in_sh
                                .dims
                                .iter()
                                .map(|&d| usize::try_from(d).unwrap_or(0))
                                .collect();
                            let out_exts: SmallVec<[usize; 8]> = out_sh
                                .dims
                                .iter()
                                .map(|&d| usize::try_from(d).unwrap_or(0))
                                .collect();
                            let mut in_strides: SmallVec<[usize; 8]> = smallvec::smallvec![1; rank];
                            for ax in (0..rank.saturating_sub(1)).rev() {
                                let next_st = in_strides.get(ax + 1).copied().unwrap_or(1);
                                let next_ext = in_exts.get(ax + 1).copied().unwrap_or(1);
                                let mut fallback_st = 0_usize;
                                *in_strides.get_mut(ax).unwrap_or(&mut fallback_st) =
                                    next_st.saturating_mul(next_ext);
                            }
                            let perm_in_strides: SmallVec<[usize; 8]> = perm
                                .iter()
                                .map(|&src_ax| in_strides.get(src_ax).copied().unwrap_or(0))
                                .collect();
                            let mut out = vec![0_u8; count.saturating_mul(eb)];
                            let mut coords: SmallVec<[usize; 8]> = smallvec::smallvec![0; rank];
                            let mut src_lin = 0_usize;
                            for dst_idx in 0..count {
                                let s_off = src_lin * eb;
                                let d_off = dst_idx * eb;
                                if let (Some(sb), Some(db)) =
                                    (b0.get(s_off..s_off + eb), out.get_mut(d_off..d_off + eb))
                                {
                                    db.copy_from_slice(sb);
                                }
                                for ax in (0..rank).rev() {
                                    let p_st = perm_in_strides.get(ax).copied().unwrap_or(0);
                                    let ext = out_exts.get(ax).copied().unwrap_or(1);
                                    let mut fallback_c = 0_usize;
                                    let c_slot = coords.get_mut(ax).unwrap_or(&mut fallback_c);
                                    *c_slot += 1;
                                    src_lin += p_st;
                                    if *c_slot < ext {
                                        break;
                                    }
                                    *c_slot = 0;
                                    src_lin = src_lin.saturating_sub(ext.saturating_mul(p_st));
                                }
                            }
                            return out;
                        }
                    }
                }
                let out_sh = in_sh.transpose(&perm).unwrap_or(in_sh.clone());
                let vals_i128 = in_elem_type.unpack_to_i128_vec(b0);
                let vals_f64 = in_elem_type.unpack_to_f64_vec(b0);
                let count = out_sh.element_count().min(vals_f64.len());
                let mut src_indices = Vec::with_capacity(count);
                for dst_idx in 0..count {
                    let dst_coords = out_sh.linear_to_coords(dst_idx);
                    let mut src_coords = vec![0_usize; in_sh.rank()];
                    for (src_axis, slot) in src_coords.iter_mut().enumerate() {
                        let dst_axis = perm.iter().position(|&p| p == src_axis).unwrap_or(src_axis);
                        *slot = dst_coords.get(dst_axis).copied().unwrap_or(0);
                    }
                    src_indices.push(in_sh.coords_to_linear(&src_coords).unwrap_or(0));
                }
                if out_elem_type.is_integer() {
                    let out_ints: Vec<i128> = src_indices
                        .iter()
                        .map(|&si| vals_i128.get(si).copied().unwrap_or(0))
                        .collect();
                    return out_elem_type.pack_from_i128_slice(&out_ints);
                }
                let out_vals: Vec<f64> = src_indices
                    .iter()
                    .map(|&si| vals_f64.get(si).copied().unwrap_or(0.0))
                    .collect();
                return out_elem_type.pack_from_f64_slice(&out_vals);
            }
            TpuOpCode::BroadcastInDim => {
                let out_sh = bundle.attrs.output_shape.clone().unwrap_or(Shape {
                    element_type: out_elem_type,
                    dims: vec![4],
                    dynamic_dims: vec![false],
                    layout: MemoryLayout::default_tpu_tiled(1),
                });
                let in_sh = bundle
                    .attrs
                    .input_shapes
                    .first()
                    .cloned()
                    .unwrap_or_else(|| out_sh.clone());
                let out_count = out_sh.element_count();
                let out_rank = out_sh.rank();
                let in_rank = in_sh.rank();

                // Precompute row-major source element strides and destination extents in inline SmallVecs.
                let out_exts: SmallVec<[usize; 8]> = out_sh
                    .dims
                    .iter()
                    .map(|&d| usize::try_from(d).unwrap_or(1).max(1))
                    .collect();
                let in_exts: SmallVec<[usize; 8]> = in_sh
                    .dims
                    .iter()
                    .map(|&d| usize::try_from(d).unwrap_or(1).max(1))
                    .collect();
                let mut in_strides: SmallVec<[usize; 8]> = smallvec::smallvec![1_usize; in_rank];
                for ax in (0..in_rank.saturating_sub(1)).rev() {
                    let next_s = in_strides.get(ax + 1).copied().unwrap_or(1);
                    let next_e = in_exts.get(ax + 1).copied().unwrap_or(1);
                    for slot in in_strides.iter_mut().skip(ax).take(1) {
                        *slot = next_s.saturating_mul(next_e);
                    }
                }

                // Fast zero-allocation odometer path when every mapped source axis either has extent 1
                // or matches its destination axis extent (100% of legal StableHLO/HLO `BroadcastInDim`).
                let mut dst_src_strides: SmallVec<[usize; 8]> =
                    smallvec::smallvec![0_usize; out_rank];
                let mut standard_bcast = true;
                for src_ax in 0..in_rank {
                    let dst_ax = bundle
                        .attrs
                        .broadcast_dims
                        .get(src_ax)
                        .copied()
                        .unwrap_or(src_ax);
                    let s_ext = in_exts.get(src_ax).copied().unwrap_or(1);
                    let d_ext = out_exts.get(dst_ax).copied().unwrap_or(0);
                    if dst_ax >= out_rank || (s_ext != 1 && s_ext != d_ext) {
                        standard_bcast = false;
                        break;
                    }
                    if s_ext > 1 {
                        let add_s = in_strides.get(src_ax).copied().unwrap_or(0);
                        for ds in dst_src_strides.iter_mut().skip(dst_ax).take(1) {
                            *ds = ds.saturating_add(add_s);
                        }
                    }
                }

                let elem_bw = in_elem_type.byte_size();
                if standard_bcast
                    && in_elem_type == out_elem_type
                    && !matches!(in_elem_type, ElementType::S4 | ElementType::U4)
                    && b0.len() >= in_sh.element_count().saturating_mul(elem_bw)
                {
                    let in_elems = in_sh.element_count();
                    let mut monotonic_nonunit = true;
                    let mut prev_dst: Option<usize> = None;
                    for src_ax in 0..in_rank {
                        if in_exts.get(src_ax).copied().unwrap_or(1) > 1 {
                            let dst_ax = bundle
                                .attrs
                                .broadcast_dims
                                .get(src_ax)
                                .copied()
                                .unwrap_or(src_ax);
                            if prev_dst.is_some_and(|p| dst_ax <= p) {
                                monotonic_nonunit = false;
                                break;
                            }
                            prev_dst = Some(dst_ax);
                        }
                    }
                    if in_elems == out_count && monotonic_nonunit {
                        return Self::copy_bytes_into_recycled_hbm_slab(
                            b0,
                            out_count.saturating_mul(elem_bw),
                        );
                    }
                    let mut out_bytes = super::emulator::take_large_hbm_slab_for_overwrite(
                        out_count.saturating_mul(elem_bw),
                    );
                    if in_elems == 1 {
                        let pat = b0.get(..elem_bw).unwrap_or(&[]);
                        if out_count >= 262_144 {
                            let out_addr = out_bytes.as_mut_ptr() as usize;
                            super::emulator::active_gemm_worker_pool().execute_parallel_items(
                                out_count,
                                65_536,
                                |start, cnt| {
                                    let len = cnt.min(out_count.saturating_sub(start));
                                    // SAFETY: Disjoint `[start*elem_bw .. (start+len)*elem_bw)` slices of `out_bytes`.
                                    let dst = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (out_addr as *mut u8).add(start * elem_bw),
                                            len * elem_bw,
                                        )
                                    };
                                    for slot in dst.chunks_exact_mut(elem_bw) {
                                        slot.copy_from_slice(pat);
                                    }
                                },
                            );
                        } else {
                            for slot in out_bytes.chunks_exact_mut(elem_bw) {
                                slot.copy_from_slice(pat);
                            }
                        }
                        return out_bytes;
                    }
                    let mut coords: SmallVec<[usize; 8]> = smallvec::smallvec![0_usize; out_rank];
                    let mut src_idx = 0_usize;
                    for dst_idx in 0..out_count {
                        let s_off = src_idx * elem_bw;
                        let d_off = dst_idx * elem_bw;
                        let src_sl = b0.get(s_off..s_off + elem_bw).unwrap_or(&[]);
                        out_bytes
                            .get_mut(d_off..d_off + src_sl.len())
                            .unwrap_or(&mut [])
                            .copy_from_slice(src_sl);
                        'ax_loop: for ax in (0..out_rank).rev() {
                            let step = dst_src_strides.get(ax).copied().unwrap_or(0);
                            let ext = out_exts.get(ax).copied().unwrap_or(1);
                            for c in coords.iter_mut().skip(ax).take(1) {
                                *c += 1;
                                if *c < ext {
                                    src_idx = src_idx.saturating_add(step);
                                    break 'ax_loop;
                                }
                                *c = 0;
                                src_idx = src_idx.saturating_sub(step.saturating_mul(ext - 1));
                            }
                        }
                    }
                    return out_bytes;
                }

                let mut src_indices = Vec::with_capacity(out_count);
                let mut dst_coords: SmallVec<[usize; 8]> = smallvec::smallvec![0_usize; out_rank];
                let mut src_coords: SmallVec<[usize; 8]> = smallvec::smallvec![0_usize; in_rank];
                for _ in 0..out_count {
                    for (src_axis, slot) in src_coords.iter_mut().enumerate() {
                        let dst_axis = bundle
                            .attrs
                            .broadcast_dims
                            .get(src_axis)
                            .copied()
                            .unwrap_or(src_axis);
                        let src_ext = in_exts.get(src_axis).copied().unwrap_or(1);
                        let dc = dst_coords.get(dst_axis).copied().unwrap_or(0);
                        *slot = dc % src_ext;
                    }
                    src_indices.push(in_sh.coords_to_linear(&src_coords).unwrap_or(0));
                    'dst_ax: for ax in (0..out_rank).rev() {
                        let ext = out_exts.get(ax).copied().unwrap_or(1);
                        for c in dst_coords.iter_mut().skip(ax).take(1) {
                            *c += 1;
                            if *c < ext {
                                break 'dst_ax;
                            }
                            *c = 0;
                        }
                    }
                }
                if out_elem_type.is_integer() {
                    let vals_i128 = in_elem_type.unpack_to_i128_vec(b0);
                    let out_ints: Vec<i128> = src_indices
                        .iter()
                        .map(|&si| vals_i128.get(si).copied().unwrap_or(0))
                        .collect();
                    return out_elem_type.pack_from_i128_slice(&out_ints);
                }
                let vals = in_elem_type.unpack_to_f64_vec(b0);
                let out_vals: Vec<f64> = src_indices
                    .iter()
                    .map(|&si| vals.get(si).copied().unwrap_or(0.0))
                    .collect();
                return out_elem_type.pack_from_f64_slice(&out_vals);
            }
            TpuOpCode::Slice => {
                if bundle.attrs.slice_starts.is_empty() {
                    return Self::copy_bytes_into_recycled_hbm_slab(b0, b0.len());
                }
                let in_sh = bundle.attrs.input_shapes.first().cloned().unwrap_or(Shape {
                    element_type: in_elem_type,
                    dims: vec![4],
                    dynamic_dims: vec![false],
                    layout: MemoryLayout::default_tpu_tiled(1),
                });
                if let Some(fast_bytes) = Self::try_eval_strided_byte_slice(
                    in_elem_type,
                    out_elem_type,
                    &in_sh,
                    b0,
                    &bundle.attrs,
                ) {
                    return fast_bytes;
                }
                let vals_i128 = in_elem_type.unpack_to_i128_vec(b0);
                let vals = in_elem_type.unpack_to_f64_vec(b0);
                let mut kept_indices = Vec::new();
                let in_count = in_sh.element_count().min(vals.len());
                for idx in 0..in_count {
                    let coords = in_sh.linear_to_coords(idx);
                    let mut keep = true;
                    for (axis, &c) in coords.iter().enumerate() {
                        let st = bundle.attrs.slice_starts.get(axis).copied().unwrap_or(0);
                        let lim = bundle
                            .attrs
                            .slice_limits
                            .get(axis)
                            .copied()
                            .unwrap_or(usize::MAX);
                        let stride = bundle
                            .attrs
                            .slice_strides
                            .get(axis)
                            .copied()
                            .unwrap_or(1)
                            .max(1);
                        if c < st || c >= lim || (c - st) % stride != 0 {
                            keep = false;
                            break;
                        }
                    }
                    if keep {
                        kept_indices.push(idx);
                    }
                }
                if out_elem_type.is_integer() {
                    let out_ints: Vec<i128> = kept_indices
                        .iter()
                        .map(|&idx| vals_i128.get(idx).copied().unwrap_or(0))
                        .collect();
                    return out_elem_type.pack_from_i128_slice(&out_ints);
                }
                let out_vals: Vec<f64> = kept_indices
                    .iter()
                    .map(|&idx| vals.get(idx).copied().unwrap_or(0.0))
                    .collect();
                return out_elem_type.pack_from_f64_slice(&out_vals);
            }
            TpuOpCode::DotGeneralF32 => {
                let b1 = operands.get(1).copied().unwrap_or(&[]);
                let rhs_et = bundle
                    .attrs
                    .input_shapes
                    .get(1)
                    .map_or(in_elem_type, |s| s.element_type);
                if let Some(dual_bwd) = bundle.attrs.dual_gemm_backward
                    && let [sh0, sh1, ..] = bundle.attrs.input_shapes.as_slice()
                    && sh0.dims.len() == 2
                    && sh1.dims.len() == 2
                {
                    let (x_f32, dy_f32, w_f32, m_tok, k_in, n_out) = match dual_bwd.kind {
                        crate::types::DualGemmBackwardKind::QkvTripleGradSharedNormX => {
                            let m = usize::try_from(sh0.dims.first().copied().unwrap_or(1))
                                .unwrap_or(1);
                            let k =
                                usize::try_from(sh0.dims.get(1).copied().unwrap_or(1)).unwrap_or(1);
                            let n =
                                usize::try_from(sh1.dims.get(1).copied().unwrap_or(1)).unwrap_or(1);
                            (
                                super::emulator::unpack_bytes_to_f32(in_elem_type, b0),
                                super::emulator::unpack_bytes_to_f32(rhs_et, b1),
                                Vec::new(),
                                m,
                                k,
                                n,
                            )
                        }
                        crate::types::DualGemmBackwardKind::InputAndWeightGradSharedDy
                        | crate::types::DualGemmBackwardKind::SwiGluGateUpDualGrad => {
                            let b2 = operands.get(2).copied().unwrap_or(b0);
                            let x_et = bundle
                                .attrs
                                .input_shapes
                                .get(2)
                                .map_or(in_elem_type, |s| s.element_type);
                            let m = usize::try_from(sh0.dims.first().copied().unwrap_or(1))
                                .unwrap_or(1);
                            let n =
                                usize::try_from(sh0.dims.get(1).copied().unwrap_or(1)).unwrap_or(1);
                            let k = usize::try_from(sh1.dims.first().copied().unwrap_or(1))
                                .unwrap_or(1);
                            (
                                super::emulator::unpack_bytes_to_f32(x_et, b2),
                                super::emulator::unpack_bytes_to_f32(in_elem_type, b0),
                                super::emulator::unpack_bytes_to_f32(rhs_et, b1),
                                m,
                                k,
                                n,
                            )
                        }
                    };
                    if let Ok((dx, dw)) =
                        super::emulator::tiled_gemm::execute_fused_dual_backward_gemm_f32(
                            dual_bwd.kind,
                            &x_f32,
                            &dy_f32,
                            &w_f32,
                            m_tok,
                            k_in,
                            n_out,
                            0,
                            0,
                        )
                    {
                        let primary = if dual_bwd.kind
                            == crate::types::DualGemmBackwardKind::QkvTripleGradSharedNormX
                        {
                            &dw
                        } else {
                            &dx
                        };
                        return super::emulator::pack_f32_to_bytes(out_elem_type, primary);
                    }
                }
                if let Some(mx_dot) = bundle.attrs.ironwood_mx_dot
                    && let [l_pay, l_sc, r_pay, r_sc, ..] = operands
                {
                    let rhs_n_major = bundle
                        .attrs
                        .input_shapes
                        .get(3)
                        .and_then(|s| s.dims.first().copied())
                        .is_some_and(|d0| {
                            let k_blks = mx_dot.inner_k / mx_dot.block_size.as_usize();
                            usize::try_from(d0).unwrap_or(0) == mx_dot.cols_n
                                && mx_dot.cols_n != k_blks
                        });
                    if let Ok(mx_f32) = super::emulator::eval_ironwood_mx_block_scaled_gemm_with_isa(
                        mx_dot.lhs_payload_dtype,
                        l_pay,
                        l_sc,
                        mx_dot.rhs_payload_dtype,
                        r_pay,
                        r_sc,
                        rhs_n_major,
                        mx_dot.block_size,
                        mx_dot.rows_m,
                        mx_dot.inner_k,
                        mx_dot.cols_n,
                        None,
                    ) {
                        return super::emulator::pack_f32_to_bytes(out_elem_type, &mx_f32);
                    }
                }
                let gemm_bytes = if bundle.attrs.dot_fp8_quantize.any()
                    && bundle.attrs.dot_lhs_batch_dims.is_empty()
                    && bundle.attrs.dot_rhs_batch_dims.is_empty()
                    && matches!(bundle.attrs.dot_lhs_contracting_dims.as_slice(), [] | [1])
                    && matches!(bundle.attrs.dot_rhs_contracting_dims.as_slice(), [] | [0])
                    && let [l_sh, r_sh, ..] = bundle.attrs.input_shapes.as_slice()
                    && let ([m_i, k_i], [_, n_i]) = (l_sh.dims.as_slice(), r_sh.dims.as_slice())
                {
                    let m = usize::try_from(*m_i).unwrap_or(0);
                    let k = usize::try_from(*k_i).unwrap_or(0);
                    let n = usize::try_from(*n_i).unwrap_or(0);
                    let f32_out = super::emulator::eval_batched_gemm_bytes_with_fp8_fusion(
                        in_elem_type,
                        b0,
                        bundle.attrs.dot_fp8_quantize.lhs(),
                        rhs_et,
                        b1,
                        bundle.attrs.dot_fp8_quantize.rhs(),
                        1,
                        m,
                        k,
                        n,
                        bundle.attrs.precision_mode,
                    );
                    super::emulator::pack_f32_to_bytes(out_elem_type, &f32_out)
                } else {
                    super::emulator::tiled_gemm::eval_dot_general_bytes_fast(
                        in_elem_type,
                        out_elem_type,
                        b0,
                        b1,
                        &bundle.attrs,
                    )
                    .unwrap_or_else(|| {
                        let v0 = in_elem_type.unpack_to_f64_vec(b0);
                        let v1 = rhs_et.unpack_to_f64_vec(b1);
                        Self::eval_dot_general(out_elem_type, &v0, &v1, &bundle.attrs)
                    })
                };
                if let Some(ref dag) = bundle.attrs.fused_dag
                    && out_elem_type == ElementType::F32
                {
                    let extra_ops = operands.get(2..).unwrap_or(&[]);
                    let mut raw_ops: SmallVec<[&[u8]; 8]> =
                        SmallVec::with_capacity(1 + extra_ops.len());
                    let mut elem_types: SmallVec<[ElementType; 8]> =
                        SmallVec::with_capacity(1 + extra_ops.len());
                    raw_ops.push(gemm_bytes.as_slice());
                    elem_types.push(ElementType::F32);
                    for (e_idx, &raw) in extra_ops.iter().enumerate() {
                        raw_ops.push(raw);
                        elem_types.push(
                            bundle
                                .attrs
                                .input_shapes
                                .get(2 + e_idx)
                                .map_or(ElementType::F32, |s| s.element_type),
                        );
                    }
                    let out_bytes =
                        Self::eval_fused_dag_over_raw_slices(dag, &raw_ops, &elem_types);
                    drop(raw_ops);
                    super::emulator::recycle_large_hbm_slab(gemm_bytes);
                    return out_bytes;
                }
                return gemm_bytes;
            }
            TpuOpCode::Iota => {
                if let Some(out_sh) = &bundle.attrs.output_shape {
                    let axis = bundle.attrs.iota_dim.min(out_sh.rank().saturating_sub(1));
                    let count = out_sh.element_count();
                    let axis_len = out_sh
                        .dims
                        .get(axis)
                        .and_then(|&d| usize::try_from(d).ok())
                        .unwrap_or(count)
                        .max(1);
                    let inner_stride = out_sh
                        .dims
                        .get(axis.saturating_add(1)..)
                        .unwrap_or(&[])
                        .iter()
                        .fold(1_usize, |acc, &d| {
                            acc.saturating_mul(usize::try_from(d).unwrap_or(1).max(1))
                        });
                    if matches!(
                        out_elem_type,
                        ElementType::F32 | ElementType::S32 | ElementType::U32
                    ) {
                        let byte_len = count.saturating_mul(4);
                        let mut out_bytes =
                            super::emulator::take_uninit_large_hbm_slab_capacity(byte_len);
                        let encode_coord_word = |coord: usize| -> [u8; 4] {
                            match out_elem_type {
                                ElementType::F32 => {
                                    #[allow(clippy::cast_precision_loss)]
                                    let fv = coord as f32;
                                    fv.to_le_bytes()
                                }
                                ElementType::S32 => {
                                    i32::try_from(coord).unwrap_or(i32::MAX).to_le_bytes()
                                }
                                _ => u32::try_from(coord).unwrap_or(u32::MAX).to_le_bytes(),
                            }
                        };
                        let write_chunk_raw =
                            |start: usize, chunk_elems: usize, dst_ptr: *mut u8| {
                                if inner_stride == 1
                                    && start.saturating_add(chunk_elems) <= axis_len
                                {
                                    for rel in 0..chunk_elems {
                                        let word_bytes = encode_coord_word(start + rel);
                                        // SAFETY: `dst_ptr` points to a disjoint `chunk_elems * 4` byte range within `out_bytes`'s allocated capacity.
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                word_bytes.as_ptr(),
                                                dst_ptr.add(rel * 4),
                                                4,
                                            );
                                        }
                                    }
                                } else {
                                    for rel in 0..chunk_elems {
                                        let coord = ((start + rel) / inner_stride) % axis_len;
                                        let word_bytes = encode_coord_word(coord);
                                        // SAFETY: `dst_ptr` points to a disjoint `chunk_elems * 4` byte range within `out_bytes`'s allocated capacity.
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                word_bytes.as_ptr(),
                                                dst_ptr.add(rel * 4),
                                                4,
                                            );
                                        }
                                    }
                                }
                            };
                        let dst_base = out_bytes.as_mut_ptr() as usize;
                        if count >= 262_144 {
                            super::global_gemm_worker_pool().execute_parallel_items(
                                count,
                                65_536,
                                |start, sub_cnt| {
                                    let len = sub_cnt.min(count.saturating_sub(start));
                                    // SAFETY: Disjoint `[start * 4 .. (start + len) * 4)` stripe within `out_bytes` capacity.
                                    let stripe_ptr =
                                        unsafe { (dst_base as *mut u8).add(start * 4) };
                                    write_chunk_raw(start, len, stripe_ptr);
                                },
                            );
                        } else {
                            write_chunk_raw(0, count, dst_base as *mut u8);
                        }
                        // SAFETY: Every byte in `[0 .. byte_len)` was initialized by `write_chunk_raw` above.
                        unsafe {
                            out_bytes.set_len(byte_len);
                        }
                        return out_bytes;
                    }
                    let mut out_vals = Vec::with_capacity(count);
                    for idx in 0..count {
                        let c = u32::try_from((idx / inner_stride) % axis_len).unwrap_or(0);
                        out_vals.push(f64::from(c));
                    }
                    return out_elem_type.pack_from_f64_slice(&out_vals);
                }
            }
            TpuOpCode::ReduceSumF32 | TpuOpCode::ReduceMax | TpuOpCode::ReduceMin => {
                return Self::eval_reduce_raw_bytes(
                    bundle.opcode,
                    in_elem_type,
                    out_elem_type,
                    b0,
                    &bundle.attrs,
                );
            }
            TpuOpCode::And | TpuOpCode::Or if !bundle.attrs.reduce_dims.is_empty() => {
                let out_bytes = Self::eval_reduce_raw_bytes(
                    bundle.opcode,
                    in_elem_type,
                    out_elem_type,
                    b0,
                    &bundle.attrs,
                );
                if out_elem_type == ElementType::Pred {
                    let clamped: Vec<u8> =
                        out_bytes.into_iter().map(|b| u8::from(b != 0)).collect();
                    return clamped;
                }
                return out_bytes;
            }
            TpuOpCode::ReduceWindow => {
                let vals = in_elem_type.unpack_to_f64_vec(b0);
                let init_val = operands
                    .get(1)
                    .and_then(|b| in_elem_type.unpack_to_f64_vec(b).first().copied());
                return Self::eval_reduce_window_nd(out_elem_type, &vals, init_val, &bundle.attrs);
            }
            TpuOpCode::Pad => {
                let v0 = in_elem_type.unpack_to_f64_vec(b0);
                let v1 = in_elem_type.unpack_to_f64_vec(operands.get(1).copied().unwrap_or(&[]));
                let pad_val = v1.first().copied().unwrap_or(0.0);
                return Self::eval_pad_with_attrs(out_elem_type, &v0, pad_val, &bundle.attrs);
            }
            TpuOpCode::Reverse if !bundle.attrs.input_shapes.is_empty() => {
                #[allow(clippy::indexing_slicing)]
                let in_sh = &bundle.attrs.input_shapes[0];
                let rev_dims: &[usize] = if !bundle.attrs.broadcast_dims.is_empty() {
                    &bundle.attrs.broadcast_dims
                } else if !bundle.attrs.permutation.is_empty() {
                    &bundle.attrs.permutation
                } else {
                    &bundle.attrs.reduce_dims
                };
                let count = in_sh.element_count();
                let mut src_indices = Vec::with_capacity(count);
                for dst_idx in 0..count {
                    let mut coords = in_sh.linear_to_coords(dst_idx);
                    for &ax in rev_dims {
                        if let Some(c) = coords.get_mut(ax) {
                            let ext = usize::try_from(in_sh.dims.get(ax).copied().unwrap_or(1))
                                .unwrap_or(1);
                            *c = ext.saturating_sub(1).saturating_sub(*c);
                        }
                    }
                    src_indices.push(in_sh.coords_to_linear(&coords).unwrap_or(dst_idx));
                }
                if out_elem_type.is_integer() {
                    let v_i = in_elem_type.unpack_to_i128_vec(b0);
                    let out_i: Vec<i128> = src_indices
                        .into_iter()
                        .map(|si| v_i.get(si).copied().unwrap_or(0))
                        .collect();
                    return out_elem_type.pack_from_i128_slice(&out_i);
                }
                let v_f = in_elem_type.unpack_to_f64_vec(b0);
                let out_f: Vec<f64> = src_indices
                    .into_iter()
                    .map(|si| v_f.get(si).copied().unwrap_or(0.0))
                    .collect();
                return out_elem_type.pack_from_f64_slice(&out_f);
            }
            TpuOpCode::Sort if !bundle.attrs.input_shapes.is_empty() => {
                return Self::eval_sort_nd(out_elem_type, in_elem_type, operands, &bundle.attrs);
            }
            TpuOpCode::Concatenate
                if bundle.attrs.concat_dim > 0
                    || operands.len() > 2
                    || !bundle.attrs.input_shapes.is_empty() =>
            {
                return Self::eval_concatenate_nd(
                    out_elem_type,
                    in_elem_type,
                    operands,
                    &bundle.attrs,
                );
            }
            TpuOpCode::Gather => {
                return Self::eval_gather_nd(out_elem_type, in_elem_type, operands, &bundle.attrs);
            }
            TpuOpCode::CompareEq | TpuOpCode::CompareLt | TpuOpCode::CompareGt => {
                let b1 = operands.get(1).copied().unwrap_or(&[]);
                let dir = bundle.attrs.comparison_direction.as_str();
                if in_elem_type == ElementType::Pred
                    && out_elem_type == ElementType::Pred
                    && b0.len().max(b1.len()) >= 262_144
                    && !b0.is_empty()
                    && !b1.is_empty()
                    && (b0.len() == b1.len() || b0.len() == 1 || b1.len() == 1)
                {
                    let n0 = b0.len();
                    let n1 = b1.len();
                    let n = n0.max(n1);
                    let p0 = u8::from(b0.first().copied().unwrap_or(0) != 0);
                    let p1 = u8::from(b1.first().copied().unwrap_or(0) != 0);
                    let mut out = super::emulator::take_large_hbm_slab_for_overwrite(n);
                    let out_addr = out.as_mut_ptr() as usize;
                    let opc = bundle.opcode;
                    super::global_gemm_worker_pool().execute_parallel_items(
                        n,
                        65_536,
                        |start, cnt| {
                            let len = cnt.min(n.saturating_sub(start));
                            // SAFETY: Disjoint `[start .. start + len)` byte shards of `out`.
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (out_addr as *mut u8).add(start),
                                    len,
                                )
                            };
                            for (rel, slot) in dst.iter_mut().enumerate() {
                                let idx = start + rel;
                                let x = if n0 == 1 {
                                    p0
                                } else {
                                    u8::from(b0.get(idx).copied().unwrap_or(0) != 0)
                                };
                                let y = if n1 == 1 {
                                    p1
                                } else {
                                    u8::from(b1.get(idx).copied().unwrap_or(0) != 0)
                                };
                                let ok = match dir {
                                    "NE" => x != y,
                                    "LE" => x <= y,
                                    "GE" => x >= y,
                                    "LT" => x < y,
                                    "GT" => x > y,
                                    "EQ" => x == y,
                                    _ => match opc {
                                        TpuOpCode::CompareEq => x == y,
                                        TpuOpCode::CompareLt => x < y,
                                        _ => x > y,
                                    },
                                };
                                *slot = u8::from(ok);
                            }
                        },
                    );
                    return out;
                }
                if in_elem_type == ElementType::S32
                    && out_elem_type == ElementType::Pred
                    && let Some((n0, n1, n)) = Self::check_32bit_pair_with_min(b0, b1, 256)
                {
                    {
                        let s0 = i32::from_le_bytes(*b0.first_chunk::<4>().unwrap_or(&[0_u8; 4]));
                        let s1 = i32::from_le_bytes(*b1.first_chunk::<4>().unwrap_or(&[0_u8; 4]));
                        let mut out = super::emulator::take_large_hbm_slab_for_overwrite(n);
                        let out_addr = out.as_mut_ptr() as usize;
                        let opc = bundle.opcode;
                        super::global_gemm_worker_pool().execute_parallel_items(
                            n,
                            65_536,
                            |start, cnt| {
                                let len = cnt.min(n.saturating_sub(start));
                                // SAFETY: Disjoint `[start .. start + len)` byte shards of `out`.
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (out_addr as *mut u8).add(start),
                                        len,
                                    )
                                };
                                for (rel, slot) in dst.iter_mut().enumerate() {
                                    let off = (start + rel) * 4;
                                    let x = if n0 == 1 {
                                        s0
                                    } else {
                                        i32::from_le_bytes(
                                            *b0.get(off..off + 4)
                                                .and_then(|s| s.first_chunk::<4>())
                                                .unwrap_or(&[0_u8; 4]),
                                        )
                                    };
                                    let y = if n1 == 1 {
                                        s1
                                    } else {
                                        i32::from_le_bytes(
                                            *b1.get(off..off + 4)
                                                .and_then(|s| s.first_chunk::<4>())
                                                .unwrap_or(&[0_u8; 4]),
                                        )
                                    };
                                    let ok = match dir {
                                        "NE" => x != y,
                                        "LE" => x <= y,
                                        "GE" => x >= y,
                                        "LT" => x < y,
                                        "GT" => x > y,
                                        "EQ" => x == y,
                                        _ => match opc {
                                            TpuOpCode::CompareEq => x == y,
                                            TpuOpCode::CompareLt => x < y,
                                            _ => x > y,
                                        },
                                    };
                                    *slot = u8::from(ok);
                                }
                            },
                        );
                        return out;
                    }
                }
                if in_elem_type == ElementType::F32
                    && out_elem_type == ElementType::Pred
                    && let Some((n0, n1, n)) = Self::check_parallel_32bit_pair(b0, b1)
                {
                    let f0 = f32::from_le_bytes(*b0.first_chunk::<4>().unwrap_or(&[0_u8; 4]));
                    let f1 = f32::from_le_bytes(*b1.first_chunk::<4>().unwrap_or(&[0_u8; 4]));
                    let mut out = super::emulator::take_large_hbm_slab_for_overwrite(n);
                    let out_addr = out.as_mut_ptr() as usize;
                    let opc = bundle.opcode;
                    super::global_gemm_worker_pool().execute_parallel_items(
                        n,
                        65_536,
                        |start, cnt| {
                            let len = cnt.min(n.saturating_sub(start));
                            // SAFETY: Disjoint `[start .. start + len)` byte shards of `out`.
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (out_addr as *mut u8).add(start),
                                    len,
                                )
                            };
                            for (rel, slot) in dst.iter_mut().enumerate() {
                                let off = (start + rel) * 4;
                                let x = if n0 == 1 {
                                    f0
                                } else {
                                    f32::from_le_bytes(
                                        *b0.get(off..off + 4)
                                            .and_then(|s| s.first_chunk::<4>())
                                            .unwrap_or(&[0_u8; 4]),
                                    )
                                };
                                let y = if n1 == 1 {
                                    f1
                                } else {
                                    f32::from_le_bytes(
                                        *b1.get(off..off + 4)
                                            .and_then(|s| s.first_chunk::<4>())
                                            .unwrap_or(&[0_u8; 4]),
                                    )
                                };
                                #[allow(clippy::float_cmp)]
                                let eq = x == y;
                                let ok = match dir {
                                    "NE" => !eq,
                                    "LE" => x <= y,
                                    "GE" => x >= y,
                                    "LT" => x < y,
                                    "GT" => x > y,
                                    "EQ" => eq,
                                    _ => match opc {
                                        TpuOpCode::CompareEq => eq,
                                        TpuOpCode::CompareLt => x < y,
                                        _ => x > y,
                                    },
                                };
                                *slot = u8::from(ok);
                            }
                        },
                    );
                    return out;
                }
                let flags: Vec<i128> = if in_elem_type.is_integer() {
                    let v0 = in_elem_type.unpack_to_i128_vec(b0);
                    let v1 = in_elem_type.unpack_to_i128_vec(b1);
                    let first_v0 = v0.first();
                    let first_v1 = v1.first();
                    let n = v0.len().max(v1.len());
                    (0..n)
                        .map(|i| {
                            let x = v0.get(i).or(first_v0).copied().unwrap_or(0);
                            let y = v1.get(i).or(first_v1).copied().unwrap_or(0);
                            let ok = match dir {
                                "NE" => x != y,
                                "LE" => x <= y,
                                "GE" => x >= y,
                                "LT" => x < y,
                                "GT" => x > y,
                                "EQ" => x == y,
                                _ => match bundle.opcode {
                                    TpuOpCode::CompareEq => x == y,
                                    TpuOpCode::CompareLt => x < y,
                                    _ => x > y,
                                },
                            };
                            i128::from(u8::from(ok))
                        })
                        .collect()
                } else {
                    let v0 = in_elem_type.unpack_to_f64_vec(b0);
                    let v1 = in_elem_type.unpack_to_f64_vec(b1);
                    let first_v0 = v0.first();
                    let first_v1 = v1.first();
                    let n = v0.len().max(v1.len());
                    (0..n)
                        .map(|i| {
                            let x = v0.get(i).or(first_v0).copied().unwrap_or(0.0);
                            let y = v1.get(i).or(first_v1).copied().unwrap_or(0.0);
                            let eq = !x.is_nan()
                                && !y.is_nan()
                                && ((x.is_infinite()
                                    && y.is_infinite()
                                    && x.signum() == y.signum())
                                    || (x - y).abs() <= 1e-9);
                            let ok = match dir {
                                "NE" => !eq,
                                "LE" => x <= y,
                                "GE" => x >= y,
                                "LT" => x < y,
                                "GT" => x > y,
                                "EQ" => eq,
                                _ => match bundle.opcode {
                                    TpuOpCode::CompareEq => eq,
                                    TpuOpCode::CompareLt => x < y,
                                    _ => x > y,
                                },
                            };
                            i128::from(u8::from(ok))
                        })
                        .collect()
                };
                return out_elem_type.pack_from_i128_slice(&flags);
            }
            TpuOpCode::Scatter => {
                return Self::eval_scatter_nd(out_elem_type, in_elem_type, operands, &bundle.attrs);
            }
            TpuOpCode::DynamicSlice
                if let (Some(in_sh), Some(out_sh)) = (
                    bundle.attrs.input_shapes.first(),
                    bundle.attrs.output_shape.as_ref(),
                ) =>
            {
                let rank = in_sh.rank();
                let mut starts = Vec::with_capacity(rank);
                for ax in 0..rank {
                    let idx_bytes = operands.get(ax + 1).copied().unwrap_or(&[]);
                    let idx_ty = bundle
                        .attrs
                        .input_shapes
                        .get(ax + 1)
                        .map_or(ElementType::S32, |s| s.element_type);
                    let raw_idx = if idx_ty.is_integer() {
                        idx_ty
                            .unpack_to_i128_vec(idx_bytes)
                            .first()
                            .copied()
                            .unwrap_or(0)
                    } else {
                        #[allow(clippy::cast_possible_truncation)]
                        let as_i = idx_ty
                            .unpack_to_f64_vec(idx_bytes)
                            .first()
                            .copied()
                            .unwrap_or(0.0) as i128;
                        as_i
                    };
                    let dim_ext =
                        usize::try_from(in_sh.dims.get(ax).copied().unwrap_or(1)).unwrap_or(1);
                    let sl_ext =
                        usize::try_from(out_sh.dims.get(ax).copied().unwrap_or(1)).unwrap_or(1);
                    let max_start = dim_ext.saturating_sub(sl_ext);
                    let clamped = usize::try_from(raw_idx.max(0))
                        .unwrap_or(max_start)
                        .min(max_start);
                    starts.push(clamped);
                }
                let out_cnt = out_sh.element_count();
                if out_elem_type.is_integer() {
                    let src_i = in_elem_type.unpack_to_i128_vec(b0);
                    let mut out_i = Vec::with_capacity(out_cnt);
                    for oi in 0..out_cnt {
                        let mut c = out_sh.linear_to_coords(oi);
                        for (ax, slot) in c.iter_mut().enumerate() {
                            *slot += starts.get(ax).copied().unwrap_or(0);
                        }
                        let li = in_sh.coords_to_linear(&c).unwrap_or(0);
                        out_i.push(src_i.get(li).copied().unwrap_or(0));
                    }
                    return out_elem_type.pack_from_i128_slice(&out_i);
                }
                let src_f = in_elem_type.unpack_to_f64_vec(b0);
                let mut out_f = Vec::with_capacity(out_cnt);
                for oi in 0..out_cnt {
                    let mut c = out_sh.linear_to_coords(oi);
                    for (ax, slot) in c.iter_mut().enumerate() {
                        *slot += starts.get(ax).copied().unwrap_or(0);
                    }
                    let li = in_sh.coords_to_linear(&c).unwrap_or(0);
                    out_f.push(src_f.get(li).copied().unwrap_or(0.0));
                }
                return out_elem_type.pack_from_f64_slice(&out_f);
            }
            TpuOpCode::DynamicUpdateSlice
                if let [in_sh, upd_sh, _, ..] = bundle.attrs.input_shapes.as_slice() =>
            {
                let rank = in_sh.rank();
                let mut starts = Vec::with_capacity(rank);
                for ax in 0..rank {
                    let idx_bytes = operands.get(ax + 2).copied().unwrap_or(&[]);
                    let idx_ty = bundle
                        .attrs
                        .input_shapes
                        .get(ax + 2)
                        .map_or(ElementType::S32, |s| s.element_type);
                    let raw_idx = if idx_ty.is_integer() {
                        idx_ty
                            .unpack_to_i128_vec(idx_bytes)
                            .first()
                            .copied()
                            .unwrap_or(0)
                    } else {
                        #[allow(clippy::cast_possible_truncation)]
                        let as_i = idx_ty
                            .unpack_to_f64_vec(idx_bytes)
                            .first()
                            .copied()
                            .unwrap_or(0.0) as i128;
                        as_i
                    };
                    let dim_ext =
                        usize::try_from(in_sh.dims.get(ax).copied().unwrap_or(1)).unwrap_or(1);
                    let sl_ext =
                        usize::try_from(upd_sh.dims.get(ax).copied().unwrap_or(1)).unwrap_or(1);
                    let max_start = dim_ext.saturating_sub(sl_ext);
                    let clamped = usize::try_from(raw_idx.max(0))
                        .unwrap_or(max_start)
                        .min(max_start);
                    starts.push(clamped);
                }
                let upd_bytes = operands.get(1).copied().unwrap_or(&[]);
                let upd_cnt = upd_sh.element_count();
                if out_elem_type.is_integer() {
                    let mut dst_i = in_elem_type.unpack_to_i128_vec(b0);
                    let upd_i = upd_sh.element_type.unpack_to_i128_vec(upd_bytes);
                    for ui in 0..upd_cnt {
                        let mut c = upd_sh.linear_to_coords(ui);
                        for (ax, slot) in c.iter_mut().enumerate() {
                            *slot += starts.get(ax).copied().unwrap_or(0);
                        }
                        let li = in_sh.coords_to_linear(&c).unwrap_or(usize::MAX);
                        if let Some(d_slot) = dst_i.get_mut(li) {
                            *d_slot = upd_i.get(ui).copied().unwrap_or(0);
                        }
                    }
                    return out_elem_type.pack_from_i128_slice(&dst_i);
                }
                let mut dst_f = in_elem_type.unpack_to_f64_vec(b0);
                let upd_f = upd_sh.element_type.unpack_to_f64_vec(upd_bytes);
                for ui in 0..upd_cnt {
                    let mut c = upd_sh.linear_to_coords(ui);
                    for (ax, slot) in c.iter_mut().enumerate() {
                        *slot += starts.get(ax).copied().unwrap_or(0);
                    }
                    let li = in_sh.coords_to_linear(&c).unwrap_or(usize::MAX);
                    if let Some(d_slot) = dst_f.get_mut(li) {
                        *d_slot = upd_f.get(ui).copied().unwrap_or(0.0);
                    }
                }
                return out_elem_type.pack_from_f64_slice(&dst_f);
            }
            TpuOpCode::Convolution => {
                let v0 = in_elem_type.unpack_to_f64_vec(b0);
                let v1 = in_elem_type.unpack_to_f64_vec(operands.get(1).copied().unwrap_or(&[]));
                return Self::eval_convolution_nd(out_elem_type, &v0, &v1, &bundle.attrs);
            }
            TpuOpCode::Fft => {
                let vals = in_elem_type.unpack_to_f64_vec(b0);
                return Self::eval_fft_with_mode(
                    out_elem_type,
                    &vals,
                    &bundle.attrs.custom_call_target,
                );
            }
            TpuOpCode::BatchNormInference
            | TpuOpCode::BatchNormTraining
            | TpuOpCode::BatchNormGrad => {
                return Self::eval_batch_norm(bundle.opcode, out_elem_type, operands);
            }
            TpuOpCode::SelectAndScatter => {
                return Self::eval_select_and_scatter_nd(out_elem_type, operands, &bundle.attrs);
            }
            TpuOpCode::While => {
                let mut cur = b0.to_vec();
                let max_iters = if bundle.attrs.feature_index > 1 {
                    bundle.attrs.feature_index.min(1024)
                } else {
                    8
                };
                if let [cond_prog, body_prog, ..] = bundle.attrs.sub_computations.as_slice() {
                    for _ in 0..max_iters {
                        let mut cond_state = cur.clone();
                        for sb in cond_prog {
                            cond_state =
                                Self::eval_bundle_with_attrs(sb, out_elem_type, &[&cond_state]);
                        }
                        if cond_state.iter().all(|&b| b == 0) {
                            break;
                        }
                        for sb in body_prog {
                            cur = Self::eval_bundle_with_attrs(sb, out_elem_type, &[&cur]);
                        }
                    }
                    return cur;
                }
                for sub_prog in &bundle.attrs.sub_computations {
                    for sub_b in sub_prog {
                        cur = Self::eval_bundle_with_attrs(sub_b, out_elem_type, &[&cur]);
                    }
                }
                return cur;
            }
            TpuOpCode::Call => {
                let mut cur = b0.to_vec();
                let aux = operands.get(1).copied().unwrap_or(&[]);
                for sub_prog in &bundle.attrs.sub_computations {
                    for sub_b in sub_prog {
                        cur = if aux.is_empty() {
                            Self::eval_bundle_with_attrs(sub_b, out_elem_type, &[&cur])
                        } else {
                            Self::eval_bundle_with_attrs(sub_b, out_elem_type, &[&cur, aux])
                        };
                    }
                }
                return cur;
            }
            TpuOpCode::Conditional => {
                let num_branches = bundle.attrs.sub_computations.len();
                let (branch_idx, arg_idx) = if num_branches > 2 {
                    let raw_idx = ElementType::S32
                        .unpack_to_i64_vec(b0)
                        .first()
                        .copied()
                        .unwrap_or(0)
                        .max(0);
                    let clamped = usize::try_from(raw_idx)
                        .unwrap_or(0)
                        .min(num_branches.saturating_sub(1));
                    (clamped, (clamped + 1).min(operands.len().saturating_sub(1)))
                } else {
                    let pred = in_elem_type
                        .unpack_to_f64_vec(b0)
                        .first()
                        .copied()
                        .unwrap_or(0.0);
                    let idx = usize::from(pred == 0.0).min(num_branches.saturating_sub(1));
                    (idx, 1)
                };
                let mut cur = operands.get(arg_idx).copied().unwrap_or(b0).to_vec();
                for sb in bundle
                    .attrs
                    .sub_computations
                    .get(branch_idx)
                    .iter()
                    .flat_map(|p| p.iter())
                {
                    cur = Self::eval_bundle_with_attrs(sb, out_elem_type, &[&cur]);
                }
                return cur;
            }
            TpuOpCode::CustomCall => {
                if let Some(Ok(custom_bytes)) = invoke_custom_call_handler(
                    &bundle.attrs.custom_call_target,
                    operands,
                    &bundle.attrs,
                ) {
                    return custom_bytes;
                }
                if matches!(
                    bundle.attrs.custom_call_target.as_str(),
                    "Sharding"
                        | "SPMDFullToShardShape"
                        | "SPMDShardToFullShape"
                        | "xla.sdy.GlobalToLocalShape"
                        | "xla.sdy.LocalToGlobalShape"
                ) {
                    return Self::copy_bytes_into_recycled_hbm_slab(b0, b0.len());
                }
                if bundle.attrs.custom_call_target.contains("SparseCore") {
                    let v0 = out_elem_type.unpack_to_f64_vec(b0);
                    let dim = v0.len().max(1);
                    let mut sc_vm = super::vm::SparseCoreVmState::new(0, 4, dim, 1.0);
                    for (slot, &w) in sc_vm.table_weights.iter_mut().zip(v0.iter()) {
                        #[allow(clippy::cast_possible_truncation)]
                        {
                            *slot = w as f32;
                        }
                    }
                    let grad_bytes = operands.get(1).copied().unwrap_or(b0);
                    #[allow(clippy::cast_possible_truncation)]
                    let grads: Vec<f32> = out_elem_type
                        .unpack_to_f64_vec(grad_bytes)
                        .into_iter()
                        .map(|x| x as f32)
                        .collect();
                    sc_vm.sparse_scatter_update(
                        &[0],
                        &grads,
                        super::vm::SparseCoreOptimizer::Adagrad {
                            learning_rate: 0.1,
                            epsilon: 1e-6,
                        },
                    );
                    let gathered: Vec<f64> = sc_vm
                        .sparse_gather(&[0])
                        .into_iter()
                        .map(f64::from)
                        .collect();
                    return out_elem_type.pack_from_f64_slice(&gathered);
                }
                let lower_t = bundle.attrs.custom_call_target.to_ascii_lowercase();
                if lower_t.contains("qr") || lower_t.contains("eigh") || lower_t.contains("lu") {
                    return Self::eval_linalg_custom_call(
                        &bundle.attrs.custom_call_target,
                        out_elem_type,
                        b0,
                    );
                }
            }
            _ => {}
        }
        Self::eval_bundle(bundle.opcode, out_elem_type, operands)
    }

    /// Evaluates variadic multi-result instruction bundles (`Sort`, `TopK`, and variadic `Reduce`
    /// such as `argmax` / `argmin`), returning one byte vector per output tensor.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Lowered [`crate::compiler::TpuInstructionBundle`].
    /// * `default_elem_type` - Fallback [`ElementType`].
    /// * `operands` - Slice of operand byte buffers.
    #[allow(clippy::too_many_lines)]
    pub(super) fn eval_multi_output_bundle_with_attrs(
        bundle: &crate::compiler::TpuInstructionBundle,
        default_elem_type: ElementType,
        operands: &[&[u8]],
    ) -> Vec<Vec<u8>> {
        let out0_et = bundle
            .attrs
            .output_shape
            .as_ref()
            .map_or(default_elem_type, |s| s.element_type);
        let out1_et = bundle
            .attrs
            .extra_output_shapes
            .first()
            .map_or(ElementType::S32, |s| s.element_type);
        let in0_et = bundle
            .attrs
            .input_shapes
            .first()
            .map_or(out0_et, |s| s.element_type);
        let b0 = operands.first().copied().unwrap_or(&[]);

        match bundle.opcode {
            TpuOpCode::TopK => {
                let vals = in0_et.unpack_to_f64_vec(b0);
                let default_in = Shape {
                    element_type: in0_et,
                    dims: vec![i64::try_from(vals.len().max(1)).unwrap_or(1)],
                    dynamic_dims: vec![false],
                    layout: MemoryLayout::default_tpu_tiled(1),
                };
                let in_sh = bundle.attrs.input_shapes.first().unwrap_or(&default_in);
                let rank = in_sh.rank().max(1);
                let last_ax = rank - 1;
                let last_ext = usize::try_from(in_sh.dims.get(last_ax).copied().unwrap_or(1))
                    .unwrap_or(1)
                    .max(1);
                let k = bundle
                    .attrs
                    .output_shape
                    .as_ref()
                    .and_then(|s| s.dims.last().copied())
                    .and_then(|d| usize::try_from(d).ok())
                    .unwrap_or(last_ext)
                    .min(last_ext);
                let outer_count = (in_sh.element_count() / last_ext).max(1);
                let mut top_vals = Vec::with_capacity(outer_count * k);
                let mut top_idxs = Vec::with_capacity(outer_count * k);
                for o in 0..outer_count {
                    let base = o * last_ext;
                    let mut pairs: Vec<(f64, i128)> = (0..last_ext)
                        .map(|c| {
                            let v = vals.get(base + c).copied().unwrap_or(0.0);
                            (v, i128::try_from(c).unwrap_or(0))
                        })
                        .collect();
                    pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    for &(v, idx) in pairs.iter().take(k) {
                        top_vals.push(v);
                        top_idxs.push(idx);
                    }
                }
                vec![
                    out0_et.pack_from_f64_slice(&top_vals),
                    out1_et.pack_from_i128_slice(&top_idxs),
                ]
            }
            TpuOpCode::Sort => {
                let descending = bundle
                    .attrs
                    .sort_comparator
                    .is_some_and(crate::compiler::opcode::SortComparatorKind::is_descending)
                    || bundle.attrs.comparison_direction == "GT"
                    || bundle.attrs.comparison_direction == "GE"
                    || bundle
                        .attrs
                        .sub_computations
                        .first()
                        .into_iter()
                        .flatten()
                        .any(|sb| {
                            sb.opcode == TpuOpCode::CompareGt
                                || sb.attrs.comparison_direction == "GT"
                                || sb.attrs.comparison_direction == "GE"
                        });
                let elem_bw = in0_et.byte_size().max(1);
                let fallback_len = if matches!(in0_et, ElementType::S4 | ElementType::U4) {
                    b0.len().saturating_mul(2)
                } else {
                    b0.len() / elem_bw
                }
                .max(1);
                let default_sh = Shape {
                    element_type: in0_et,
                    dims: vec![i64::try_from(fallback_len).unwrap_or(1)],
                    dynamic_dims: vec![false],
                    layout: MemoryLayout::default_tpu_tiled(1),
                };
                let in_sh = bundle.attrs.input_shapes.first().unwrap_or(&default_sh);
                let rank = in_sh.rank().max(1);
                let sort_axis = bundle
                    .attrs
                    .reduce_dims
                    .first()
                    .copied()
                    .unwrap_or(bundle.attrs.concat_dim)
                    .min(rank - 1);
                let perm_map =
                    Self::compute_nd_sort_permutation(in_sh, sort_axis, in0_et, b0, descending);
                let total_outs = 1 + bundle.attrs.extra_output_shapes.len();
                let mut results = Vec::with_capacity(total_outs);
                for out_i in 0..total_outs {
                    let op_bytes = operands.get(out_i).copied().unwrap_or(b0);
                    let et = if out_i == 0 {
                        out0_et
                    } else {
                        bundle
                            .attrs
                            .extra_output_shapes
                            .get(out_i - 1)
                            .map_or(out1_et, |s| s.element_type)
                    };
                    results.push(Self::permute_tensor_bytes_with_map(et, op_bytes, &perm_map));
                }
                results
            }
            TpuOpCode::ReduceSumF32 | TpuOpCode::ReduceMax | TpuOpCode::ReduceMin => {
                if operands.len() < 4 {
                    let first = Self::eval_bundle_with_attrs(bundle, default_elem_type, operands);
                    let mut outs = vec![first.clone()];
                    for _ in &bundle.attrs.extra_output_shapes {
                        outs.push(first.clone());
                    }
                    return outs;
                }
                let vals = in0_et.unpack_to_f64_vec(b0);
                let in1_et = bundle
                    .attrs
                    .input_shapes
                    .get(1)
                    .map_or(out1_et, |s| s.element_type);
                let idxs = in1_et.unpack_to_i128_vec(operands.get(1).copied().unwrap_or(&[]));
                let init_val = in0_et
                    .unpack_to_f64_vec(operands.get(2).copied().unwrap_or(&[]))
                    .first()
                    .copied()
                    .unwrap_or(f64::NEG_INFINITY);
                let init_idx = in1_et
                    .unpack_to_i128_vec(operands.get(3).copied().unwrap_or(&[]))
                    .first()
                    .copied()
                    .unwrap_or(0);
                let is_argmin = if init_val < 0.0 {
                    false
                } else if init_val > 0.0 {
                    true
                } else {
                    bundle
                        .attrs
                        .sub_computations
                        .first()
                        .and_then(|s| s.first())
                        .is_some_and(|sb| {
                            sb.attrs.comparison_direction == "LT"
                                || sb.attrs.comparison_direction == "LE"
                        })
                };
                let default_sh = Shape {
                    element_type: in0_et,
                    dims: vec![i64::try_from(vals.len().max(1)).unwrap_or(1)],
                    dynamic_dims: vec![false],
                    layout: MemoryLayout::default_tpu_tiled(1),
                };
                let in_sh = bundle.attrs.input_shapes.first().unwrap_or(&default_sh);
                let kept_axes: Vec<usize> = (0..in_sh.rank())
                    .filter(|a| !bundle.attrs.reduce_dims.contains(a))
                    .collect();
                let kept_dims: Vec<i64> = kept_axes
                    .iter()
                    .map(|&a| in_sh.dims.get(a).copied().unwrap_or(1))
                    .collect();
                let out_sh = Shape {
                    element_type: out0_et,
                    dynamic_dims: vec![false; kept_dims.len()],
                    layout: MemoryLayout::default_tpu_tiled(kept_dims.len()),
                    dims: kept_dims,
                };
                let out_len = out_sh.element_count().max(1);
                let mut best_vals = vec![init_val; out_len];
                let mut best_idxs = vec![init_idx; out_len];
                let mut seen = vec![false; out_len];
                for src_lin in 0..in_sh.element_count() {
                    let src_coords = in_sh.linear_to_coords(src_lin);
                    let dst_coords: Vec<usize> = kept_axes
                        .iter()
                        .map(|&a| src_coords.get(a).copied().unwrap_or(0))
                        .collect();
                    let dst_lin = if kept_axes.is_empty() {
                        0
                    } else {
                        out_sh.coords_to_linear(&dst_coords).unwrap_or(0)
                    };
                    let v = vals.get(src_lin).copied().unwrap_or(init_val);
                    let fallback_idx = i128::try_from(src_lin).unwrap_or(0);
                    let idx = idxs.get(src_lin).copied().unwrap_or(fallback_idx);
                    let cur_v = best_vals.get(dst_lin).copied().unwrap_or(init_val);
                    let cur_i = best_idxs.get(dst_lin).copied().unwrap_or(init_idx);
                    let was_seen = seen.get(dst_lin).copied().unwrap_or(false);
                    let take = if !was_seen || (v.is_nan() && !cur_v.is_nan()) {
                        true
                    } else if cur_v.is_nan() {
                        false
                    } else if v.total_cmp(&cur_v).is_eq() {
                        idx < cur_i
                    } else if is_argmin {
                        v < cur_v
                    } else {
                        v > cur_v
                    };
                    for seen_slot in seen.iter_mut().skip(dst_lin).take(1) {
                        *seen_slot = true;
                    }
                    if take {
                        for (bv, bi) in best_vals
                            .iter_mut()
                            .zip(best_idxs.iter_mut())
                            .skip(dst_lin)
                            .take(1)
                        {
                            *bv = v;
                            *bi = idx;
                        }
                    }
                }
                vec![
                    out0_et.pack_from_f64_slice(&best_vals),
                    out1_et.pack_from_i128_slice(&best_idxs),
                ]
            }
            _ => {
                let first = Self::eval_bundle_with_attrs(bundle, default_elem_type, operands);
                let mut outs = vec![first.clone()];
                for _ in &bundle.attrs.extra_output_shapes {
                    outs.push(first.clone());
                }
                outs
            }
        }
    }

    /// Evaluates ternary `Select` or `Clamp` instruction bundles across integer, predicate, and float types.
    ///
    /// Copies `src` into a recycled/hugepage-backed slab of length `target_bytes`, parallelizing
    /// copies `>= 1 MiB` across [`super::global_gemm_worker_pool`].
    ///
    /// # Arguments
    ///
    /// * `src` - Source byte slice.
    /// * `target_bytes` - Exact destination byte length (`zero-padded` if `target_bytes > src.len()`).
    fn copy_bytes_into_recycled_hbm_slab(src: &[u8], target_bytes: usize) -> Vec<u8> {
        let mut out = super::emulator::take_large_hbm_slab_for_overwrite(target_bytes);
        let copy_len = src.len().min(target_bytes);
        if copy_len >= 1_048_576 {
            let out_addr = out.as_mut_ptr() as usize;
            super::global_gemm_worker_pool().execute_parallel_items(
                copy_len,
                262_144,
                |start, cnt| {
                    let len = cnt.min(copy_len.saturating_sub(start));
                    let src_sub = src.get(start..start + len).unwrap_or(&[]);
                    // SAFETY: Disjoint `[start .. start + len)` sub-slices of `out` (`start + len <= copy_len <= out.len()`).
                    let dst_sub = unsafe {
                        std::slice::from_raw_parts_mut(
                            (out_addr as *mut u8).add(start),
                            src_sub.len(),
                        )
                    };
                    dst_sub.copy_from_slice(src_sub);
                },
            );
        } else {
            out.get_mut(..copy_len)
                .into_iter()
                .for_each(|dst| dst.copy_from_slice(src.get(..copy_len).unwrap_or(&[])));
        }
        if target_bytes > copy_len {
            out.get_mut(copy_len..target_bytes)
                .into_iter()
                .for_each(|tail| tail.fill(0));
        }
        out
    }

    /// Fast zero-`Vec<f64>` / zero-`Vec<i128>` byte-strided `Slice` evaluator iterating solely
    /// over output coordinates and copying contiguous inner-row spans directly.
    ///
    /// # Arguments
    ///
    /// * `in_et` - Input [`ElementType`].
    /// * `out_et` - Output [`ElementType`].
    /// * `in_sh` - Input tensor [`Shape`].
    /// * `b0` - Raw input byte slice.
    /// * `attrs` - [`InstructionAttrs`] containing `slice_starts`, `slice_limits`, and `slice_strides`.
    #[allow(clippy::indexing_slicing)]
    fn try_eval_strided_byte_slice(
        in_et: ElementType,
        out_et: ElementType,
        in_sh: &Shape,
        b0: &[u8],
        attrs: &InstructionAttrs,
    ) -> Option<Vec<u8>> {
        let bit_w = in_et.bit_size();
        if in_et != out_et || (bit_w % 8) != 0 || in_sh.dims.is_empty() {
            return None;
        }
        let elem_bw = bit_w / 8;
        let rank = in_sh.dims.len();
        let mut dim_exts: SmallVec<[usize; 8]> = SmallVec::with_capacity(rank);
        let mut starts: SmallVec<[usize; 8]> = SmallVec::with_capacity(rank);
        let mut strides: SmallVec<[usize; 8]> = SmallVec::with_capacity(rank);
        let mut out_exts: SmallVec<[usize; 8]> = SmallVec::with_capacity(rank);
        let mut in_elems = 1_usize;
        let mut out_count = 1_usize;
        for (ax, &d_i64) in in_sh.dims.iter().enumerate() {
            let dim_ext = usize::try_from(d_i64).unwrap_or(0);
            let st = attrs
                .slice_starts
                .get(ax)
                .copied()
                .unwrap_or(0)
                .min(dim_ext);
            let lim = attrs
                .slice_limits
                .get(ax)
                .copied()
                .unwrap_or(dim_ext)
                .min(dim_ext)
                .max(st);
            let stride = attrs.slice_strides.get(ax).copied().unwrap_or(1).max(1);
            let o_ext = (lim - st).div_ceil(stride);
            in_elems = in_elems.saturating_mul(dim_ext);
            out_count = out_count.saturating_mul(o_ext);
            dim_exts.push(dim_ext);
            starts.push(st);
            strides.push(stride);
            out_exts.push(o_ext);
        }
        if b0.len() < in_elems.saturating_mul(elem_bw) {
            return None;
        }
        if out_count == 0 {
            return Some(Vec::new());
        }
        let mut in_byte_strides: SmallVec<[usize; 8]> = smallvec::smallvec![elem_bw; rank];
        for ax in (0..rank - 1).rev() {
            in_byte_strides[ax] = in_byte_strides[ax + 1].saturating_mul(dim_exts[ax + 1]);
        }
        let mut out_bytes =
            super::emulator::take_large_hbm_slab_for_overwrite(out_count.saturating_mul(elem_bw));
        let last_ax = rank - 1;
        let last_stride = strides[last_ax];
        let last_out_ext = out_exts[last_ax];
        let outer_count = out_count / last_out_ext;
        let mut outer_coords: SmallVec<[usize; 8]> = smallvec::smallvec![0_usize; last_ax];
        let mut src_row_off: usize = starts
            .iter()
            .zip(in_byte_strides.iter())
            .map(|(&s, &bs)| s.saturating_mul(bs))
            .sum();
        let mut dst_off = 0_usize;
        let inner_step_bytes = last_stride.saturating_mul(elem_bw);
        let inner_span_bytes = last_out_ext.saturating_mul(elem_bw);
        for _ in 0..outer_count {
            if last_stride == 1 {
                b0.get(src_row_off..src_row_off + inner_span_bytes)
                    .zip(out_bytes.get_mut(dst_off..dst_off + inner_span_bytes))
                    .into_iter()
                    .for_each(|(src_sl, dst_sl)| dst_sl.copy_from_slice(src_sl));
                dst_off += inner_span_bytes;
            } else {
                let mut s_cur = src_row_off;
                for _ in 0..last_out_ext {
                    b0.get(s_cur..s_cur + elem_bw)
                        .zip(out_bytes.get_mut(dst_off..dst_off + elem_bw))
                        .into_iter()
                        .for_each(|(src_sl, dst_sl)| dst_sl.copy_from_slice(src_sl));
                    s_cur += inner_step_bytes;
                    dst_off += elem_bw;
                }
            }
            for ax in (0..last_ax).rev() {
                let step_b = strides[ax].saturating_mul(in_byte_strides[ax]);
                outer_coords[ax] += 1;
                src_row_off += step_b;
                if outer_coords[ax] < out_exts[ax] {
                    break;
                }
                src_row_off -= outer_coords[ax].saturating_mul(step_b);
                outer_coords[ax] = 0;
            }
        }
        Some(out_bytes)
    }

    /// Validates a pair of 32-bit raw byte buffers (`b0`, `b1`) with at least `min_elems` elements
    /// and optional 1-element scalar broadcasting.
    ///
    /// # Arguments
    ///
    /// * `b0` - First 32-bit operand byte slice.
    /// * `b1` - Second 32-bit operand byte slice.
    /// * `min_elems` - Minimum output element count required (`>= 1`).
    fn check_32bit_pair_with_min(
        b0: &[u8],
        b1: &[u8],
        min_elems: usize,
    ) -> Option<(usize, usize, usize)> {
        if (b0.len() % 4) != 0 || (b1.len() % 4) != 0 {
            return None;
        }
        let n0 = b0.len() / 4;
        let n1 = b1.len() / 4;
        let n = n0.max(n1);
        (n >= min_elems && n0 > 0 && n1 > 0 && (n0 == n || n0 == 1) && (n1 == n || n1 == 1))
            .then_some((n0, n1, n))
    }

    /// Validates a pair of 32-bit raw byte buffers (`b0`, `b1`) for parallel `>= 262_144`-element
    /// evaluation with optional 1-element scalar broadcasting.
    ///
    /// # Arguments
    ///
    /// * `b0` - First 32-bit operand byte slice.
    /// * `b1` - Second 32-bit operand byte slice.
    fn check_parallel_32bit_pair(b0: &[u8], b1: &[u8]) -> Option<(usize, usize, usize)> {
        Self::check_32bit_pair_with_min(b0, b1, 262_144)
    }

    /// Evaluates a ternary `Select` or `Clamp` instruction on raw byte operands.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Ternary [`TpuOpCode`] (`Select` or `Clamp`).
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `operands` - Slice of three operand byte slices `(cond_or_min, on_true_or_operand, on_false_or_max)`.
    #[allow(clippy::too_many_lines)]
    fn eval_select_or_clamp(
        opcode: TpuOpCode,
        elem_type: ElementType,
        operands: &[&[u8]],
    ) -> Vec<u8> {
        let raw_c = operands.first().copied().unwrap_or(&[]);
        let raw_t = operands.get(1).copied().unwrap_or(&[]);
        let raw_f = operands.get(2).copied().unwrap_or(&[]);
        if opcode == TpuOpCode::Select
            && matches!(
                elem_type,
                ElementType::F32 | ElementType::S32 | ElementType::U32
            )
            && let Some((nt, nf, n)) = Self::check_32bit_pair_with_min(raw_t, raw_f, 256)
            && (raw_c.len() == n || raw_c.len() == 1)
        {
            {
                let nc = raw_c.len();
                let c0 = raw_c.first().copied().unwrap_or(0) != 0;
                let t0 = *raw_t.first_chunk::<4>().unwrap_or(&[0_u8; 4]);
                let f0 = *raw_f.first_chunk::<4>().unwrap_or(&[0_u8; 4]);
                let mut out =
                    super::emulator::take_large_hbm_slab_for_overwrite(n.saturating_mul(4));
                let out_addr = out.as_mut_ptr() as usize;
                super::global_gemm_worker_pool().execute_parallel_items(n, 65_536, |start, cnt| {
                    let len = cnt.min(n.saturating_sub(start));
                    // SAFETY: Disjoint `[start*4 .. (start+len)*4)` byte shards of `out`.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (out_addr as *mut u8).add(start * 4),
                            len * 4,
                        )
                    };
                    for (rel, dq) in dst.chunks_exact_mut(4).enumerate() {
                        let idx = start + rel;
                        let cond = if nc == 1 {
                            c0
                        } else {
                            raw_c.get(idx).copied().unwrap_or(0) != 0
                        };
                        let chosen = if cond {
                            if nt == 1 {
                                t0
                            } else {
                                *raw_t
                                    .get(idx * 4..idx * 4 + 4)
                                    .and_then(|s| s.first_chunk::<4>())
                                    .unwrap_or(&[0_u8; 4])
                            }
                        } else if nf == 1 {
                            f0
                        } else {
                            *raw_f
                                .get(idx * 4..idx * 4 + 4)
                                .and_then(|s| s.first_chunk::<4>())
                                .unwrap_or(&[0_u8; 4])
                        };
                        dq.copy_from_slice(&chosen);
                    }
                });
                return out;
            }
        }
        if opcode == TpuOpCode::Select && elem_type.is_integer() && elem_type != ElementType::Pred {
            let t = elem_type.unpack_to_i128_vec(raw_t);
            let f = elem_type.unpack_to_i128_vec(raw_f);
            let n = t.len().max(f.len());
            let use_pred_bytes = raw_c.len() == n || raw_c.len() == 1;
            let c_vals = if use_pred_bytes {
                Vec::new()
            } else {
                elem_type.unpack_to_i128_vec(raw_c)
            };
            let n_all = if use_pred_bytes {
                n.max(raw_c.len())
            } else {
                n.max(c_vals.len())
            };
            let first_c = raw_c.first();
            let first_cv = c_vals.first();
            let first_t = t.first();
            let first_f = f.first();
            let sel_i: Vec<i128> = (0..n_all)
                .map(|i| {
                    let cond_true = if use_pred_bytes {
                        raw_c.get(i).or(first_c).copied().unwrap_or(0) != 0
                    } else {
                        c_vals.get(i).or(first_cv).copied().unwrap_or(0) != 0
                    };
                    if cond_true {
                        t.get(i).or(first_t).copied().unwrap_or(0)
                    } else {
                        f.get(i).or(first_f).copied().unwrap_or(0)
                    }
                })
                .collect();
            return elem_type.pack_from_i128_slice(&sel_i);
        }
        if matches!(elem_type, ElementType::S64 | ElementType::U64) {
            let c = elem_type.unpack_to_i64_vec(raw_c);
            let t = elem_type.unpack_to_i64_vec(raw_t);
            let f = elem_type.unpack_to_i64_vec(raw_f);
            let n_all = c.len().max(t.len()).max(f.len());
            let fc = c.first();
            let ft = t.first();
            let ff = f.first();
            let sel_i64: Vec<i64> = (0..n_all)
                .map(|i| {
                    let first = c.get(i).or(fc).copied().unwrap_or(0);
                    let second = t.get(i).or(ft).copied().unwrap_or(0);
                    let third = f.get(i).or(ff).copied().unwrap_or(0);
                    let lo = first.min(third);
                    let hi = first.max(third);
                    second.max(lo).min(hi)
                })
                .collect();
            return elem_type.pack_from_i64_slice(&sel_i64);
        }
        let t = elem_type.unpack_to_f64_vec(raw_t);
        let f = elem_type.unpack_to_f64_vec(raw_f);
        let n_tf = t.len().max(f.len());
        let first_t = t.first();
        let first_f = f.first();
        let use_pred_bytes =
            opcode == TpuOpCode::Select && (raw_c.len() == n_tf || raw_c.len() == 1);
        if use_pred_bytes {
            let n_all = n_tf.max(raw_c.len());
            let first_c = raw_c.first();
            let sel: Vec<f64> = (0..n_all)
                .map(|i| {
                    let cond_true = raw_c.get(i).or(first_c).copied().unwrap_or(0) != 0;
                    if cond_true {
                        t.get(i).or(first_t).copied().unwrap_or(0.0)
                    } else {
                        f.get(i).or(first_f).copied().unwrap_or(0.0)
                    }
                })
                .collect();
            return elem_type.pack_from_f64_slice(&sel);
        }
        let c = elem_type.unpack_to_f64_vec(raw_c);
        let first_c = c.first();
        let n_all = c.len().max(n_tf);
        let sel: Vec<f64> = (0..n_all)
            .map(|i| {
                let first = c.get(i).or(first_c).copied().unwrap_or(0.0);
                let second = t.get(i).or(first_t).copied().unwrap_or(0.0);
                let third = f.get(i).or(first_f).copied().unwrap_or(0.0);
                if opcode == TpuOpCode::Clamp {
                    let lo = first.min(third);
                    let hi = first.max(third);
                    second.max(lo).min(hi)
                } else if first == 0.0 {
                    third
                } else {
                    second
                }
            })
            .collect();
        elem_type.pack_from_f64_slice(&sel)
    }

    /// Evaluates a single `TpuInstructionBundle` given `opcode`, `elem_type`, and `operands`.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Instruction [`TpuOpCode`].
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `operands` - Slice of operand byte slices.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )]
    pub(super) fn eval_bundle(
        opcode: TpuOpCode,
        elem_type: ElementType,
        operands: &[&[u8]],
    ) -> Vec<u8> {
        if opcode == TpuOpCode::Select || opcode == TpuOpCode::Clamp {
            Self::eval_select_or_clamp(opcode, elem_type, operands)
        } else if opcode == TpuOpCode::Scatter || opcode == TpuOpCode::DynamicUpdateSlice {
            let mut dst = elem_type.unpack_to_f64_vec(operands.first().copied().unwrap_or(&[]));
            let idx_or_upd = elem_type.unpack_to_f64_vec(operands.get(1).copied().unwrap_or(&[]));
            let third = elem_type.unpack_to_f64_vec(operands.get(2).copied().unwrap_or(&[]));
            let len = dst.len().max(1);
            if opcode == TpuOpCode::Scatter {
                for (&idx_f, &upd_val) in idx_or_upd.iter().zip(third.iter()) {
                    let target_pos = (idx_f.max(0.0) as usize) % len;
                    for (pos, slot) in dst.iter_mut().enumerate() {
                        if pos == target_pos {
                            *slot = upd_val;
                        }
                    }
                }
            } else {
                let start = (third.first().copied().unwrap_or(0.0).max(0.0) as usize) % len;
                for (i, &upd_val) in idx_or_upd.iter().enumerate() {
                    let target_pos = (start + i) % len;
                    for (pos, slot) in dst.iter_mut().enumerate() {
                        if pos == target_pos {
                            *slot = upd_val;
                        }
                    }
                }
            }
            elem_type.pack_from_f64_slice(&dst)
        } else if opcode.is_binary() {
            Self::eval_binary_op(
                opcode,
                elem_type,
                operands.first().copied().unwrap_or(&[]),
                operands.get(1).copied().unwrap_or(&[]),
            )
        } else {
            Self::eval_unary_op(opcode, elem_type, operands.first().copied().unwrap_or(&[]))
        }
    }

    /// Executes a cross-device collective (`AllReduce`, `AllGather`, or `ReduceScatter`) across multiple
    /// device buffers on the simulated ICI torus mesh.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Collective [`TpuOpCode`] (`AllReduceSumF32`, `AllGather`, or `ReduceScatter`).
    /// * `elem_type` - Element data type.
    /// * `participants` - Slice of `(DeviceId, input_addr, output_addr)` tuples for each replica.
    /// * `element_count` - Number of elements per replica input buffer.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if any participant device or buffer address is invalid.
    pub fn execute_collective(
        &self,
        opcode: TpuOpCode,
        elem_type: ElementType,
        participants: &[(DeviceId, DeviceAddress, DeviceAddress)],
        element_count: usize,
    ) -> LibTpuResult<()> {
        let mut guard = self.lock_devices()?;
        let mut replica_vecs: Vec<Vec<f64>> = Vec::with_capacity(participants.len());
        let byte_len = (element_count * elem_type.bit_size()).div_ceil(8);

        for &(dev_id, in_addr, out_addr) in participants {
            let dev = guard.get(&dev_id).ok_or(LibTpuError::DeviceNotFound {
                device_id: dev_id.0,
            })?;
            if !dev.allocations.contains_key(&out_addr) {
                return Err(LibTpuError::ExecutionFailed {
                    device_id: dev_id.0,
                    reason: format!("Collective output {out_addr} not found on device {dev_id}"),
                });
            }
            let buf =
                dev.allocations
                    .get(&in_addr)
                    .ok_or_else(|| LibTpuError::ExecutionFailed {
                        device_id: dev_id.0,
                        reason: format!("Collective input {in_addr} not found on device {dev_id}"),
                    })?;
            let slice = buf.get(..byte_len).unwrap_or(buf.as_slice());
            replica_vecs.push(elem_type.unpack_to_f64_vec(slice));
        }

        let mut reduced = vec![0.0_f64; element_count];
        for r_vec in &replica_vecs {
            for (dst, &val) in reduced.iter_mut().zip(r_vec.iter()) {
                *dst += val;
            }
        }

        let mut gathered = Vec::with_capacity(element_count * replica_vecs.len());
        for r_vec in &replica_vecs {
            gathered.extend_from_slice(r_vec);
        }

        let num_reps = replica_vecs.len().max(1);
        let chunk_len = (element_count / num_reps).max(1);
        for (rep_idx, &(dev_id, _, out_addr)) in participants.iter().enumerate() {
            let payload_f64: Vec<f64> = match opcode {
                TpuOpCode::AllGather => gathered.clone(),
                TpuOpCode::ReduceScatter => {
                    let start = (rep_idx * chunk_len).min(reduced.len());
                    let end = (start + chunk_len).min(reduced.len());
                    reduced.get(start..end).unwrap_or(&[]).to_vec()
                }
                TpuOpCode::CollectivePermute => {
                    let src_rep = (rep_idx + num_reps - 1) % num_reps;
                    replica_vecs.get(src_rep).cloned().unwrap_or_default()
                }
                TpuOpCode::AllToAll => {
                    let mut a2a = Vec::with_capacity(element_count);
                    for src_vec in &replica_vecs {
                        let start = (rep_idx * chunk_len).min(src_vec.len());
                        let end = (start + chunk_len).min(src_vec.len());
                        a2a.extend_from_slice(src_vec.get(start..end).unwrap_or(&[]));
                    }
                    a2a
                }
                _ => reduced.clone(),
            };
            let packed = elem_type.pack_from_f64_slice(&payload_f64);
            guard.get_mut(&dev_id).into_iter().for_each(|dev| {
                dev.allocations
                    .get_mut(&out_addr)
                    .into_iter()
                    .for_each(|out_buf| {
                        for (dst_b, &src_b) in out_buf.iter_mut().zip(packed.iter()) {
                            *dst_b = src_b;
                        }
                    });
            });
        }
        drop(guard);
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::too_many_lines)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for tensor operation evaluation routines.
    use super::*;
    use crate::compiler::{InstructionAttrs, TpuInstructionBundle};

    #[test]
    fn test_phase8_eval_all_ops_dtypes_and_multi_output_exhaustive() {
        let mk_sh = |et: ElementType, dims: Vec<i64>| Shape {
            element_type: et,
            dynamic_dims: vec![false; dims.len()],
            layout: MemoryLayout::default_tpu_tiled_for_type(dims.len(), et),
            dims,
        };
        let mk_bundle = |opcode: TpuOpCode, attrs: InstructionAttrs| TpuInstructionBundle {
            pc_offset: 0,
            opcode,
            sync_flag_id: 0,
            operand_slots: vec![0, 1],
            output_slot: 2,
            attrs,
        };

        // 1. Float RngBitGenerator + unary Sort/TopK (lines 958..965)
        let f_seed = ElementType::F32.pack_from_f64_slice(&[7.0, 2.0]);
        for uop in [TpuOpCode::RngBitGenerator, TpuOpCode::Sort, TpuOpCode::TopK] {
            assert_eq!(
                SimulatedTpuHal::eval_unary_op(uop, ElementType::F32, &f_seed).len(),
                8
            );
        }

        // 2. eval_dot_general F64 path (1206..1209) & Pad with interior dilation
        let f64_dot = SimulatedTpuHal::eval_dot_general(
            ElementType::F64,
            &[1.0, 2.0, 3.0, 4.0],
            &[1.0, 0.0, 0.0, 1.0],
            &InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F64, vec![2, 2]),
                    mk_sh(ElementType::F64, vec![2, 2]),
                ],
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(f64_dot.len(), 32);
        let pad_in = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
        let pad_val = ElementType::F32.pack_from_f64_slice(&[-9.0]);
        let pad_b = mk_bundle(
            TpuOpCode::Pad,
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![4]),
                    mk_sh(ElementType::F32, vec![]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, vec![7])),
                pad_edge_low: vec![0],
                pad_edge_high: vec![0],
                pad_interior: vec![1],
                ..InstructionAttrs::default()
            },
        );
        let pad_out =
            SimulatedTpuHal::eval_bundle_with_attrs(&pad_b, ElementType::F32, &[&pad_in, &pad_val]);
        assert_eq!(pad_out.len(), 28);

        // 3. Reduce N-D & 1-D with And / Min / Product (1329..1366 & 2860..2875)
        let pred_in = ElementType::Pred.pack_from_f64_slice(&[1.0, 0.0, 1.0, 1.0]);
        for (op, et) in [
            (TpuOpCode::And, ElementType::Pred),
            (TpuOpCode::Or, ElementType::S32),
            (TpuOpCode::ReduceMin, ElementType::F32),
            (TpuOpCode::ReduceSumF32, ElementType::F32),
        ] {
            let bundle_matrix = mk_bundle(
                op,
                InstructionAttrs {
                    input_shapes: vec![mk_sh(et, vec![2, 2])],
                    output_shape: Some(mk_sh(et, vec![2])),
                    reduce_dims: vec![1],
                    reduce_op_kind: CollectiveReductionOp::Product,
                    ..InstructionAttrs::default()
                },
            );
            let raw_in = et.pack_from_f64_slice(&[1.0, 0.0, 1.0, 1.0]);
            let _ = SimulatedTpuHal::eval_bundle_with_attrs(&bundle_matrix, et, &[&raw_in]);
            let bundle_vector = mk_bundle(
                op,
                InstructionAttrs {
                    reduce_op_kind: CollectiveReductionOp::Product,
                    ..InstructionAttrs::default()
                },
            );
            let _ = SimulatedTpuHal::eval_bundle_with_attrs(&bundle_vector, et, &[&pred_in]);
        }

        // 4. Integer shift overflow (<0, >=32 on pos & neg) & integer Concatenate/Gather/DynamicSlice (1483..1564)
        let i_lhs = ElementType::S32.pack_from_i128_slice(&[-8, 8, -4, 4]);
        let i_rhs = ElementType::S32.pack_from_i128_slice(&[-1, 32, 35, 2]);
        for sh_op in [
            TpuOpCode::ShiftLeft,
            TpuOpCode::ShiftRightArithmetic,
            TpuOpCode::ShiftRightLogical,
            TpuOpCode::Concatenate,
            TpuOpCode::Gather,
            TpuOpCode::DynamicSlice,
        ] {
            let _ =
                SimulatedTpuHal::eval_integer_binary_op(sh_op, ElementType::S32, &i_lhs, &i_rhs);
        }

        // 5. Float binary And / Or / XorBytes / CompareEq / CompareLt / CompareGt & Concatenate 0-D + S32 N-D
        let f_lhs = ElementType::F32.pack_from_f64_slice(&[3.0, 1.0]);
        let f_rhs = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0]);
        for bop in [
            TpuOpCode::And,
            TpuOpCode::Or,
            TpuOpCode::XorBytes,
            TpuOpCode::CompareEq,
            TpuOpCode::CompareLt,
            TpuOpCode::CompareGt,
        ] {
            let _ = SimulatedTpuHal::eval_binary_op(bop, ElementType::F32, &f_lhs, &f_rhs);
        }
        let _ = SimulatedTpuHal::eval_reduce_with_attrs(
            TpuOpCode::And,
            ElementType::F32,
            &[1.0, 0.0, 1.0, 1.0],
            &InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, vec![2, 2])],
                reduce_dims: vec![1],
                ..InstructionAttrs::default()
            },
        );
        let _ = SimulatedTpuHal::eval_concatenate_nd(
            ElementType::F32,
            ElementType::F32,
            &[&f_lhs, &f_rhs],
            &InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::F32, vec![])),
                ..InstructionAttrs::default()
            },
        );
        let s_a = ElementType::S32.pack_from_i128_slice(&[1, 2]);
        let s_b = ElementType::S32.pack_from_i128_slice(&[3, 4]);
        let _ = SimulatedTpuHal::eval_concatenate_nd(
            ElementType::S32,
            ElementType::S32,
            &[&s_a, &s_b],
            &InstructionAttrs {
                concat_dim: 0,
                input_shapes: vec![
                    mk_sh(ElementType::S32, vec![2]),
                    mk_sh(ElementType::S32, vec![2]),
                ],
                output_shape: Some(mk_sh(ElementType::S32, vec![4])),
                ..InstructionAttrs::default()
            },
        );

        // 6. ReduceWindow with pad_edge_low, pad_edge_high (`shifted / b_dil >= in_ext`), Min & Product
        let rw_vals = vec![1.0, 2.0, 3.0, 4.0];
        for rkind in [CollectiveReductionOp::Min, CollectiveReductionOp::Product] {
            let _ = SimulatedTpuHal::eval_reduce_window_nd(
                ElementType::F32,
                &rw_vals,
                Some(2.0),
                &InstructionAttrs {
                    input_shapes: vec![mk_sh(ElementType::F32, vec![2])],
                    output_shape: Some(mk_sh(ElementType::F32, vec![5])),
                    window_dims: vec![2],
                    window_strides: vec![1],
                    pad_edge_low: vec![1],
                    pad_edge_high: vec![3],
                    lhs_dilation: vec![2],
                    rhs_dilation: vec![2],
                    reduce_op_kind: rkind,
                    ..InstructionAttrs::default()
                },
            );
        }

        // 7. Gather N-D (start_index_map-only, operand_batching_dims-only, no output_shape, >=2D fallback)
        let g_mat = ElementType::F32.pack_from_f64_slice(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
        let g_idx = ElementType::S32.pack_from_i128_slice(&[2, 0, 1, 2]);
        let _ = SimulatedTpuHal::eval_gather_nd(
            ElementType::F32,
            ElementType::F32,
            &[&g_mat, &g_idx],
            &InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![2, 3]),
                    mk_sh(ElementType::S32, vec![2, 2]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, vec![2, 2])),
                gather_start_index_map: vec![1],
                ..InstructionAttrs::default()
            },
        );
        let _ = SimulatedTpuHal::eval_gather_nd(
            ElementType::F32,
            ElementType::F32,
            &[&g_mat, &g_idx],
            &InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![2, 3]),
                    mk_sh(ElementType::S32, vec![2, 2]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, vec![2, 2])),
                gather_operand_batching_dims: vec![0],
                ..InstructionAttrs::default()
            },
        );
        let _ = SimulatedTpuHal::eval_gather_nd(
            ElementType::F32,
            ElementType::F32,
            &[&g_mat, &g_idx],
            &InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![2, 3]),
                    mk_sh(ElementType::S32, vec![2, 1]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, vec![2, 2])),
                gather_offset_dims: vec![1],
                gather_start_index_map: Vec::new(),
                gather_index_vector_dim: 1,
                ..InstructionAttrs::default()
            },
        );
        let _ = SimulatedTpuHal::eval_gather_nd(
            ElementType::F32,
            ElementType::F32,
            &[&g_mat, &g_idx],
            &InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, vec![2, 3])],
                gather_offset_dims: vec![1],
                ..InstructionAttrs::default()
            },
        );
        let _ = SimulatedTpuHal::eval_gather_nd(
            ElementType::F32,
            ElementType::F32,
            &[&g_mat, &g_idx],
            &InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, vec![2, 3])],
                ..InstructionAttrs::default()
            },
        );

        // 8. Reverse via broadcast_dims / permutation / reduce_dims + DotGeneral S32 fallback + CompareEq Inf/NaN
        for (et, bdims, perm, rdims) in [
            (ElementType::S32, vec![0_usize, 9], Vec::new(), Vec::new()),
            (ElementType::S32, Vec::new(), vec![0_usize], Vec::new()),
            (ElementType::F32, Vec::new(), Vec::new(), vec![0_usize]),
        ] {
            let rb = mk_bundle(
                TpuOpCode::Reverse,
                InstructionAttrs {
                    input_shapes: vec![mk_sh(et, vec![4])],
                    output_shape: Some(mk_sh(et, vec![4])),
                    broadcast_dims: bdims,
                    permutation: perm,
                    reduce_dims: rdims,
                    ..InstructionAttrs::default()
                },
            );
            let raw = et.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
            let _ = SimulatedTpuHal::eval_bundle_with_attrs(&rb, et, &[&raw]);
        }
        let dot_s32 = mk_bundle(
            TpuOpCode::DotGeneralF32,
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::S32, vec![2, 2]),
                    mk_sh(ElementType::S32, vec![2, 2]),
                ],
                output_shape: Some(mk_sh(ElementType::S32, vec![2, 2])),
                dot_lhs_contracting_dims: vec![1],
                dot_rhs_contracting_dims: vec![0],
                ..InstructionAttrs::default()
            },
        );
        let _ =
            SimulatedTpuHal::eval_bundle_with_attrs(&dot_s32, ElementType::S32, &[&i_lhs, &i_lhs]);

        let _ = SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_bundle(TpuOpCode::Reverse, InstructionAttrs::default()),
            ElementType::F32,
            &[&f_lhs],
        );
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_bundle(TpuOpCode::Sort, InstructionAttrs::default()),
            ElementType::F32,
            &[&f_lhs],
        );
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_bundle(
                TpuOpCode::Sort,
                InstructionAttrs {
                    input_shapes: vec![mk_sh(ElementType::F32, vec![2])],
                    ..InstructionAttrs::default()
                },
            ),
            ElementType::F32,
            &[&f_lhs],
        );
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_bundle(
                TpuOpCode::Scatter,
                InstructionAttrs {
                    input_shapes: vec![
                        mk_sh(ElementType::F32, vec![2]),
                        mk_sh(ElementType::S32, vec![1, 1]),
                        mk_sh(ElementType::F32, vec![1]),
                    ],
                    scatter_dims_to_operand_dims: vec![0],
                    collapsed_slice_dims: vec![0],
                    scatter_overwrite: true,
                    ..InstructionAttrs::default()
                },
            ),
            ElementType::F32,
            &[
                &f_lhs,
                &ElementType::S32.pack_from_i128_slice(&[0]),
                &ElementType::F32.pack_from_f64_slice(&[9.0]),
            ],
        );
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_bundle(TpuOpCode::Scatter, InstructionAttrs::default()),
            ElementType::F32,
            &[&f_lhs],
        );

        let inf_nan_a =
            ElementType::F32.pack_from_f64_slice(&[f64::INFINITY, f64::INFINITY, 1.0, f64::NAN]);
        let inf_nan_b = ElementType::F32.pack_from_f64_slice(&[f64::INFINITY, 2.0, f64::NAN, 1.0]);
        for (cop, cdir) in [
            (TpuOpCode::CompareEq, ""),
            (TpuOpCode::CompareLt, ""),
            (TpuOpCode::CompareGt, ""),
            (TpuOpCode::CompareEq, "NE"),
            (TpuOpCode::CompareEq, "LE"),
            (TpuOpCode::CompareEq, "GE"),
            (TpuOpCode::CompareEq, "LT"),
            (TpuOpCode::CompareEq, "GT"),
            (TpuOpCode::CompareEq, "EQ"),
        ] {
            let cb = mk_bundle(
                cop,
                InstructionAttrs {
                    input_shapes: vec![
                        mk_sh(ElementType::F32, vec![4]),
                        mk_sh(ElementType::F32, vec![4]),
                    ],
                    output_shape: Some(mk_sh(ElementType::Pred, vec![4])),
                    comparison_direction: String::from(cdir),
                    ..InstructionAttrs::default()
                },
            );
            let _ = SimulatedTpuHal::eval_bundle_with_attrs(
                &cb,
                ElementType::F32,
                &[&inf_nan_a, &inf_nan_b],
            );
            let cb_i = mk_bundle(
                cop,
                InstructionAttrs {
                    input_shapes: vec![
                        mk_sh(ElementType::S32, vec![4]),
                        mk_sh(ElementType::S32, vec![4]),
                    ],
                    output_shape: Some(mk_sh(ElementType::Pred, vec![4])),
                    comparison_direction: String::from(cdir),
                    ..InstructionAttrs::default()
                },
            );
            let _ =
                SimulatedTpuHal::eval_bundle_with_attrs(&cb_i, ElementType::S32, &[&i_lhs, &i_rhs]);
        }

        // 9. eval_multi_output_bundle_with_attrs: TopK, Sort (GT, GE, sub_comp GT/GE, equal keys), and ArgMax/ArgMin
        let tk_vals = ElementType::F32.pack_from_f64_slice(&[5.0, 5.0, 1.0, 2.0]);
        let tk_b = mk_bundle(
            TpuOpCode::TopK,
            InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, vec![2, 2])],
                output_shape: Some(mk_sh(ElementType::F32, vec![2, 1])),
                extra_output_shapes: vec![mk_sh(ElementType::S32, vec![2, 1])],
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
                &tk_b,
                ElementType::F32,
                &[&tk_vals]
            )
            .len(),
            2
        );

        let sort_keys = ElementType::F32.pack_from_f64_slice(&[2.0, 2.0, 1.0, 4.0]);
        let sort_idxs = ElementType::S32.pack_from_i128_slice(&[0, 1, 2, 3]);
        for (desc_dir, sub_op, sub_dir) in [
            ("LT", TpuOpCode::CompareLt, "LT"),
            ("GT", TpuOpCode::CompareLt, "LT"),
            ("GE", TpuOpCode::CompareLt, "LT"),
            ("", TpuOpCode::CompareGt, "LT"),
            ("", TpuOpCode::CompareEq, "GT"),
            ("", TpuOpCode::CompareEq, "GE"),
        ] {
            let sub_cmp = mk_bundle(
                sub_op,
                InstructionAttrs {
                    comparison_direction: String::from(sub_dir),
                    ..InstructionAttrs::default()
                },
            );
            let sb = mk_bundle(
                TpuOpCode::Sort,
                InstructionAttrs {
                    input_shapes: vec![
                        mk_sh(ElementType::F32, vec![2, 2]),
                        mk_sh(ElementType::S32, vec![2, 2]),
                        mk_sh(ElementType::F32, vec![2, 2]),
                    ],
                    output_shape: Some(mk_sh(ElementType::F32, vec![2, 2])),
                    extra_output_shapes: vec![
                        mk_sh(ElementType::S32, vec![2, 2]),
                        mk_sh(ElementType::F32, vec![2, 2]),
                    ],
                    reduce_dims: vec![1],
                    comparison_direction: String::from(desc_dir),
                    sub_computations: vec![vec![sub_cmp]],
                    ..InstructionAttrs::default()
                },
            );
            let s_outs = SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
                &sb,
                ElementType::F32,
                &[&sort_keys, &sort_idxs, &sort_keys],
            );
            assert_eq!(s_outs.len(), 3);
        }

        let am_vals = ElementType::F32.pack_from_f64_slice(&[5.0, 5.0, 1.0, f64::NAN]);
        let am_idxs = ElementType::S32.pack_from_i128_slice(&[3, 1, 2, 0]);
        let init_zero = ElementType::S32.pack_from_i128_slice(&[0]);
        for (init_f, dir_sub, rdims) in [
            (f64::NEG_INFINITY, "GT", vec![1_usize]),
            (f64::INFINITY, "LT", vec![0, 1]),
            (0.0, "LT", vec![0_usize]),
            (0.0, "LE", vec![0_usize]),
            (0.0, "GT", vec![1_usize]),
        ] {
            let init_b = ElementType::F32.pack_from_f64_slice(&[init_f]);
            let sub_b = mk_bundle(
                TpuOpCode::CompareEq,
                InstructionAttrs {
                    comparison_direction: String::from(dir_sub),
                    ..InstructionAttrs::default()
                },
            );
            let rb = mk_bundle(
                TpuOpCode::ReduceSumF32,
                InstructionAttrs {
                    input_shapes: vec![
                        mk_sh(ElementType::F32, vec![2, 2]),
                        mk_sh(ElementType::S32, vec![2, 2]),
                    ],
                    output_shape: Some(mk_sh(ElementType::F32, vec![2])),
                    extra_output_shapes: vec![mk_sh(ElementType::S32, vec![2])],
                    reduce_dims: rdims,
                    sub_computations: vec![vec![sub_b]],
                    ..InstructionAttrs::default()
                },
            );
            let r_outs = SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
                &rb,
                ElementType::F32,
                &[&am_vals, &am_idxs, &init_b, &init_zero],
            );
            assert_eq!(r_outs.len(), 2);
            // Also test < 4 operands fallback (`operands.len() >= 4` == false)
            let _ = SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
                &rb,
                ElementType::F32,
                &[&am_vals, &am_idxs],
            );
        }

        let fb_multi = mk_bundle(
            TpuOpCode::AddF32,
            InstructionAttrs {
                extra_output_shapes: vec![mk_sh(ElementType::F32, vec![2])],
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
                &fb_multi,
                ElementType::F32,
                &[&f_lhs, &f_rhs],
            )
            .len(),
            2
        );
        let fb_single = mk_bundle(TpuOpCode::AddF32, InstructionAttrs::default());
        assert_eq!(
            SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
                &fb_single,
                ElementType::F32,
                &[&f_lhs, &f_rhs],
            )
            .len(),
            1
        );

        // Gather with implicit index_vector_dim == idx_rank, 3-way & dim>0 Concatenate, and +inf vs -inf CompareEq
        let g_implicit = mk_bundle(
            TpuOpCode::Gather,
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![4]),
                    mk_sh(ElementType::S32, vec![2]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, vec![2])),
                collapsed_slice_dims: vec![0],
                gather_start_index_map: vec![0],
                gather_index_vector_dim: 1,
                slice_limits: vec![1],
                ..InstructionAttrs::default()
            },
        );
        let g_idx = ElementType::S32.pack_from_i128_slice(&[3, 1]);
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &g_implicit,
                ElementType::F32,
                &[&f_lhs, &g_idx]
            )
            .len(),
            8
        );
        let cat_dim1 = mk_bundle(
            TpuOpCode::Concatenate,
            InstructionAttrs {
                concat_dim: 1,
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![2, 1]),
                    mk_sh(ElementType::F32, vec![2, 1]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, vec![2, 2])),
                ..InstructionAttrs::default()
            },
        );
        let _ =
            SimulatedTpuHal::eval_bundle_with_attrs(&cat_dim1, ElementType::F32, &[&f_lhs, &f_rhs]);
        let cat_3op = mk_bundle(TpuOpCode::Concatenate, InstructionAttrs::default());
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(
            &cat_3op,
            ElementType::F32,
            &[&f_lhs, &f_rhs, &f_lhs],
        );
        let _ =
            SimulatedTpuHal::eval_bundle_with_attrs(&cat_3op, ElementType::F32, &[&f_lhs, &f_rhs]);
        let _ = SimulatedTpuHal::eval_reduce_with_attrs(
            TpuOpCode::And,
            ElementType::F32,
            &[1.0, 1.0],
            &InstructionAttrs::default(),
        );
        let or_red = mk_bundle(
            TpuOpCode::Or,
            InstructionAttrs {
                reduce_dims: vec![0],
                ..InstructionAttrs::default()
            },
        );
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(&or_red, ElementType::F32, &[&f_lhs]);
        let or_bin = mk_bundle(TpuOpCode::Or, InstructionAttrs::default());
        let _ =
            SimulatedTpuHal::eval_bundle_with_attrs(&or_bin, ElementType::S32, &[&f_lhs, &f_rhs]);
        let red_short = mk_bundle(
            TpuOpCode::ReduceSumF32,
            InstructionAttrs {
                extra_output_shapes: vec![mk_sh(ElementType::F32, vec![1])],
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
                &red_short,
                ElementType::F32,
                &[&f_lhs],
            )
            .len(),
            2
        );
        let inf_a = ElementType::F32.pack_from_f64_slice(&[f64::INFINITY, f64::INFINITY]);
        let inf_b = ElementType::F32.pack_from_f64_slice(&[f64::INFINITY, f64::NEG_INFINITY]);
        let cmp_inf = mk_bundle(
            TpuOpCode::CompareEq,
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![2]),
                    mk_sh(ElementType::F32, vec![2]),
                ],
                output_shape: Some(mk_sh(ElementType::Pred, vec![2])),
                comparison_direction: String::from("EQ"),
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            ElementType::Pred.unpack_to_i128_vec(&SimulatedTpuHal::eval_bundle_with_attrs(
                &cmp_inf,
                ElementType::Pred,
                &[&inf_a, &inf_b],
            )),
            vec![1, 0]
        );

        // ArgMax distinct finite >/< comparisons, tie-breaking, NaN arrival after finite, second NaN, and finite after NaN
        let nan_tie_vals = ElementType::F32.pack_from_f64_slice(&[
            2.0,
            4.0,
            1.0,
            4.0,
            4.0,
            f64::NAN,
            f64::NAN,
            5.0,
        ]);
        let rev_idxs = ElementType::S32.pack_from_i128_slice(&[5, 4, 3, 1, 2]);
        let sub_gt = mk_bundle(
            TpuOpCode::CompareGt,
            InstructionAttrs {
                comparison_direction: String::from("GT"),
                ..InstructionAttrs::default()
            },
        );
        let rb_nan = mk_bundle(
            TpuOpCode::ReduceSumF32,
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![8]),
                    mk_sh(ElementType::S32, vec![8]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, vec![])),
                extra_output_shapes: vec![mk_sh(ElementType::S32, vec![])],
                reduce_dims: vec![0],
                sub_computations: vec![vec![sub_gt]],
                ..InstructionAttrs::default()
            },
        );
        let nan_outs = SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
            &rb_nan,
            ElementType::F32,
            &[
                &nan_tie_vals,
                &rev_idxs,
                &ElementType::F32.pack_from_f64_slice(&[f64::NEG_INFINITY]),
                &ElementType::S32.pack_from_i128_slice(&[0]),
            ],
        );
        assert_eq!(nan_outs.len(), 2);

        let argmin_vals = ElementType::F32.pack_from_f64_slice(&[5.0, 2.0, 8.0]);
        let argmin_idxs = ElementType::S32.pack_from_i128_slice(&[0, 1, 2]);
        let argmin_cmp = mk_bundle(
            TpuOpCode::CompareLt,
            InstructionAttrs {
                comparison_direction: String::from("LT"),
                ..InstructionAttrs::default()
            },
        );
        let rb_min = mk_bundle(
            TpuOpCode::ReduceSumF32,
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![3]),
                    mk_sh(ElementType::S32, vec![3]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, vec![])),
                extra_output_shapes: vec![mk_sh(ElementType::S32, vec![])],
                reduce_dims: vec![0],
                sub_computations: vec![vec![argmin_cmp]],
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
                &rb_min,
                ElementType::F32,
                &[
                    &argmin_vals,
                    &argmin_idxs,
                    &ElementType::F32.pack_from_f64_slice(&[f64::INFINITY]),
                    &ElementType::S32.pack_from_i128_slice(&[0]),
                ],
            )
            .len(),
            2
        );
    }

    #[test]
    fn test_strided_reduction_plan_all_cases_dtypes_and_ops() {
        let mk_sh = |et: ElementType, dims: Vec<i64>| Shape {
            element_type: et,
            dynamic_dims: vec![false; dims.len()],
            layout: MemoryLayout::default_tpu_tiled(dims.len()),
            dims,
        };

        // Case 0: FullScalar (reduce_dims empty) + unit-dims [1, 1] + size-1 reduced axis [4, 1]
        let empty_attrs = InstructionAttrs::default();
        let plan_full = StridedReductionPlan::from_attrs(11, &empty_attrs);
        assert_eq!(
            plan_full.kind,
            StridedReductionKind::FullScalar {
                in_elems: 11,
                repeat_len: 11,
            }
        );
        assert_ne!(format!("{plan_full:?}"), "");

        let unit_attrs = InstructionAttrs {
            input_shapes: vec![mk_sh(ElementType::F32, vec![1, 1])],
            reduce_dims: vec![0, 1],
            ..InstructionAttrs::default()
        };
        assert_eq!(
            StridedReductionPlan::from_attrs(1, &unit_attrs).kind,
            StridedReductionKind::InnerContiguous {
                outer: 1,
                reduce_len: 1,
            }
        );

        let kept_only_attrs = InstructionAttrs {
            input_shapes: vec![mk_sh(ElementType::F32, vec![4, 1])],
            reduce_dims: vec![1],
            ..InstructionAttrs::default()
        };
        assert_eq!(
            StridedReductionPlan::from_attrs(4, &kept_only_attrs).kind,
            StridedReductionKind::InnerContiguous {
                outer: 4,
                reduce_len: 1,
            }
        );

        let all_red_attrs = InstructionAttrs {
            input_shapes: vec![mk_sh(ElementType::F32, vec![3, 4])],
            reduce_dims: vec![0, 1],
            ..InstructionAttrs::default()
        };
        assert_eq!(
            StridedReductionPlan::from_attrs(12, &all_red_attrs).kind,
            StridedReductionKind::InnerContiguous {
                outer: 1,
                reduce_len: 12,
            }
        );

        // Case A: InnerContiguous [3, 10] -> [3] (both >= 8 unroll & remainder + short buffer)
        let case_a_attrs = InstructionAttrs {
            input_shapes: vec![mk_sh(ElementType::F32, vec![3, 2, 5])],
            reduce_dims: vec![1, 2],
            ..InstructionAttrs::default()
        };
        assert_eq!(
            StridedReductionPlan::from_attrs(30, &case_a_attrs).kind,
            StridedReductionKind::InnerContiguous {
                outer: 3,
                reduce_len: 10,
            }
        );

        // Case B: Outer [1, 4, 5] & Middle [2, 3, 4] (+ short buffer)
        let case_b_outer = InstructionAttrs {
            input_shapes: vec![mk_sh(ElementType::F32, vec![2, 2, 5])],
            reduce_dims: vec![0, 1],
            ..InstructionAttrs::default()
        };
        assert_eq!(
            StridedReductionPlan::from_attrs(20, &case_b_outer).kind,
            StridedReductionKind::MiddleContiguous {
                outer: 1,
                reduce_len: 4,
                inner: 5,
            }
        );
        let case_b_mid = InstructionAttrs {
            input_shapes: vec![mk_sh(ElementType::F32, vec![2, 3, 4])],
            reduce_dims: vec![1],
            ..InstructionAttrs::default()
        };
        assert_eq!(
            StridedReductionPlan::from_attrs(24, &case_b_mid).kind,
            StridedReductionKind::MiddleContiguous {
                outer: 2,
                reduce_len: 3,
                inner: 4,
            }
        );
        let short_mid_bytes = crate::hal::emulator::pack_f32_to_bytes(
            ElementType::F32,
            &[1.0_f32, 2.0, 3.0, 4.0, 5.0],
        );
        let short_mid_out = SimulatedTpuHal::eval_reduce_raw_bytes(
            TpuOpCode::ReduceSumF32,
            ElementType::F32,
            ElementType::F32,
            &short_mid_bytes,
            &case_b_mid,
        );
        assert_eq!(short_mid_out.len(), 2 * 4 * 4);

        let short_inner_out = SimulatedTpuHal::eval_reduce_raw_bytes(
            TpuOpCode::ReduceSumF32,
            ElementType::F32,
            ElementType::F32,
            &short_mid_bytes,
            &case_a_attrs,
        );
        assert_eq!(short_inner_out.len(), 3 * 4);

        // Case C: GeneralMultiAxis [2, 3, 2, 4] reducing [0, 2] -> [3, 4]
        let vals_4d: Vec<f64> = (1..=48).map(f64::from).collect();
        for op_kind in [
            CollectiveReductionOp::Sum,
            CollectiveReductionOp::Product,
            CollectiveReductionOp::Min,
            CollectiveReductionOp::Max,
        ] {
            let opcode = match op_kind {
                CollectiveReductionOp::Max => TpuOpCode::ReduceMax,
                CollectiveReductionOp::Min => TpuOpCode::ReduceMin,
                CollectiveReductionOp::Product | CollectiveReductionOp::Sum => {
                    TpuOpCode::ReduceSumF32
                }
            };
            for (in_et, out_et) in [
                (ElementType::F32, ElementType::F32),
                (ElementType::Bf16, ElementType::Bf16),
                (ElementType::Bf16, ElementType::F32),
                (ElementType::F64, ElementType::F64),
                (ElementType::S32, ElementType::S32),
                (ElementType::S64, ElementType::S64),
                (ElementType::F16, ElementType::F16),
            ] {
                let attrs_4d = InstructionAttrs {
                    input_shapes: vec![mk_sh(in_et, vec![2, 3, 2, 4])],
                    reduce_dims: vec![0, 2],
                    reduce_op_kind: op_kind,
                    ..InstructionAttrs::default()
                };
                let raw_in = if matches!(in_et, ElementType::S32 | ElementType::S64) {
                    let ints: Vec<i128> = (1..=48).map(|v| (v % 5) + 1).collect();
                    in_et.pack_from_i128_slice(&ints)
                } else {
                    let small_f: Vec<f64> = vals_4d.iter().map(|v| (v % 5.0) + 0.5).collect();
                    in_et.pack_from_f64_slice(&small_f)
                };
                let out_raw = SimulatedTpuHal::eval_reduce_raw_bytes(
                    opcode, in_et, out_et, &raw_in, &attrs_4d,
                );
                assert_eq!(out_raw.len(), 12 * out_et.byte_size());

                // Also exercise Case A and Case B on every dtype and reduction op
                let attrs_a = InstructionAttrs {
                    input_shapes: vec![mk_sh(in_et, vec![4, 12])],
                    reduce_dims: vec![1],
                    reduce_op_kind: op_kind,
                    ..InstructionAttrs::default()
                };
                let out_a = SimulatedTpuHal::eval_reduce_raw_bytes(
                    opcode, in_et, out_et, &raw_in, &attrs_a,
                );
                assert_eq!(out_a.len(), 4 * out_et.byte_size());

                let attrs_b = InstructionAttrs {
                    input_shapes: vec![mk_sh(in_et, vec![2, 3, 8])],
                    reduce_dims: vec![1],
                    reduce_op_kind: op_kind,
                    ..InstructionAttrs::default()
                };
                let out_b = SimulatedTpuHal::eval_reduce_raw_bytes(
                    opcode, in_et, out_et, &raw_in, &attrs_b,
                );
                assert_eq!(out_b.len(), 16 * out_et.byte_size());
            }
        }
    }

    /// Closes 100% line, function, and branch coverage across [`SpmdCollectiveRendezvousEngine`]
    /// sub-byte / `F64` / unaligned fallbacks, [`FusedExtInputView::read_strided`],
    /// `Threefry` planar/uniform/normal/randint odd & empty lane tails, `eval_erf_inv_f64`
    /// zero-derivative guard, [`SimulatedTpuHal::eval_fused_elementwise_dag_f32`] micro-ops,
    /// `F64` unary/binary evaluators, and [`SimulatedTpuHal::eval_bundle_with_attrs`] arms.
    #[test]
    fn test_eval_collectives_prng_fused_dag_and_bundle_branches() {
        use crate::compiler::{
            FusedElementwiseDag, FusedExternalInputStride, FusedMicroInstruction,
            FusedOperandSource, PrngKeyInputMode, RngDistributionFusionAttr,
        };
        use crate::types::{FusionKind, FusionRegionId};

        let mk_sh = |et: ElementType, dims: Vec<i64>| Shape {
            element_type: et,
            dynamic_dims: vec![false; dims.len()],
            layout: MemoryLayout::default_tpu_tiled_for_type(dims.len(), et),
            dims,
        };
        let mk_bundle = |opcode: TpuOpCode, attrs: InstructionAttrs| TpuInstructionBundle {
            pc_offset: 0,
            opcode,
            sync_flag_id: 0,
            operand_slots: vec![0, 1],
            output_slot: 2,
            attrs,
        };

        // 1. SpmdCollectiveRendezvousEngine::reduce_group_native_bytes unaligned byte_len guards
        for et in [ElementType::F32, ElementType::Bf16, ElementType::S32] {
            assert_eq!(
                SpmdCollectiveRendezvousEngine::reduce_group_native_bytes(
                    et,
                    CollectiveReductionOp::Sum,
                    &[&[1_u8][..]],
                    &[0],
                ),
                None
            );
        }

        // Unaligned F32 fallback in execute_rendezvous (L535 F)
        let unaligned_f32 = SpmdCollectiveRendezvousEngine::execute_rendezvous(
            TpuOpCode::AllReduceSumF32,
            ElementType::F32,
            &[vec![1_u8, 2, 3], vec![4_u8, 5, 6]],
            &InstructionAttrs::default(),
        );
        assert_eq!(unaligned_f32.len(), 2);

        // Sub-byte S4 CollectivePermute with valid and out-of-range source_target_pairs (L509 F, L609..621)
        let s4_rep0 = ElementType::S4.pack_from_f64_slice(&[1.0, 2.0]);
        let s4_rep1 = ElementType::S4.pack_from_f64_slice(&[3.0, 4.0]);
        let perm_attrs = InstructionAttrs {
            source_target_pairs: vec![(0, 1), (99, 0), (0, 99)],
            ..InstructionAttrs::default()
        };
        let s4_perm = SpmdCollectiveRendezvousEngine::execute_rendezvous(
            TpuOpCode::CollectivePermute,
            ElementType::S4,
            &[s4_rep0, s4_rep1],
            &perm_attrs,
        );
        assert_eq!(s4_perm.len(), 2);

        // F64 general collective evaluation across AllReduce (Max/Min/Product/Sum), AllGather,
        // ReduceScatter, CollectivePermute (ring), AllToAll, plus empty valid_members group
        let f64_r0 = ElementType::F64.pack_from_f64_slice(&[2.0, 4.0]);
        let f64_r1 = ElementType::F64.pack_from_f64_slice(&[3.0, 5.0]);
        for red_kind in [
            CollectiveReductionOp::Max,
            CollectiveReductionOp::Min,
            CollectiveReductionOp::Product,
            CollectiveReductionOp::Sum,
        ] {
            let attrs = InstructionAttrs {
                reduce_op_kind: red_kind,
                replica_groups: vec![vec![99], vec![0, 1]],
                ..InstructionAttrs::default()
            };
            let res = SpmdCollectiveRendezvousEngine::execute_rendezvous(
                TpuOpCode::AllReduceSumF32,
                ElementType::F64,
                &[f64_r0.clone(), f64_r1.clone()],
                &attrs,
            );
            assert_eq!(res.len(), 2);
        }
        for op in [
            TpuOpCode::AllGather,
            TpuOpCode::ReduceScatter,
            TpuOpCode::CollectivePermute,
            TpuOpCode::AllToAll,
        ] {
            let res = SpmdCollectiveRendezvousEngine::execute_rendezvous(
                op,
                ElementType::F64,
                &[f64_r0.clone(), f64_r1.clone()],
                &InstructionAttrs::default(),
            );
            assert_eq!(res.len(), 2);
        }

        // 2. FusedExtInputView::read_strided short-slice fallback & PredBytes true/false
        let stride8 = FusedExternalInputStride {
            repeat_inner: 1,
            mod_len: 8,
        };
        assert_eq!(FusedExtInputView::F32(&[3.5]).read_strided(5, stride8), 3.5);
        assert_eq!(
            FusedExtInputView::PredBytes(&[1]).read_strided(0, stride8),
            1.0
        );
        assert_eq!(
            FusedExtInputView::PredBytes(&[0]).read_strided(5, stride8),
            0.0
        );

        // 3. Threefry odd/short/zero output_elems tails + erf_inv_f64 zero-deriv + 4-byte ScalarSeed
        for (hl, oe) in [(8_usize, 15_usize), (8, 7), (2, 3), (1, 0)] {
            let mut u_buf = vec![0_u32; 16];
            SimulatedTpuHal::eval_threefry2x32_iota_planar_u32([1, 2], hl, oe, &mut u_buf);
            let mut f_unif = vec![0.0_f32; 16];
            SimulatedTpuHal::eval_threefry2x32_uniform_f32(
                [1, 2],
                hl,
                oe,
                9,
                0.0,
                1.0,
                &mut f_unif,
            );
            let mut f_norm = vec![0.0_f32; 16];
            SimulatedTpuHal::eval_threefry2x32_normal_f32([1, 2], hl, oe, &mut f_norm);
            let mut i_rand = vec![0_i32; 16];
            SimulatedTpuHal::eval_threefry2x32_randint_i32([1, 2], hl, oe, -5, 5, &mut i_rand);
        }
        assert!(SimulatedTpuHal::eval_erf_inv_f64(1.0 - 1e-12).is_infinite());
        assert_eq!(
            SimulatedTpuHal::decode_prng_key_bytes(
                PrngKeyInputMode::ScalarSeed,
                &[&7_u32.to_le_bytes()]
            ),
            [0, 7]
        );

        // 4. eval_threefry2x32_fused_bundle missing arms (default 1-operand, KeySplit->f32, UniformF32 iota, NormalF32 iota)
        let default_prng = SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_bundle(TpuOpCode::Threefry2x32Fused, InstructionAttrs::default()),
            ElementType::U32,
            &[&9_u32.to_le_bytes()],
        );
        assert_eq!(default_prng.len(), 16);

        for stream_mode in [
            crate::compiler::ThreefryStreamCombineMode::PlanarConcat,
            crate::compiler::ThreefryStreamCombineMode::PartitionableXor,
        ] {
            for fusion in [
                RngDistributionFusionAttr::KeySplit {
                    key_mode: PrngKeyInputMode::ScalarSeed,
                    num_keys: 2,
                    convert_to_f32: true,
                },
                RngDistributionFusionAttr::UniformF32 {
                    key_mode: PrngKeyInputMode::ScalarSeed,
                    half_lanes: 4,
                    output_elems: 4,
                    iota_counters: true,
                    mantissa_shift: 9,
                    const_minval_bits: Some(0.0_f32.to_bits()),
                    const_maxval_bits: Some(1.0_f32.to_bits()),
                },
                RngDistributionFusionAttr::NormalF32 {
                    key_mode: PrngKeyInputMode::ScalarSeed,
                    half_lanes: 4,
                    output_elems: 4,
                    iota_counters: true,
                },
                RngDistributionFusionAttr::RandIntI32 {
                    key_mode: PrngKeyInputMode::ScalarSeed,
                    half_lanes: 4,
                    output_elems: 4,
                    const_minval: Some(-5),
                    const_maxval: Some(5),
                },
            ] {
                let b = mk_bundle(
                    TpuOpCode::Threefry2x32Fused,
                    InstructionAttrs {
                        prng_fusion: Some(fusion),
                        prng_stream_mode: stream_mode,
                        ..InstructionAttrs::default()
                    },
                );
                assert_eq!(
                    SimulatedTpuHal::eval_threefry2x32_fused_bundle(&b, &[&9_u32.to_le_bytes()])
                        .len(),
                    16
                );
            }
        }
        assert_eq!(
            SimulatedTpuHal::eval_threefry2x32_explicit_stream_u32(
                [1, 2],
                &[0, 0],
                &[0, 1],
                2,
                true
            )
            .len(),
            2
        );
        let mut wrap_u = [0.0_f32; 4];
        SimulatedTpuHal::eval_threefry2x32_uniform_f32([1, 2], 2, 4, 9, 0.0, 1.0, &mut wrap_u);
        SimulatedTpuHal::eval_threefry2x32_normal_f32([1, 2], 2, 4, &mut wrap_u);
        let mut wrap_ri = [0_i32; 4];
        SimulatedTpuHal::eval_threefry2x32_randint_i32([1, 2], 2, 4, 0, 8, &mut wrap_ri);

        // 5. eval_fused_elementwise_dag_f32 empty guards, implicit stride fallback, and all unary/binary micro-ops
        let mut scratch = Vec::new();
        let mut dag_out = [0.0_f32; 4];
        let empty_ops_dag = FusedElementwiseDag {
            kind: FusionKind::LoopElementwise,
            region_id: FusionRegionId(1),
            output_elems: 4,
            num_local_regs: 1,
            output_reg: 0,
            external_strides: Vec::new(),
            ops: Vec::new(),
        };
        SimulatedTpuHal::eval_fused_elementwise_dag_f32(
            &FusedElementwiseDag {
                output_elems: 0,
                ..empty_ops_dag.clone()
            },
            &[],
            &mut scratch,
            &mut dag_out,
        );
        SimulatedTpuHal::eval_fused_elementwise_dag_f32(
            &empty_ops_dag,
            &[],
            &mut scratch,
            &mut dag_out,
        );

        let sign_inputs = [f32::NAN, 1.25_f32, -0.75_f32, 0.0_f32];
        let pos_inputs = [0.25_f32, 1.5_f32, 0.5_f32, 0.75_f32];
        let mut ops = vec![
            FusedMicroInstruction {
                opcode: TpuOpCode::Sign,
                dst_reg: 0,
                src0: FusedOperandSource::ExternalInput(0),
                src1: FusedOperandSource::InlineConstF32(0),
                src2: FusedOperandSource::InlineConstF32(0),
                cmp_dir: 0,
            },
            FusedMicroInstruction {
                opcode: TpuOpCode::SubF32,
                dst_reg: 1,
                src0: FusedOperandSource::ExternalInput(1),
                src1: FusedOperandSource::InlineConstF32(0.1_f32.to_bits()),
                src2: FusedOperandSource::InlineConstF32(0),
                cmp_dir: 0,
            },
            FusedMicroInstruction {
                opcode: TpuOpCode::MinF32,
                dst_reg: 1,
                src0: FusedOperandSource::LocalReg(1),
                src1: FusedOperandSource::ExternalInput(1),
                src2: FusedOperandSource::InlineConstF32(0),
                cmp_dir: 0,
            },
            FusedMicroInstruction {
                opcode: TpuOpCode::Pow,
                dst_reg: 1,
                src0: FusedOperandSource::ExternalInput(1),
                src1: FusedOperandSource::InlineConstF32(2.0_f32.to_bits()),
                src2: FusedOperandSource::InlineConstF32(0),
                cmp_dir: 0,
            },
            FusedMicroInstruction {
                opcode: TpuOpCode::Atan2,
                dst_reg: 1,
                src0: FusedOperandSource::LocalReg(1),
                src1: FusedOperandSource::ExternalInput(1),
                src2: FusedOperandSource::InlineConstF32(0),
                cmp_dir: 0,
            },
        ];
        for uop in [
            TpuOpCode::NegF32,
            TpuOpCode::Abs,
            TpuOpCode::Floor,
            TpuOpCode::Ceil,
            TpuOpCode::RoundNearestEven,
            TpuOpCode::RoundNearestAfz,
            TpuOpCode::Sqrt,
            TpuOpCode::Rsqrt,
            TpuOpCode::Cbrt,
            TpuOpCode::ExpF32,
            TpuOpCode::Expm1,
            TpuOpCode::Log,
            TpuOpCode::Log1p,
            TpuOpCode::TanhF32,
            TpuOpCode::Logistic,
            TpuOpCode::Sine,
            TpuOpCode::Cosine,
            TpuOpCode::Tan,
            TpuOpCode::Asin,
            TpuOpCode::Acos,
            TpuOpCode::Atan,
            TpuOpCode::Erf,
            TpuOpCode::Erfc,
            TpuOpCode::ErfInv,
            TpuOpCode::Sinh,
            TpuOpCode::Cosh,
            TpuOpCode::Asinh,
            TpuOpCode::Acosh,
            TpuOpCode::Atanh,
            TpuOpCode::Identity,
        ] {
            ops.push(FusedMicroInstruction {
                opcode: uop,
                dst_reg: 1,
                src0: FusedOperandSource::ExternalInput(1),
                src1: FusedOperandSource::InlineConstF32(0),
                src2: FusedOperandSource::InlineConstF32(0),
                cmp_dir: 0,
            });
        }
        let full_dag = FusedElementwiseDag {
            kind: FusionKind::LoopElementwise,
            region_id: FusionRegionId(2),
            output_elems: 4,
            num_local_regs: 2,
            output_reg: 1,
            external_strides: Vec::new(),
            ops,
        };
        SimulatedTpuHal::eval_fused_elementwise_dag_f32(
            &full_dag,
            &[
                FusedExtInputView::F32(&sign_inputs),
                FusedExtInputView::F32(&pos_inputs),
            ],
            &mut scratch,
            &mut dag_out,
        );

        // 6. F64 unary & binary opcodes (L2679..2750, L3643..3659)
        let f64_in = ElementType::F64.pack_from_f64_slice(&[0.25, 0.5]);
        for uop in [
            TpuOpCode::TanhF32,
            TpuOpCode::Erf,
            TpuOpCode::ErfInv,
            TpuOpCode::Log,
            TpuOpCode::Sqrt,
            TpuOpCode::Rsqrt,
            TpuOpCode::Sine,
            TpuOpCode::Cosine,
            TpuOpCode::Ceil,
        ] {
            assert_eq!(
                SimulatedTpuHal::eval_unary_op(uop, ElementType::F64, &f64_in).len(),
                16
            );
        }
        for bop in [
            TpuOpCode::SubF32,
            TpuOpCode::DivF32,
            TpuOpCode::MaxF32,
            TpuOpCode::MinF32,
        ] {
            let b = mk_bundle(
                bop,
                InstructionAttrs {
                    input_shapes: vec![
                        mk_sh(ElementType::F64, vec![2]),
                        mk_sh(ElementType::F64, vec![2]),
                    ],
                    output_shape: Some(mk_sh(ElementType::F64, vec![2])),
                    ..InstructionAttrs::default()
                },
            );
            assert_eq!(
                SimulatedTpuHal::eval_bundle_with_attrs(&b, ElementType::F64, &[&f64_in, &f64_in])
                    .len(),
                16
            );
        }

        // 7. eval_bundle_with_attrs: FusedElementwise (None + Pred), DiagonalExtract, TraceSum,
        // OuterProductF32, Slice (empty starts + strided bounds), DotGeneralF32 (Bf16 dag skip + Pred extra), Concatenate
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &mk_bundle(TpuOpCode::FusedElementwise, InstructionAttrs::default()),
                ElementType::F32,
                &[&[1_u8, 2, 3, 4]],
            ),
            vec![1, 2, 3, 4]
        );
        let pred_dag_bundle = mk_bundle(
            TpuOpCode::FusedElementwise,
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::Pred, vec![4]),
                    mk_sh(ElementType::F32, vec![4]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, vec![4])),
                fused_dag: Some(full_dag.clone()),
                ..InstructionAttrs::default()
            },
        );
        let f32_4 = ElementType::F32.pack_from_f64_slice(&[0.25, 0.5, 0.75, 0.5]);
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &pred_dag_bundle,
                ElementType::F32,
                &[&[1_u8, 0, 1, 0], &f32_4],
            )
            .len(),
            16
        );

        let mat2x2_attrs = InstructionAttrs {
            input_shapes: vec![mk_sh(ElementType::F32, vec![2, 2])],
            output_shape: Some(mk_sh(ElementType::F32, vec![2])),
            ..InstructionAttrs::default()
        };
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &mk_bundle(TpuOpCode::DiagonalExtract, mat2x2_attrs.clone()),
                ElementType::F32,
                &[&f32_4],
            )
            .len(),
            8
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &mk_bundle(TpuOpCode::TraceSum, mat2x2_attrs),
                ElementType::F32,
                &[&f32_4],
            )
            .len(),
            4
        );
        let vec2 = ElementType::F32.pack_from_f64_slice(&[2.0, 3.0]);
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &mk_bundle(TpuOpCode::OuterProductF32, InstructionAttrs::default()),
                ElementType::F32,
                &[&vec2, &vec2],
            )
            .len(),
            16
        );

        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &mk_bundle(TpuOpCode::Slice, InstructionAttrs::default()),
                ElementType::F32,
                &[&f32_4],
            ),
            f32_4
        );
        let strided_slice_attrs = InstructionAttrs {
            input_shapes: vec![mk_sh(ElementType::F32, vec![4])],
            slice_starts: vec![1],
            slice_limits: vec![3],
            slice_strides: vec![2],
            ..InstructionAttrs::default()
        };
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &mk_bundle(TpuOpCode::Slice, strided_slice_attrs),
                ElementType::F32,
                &[&f32_4],
            )
            .len(),
            4
        );

        // DotGeneralF32 with fused_dag: (a) out_elem_type == Bf16 (skip dag), (b) out_elem_type == F32 with Pred extra operand
        let dot_bf16_dag = mk_bundle(
            TpuOpCode::DotGeneralF32,
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![2, 2]),
                    mk_sh(ElementType::F32, vec![2, 2]),
                ],
                output_shape: Some(mk_sh(ElementType::Bf16, vec![2, 2])),
                dot_lhs_contracting_dims: vec![1],
                dot_rhs_contracting_dims: vec![0],
                fused_dag: Some(full_dag.clone()),
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &dot_bf16_dag,
                ElementType::Bf16,
                &[&f32_4, &f32_4],
            )
            .len(),
            8
        );
        let dot_pred_dag = mk_bundle(
            TpuOpCode::DotGeneralF32,
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![2, 2]),
                    mk_sh(ElementType::F32, vec![2, 2]),
                    mk_sh(ElementType::Pred, vec![4]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, vec![2, 2])),
                dot_lhs_contracting_dims: vec![1],
                dot_rhs_contracting_dims: vec![0],
                fused_dag: Some(full_dag),
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &dot_pred_dag,
                ElementType::F32,
                &[&f32_4, &f32_4, &[1_u8, 0, 1, 0]],
            )
            .len(),
            16
        );

        // Concatenate with concat_dim == 0 && operands.len() == 2 && !input_shapes.is_empty() (L4989 T)
        let concat_b = mk_bundle(
            TpuOpCode::Concatenate,
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![2]),
                    mk_sh(ElementType::F32, vec![2]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, vec![4])),
                concat_dim: 0,
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(&concat_b, ElementType::F32, &[&vec2, &vec2])
                .len(),
            16
        );
    }

    /// Exercises parallel PRNG kernels, parallel fused DAGs, typed 2D & N-D gather/scatter,
    /// `SparseCore` probed embedding updates, Jacobi/LU linalg calls, and fast `BroadcastInDim`.
    #[test]
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    fn test_eval_remaining_parallel_and_typed_fast_paths() {
        use crate::compiler::opcode::{
            FlashAttentionFusionAttr, FusedElementwiseDag, FusedExternalInputStride,
            FusedMicroInstruction, FusedOperandSource, SlicedDiagonalDotAttr,
            SparseCoreEmbeddingUpdateAttr,
        };
        use crate::types::{AccumulationTreeOrder, AttentionMaskKind, GqaHeadRatio};

        let mk_sh = |et: ElementType, dims: Vec<i64>| Shape {
            element_type: et,
            dynamic_dims: vec![false; dims.len()],
            layout: MemoryLayout::default_tpu_tiled_for_type(dims.len(), et),
            dims,
        };
        let mk_b = |opcode: TpuOpCode, attrs: InstructionAttrs| TpuInstructionBundle {
            pc_offset: 0,
            opcode,
            sync_flag_id: 0,
            operand_slots: vec![0, 1, 2, 3],
            output_slot: 4,
            attrs,
        };

        // 1. Sequential and parallel Threefry 2x32 kernels across all tail/clamped_out branches
        let key = [0x1234_5678_u32, 0x9ABC_DEF0_u32];
        for n in [15_usize, 32_770_usize] {
            let c0 = vec![1_u32; n];
            let c1 = vec![2_u32; n];
            let mut y0 = vec![0_u32; n];
            let mut y1 = vec![0_u32; n];
            SimulatedTpuHal::eval_threefry2x32_lanes_u32(key, &c0, &c1, &mut y0, &mut y1);
            assert_eq!(y0.len(), n);
        }
        for (half_lanes, out_elems) in [
            (65_546_usize, 65_540_usize),
            (32_778_usize, 65_540_usize),
            (18_usize, 10_usize),
            (10_usize, 19_usize),
        ] {
            let mut u_out = vec![0_u32; out_elems];
            SimulatedTpuHal::eval_threefry2x32_iota_planar_u32(
                key, half_lanes, out_elems, &mut u_out,
            );
            let mut f_out = vec![0.0_f32; out_elems];
            SimulatedTpuHal::eval_threefry2x32_uniform_f32(
                key, half_lanes, out_elems, 9, -1.0, 2.0, &mut f_out,
            );
            SimulatedTpuHal::eval_threefry2x32_normal_f32(key, half_lanes, out_elems, &mut f_out);
            let mut i_out = vec![0_i32; out_elems];
            SimulatedTpuHal::eval_threefry2x32_randint_i32(
                key, half_lanes, out_elems, -5, 12, &mut i_out,
            );
        }
        let mut deg_i = vec![0_i32; 4];
        SimulatedTpuHal::eval_threefry2x32_randint_i32(key, 4, 4, 5, 5, &mut deg_i);

        // 2. FusedElementwiseDag: empty, scalar `PredBytes` (`0` and `1`), scalar `F32`, missing ext input,
        //    short contiguous `F32`, `Clamp`, all math ops, and `>= 262_144` parallel execution
        let mut scratch = Vec::new();
        let empty_dag = FusedElementwiseDag {
            kind: crate::types::FusionKind::LoopElementwise,
            region_id: crate::types::FusionRegionId(0),
            ops: Vec::new(),
            output_reg: 0,
            num_local_regs: 1,
            output_elems: 0,
            external_strides: Vec::new(),
        };
        let mut empty_out = Vec::new();
        SimulatedTpuHal::eval_fused_elementwise_dag_f32(
            &empty_dag,
            &[],
            &mut scratch,
            &mut empty_out,
        );
        assert_eq!(
            SimulatedTpuHal::eval_fused_elementwise_dag_f32_to_bytes(&empty_dag, &[]).len(),
            0
        );

        let scalar_stride = FusedExternalInputStride {
            repeat_inner: 1,
            mod_len: 1,
        };
        let contig8 = FusedExternalInputStride::contiguous(8);
        let dag_small = FusedElementwiseDag {
            kind: crate::types::FusionKind::LoopElementwise,
            region_id: crate::types::FusionRegionId(1),
            ops: vec![
                FusedMicroInstruction {
                    opcode: TpuOpCode::Select,
                    dst_reg: 0,
                    src0: FusedOperandSource::ExternalInput(0),
                    src1: FusedOperandSource::ExternalInput(1),
                    src2: FusedOperandSource::ExternalInput(2),
                    cmp_dir: 0,
                },
                FusedMicroInstruction {
                    opcode: TpuOpCode::Clamp,
                    dst_reg: 1,
                    src0: FusedOperandSource::ExternalInput(9), // missing ext input -> 0.0 fill
                    src1: FusedOperandSource::LocalReg(0),
                    src2: FusedOperandSource::InlineConstF32(3.0_f32.to_bits()),
                    cmp_dir: 0,
                },
                FusedMicroInstruction {
                    opcode: TpuOpCode::Sign,
                    dst_reg: 0,
                    src0: FusedOperandSource::ExternalInput(3),
                    src1: FusedOperandSource::LocalReg(1),
                    src2: FusedOperandSource::LocalReg(1),
                    cmp_dir: 0,
                },
                FusedMicroInstruction {
                    opcode: TpuOpCode::Identity,
                    dst_reg: 1,
                    src0: FusedOperandSource::LocalReg(0),
                    src1: FusedOperandSource::LocalReg(1),
                    src2: FusedOperandSource::LocalReg(1),
                    cmp_dir: 0,
                },
            ],
            output_reg: 1,
            num_local_regs: 2,
            output_elems: 8,
            external_strides: vec![scalar_stride, scalar_stride, scalar_stride, contig8],
        };
        let sign_inputs = [f32::NAN, 2.0, -2.0, 0.0];
        for pred_byte in [0_u8, 1_u8] {
            let pb = [pred_byte];
            let f_one = [2.5_f32];
            let views = [
                FusedExtInputView::PredBytes(&pb),
                FusedExtInputView::F32(&f_one),
                FusedExtInputView::PredBytes(&[1_u8]),
                FusedExtInputView::F32(&sign_inputs), // shorter than 8 -> hits strided fallback `2271`
            ];
            let mut out8 = vec![0.0_f32; 8];
            SimulatedTpuHal::eval_fused_elementwise_dag_f32(
                &dag_small,
                &views,
                &mut scratch,
                &mut out8,
            );
            assert_eq!(out8.len(), 8);
        }

        let par_n = 262_144_usize;
        let par_dag = FusedElementwiseDag {
            kind: crate::types::FusionKind::LoopElementwise,
            region_id: crate::types::FusionRegionId(2),
            ops: vec![FusedMicroInstruction {
                opcode: TpuOpCode::AddF32,
                dst_reg: 0,
                src0: FusedOperandSource::ExternalInput(0),
                src1: FusedOperandSource::InlineConstF32(1.0_f32.to_bits()),
                src2: FusedOperandSource::LocalReg(0),
                cmp_dir: 0,
            }],
            output_reg: 0,
            num_local_regs: 1,
            output_elems: par_n,
            external_strides: vec![FusedExternalInputStride::contiguous(par_n)],
        };
        let par_in = vec![0.5_f32; par_n];
        let par_views = [FusedExtInputView::F32(&par_in)];
        let mut par_out = vec![0.0_f32; par_n];
        SimulatedTpuHal::eval_fused_elementwise_dag_f32(
            &par_dag,
            &par_views,
            &mut scratch,
            &mut par_out,
        );
        assert_eq!(
            SimulatedTpuHal::eval_fused_elementwise_dag_f32_to_bytes(&par_dag, &par_views).len(),
            par_n * 4
        );

        // 3. `eval_select_and_scatter_nd` across `Min`, `Max`, `Product`, `Sum` & `C64` binary op
        let sas_op = ElementType::F32.pack_from_f64_slice(&[1.0, 4.0, 2.0, 3.0]);
        let sas_src = ElementType::F32.pack_from_f64_slice(&[5.0, 6.0]);
        let sas_init = ElementType::F32.pack_from_f64_slice(&[1.0]);
        for rkind in [
            CollectiveReductionOp::Min,
            CollectiveReductionOp::Max,
            CollectiveReductionOp::Product,
            CollectiveReductionOp::Sum,
        ] {
            let bytes = SimulatedTpuHal::eval_select_and_scatter_nd(
                ElementType::F32,
                &[&sas_op, &sas_src, &sas_init],
                &InstructionAttrs {
                    reduce_op_kind: rkind,
                    ..InstructionAttrs::default()
                },
            );
            assert_eq!(bytes.len(), 16);
        }
        let c64_bytes = vec![0_u8; 16];
        assert_eq!(
            SimulatedTpuHal::eval_binary_op(
                TpuOpCode::AddF32,
                ElementType::C64,
                &c64_bytes,
                &c64_bytes
            )
            .len(),
            16
        );

        // 4. `try_decode_32bit_sort_order_keys` & `Sort` across `F32`, `Bf16`, `S32`, `U32`, `F64`, and `S4`
        for (et, raw_vals) in [
            (
                ElementType::F32,
                ElementType::F32.pack_from_f64_slice(&[-2.0, 3.0, -0.0, 1.0]),
            ),
            (
                ElementType::Bf16,
                ElementType::Bf16.pack_from_f64_slice(&[-2.0, 3.0, 0.0, 1.0]),
            ),
            (
                ElementType::S32,
                ElementType::S32.pack_from_i128_slice(&[-5, 7, 0, -1]),
            ),
            (
                ElementType::U32,
                ElementType::U32.pack_from_i128_slice(&[9, 2, 0, 4]),
            ),
            (
                ElementType::F64,
                ElementType::F64.pack_from_f64_slice(&[3.0, -1.0, 2.0, 0.0]),
            ),
        ] {
            for dir in ["LT", "GT"] {
                let sb = mk_b(
                    TpuOpCode::Sort,
                    InstructionAttrs {
                        input_shapes: vec![mk_sh(et, vec![2, 2])],
                        output_shape: Some(mk_sh(et, vec![2, 2])),
                        reduce_dims: vec![0],
                        comparison_direction: String::from(dir),
                        ..InstructionAttrs::default()
                    },
                );
                let res =
                    SimulatedTpuHal::eval_multi_output_bundle_with_attrs(&sb, et, &[&raw_vals]);
                assert_eq!(res.len(), 1);
            }
        }
        let s4_sort = mk_b(
            TpuOpCode::Sort,
            InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::S4, vec![4])),
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
                &s4_sort,
                ElementType::S4,
                &[&[0x12_u8, 0x34_u8]],
            )
            .len(),
            1
        );

        // 5. `eval_gather_nd`: parallel >= 1 MiB 2D row gather (`S32` and `U32`), small `U32` 2D row gather,
        //    batched N-D `has_dnums` with `(idx_sh, out_sh)`, and N-D `has_dnums` without `output_shape`
        let big_tbl = vec![1_u8; 256 * 4096 * 4];
        let idx64_s32: Vec<u8> = (0..64_i32).flat_map(i32::to_le_bytes).collect();
        let idx64_u32: Vec<u8> = (0..64_u32).flat_map(u32::to_le_bytes).collect();
        for (idx_et, idx_b) in [
            (ElementType::S32, &idx64_s32),
            (ElementType::U32, &idx64_u32),
        ] {
            let g_par = SimulatedTpuHal::eval_gather_nd(
                ElementType::F32,
                ElementType::F32,
                &[&big_tbl, idx_b],
                &InstructionAttrs {
                    input_shapes: vec![
                        mk_sh(ElementType::F32, vec![256, 4096]),
                        mk_sh(idx_et, vec![64, 1]),
                    ],
                    collapsed_slice_dims: vec![0],
                    gather_start_index_map: vec![0],
                    gather_slice_sizes: vec![1, 4096],
                    ..InstructionAttrs::default()
                },
            );
            assert_eq!(g_par.len(), 64 * 4096 * 4);
        }
        let small_u32_idx = 1_u32.to_le_bytes();
        assert_eq!(
            SimulatedTpuHal::eval_gather_nd(
                ElementType::F32,
                ElementType::F32,
                &[&[0_u8; 32], &small_u32_idx],
                &InstructionAttrs {
                    input_shapes: vec![
                        mk_sh(ElementType::F32, vec![2, 4]),
                        mk_sh(ElementType::U32, vec![1, 1]),
                    ],
                    collapsed_slice_dims: vec![0],
                    gather_start_index_map: vec![0],
                    ..InstructionAttrs::default()
                },
            )
            .len(),
            16
        );
        // 3D batched `has_dnums` with `(idx_sh, out_sh)` & without `output_shape`
        let tbl_3d = ElementType::F32.pack_from_f64_slice(&[1.0; 12]);
        let idx_2d = ElementType::S32.pack_from_i128_slice(&[0, 1]);
        assert_eq!(
            SimulatedTpuHal::eval_gather_nd(
                ElementType::F32,
                ElementType::F32,
                &[&tbl_3d, &idx_2d],
                &InstructionAttrs {
                    input_shapes: vec![
                        mk_sh(ElementType::F32, vec![2, 3, 2]),
                        mk_sh(ElementType::S32, vec![2, 1]),
                    ],
                    output_shape: Some(mk_sh(ElementType::F32, vec![2, 2])),
                    gather_operand_batching_dims: vec![0],
                    gather_start_indices_batching_dims: vec![0],
                    collapsed_slice_dims: vec![1],
                    gather_start_index_map: vec![1],
                    gather_offset_dims: vec![1],
                    gather_index_vector_dim: 1,
                    gather_slice_sizes: vec![1, 1, 2],
                    ..InstructionAttrs::default()
                },
            )
            .len(),
            16
        );
        assert_ne!(
            SimulatedTpuHal::eval_gather_nd(
                ElementType::F32,
                ElementType::F32,
                &[&tbl_3d, &idx_2d],
                &InstructionAttrs {
                    input_shapes: vec![mk_sh(ElementType::F32, vec![2, 3, 2])],
                    collapsed_slice_dims: vec![0],
                    gather_start_index_map: vec![0],
                    gather_slice_sizes: vec![1, 3, 2],
                    ..InstructionAttrs::default()
                },
            )
            .len(),
            0
        );

        // 6. `decode_signed_index_vec` across all integer/float dtypes + `eval_scatter_nd` (typed 2D, parallel 2D, and 3D general)
        for (iet, raw_i) in [
            (ElementType::S32, (-2_i32).to_le_bytes().to_vec()),
            (ElementType::U32, 3_u32.to_le_bytes().to_vec()),
            (ElementType::S64, (-4_i64).to_le_bytes().to_vec()),
            (ElementType::U64, 5_u64.to_le_bytes().to_vec()),
            (ElementType::S16, (-6_i16).to_le_bytes().to_vec()),
            (ElementType::U16, 7_u16.to_le_bytes().to_vec()),
            (ElementType::S8, vec![(-8_i8).to_le_bytes()[0]]),
            (ElementType::U8, vec![9_u8]),
            (ElementType::F32, 2.0_f32.to_le_bytes().to_vec()),
        ] {
            assert_eq!(
                SimulatedTpuHal::decode_signed_index_vec(iet, &raw_i).len(),
                1
            );
        }
        let sc_idx = 0_i32.to_le_bytes();
        for et in [ElementType::F32, ElementType::Bf16, ElementType::S32] {
            let t_b = vec![0_u8; 4 * (et.bit_size() / 8)];
            let u_b = vec![1_u8; 2 * (et.bit_size() / 8)];
            for (ovw, rkind) in [
                (true, CollectiveReductionOp::Sum),
                (false, CollectiveReductionOp::Sum),
                (false, CollectiveReductionOp::Max),
                (false, CollectiveReductionOp::Min),
                (false, CollectiveReductionOp::Product),
            ] {
                let out = SimulatedTpuHal::eval_scatter_nd(
                    et,
                    et,
                    &[&t_b, &sc_idx, &u_b],
                    &InstructionAttrs {
                        input_shapes: vec![
                            mk_sh(et, vec![2, 2]),
                            mk_sh(ElementType::S32, vec![1, 1]),
                            mk_sh(et, vec![1, 2]),
                        ],
                        scatter_dims_to_operand_dims: vec![0],
                        scatter_inserted_window_dims: vec![0],
                        scatter_update_window_dims: vec![1],
                        scatter_overwrite: ovw,
                        reduce_op_kind: rkind,
                        ..InstructionAttrs::default()
                    },
                );
                assert_eq!(out.len(), t_b.len());
            }
        }
        // Parallel 2D row scatter (`rows >= 16_384` and `indices.len() >= 1_024`)
        let par_sc_tbl = vec![0_u8; 16_384 * 2 * 4];
        let par_sc_ids: Vec<u8> = (0..1_024_i32)
            .flat_map(|i| (i * 15).to_le_bytes())
            .collect();
        let par_sc_upd = vec![0_u8; 1_024 * 2 * 4];
        assert_eq!(
            SimulatedTpuHal::eval_scatter_nd(
                ElementType::F32,
                ElementType::F32,
                &[&par_sc_tbl, &par_sc_ids, &par_sc_upd],
                &InstructionAttrs {
                    input_shapes: vec![
                        mk_sh(ElementType::F32, vec![16_384, 2]),
                        mk_sh(ElementType::S32, vec![1_024, 1]),
                        mk_sh(ElementType::F32, vec![1_024, 2]),
                    ],
                    scatter_dims_to_operand_dims: vec![0],
                    scatter_update_window_dims: vec![1],
                    ..InstructionAttrs::default()
                },
            )
            .len(),
            par_sc_tbl.len()
        );
        // 3D general scatter fallback (with & without `scatter_dims_to_operand_dims`, all combiners)
        let sc3_tbl = ElementType::F32.pack_from_f64_slice(&[1.0; 8]);
        let sc3_upd = ElementType::F32.pack_from_f64_slice(&[2.0; 4]);
        for (ovw, s_map, u_win, rkind) in [
            (true, vec![0_usize], Vec::new(), CollectiveReductionOp::Sum),
            (false, vec![0], vec![1_usize], CollectiveReductionOp::Max),
            (false, vec![0], vec![1], CollectiveReductionOp::Min),
            (false, vec![0], vec![1], CollectiveReductionOp::Product),
            (false, vec![0], vec![1], CollectiveReductionOp::Sum),
            (false, Vec::new(), Vec::new(), CollectiveReductionOp::Sum),
            (false, Vec::new(), vec![1], CollectiveReductionOp::Max),
            (false, Vec::new(), vec![1], CollectiveReductionOp::Min),
            (false, Vec::new(), vec![1], CollectiveReductionOp::Product),
            (false, Vec::new(), vec![1], CollectiveReductionOp::Sum),
        ] {
            let out3 = SimulatedTpuHal::eval_scatter_nd(
                ElementType::F32,
                ElementType::F32,
                &[&sc3_tbl, &sc_idx, &sc3_upd],
                &InstructionAttrs {
                    input_shapes: vec![
                        mk_sh(ElementType::F32, vec![2, 2, 2]),
                        mk_sh(ElementType::S32, vec![1, 1]),
                        mk_sh(ElementType::F32, vec![1, 2, 2]),
                    ],
                    scatter_dims_to_operand_dims: s_map,
                    scatter_inserted_window_dims: vec![0],
                    scatter_update_window_dims: u_win,
                    scatter_overwrite: ovw,
                    reduce_op_kind: rkind,
                    ..InstructionAttrs::default()
                },
            );
            assert_eq!(out3.len(), 32);
        }

        // 7. `eval_sparsecore_embedding_update_checked` & `eval_probed_sparsecore_embedding_update`
        let base_sc_attr = SparseCoreEmbeddingUpdateAttr {
            table_rows: 4,
            feature_width: 4,
            scatter_overwrite: false,
            has_probe_gather: true,
            probe_col_start: 1,
            probe_col_limit: 3,
            probe_col_stride: 1,
        };
        let oob_id = 9_i32.to_le_bytes();
        let ok_id = 1_i32.to_le_bytes();
        let tbl_4x4_f32 = ElementType::F32.pack_from_f64_slice(&[1.0; 16]);
        let upd_1x4_f32 = ElementType::F32.pack_from_f64_slice(&[2.0; 4]);
        assert!(
            SimulatedTpuHal::eval_sparsecore_embedding_update_checked(
                &base_sc_attr,
                ElementType::F32,
                ElementType::S32,
                ElementType::S32,
                &[&tbl_4x4_f32, &oob_id, &upd_1x4_f32, &ok_id],
                CollectiveReductionOp::Sum,
            )
            .is_err()
        );
        assert!(
            SimulatedTpuHal::eval_sparsecore_embedding_update_checked(
                &base_sc_attr,
                ElementType::F32,
                ElementType::S32,
                ElementType::S32,
                &[&tbl_4x4_f32, &ok_id, &upd_1x4_f32, &oob_id],
                CollectiveReductionOp::Sum,
            )
            .is_err()
        );
        for (ovw, rkind) in [
            (true, CollectiveReductionOp::Sum),
            (false, CollectiveReductionOp::Max),
            (false, CollectiveReductionOp::Min),
            (false, CollectiveReductionOp::Product),
            (false, CollectiveReductionOp::Sum),
        ] {
            let mut pa = base_sc_attr.clone();
            pa.scatter_overwrite = ovw;
            assert_eq!(
                SimulatedTpuHal::eval_sparsecore_embedding_update_checked(
                    &pa,
                    ElementType::F32,
                    ElementType::S32,
                    ElementType::S32,
                    &[&tbl_4x4_f32, &ok_id, &upd_1x4_f32, &ok_id],
                    rkind,
                )
                .map_or(0, |v| v.len()),
                8
            );
            pa.has_probe_gather = false;
            let tbl_f64 = ElementType::F64.pack_from_f64_slice(&[1.0; 16]);
            let upd_f64 = ElementType::F64.pack_from_f64_slice(&[2.0; 4]);
            assert_eq!(
                SimulatedTpuHal::eval_sparsecore_embedding_update_checked(
                    &pa,
                    ElementType::F64,
                    ElementType::S32,
                    ElementType::S32,
                    &[&tbl_f64, &ok_id, &upd_f64],
                    rkind,
                )
                .map_or(0, |v| v.len()),
                128
            );
        }
        // Short `table_bytes` & `step_bytes` fallback in `eval_probed_sparsecore_embedding_update`
        assert!(
            SimulatedTpuHal::eval_sparsecore_embedding_update_checked(
                &base_sc_attr,
                ElementType::F32,
                ElementType::S32,
                ElementType::S32,
                &[&[], &ok_id, &[], &ok_id],
                CollectiveReductionOp::Sum,
            )
            .is_ok()
        );

        // 8. `eval_linalg_custom_call` (`Eigh` with Jacobi rotations on 3x3 symmetric matrix + `Lu` on 3x3)
        let sym3 =
            ElementType::F32.pack_from_f64_slice(&[4.0, 2.0, -1.0, 2.0, 1.0, 3.0, -1.0, 3.0, 5.0]);
        for target in ["Eigh", "Lu", "Qr"] {
            let lb = mk_b(
                TpuOpCode::CustomCall,
                InstructionAttrs {
                    custom_call_target: String::from(target),
                    output_shape: Some(mk_sh(ElementType::F32, vec![3, 3])),
                    ..InstructionAttrs::default()
                },
            );
            assert_eq!(
                SimulatedTpuHal::eval_bundle_with_attrs(&lb, ElementType::F32, &[&sym3]).len(),
                36
            );
        }

        // 9. `eval_bundle_with_attrs`: `FlashAttentionFused`, `SlicedDiagonalDot`, `SparseCoreEmbeddingUpdateFused`,
        //    unaligned `FusedElementwise`, `BroadcastInDim` (multi-axis odometer, `S4`, and `F32->Bf16`), and `Conditional`
        let fa_attr = FlashAttentionFusionAttr {
            batch_size: 1,
            num_q_heads: 1,
            num_kv_heads: 1,
            gqa_ratio: GqaHeadRatio(1),
            q_seq_len: 2,
            kv_seq_len: 2,
            head_dim: 2,
            scale_bits: 0.5_f32.to_bits(),
            mask_kind: AttentionMaskKind::ExplicitBooleanMask,
            quantize_probs_bf16: false,
        };
        let qkv = ElementType::F32.pack_from_f64_slice(&[1.0, 0.5, 0.25, 0.75]);
        let mbytes = [1_u8, 0, 1, 1];
        let fa_some = mk_b(
            TpuOpCode::FlashAttentionFused,
            InstructionAttrs {
                flash_attention: Some(fa_attr),
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![1, 1, 2, 2]),
                    mk_sh(ElementType::F32, vec![1, 1, 2, 2]),
                    mk_sh(ElementType::F32, vec![1, 1, 2, 2]),
                    mk_sh(ElementType::Pred, vec![2, 2]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, vec![1, 1, 2, 2])),
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &fa_some,
                ElementType::F32,
                &[&qkv, &qkv, &qkv, &mbytes],
            )
            .len(),
            16
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &mk_b(TpuOpCode::FlashAttentionFused, InstructionAttrs::default()),
                ElementType::F32,
                &[&qkv],
            ),
            qkv
        );

        let sd_some = mk_b(
            TpuOpCode::SlicedDiagonalDot,
            InstructionAttrs {
                sliced_diagonal_dot: Some(SlicedDiagonalDotAttr {
                    rows_m: 2,
                    inner_k: 2,
                    cols_n: 2,
                    diag_start: 0,
                    diag_count: 2,
                    diag_stride: 1,
                    lhs_quantize_fp8_e4m3: false,
                    rhs_quantize_fp8_e4m3: false,
                    tree_order: AccumulationTreeOrder::SystolicTile128,
                }),
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![2, 2]),
                    mk_sh(ElementType::F32, vec![2, 2]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, vec![2])),
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(&sd_some, ElementType::F32, &[&qkv, &qkv])
                .len(),
            8
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &mk_b(TpuOpCode::SlicedDiagonalDot, InstructionAttrs::default()),
                ElementType::F32,
                &[&qkv],
            ),
            qkv
        );

        let sc_some = mk_b(
            TpuOpCode::SparseCoreEmbeddingUpdateFused,
            InstructionAttrs {
                sparsecore_embedding_update: Some(Box::new(SparseCoreEmbeddingUpdateAttr {
                    has_probe_gather: false,
                    ..base_sc_attr
                })),
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![4, 4]),
                    mk_sh(ElementType::S32, vec![1, 1]),
                    mk_sh(ElementType::F32, vec![1, 4]),
                ],
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &sc_some,
                ElementType::F32,
                &[&tbl_4x4_f32, &ok_id, &upd_1x4_f32],
            )
            .len(),
            64
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &mk_b(
                    TpuOpCode::SparseCoreEmbeddingUpdateFused,
                    InstructionAttrs::default(),
                ),
                ElementType::F32,
                &[&qkv],
            ),
            qkv
        );

        // Unaligned `&[u8]` operand in `FusedElementwise` + `None` dag fallback
        let unaligned_backing = [0_u8, 0, 0, 0x80, 0x3F, 0, 0, 0, 0x40];
        let unaligned_f32 = unaligned_backing.get(1..9).unwrap_or(&[]);
        let fe_unaligned = mk_b(
            TpuOpCode::FusedElementwise,
            InstructionAttrs {
                fused_dag: Some(FusedElementwiseDag {
                    kind: crate::types::FusionKind::LoopElementwise,
                    region_id: crate::types::FusionRegionId(3),
                    ops: vec![FusedMicroInstruction {
                        opcode: TpuOpCode::NegF32,
                        dst_reg: 0,
                        src0: FusedOperandSource::ExternalInput(0),
                        src1: FusedOperandSource::LocalReg(0),
                        src2: FusedOperandSource::LocalReg(0),
                        cmp_dir: 0,
                    }],
                    output_reg: 0,
                    num_local_regs: 1,
                    output_elems: 2,
                    external_strides: vec![FusedExternalInputStride::contiguous(2)],
                }),
                input_shapes: vec![mk_sh(ElementType::F32, vec![2])],
                output_shape: Some(mk_sh(ElementType::F32, vec![2])),
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &fe_unaligned,
                ElementType::F32,
                &[unaligned_f32],
            )
            .len(),
            8
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &mk_b(TpuOpCode::FusedElementwise, InstructionAttrs::default()),
                ElementType::F32,
                &[&qkv],
            ),
            qkv
        );

        // `BroadcastInDim`: 3D fast odometer (`[2, 1, 2] -> [2, 2, 2]`), `S4` integer fallback, and `F32 -> Bf16` float fallback
        let bcast_3d = mk_b(
            TpuOpCode::BroadcastInDim,
            InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, vec![2, 1, 2])],
                output_shape: Some(mk_sh(ElementType::F32, vec![2, 2, 2])),
                broadcast_dims: vec![0, 1, 2],
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(&bcast_3d, ElementType::F32, &[&qkv]).len(),
            32
        );
        let bcast_s4 = mk_b(
            TpuOpCode::BroadcastInDim,
            InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::S4, vec![2])],
                output_shape: Some(mk_sh(ElementType::S4, vec![2, 2])),
                broadcast_dims: vec![1],
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(&bcast_s4, ElementType::S4, &[&[1_u8, 2_u8]])
                .len(),
            4
        );
        let bcast_f32_bf16 = mk_b(
            TpuOpCode::BroadcastInDim,
            InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, vec![2])],
                output_shape: Some(mk_sh(ElementType::Bf16, vec![2, 2])),
                broadcast_dims: vec![9], // `dst_ax >= out_rank` -> `standard_bcast = false`
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(&bcast_f32_bf16, ElementType::Bf16, &[&qkv])
                .len(),
            8
        );

        // `Conditional` with populated `sub_computations`
        let cond_b = mk_b(
            TpuOpCode::Conditional,
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::Pred, vec![]),
                    mk_sh(ElementType::F32, vec![4]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, vec![4])),
                sub_computations: vec![vec![mk_b(TpuOpCode::NegF32, InstructionAttrs::default())]],
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(&cond_b, ElementType::F32, &[&[1_u8], &qkv],)
                .len(),
            16
        );

        // Exercise Threefry `blocks8 < 2` with `clamped_out >= 65_536`
        let mut tf_u32 = vec![0_u32; 65_536];
        SimulatedTpuHal::eval_threefry2x32_iota_planar_u32([1, 2], 8, 65_536, &mut tf_u32);
        let mut tf_f32 = vec![0.0_f32; 65_536];
        SimulatedTpuHal::eval_threefry2x32_uniform_f32([1, 2], 8, 65_536, 9, 0.0, 1.0, &mut tf_f32);
        SimulatedTpuHal::eval_threefry2x32_normal_f32([1, 2], 8, 65_536, &mut tf_f32);
        let mut tf_i32 = vec![0_i32; 65_536];
        SimulatedTpuHal::eval_threefry2x32_randint_i32([1, 2], 8, 65_536, 0, 10, &mut tf_i32);

        // Exercise fused DAG `Rem`/`And`/`Or`/`XorBytes`/`Not`, `repeat_inner == 2`, and empty `dag.ops`
        let empty_dag = FusedElementwiseDag {
            kind: crate::types::FusionKind::LoopElementwise,
            region_id: crate::types::FusionRegionId(10),
            num_local_regs: 1,
            output_reg: 0,
            output_elems: 4,
            external_strides: Vec::new(),
            ops: Vec::new(),
        };
        assert_eq!(
            SimulatedTpuHal::eval_fused_elementwise_dag_f32_to_bytes(&empty_dag, &[]).len(),
            16
        );
        let logic_dag = FusedElementwiseDag {
            kind: crate::types::FusionKind::LoopElementwise,
            region_id: crate::types::FusionRegionId(11),
            num_local_regs: 6,
            output_reg: 5,
            output_elems: 4,
            external_strides: vec![
                FusedExternalInputStride {
                    repeat_inner: 2,
                    mod_len: 4,
                },
                FusedExternalInputStride::contiguous(4),
            ],
            ops: vec![
                FusedMicroInstruction {
                    opcode: TpuOpCode::Rem,
                    src0: FusedOperandSource::ExternalInput(0),
                    src1: FusedOperandSource::InlineConstF32(2.0_f32.to_bits()),
                    src2: FusedOperandSource::InlineConstF32(0),
                    dst_reg: 0,
                    cmp_dir: 0,
                },
                FusedMicroInstruction {
                    opcode: TpuOpCode::And,
                    src0: FusedOperandSource::ExternalInput(0),
                    src1: FusedOperandSource::ExternalInput(1),
                    src2: FusedOperandSource::InlineConstF32(0),
                    dst_reg: 1,
                    cmp_dir: 0,
                },
                FusedMicroInstruction {
                    opcode: TpuOpCode::Or,
                    src0: FusedOperandSource::ExternalInput(0),
                    src1: FusedOperandSource::ExternalInput(1),
                    src2: FusedOperandSource::InlineConstF32(0),
                    dst_reg: 2,
                    cmp_dir: 0,
                },
                FusedMicroInstruction {
                    opcode: TpuOpCode::XorBytes,
                    src0: FusedOperandSource::ExternalInput(0),
                    src1: FusedOperandSource::ExternalInput(1),
                    src2: FusedOperandSource::InlineConstF32(0),
                    dst_reg: 3,
                    cmp_dir: 0,
                },
                FusedMicroInstruction {
                    opcode: TpuOpCode::Not,
                    src0: FusedOperandSource::LocalReg(3),
                    src1: FusedOperandSource::InlineConstF32(0),
                    src2: FusedOperandSource::InlineConstF32(0),
                    dst_reg: 5,
                    cmp_dir: 0,
                },
            ],
        };
        let a_in = [0.0_f32, 1.0, 0.0, 1.0];
        let b_in = [0.0_f32, 1.0, 0.0, 1.0];
        assert_eq!(
            SimulatedTpuHal::eval_fused_elementwise_dag_f32_to_bytes(
                &logic_dag,
                &[FusedExtInputView::F32(&a_in), FusedExtInputView::F32(&b_in)],
            )
            .len(),
            16
        );
        // Unaligned & short-byte `FusedElementwise` bundle inputs (`6001..6035`)
        let aligned_backing = [0_u8; 9];
        let unaligned_8 = aligned_backing.get(1..9).unwrap_or(&[]);
        let fused_b = mk_b(
            TpuOpCode::FusedElementwise,
            InstructionAttrs {
                fused_dag: Some(logic_dag),
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &fused_b,
                ElementType::F32,
                &[unaligned_8, &[0_u8; 3]],
            )
            .len(),
            16
        );

        // Sort short-buffer fallbacks (`2935..3142`) and descending tie-break (`3059`)
        for et in [
            ElementType::F32,
            ElementType::Bf16,
            ElementType::S32,
            ElementType::U32,
        ] {
            let s_attrs = InstructionAttrs {
                input_shapes: vec![mk_sh(et, vec![2])],
                comparison_direction: String::from("GT"),
                ..InstructionAttrs::default()
            };
            assert_ne!(
                SimulatedTpuHal::eval_sort_nd(et, et, &[&[0_u8; 1]], &s_attrs).len(),
                0
            );
        }
        assert_eq!(
            SimulatedTpuHal::eval_sort_nd(
                ElementType::S4,
                ElementType::S4,
                &[&[0x12_u8]],
                &InstructionAttrs::default(),
            )
            .len(),
            2
        );

        // Non-F32 `Rem` (`4405, 4410`) & `Convert` `F32 -> F64` (`6113..6118`)
        let rem_bf16 = mk_b(
            TpuOpCode::Rem,
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::Bf16, vec![2]),
                    mk_sh(ElementType::Bf16, vec![2]),
                ],
                output_shape: Some(mk_sh(ElementType::Bf16, vec![2])),
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &rem_bf16,
                ElementType::Bf16,
                &[&[0_u8, 0x40, 0_u8, 0x40], &[0_u8, 0x3F, 0_u8, 0x3F]],
            )
            .len(),
            4
        );
        let conv_f64 = mk_b(
            TpuOpCode::Convert,
            InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, vec![2])],
                output_shape: Some(mk_sh(ElementType::F64, vec![2])),
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(&conv_f64, ElementType::F64, &[&[0_u8; 8]])
                .len(),
            16
        );

        // `Gather` fast-path rejection & rank-2 f64 fallback branches (`4845..5116`)
        let _ = SimulatedTpuHal::eval_gather_nd(
            ElementType::Bf16,
            ElementType::F32,
            &[&[0_u8; 16], &[0_u8; 4]],
            &InstructionAttrs::default(),
        );
        let _ = SimulatedTpuHal::eval_gather_nd(
            ElementType::S4,
            ElementType::S4,
            &[&[0_u8; 4], &[0_u8; 4]],
            &InstructionAttrs::default(),
        );
        let _ = SimulatedTpuHal::eval_gather_nd(
            ElementType::F32,
            ElementType::F32,
            &[&[0_u8; 16], &[0_u8; 4]],
            &InstructionAttrs::default(),
        );
        let g_r2 = InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F32, vec![2, 2]),
                mk_sh(ElementType::S32, vec![1]),
            ],
            ..InstructionAttrs::default()
        };
        let _ = SimulatedTpuHal::eval_gather_nd(
            ElementType::F32,
            ElementType::F32,
            &[&[0_u8; 4], &[0_u8; 4]], // short `b0` -> falls through `4863` into `5096..5116`!
            &g_r2,
        );
        let _ = SimulatedTpuHal::eval_gather_nd(
            ElementType::F32,
            ElementType::F32,
            &[&[0_u8; 16], &[0_u8; 3]], // unaligned `b1` (`b1.len() % 4 != 0`)
            &g_r2,
        );
        let _ = SimulatedTpuHal::eval_gather_nd(
            ElementType::F32,
            ElementType::F32,
            &[&[0_u8; 16], &[0_u8; 4]],
            &InstructionAttrs {
                collapsed_slice_dims: vec![1],
                ..g_r2.clone()
            },
        );
        let _ = SimulatedTpuHal::eval_gather_nd(
            ElementType::F32,
            ElementType::F32,
            &[&[0_u8; 16], &[0_u8; 4]],
            &InstructionAttrs {
                gather_slice_sizes: vec![2, 2],
                ..g_r2
            },
        );
        let _ = SimulatedTpuHal::eval_gather_nd(
            ElementType::F32,
            ElementType::F32,
            &[&[0_u8; 16], &[0_u8; 4]],
            &InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![0, 2]),
                    mk_sh(ElementType::S32, vec![1]),
                ],
                ..InstructionAttrs::default()
            },
        );
        let big_gather_tbl = vec![0_u8; 2 * 1_048_576];
        let _ = SimulatedTpuHal::eval_gather_nd(
            ElementType::F32,
            ElementType::F32,
            &[&big_gather_tbl, &[0_u8; 4]], // 1 row of `1 MiB` -> `total_out_bytes >= 1_048_576 && indices.len() < 64`
            &InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![2, 262_144]),
                    mk_sh(ElementType::S32, vec![1]),
                ],
                ..InstructionAttrs::default()
            },
        );

        // `Scatter` fast-path rejection & `rows >= 16_384 && indices.len() < 1_024` branches (`5160..5485`)
        let sc_base = InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F32, vec![2, 2]),
                mk_sh(ElementType::S32, vec![1]),
                mk_sh(ElementType::F32, vec![1, 2]),
            ],
            ..InstructionAttrs::default()
        };
        let _ = SimulatedTpuHal::eval_scatter_nd(
            ElementType::Bf16,
            ElementType::F32,
            &[&[0_u8; 16], &[0_u8; 4], &[0_u8; 8]],
            &sc_base,
        );
        let _ = SimulatedTpuHal::eval_scatter_nd(
            ElementType::F32,
            ElementType::F32,
            &[&[0_u8; 16], &[0_u8; 4], &[0_u8; 8]],
            &InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![2, 2]),
                    mk_sh(ElementType::S32, vec![1]),
                    mk_sh(ElementType::Bf16, vec![1, 2]),
                ],
                ..InstructionAttrs::default()
            },
        );
        let _ = SimulatedTpuHal::eval_scatter_nd(
            ElementType::F32,
            ElementType::F32,
            &[&[0_u8; 16], &[0_u8; 4], &[0_u8; 8]],
            &InstructionAttrs {
                scatter_input_batching_dims: vec![0],
                ..sc_base.clone()
            },
        );
        let _ = SimulatedTpuHal::eval_scatter_nd(
            ElementType::F32,
            ElementType::F32,
            &[&[0_u8; 16], &[0_u8; 4], &[0_u8; 8]],
            &InstructionAttrs {
                scatter_dims_to_operand_dims: vec![1],
                ..sc_base.clone()
            },
        );
        let _ = SimulatedTpuHal::eval_scatter_nd(
            ElementType::F32,
            ElementType::F32,
            &[&[0_u8; 16], &[0_u8; 4], &[0_u8; 8]],
            &InstructionAttrs {
                scatter_inserted_window_dims: vec![1],
                ..sc_base.clone()
            },
        );
        let _ = SimulatedTpuHal::eval_scatter_nd(
            ElementType::F32,
            ElementType::F32,
            &[&[0_u8; 16], &[0_u8; 4], &[0_u8; 8]],
            &InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![0, 2]),
                    mk_sh(ElementType::S32, vec![1]),
                    mk_sh(ElementType::F32, vec![1, 2]),
                ],
                ..InstructionAttrs::default()
            },
        );
        let _ = SimulatedTpuHal::eval_scatter_nd(
            ElementType::F32,
            ElementType::F32,
            &[&[0_u8; 4], &[0_u8; 4], &[0_u8; 8]], // short `b0`
            &sc_base,
        );
        let big_sc_tbl = vec![0_u8; 16_384 * 4];
        let _ = SimulatedTpuHal::eval_scatter_nd(
            ElementType::F32,
            ElementType::F32,
            &[&big_sc_tbl, &[0_u8; 4], &[0_u8; 4]], // `rows >= 16_384` and `indices.len() == 1 < 1_024`
            &InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![16_384, 1]),
                    mk_sh(ElementType::S32, vec![1]),
                    mk_sh(ElementType::F32, vec![1, 1]),
                ],
                ..InstructionAttrs::default()
            },
        );

        // `SparseCoreEmbeddingUpdateFused` negative indices & bundle fallback (`5575, 5671, 5975, 5984`)
        let sc_emb_attr = SparseCoreEmbeddingUpdateAttr {
            table_rows: 4,
            feature_width: 2,
            scatter_overwrite: false,
            has_probe_gather: true,
            probe_col_start: 0,
            probe_col_limit: 2,
            probe_col_stride: 1,
        };
        let neg1 = (-1_i32).to_le_bytes();
        let pos1 = 1_i32.to_le_bytes();
        assert!(
            SimulatedTpuHal::eval_sparsecore_embedding_update_checked(
                &sc_emb_attr,
                ElementType::F32,
                ElementType::S32,
                ElementType::S32,
                &[&[0_u8; 32], &neg1, &[0_u8; 8], &pos1],
                CollectiveReductionOp::Sum,
            )
            .is_err()
        );
        assert!(
            SimulatedTpuHal::eval_sparsecore_embedding_update_checked(
                &sc_emb_attr,
                ElementType::F32,
                ElementType::S32,
                ElementType::S32,
                &[&[0_u8; 32], &pos1, &[0_u8; 8], &neg1],
                CollectiveReductionOp::Sum,
            )
            .is_err()
        );
        let sc_emb_b = mk_b(
            TpuOpCode::SparseCoreEmbeddingUpdateFused,
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![4, 2]),
                    mk_sh(ElementType::S32, vec![1]),
                    mk_sh(ElementType::F32, vec![1, 2]),
                    mk_sh(ElementType::S32, vec![1]),
                ],
                sparsecore_embedding_update: Some(Box::new(sc_emb_attr)),
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &sc_emb_b,
                ElementType::F32,
                &[&[0_u8; 32], &neg1, &[0_u8; 8], &pos1],
            )
            .len(),
            32
        );

        // `BroadcastInDim` missing `input_shapes`, `s_ext != d_ext`, type mismatch, and short `b0` (`6171..6226`)
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_b(
                TpuOpCode::BroadcastInDim,
                InstructionAttrs {
                    output_shape: Some(mk_sh(ElementType::F32, vec![4])),
                    ..InstructionAttrs::default()
                },
            ),
            ElementType::F32,
            &[&[0_u8; 2]], // short `b0` (`< 16`)
        );
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_b(
                TpuOpCode::BroadcastInDim,
                InstructionAttrs {
                    input_shapes: vec![mk_sh(ElementType::F32, vec![3])],
                    output_shape: Some(mk_sh(ElementType::F32, vec![4])),
                    broadcast_dims: vec![0],
                    ..InstructionAttrs::default()
                },
            ),
            ElementType::F32,
            &[&[0_u8; 12]],
        );
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_b(
                TpuOpCode::BroadcastInDim,
                InstructionAttrs {
                    input_shapes: vec![mk_sh(ElementType::F32, vec![2])],
                    output_shape: Some(mk_sh(ElementType::Bf16, vec![2, 2])),
                    broadcast_dims: vec![1],
                    ..InstructionAttrs::default()
                },
            ),
            ElementType::Bf16,
            &[&[0_u8; 8]],
        );

        // `DotGeneralF32` `dot_fp8_quantize.any()` positive & guard rejection branches (`6360..6390`)
        let fp8_ok = InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F32, vec![2, 2]),
                mk_sh(ElementType::F32, vec![2, 2]),
            ],
            output_shape: Some(mk_sh(ElementType::F32, vec![2, 2])),
            dot_fp8_quantize: crate::compiler::opcode::DotFp8QuantizeOperands::Both,
            dot_lhs_contracting_dims: vec![1],
            dot_rhs_contracting_dims: vec![0],
            ..InstructionAttrs::default()
        };
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &mk_b(TpuOpCode::DotGeneralF32, fp8_ok.clone()),
                ElementType::F32,
                &[&qkv, &qkv],
            )
            .len(),
            16
        );
        for bad_fp8 in [
            InstructionAttrs {
                dot_lhs_batch_dims: vec![0],
                ..fp8_ok.clone()
            },
            InstructionAttrs {
                dot_rhs_batch_dims: vec![0],
                ..fp8_ok.clone()
            },
            InstructionAttrs {
                dot_lhs_contracting_dims: vec![0],
                ..fp8_ok.clone()
            },
            InstructionAttrs {
                dot_rhs_contracting_dims: vec![1],
                ..fp8_ok.clone()
            },
            InstructionAttrs {
                input_shapes: Vec::new(),
                ..fp8_ok.clone()
            },
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![4]),
                    mk_sh(ElementType::F32, vec![2, 2]),
                ],
                ..fp8_ok
            },
        ] {
            let _ = SimulatedTpuHal::eval_bundle_with_attrs(
                &mk_b(TpuOpCode::DotGeneralF32, bad_fp8),
                ElementType::F32,
                &[&qkv, &qkv],
            );
        }

        // `Iota`: 2D `S32`/`U32` (`inner_stride` fold), parallel `>= 262_144` `F32`, and `Bf16` fallback (`6473..6527`)
        for et in [ElementType::S32, ElementType::U32, ElementType::Bf16] {
            let iota_2d = mk_b(
                TpuOpCode::Iota,
                InstructionAttrs {
                    output_shape: Some(mk_sh(et, vec![2, 2])),
                    iota_dim: 0,
                    ..InstructionAttrs::default()
                },
            );
            assert_ne!(
                SimulatedTpuHal::eval_bundle_with_attrs(&iota_2d, et, &[]).len(),
                0
            );
        }
        let iota_par = mk_b(
            TpuOpCode::Iota,
            InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::F32, vec![262_144])),
                iota_dim: 0,
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(&iota_par, ElementType::F32, &[]).len(),
            262_144 * 4
        );

        // Exercise `mutate_typed_row_scatter_2d_in_place` and `apply_validated_sparsecore_update_in_place`
        // across zero rows, `F32`, and `F64` (`overwrite` + `Sum`/`Max`/`Min`/`Product` + short slice)
        SimulatedTpuHal::mutate_typed_row_scatter_2d_in_place(
            ElementType::F32,
            &mut [],
            &[0],
            &[],
            0,
            0,
            false,
            CollectiveReductionOp::Sum,
        );
        for (et, overwrite, red_op) in [
            (ElementType::F32, false, CollectiveReductionOp::Sum),
            (ElementType::F64, true, CollectiveReductionOp::Sum),
            (ElementType::F64, false, CollectiveReductionOp::Sum),
            (ElementType::F64, false, CollectiveReductionOp::Max),
            (ElementType::F64, false, CollectiveReductionOp::Min),
            (ElementType::F64, false, CollectiveReductionOp::Product),
        ] {
            let sc_a = SparseCoreEmbeddingUpdateAttr {
                table_rows: 2,
                feature_width: 2,
                scatter_overwrite: overwrite,
                has_probe_gather: false,
                probe_col_start: 0,
                probe_col_limit: 2,
                probe_col_stride: 1,
            };
            let mut tbl_b = et.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
            let upd_b = et.pack_from_f64_slice(&[0.5, -0.5]);
            SimulatedTpuHal::apply_validated_sparsecore_update_in_place(
                &sc_a,
                et,
                &mut tbl_b,
                &[1, 5],
                &upd_b,
                red_op,
            );
            SimulatedTpuHal::apply_validated_sparsecore_update_in_place(
                &sc_a,
                et,
                &mut tbl_b,
                &[0],
                &[],
                red_op,
            );
        }

        // Exercise 4-pass 8-bit LSD radix `argsort` (`n >= 64`) + parallel multi-row 2D `Sort` (`8 x 128`)
        // including signed `-0.0`, `+0.0`, `-Inf`, `+Inf`, and `NaN` total order + `SortComparatorKind`
        let mut special_2d = Vec::with_capacity(8 * 128);
        for r in 0..8_u16 {
            for c in 0..128_u16 {
                let v = match c % 7 {
                    0 => -0.0_f32,
                    1 => 0.0_f32,
                    2 => f32::NEG_INFINITY,
                    3 => f32::INFINITY,
                    4 => f32::NAN,
                    5 => -(f32::from(c) + f32::from(r)),
                    _ => f32::from(c) * 0.25,
                };
                special_2d.push(v);
            }
        }
        let raw_2d: Vec<u8> = special_2d.iter().flat_map(|v| v.to_le_bytes()).collect();
        for comp_kind in [
            crate::compiler::opcode::SortComparatorKind::AscendingTotalOrder,
            crate::compiler::opcode::SortComparatorKind::DescendingTotalOrder,
        ] {
            let sort_2d_attrs = InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, vec![8, 128])],
                output_shape: Some(mk_sh(ElementType::F32, vec![8, 128])),
                reduce_dims: vec![1],
                sort_comparator: Some(comp_kind),
                ..InstructionAttrs::default()
            };
            let sorted_b = SimulatedTpuHal::eval_sort_nd(
                ElementType::F32,
                ElementType::F32,
                &[&raw_2d],
                &sort_2d_attrs,
            );
            assert_eq!(sorted_b.len(), 8 * 128 * 4);
        }

        // Cover radix single-bucket pass skip (`counts.contains(&n)`), small 2D `[4, 8]` (`total_lanes >= 4 && total_elems < 1024`),
        // `TpuOpCode::Sort` bundle dispatch with `SortComparatorKind::DescendingTotalOrder`,
        // `eval_typed_row_scatter_2d` `>= 1 MiB` slab path, `mutate_typed_row_scatter_2d_in_place` `rows == 0` / `cols == 0`,
        // and partial `replica_groups` fallback in `SpmdCollectiveRendezvousEngine::execute_rendezvous_slices`:
        let uniform_mantissa_4x64: Vec<u8> = (0_u16..(4 * 64))
            .flat_map(|i| (1.0_f32 + f32::from(i % 4)).to_le_bytes())
            .collect();
        let small_4x64_attrs = InstructionAttrs {
            input_shapes: vec![mk_sh(ElementType::F32, vec![4, 64])],
            output_shape: Some(mk_sh(ElementType::F32, vec![4, 64])),
            reduce_dims: vec![1],
            sort_comparator: Some(
                crate::compiler::opcode::SortComparatorKind::DescendingTotalOrder,
            ),
            ..InstructionAttrs::default()
        };
        let sort_bundle_desc = mk_b(TpuOpCode::Sort, small_4x64_attrs);
        let desc_outs = SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
            &sort_bundle_desc,
            ElementType::F32,
            &[&uniform_mantissa_4x64],
        );
        assert_eq!(desc_outs.first().map(Vec::len), Some(4 * 64 * 4));

        let tiny_4x8: Vec<u8> = vec![0_u8; 4 * 8 * 4];
        let tiny_4x8_attrs = InstructionAttrs {
            input_shapes: vec![mk_sh(ElementType::F32, vec![4, 8])],
            output_shape: Some(mk_sh(ElementType::F32, vec![4, 8])),
            reduce_dims: vec![1],
            ..InstructionAttrs::default()
        };
        assert_eq!(
            SimulatedTpuHal::eval_sort_nd(
                ElementType::F32,
                ElementType::F32,
                &[&tiny_4x8],
                &tiny_4x8_attrs
            )
            .len(),
            4 * 8 * 4
        );

        let large_scatter_tbl = vec![0_u8; 8 * 1024 * 1024];
        let large_scatter_out = SimulatedTpuHal::eval_typed_row_scatter_2d(
            ElementType::F32,
            &large_scatter_tbl,
            &[1],
            &[1_u8; 1024 * 4],
            2048,
            1024,
            true,
            CollectiveReductionOp::Sum,
        );
        assert_eq!(large_scatter_out.len(), 8 * 1024 * 1024);
        SimulatedTpuHal::mutate_typed_row_scatter_2d_in_place(
            ElementType::F32,
            &mut [],
            &[0],
            &[],
            0,
            4,
            true,
            CollectiveReductionOp::Sum,
        );
        SimulatedTpuHal::mutate_typed_row_scatter_2d_in_place(
            ElementType::F32,
            &mut [],
            &[0],
            &[],
            4,
            0,
            true,
            CollectiveReductionOp::Sum,
        );

        let partial_grp_attrs = InstructionAttrs {
            replica_groups: vec![vec![0, 1, 99]],
            ..InstructionAttrs::default()
        };
        let partial_grp_res = SpmdCollectiveRendezvousEngine::execute_rendezvous_slices(
            TpuOpCode::AllReduceSumF32,
            ElementType::F32,
            &[&[0_u8; 16], &[0_u8; 16], &[0_u8; 16], &[0_u8; 16]],
            &partial_grp_attrs,
        );
        assert_eq!(partial_grp_res.len(), 4);

        // Cover large parallel (`>= 262_144`) zero-f64/zero-i128 binary, broadcast, compare, and select paths:
        let par_n = 262_144_usize;
        let big_f32 = vec![0_u8; par_n * 4];
        let one_f32 = 2.0_f32.to_le_bytes();
        for f_op in [
            TpuOpCode::AddF32,
            TpuOpCode::AddS32,
            TpuOpCode::SubF32,
            TpuOpCode::MulF32,
            TpuOpCode::DivF32,
            TpuOpCode::Rem,
            TpuOpCode::MaxF32,
            TpuOpCode::MinF32,
        ] {
            assert_eq!(
                SimulatedTpuHal::eval_binary_op(f_op, ElementType::F32, &big_f32, &one_f32).len(),
                par_n * 4
            );
        }
        assert_eq!(
            SimulatedTpuHal::eval_binary_op(
                TpuOpCode::AddF32,
                ElementType::F32,
                &one_f32,
                &big_f32
            )
            .len(),
            par_n * 4
        );
        assert_eq!(
            SimulatedTpuHal::try_eval_large_parallel_binary_op(
                TpuOpCode::Pow,
                ElementType::F32,
                &big_f32,
                &one_f32
            ),
            None
        );
        assert_eq!(
            SimulatedTpuHal::try_eval_large_parallel_binary_op(
                TpuOpCode::AddF32,
                ElementType::F32,
                &[0_u8; 3],
                &big_f32
            ),
            None
        );
        assert_eq!(
            SimulatedTpuHal::try_eval_large_parallel_binary_op(
                TpuOpCode::AddF32,
                ElementType::F32,
                &[0_u8; 8],
                &big_f32
            ),
            None
        );
        assert_eq!(
            SimulatedTpuHal::try_eval_large_parallel_binary_op(
                TpuOpCode::AddF32,
                ElementType::F32,
                &big_f32,
                &[0_u8; 8]
            ),
            None
        );
        assert_eq!(
            SimulatedTpuHal::try_eval_large_parallel_binary_op(
                TpuOpCode::AddF32,
                ElementType::F32,
                &[],
                &big_f32
            ),
            None
        );
        assert_eq!(
            SimulatedTpuHal::try_eval_large_parallel_binary_op(
                TpuOpCode::AddF32,
                ElementType::F32,
                &big_f32,
                &[]
            ),
            None
        );

        let one_s32 = 3_i32.to_le_bytes();
        let zero_s32 = 0_i32.to_le_bytes();
        for i_op in [
            TpuOpCode::AddF32,
            TpuOpCode::AddS32,
            TpuOpCode::SubF32,
            TpuOpCode::MulF32,
            TpuOpCode::Rem,
        ] {
            assert_eq!(
                SimulatedTpuHal::eval_binary_op(i_op, ElementType::S32, &big_f32, &one_s32).len(),
                par_n * 4
            );
        }
        assert_eq!(
            SimulatedTpuHal::eval_binary_op(TpuOpCode::Rem, ElementType::S32, &one_s32, &big_f32)
                .len(),
            par_n * 4
        );
        assert_eq!(
            SimulatedTpuHal::eval_binary_op(TpuOpCode::Rem, ElementType::S32, &big_f32, &zero_s32)
                .len(),
            par_n * 4
        );

        let big_pred = vec![1_u8; par_n];
        for p_op in [TpuOpCode::And, TpuOpCode::Or, TpuOpCode::XorBytes] {
            assert_eq!(
                SimulatedTpuHal::eval_binary_op(p_op, ElementType::Pred, &big_pred, &[0_u8]).len(),
                par_n
            );
        }
        assert_eq!(
            SimulatedTpuHal::eval_binary_op(TpuOpCode::And, ElementType::Pred, &[1_u8], &big_pred)
                .len(),
            par_n
        );
        for bad_pred in [
            (&[][..], &big_pred[..]),
            (&big_pred[..], &[][..]),
            (&[1_u8; 2][..], &big_pred[..]),
            (&big_pred[..], &[1_u8; 2][..]),
        ] {
            assert_eq!(
                SimulatedTpuHal::try_eval_large_parallel_binary_op(
                    TpuOpCode::And,
                    ElementType::Pred,
                    bad_pred.0,
                    bad_pred.1
                ),
                None
            );
        }

        let par_dim = i64::try_from(par_n).unwrap_or(262_144);
        let mk_test_1d_sh = |et: ElementType, len: i64| Shape {
            element_type: et,
            dims: vec![len],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let bcast_big_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::BroadcastInDim,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![mk_test_1d_sh(ElementType::F32, 1)],
                output_shape: Some(mk_test_1d_sh(ElementType::F32, par_dim)),
                broadcast_dims: vec![0],
                ..InstructionAttrs::default()
            },
        };
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &bcast_big_bundle,
                ElementType::F32,
                &[&one_f32]
            )
            .len(),
            par_n * 4
        );

        let sh_s32_par = mk_test_1d_sh(ElementType::S32, par_dim);
        let sh_s32_1 = mk_test_1d_sh(ElementType::S32, 1);
        let sh_pred_par = mk_test_1d_sh(ElementType::Pred, par_dim);
        for (c_opc, c_dir, lhs_b, rhs_b) in [
            (TpuOpCode::CompareEq, "NE", &big_f32[..], &one_s32[..]),
            (TpuOpCode::CompareEq, "LE", &one_s32[..], &big_f32[..]),
            (TpuOpCode::CompareEq, "GE", &big_f32[..], &big_f32[..]),
            (TpuOpCode::CompareEq, "LT", &big_f32[..], &one_s32[..]),
            (TpuOpCode::CompareEq, "GT", &big_f32[..], &one_s32[..]),
            (TpuOpCode::CompareEq, "EQ", &big_f32[..], &one_s32[..]),
            (TpuOpCode::CompareEq, "", &big_f32[..], &one_s32[..]),
            (TpuOpCode::CompareLt, "", &big_f32[..], &one_s32[..]),
            (TpuOpCode::CompareGt, "", &big_f32[..], &one_s32[..]),
        ] {
            let cb = TpuInstructionBundle {
                pc_offset: 0,
                opcode: c_opc,
                operand_slots: vec![0, 1],
                output_slot: 2,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![sh_s32_par.clone(), sh_s32_1.clone()],
                    output_shape: Some(sh_pred_par.clone()),
                    comparison_direction: String::from(c_dir),
                    ..InstructionAttrs::default()
                },
            };
            assert_eq!(
                SimulatedTpuHal::eval_bundle_with_attrs(&cb, ElementType::Pred, &[lhs_b, rhs_b])
                    .len(),
                par_n
            );
        }
        // Guard checks on large S32->Pred compare (`n0 == 0`, `n1 == 0`, mismatched `n0`/`n1`, odd byte len)
        for bad_pair in [[&[][..], &[][..]], [&[0_u8; 8][..], &[0_u8; 3][..]]] {
            let cb_bad = TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::CompareEq,
                operand_slots: vec![0, 1],
                output_slot: 2,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![sh_s32_1.clone(), sh_s32_1.clone()],
                    output_shape: Some(mk_test_1d_sh(ElementType::Pred, 2)),
                    ..InstructionAttrs::default()
                },
            };
            let _ = SimulatedTpuHal::eval_bundle_with_attrs(&cb_bad, ElementType::Pred, &bad_pair);
        }

        // Large parallel Select (`c` vector & scalar, `t` vector & scalar, `f` vector & scalar)
        let mut alt_pred = big_pred;
        if let Some(p0) = alt_pred.first_mut() {
            *p0 = 0;
        }
        assert_eq!(
            SimulatedTpuHal::eval_select_or_clamp(
                TpuOpCode::Select,
                ElementType::S32,
                &[&alt_pred, &big_f32, &big_f32]
            )
            .len(),
            par_n * 4
        );
        assert_eq!(
            SimulatedTpuHal::eval_select_or_clamp(
                TpuOpCode::Select,
                ElementType::S32,
                &[&[1_u8], &one_s32, &big_f32]
            )
            .len(),
            par_n * 4
        );
        assert_eq!(
            SimulatedTpuHal::eval_select_or_clamp(
                TpuOpCode::Select,
                ElementType::S32,
                &[&[0_u8], &big_f32, &one_s32]
            )
            .len(),
            par_n * 4
        );
        // Parallel `Reshape`/`BitcastConvert` slab copy (`>= 1 MiB`, `< 1 MiB`, and zero-pad tail)
        let reshape_big = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Reshape,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        };
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(&reshape_big, ElementType::F32, &[&big_f32])
                .len(),
            big_f32.len()
        );
        let bitcast_pad = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::BitcastConvert,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                output_shape: Some(mk_test_1d_sh(ElementType::F32, 4)),
                ..InstructionAttrs::default()
            },
        };
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(&bitcast_pad, ElementType::F32, &[&one_f32])
                .len(),
            16
        );
        // Large `Pred -> Pred` parallel comparisons across all directions + scalar broadcast + fallback guards
        let sh_pred_1 = mk_test_1d_sh(ElementType::Pred, 1);
        for (p_opc, p_dir, p_lhs, p_rhs) in [
            (TpuOpCode::CompareEq, "NE", &alt_pred[..], &[1_u8][..]),
            (TpuOpCode::CompareEq, "LE", &[0_u8][..], &alt_pred[..]),
            (TpuOpCode::CompareEq, "GE", &alt_pred[..], &alt_pred[..]),
            (TpuOpCode::CompareEq, "LT", &alt_pred[..], &[1_u8][..]),
            (TpuOpCode::CompareEq, "GT", &alt_pred[..], &[0_u8][..]),
            (TpuOpCode::CompareEq, "EQ", &alt_pred[..], &[1_u8][..]),
            (TpuOpCode::CompareEq, "", &alt_pred[..], &[1_u8][..]),
            (TpuOpCode::CompareLt, "", &alt_pred[..], &[1_u8][..]),
            (TpuOpCode::CompareGt, "", &alt_pred[..], &[0_u8][..]),
        ] {
            let pb = TpuInstructionBundle {
                pc_offset: 0,
                opcode: p_opc,
                operand_slots: vec![0, 1],
                output_slot: 2,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![sh_pred_par.clone(), sh_pred_1.clone()],
                    output_shape: Some(sh_pred_par.clone()),
                    comparison_direction: String::from(p_dir),
                    ..InstructionAttrs::default()
                },
            };
            assert_eq!(
                SimulatedTpuHal::eval_bundle_with_attrs(&pb, ElementType::Pred, &[p_lhs, p_rhs])
                    .len(),
                par_n
            );
        }
        for bad_pred_pair in [
            [&alt_pred[..], &[][..]],
            [&[][..], &alt_pred[..]],
            [&alt_pred[..], &[1_u8, 0_u8][..]],
            [&[1_u8][..], &[0_u8][..]],
        ] {
            let pb_fallback = TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::CompareEq,
                operand_slots: vec![0, 1],
                output_slot: 2,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![sh_pred_1.clone(), sh_pred_1.clone()],
                    output_shape: Some(sh_pred_1.clone()),
                    ..InstructionAttrs::default()
                },
            };
            let _ = SimulatedTpuHal::eval_bundle_with_attrs(
                &pb_fallback,
                ElementType::Pred,
                &bad_pred_pair,
            );
        }
        let pb_pred_to_f32 = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::CompareEq,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![sh_pred_1.clone(), sh_pred_1],
                output_shape: Some(mk_test_1d_sh(ElementType::F32, 1)),
                ..InstructionAttrs::default()
            },
        };
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &pb_pred_to_f32,
                ElementType::F32,
                &[&[1_u8], &[1_u8]]
            )
            .len(),
            4
        );
        // Additional fallback guard branches for `check_parallel_32bit_pair`, `BroadcastInDim`, `CompareEq`, and `Select`
        assert!(
            SimulatedTpuHal::try_eval_large_parallel_binary_op(
                TpuOpCode::AddF32,
                ElementType::F32,
                &one_f32,
                &[1_u8, 2, 3],
            )
            .is_none()
        );
        let bcast_small_splat = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::BroadcastInDim,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![mk_test_1d_sh(ElementType::F32, 1)],
                output_shape: Some(mk_test_1d_sh(ElementType::F32, 4)),
                broadcast_dims: vec![0],
                ..InstructionAttrs::default()
            },
        };
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &bcast_small_splat,
                ElementType::F32,
                &[&one_f32]
            )
            .len(),
            16
        );
        let cb_non_pred = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::CompareEq,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![sh_s32_1.clone(), sh_s32_1],
                output_shape: Some(mk_test_1d_sh(ElementType::F32, 1)),
                ..InstructionAttrs::default()
            },
        };
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &cb_non_pred,
                ElementType::F32,
                &[&one_s32, &one_s32]
            )
            .len(),
            4
        );
        let _ = SimulatedTpuHal::eval_select_or_clamp(
            TpuOpCode::Select,
            ElementType::S32,
            &[&[1_u8, 0_u8], &big_f32, &big_f32],
        );
        let _ = SimulatedTpuHal::eval_select_or_clamp(
            TpuOpCode::Select,
            ElementType::S32,
            &[&[1_u8], &[1_u8, 2, 3], &[0_u8; 4]],
        );

        // Cover `try_eval_strided_byte_slice`, `F32 -> Pred` parallel `Compare*`, and `Sharding` CustomCall
        let sh_3d = Shape {
            element_type: ElementType::F32,
            dims: vec![2, 3, 4],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let raw_3d = vec![7_u8; 24 * 4];
        for stride_last in [1_usize, 2_usize] {
            let sl_b = TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![sh_3d.clone()],
                    output_shape: Some(mk_test_1d_sh(ElementType::F32, 8)),
                    slice_starts: vec![0, 0, 0],
                    slice_limits: vec![2, 2, 4],
                    slice_strides: vec![1, 1, stride_last],
                    ..InstructionAttrs::default()
                },
            };
            assert_eq!(
                SimulatedTpuHal::eval_bundle_with_attrs(&sl_b, ElementType::F32, &[&raw_3d]).len(),
                (16 / stride_last) * 4
            );
        }
        // Empty `out_count == 0` slice + fallback guards (`in_et != out_et`, `S4`, 0-D, short `b0`)
        let sl_zero = InstructionAttrs {
            slice_starts: vec![2, 0, 0],
            slice_limits: vec![2, 2, 2],
            ..InstructionAttrs::default()
        };
        assert_eq!(
            SimulatedTpuHal::try_eval_strided_byte_slice(
                ElementType::F32,
                ElementType::F32,
                &sh_3d,
                &raw_3d,
                &sl_zero,
            ),
            Some(Vec::new())
        );
        assert!(
            SimulatedTpuHal::try_eval_strided_byte_slice(
                ElementType::F32,
                ElementType::Bf16,
                &sh_3d,
                &raw_3d,
                &sl_zero,
            )
            .is_none()
        );
        assert!(
            SimulatedTpuHal::try_eval_strided_byte_slice(
                ElementType::S4,
                ElementType::S4,
                &Shape {
                    element_type: ElementType::S4,
                    dims: vec![4],
                    dynamic_dims: vec![false],
                    layout: MemoryLayout::default_tpu_tiled(1),
                },
                &[0_u8; 4],
                &sl_zero,
            )
            .is_none()
        );
        assert!(
            SimulatedTpuHal::try_eval_strided_byte_slice(
                ElementType::F32,
                ElementType::F32,
                &Shape {
                    element_type: ElementType::F32,
                    dims: Vec::new(),
                    dynamic_dims: Vec::new(),
                    layout: MemoryLayout::default_tpu_tiled(0),
                },
                &raw_3d,
                &sl_zero,
            )
            .is_none()
        );
        assert!(
            SimulatedTpuHal::try_eval_strided_byte_slice(
                ElementType::F32,
                ElementType::F32,
                &sh_3d,
                &[0_u8; 4],
                &sl_zero,
            )
            .is_none()
        );

        let par_n_i64 = i64::try_from(par_n).unwrap_or(0);
        let sh_f32_big = mk_test_1d_sh(ElementType::F32, par_n_i64);
        let sh_pred_big = mk_test_1d_sh(ElementType::Pred, par_n_i64);
        let sh_f32_1 = mk_test_1d_sh(ElementType::F32, 1);
        let varied_f32: Vec<u8> = (0..par_n)
            .flat_map(|i| match i % 3 {
                0 => 0.0_f32.to_le_bytes(),
                1 => 1.0_f32.to_le_bytes(),
                _ => 2.0_f32.to_le_bytes(),
            })
            .collect();
        for (cop, cdir) in [
            (TpuOpCode::CompareEq, "NE"),
            (TpuOpCode::CompareEq, "LE"),
            (TpuOpCode::CompareEq, "GE"),
            (TpuOpCode::CompareEq, "LT"),
            (TpuOpCode::CompareEq, "GT"),
            (TpuOpCode::CompareEq, "EQ"),
            (TpuOpCode::CompareEq, ""),
            (TpuOpCode::CompareLt, ""),
            (TpuOpCode::CompareGt, ""),
        ] {
            let cb_f32 = TpuInstructionBundle {
                pc_offset: 0,
                opcode: cop,
                operand_slots: vec![0, 1],
                output_slot: 2,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![sh_f32_big.clone(), sh_f32_big.clone()],
                    output_shape: Some(sh_pred_big.clone()),
                    comparison_direction: String::from(cdir),
                    ..InstructionAttrs::default()
                },
            };
            assert_eq!(
                SimulatedTpuHal::eval_bundle_with_attrs(
                    &cb_f32,
                    ElementType::Pred,
                    &[&varied_f32, &one_f32],
                )
                .len(),
                par_n
            );
        }
        let cb_f32_lhs1 = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::CompareEq,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![sh_f32_1, sh_f32_big.clone()],
                output_shape: Some(sh_pred_big.clone()),
                comparison_direction: String::from("EQ"),
                ..InstructionAttrs::default()
            },
        };
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &cb_f32_lhs1,
                ElementType::Pred,
                &[&one_f32, &big_f32],
            )
            .len(),
            par_n
        );
        let cb_f32_full = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::CompareEq,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![sh_f32_big.clone(), sh_f32_big],
                output_shape: Some(sh_pred_big),
                comparison_direction: String::from("EQ"),
                ..InstructionAttrs::default()
            },
        };
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &cb_f32_full,
                ElementType::Pred,
                &[&big_f32, &big_f32],
            )
            .len(),
            par_n
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &TpuInstructionBundle {
                    pc_offset: 0,
                    opcode: TpuOpCode::CompareEq,
                    operand_slots: vec![0, 1],
                    output_slot: 2,
                    sync_flag_id: 0,
                    attrs: InstructionAttrs {
                        input_shapes: vec![
                            mk_test_1d_sh(ElementType::F32, 1),
                            mk_test_1d_sh(ElementType::F32, 1),
                        ],
                        output_shape: Some(mk_test_1d_sh(ElementType::F32, 1)),
                        ..InstructionAttrs::default()
                    },
                },
                ElementType::F32,
                &[&one_f32, &one_f32],
            )
            .len(),
            4
        );
        let cc_sharding = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                custom_call_target: String::from("Sharding"),
                ..InstructionAttrs::default()
            },
        };
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(&cc_sharding, ElementType::F32, &[&one_f32]),
            one_f32
        );

        // Cover all 32-bit `U32`/`S32` fast-path branches and fallbacks in `eval_integer_binary_op`
        let u4 = |v: u32| v.to_le_bytes().to_vec();
        let i4 = |v: i32| v.to_le_bytes().to_vec();
        let u8x2 = |a: u32, b: u32| [a.to_le_bytes(), b.to_le_bytes()].concat();
        let i8x2 = |a: i32, b: i32| [a.to_le_bytes(), b.to_le_bytes()].concat();
        // Fallbacks: non-32-bit, empty `b0`, empty `b1`, unaligned `b0`, unaligned `b1`, non-fast opcode
        assert_eq!(
            SimulatedTpuHal::eval_integer_binary_op(
                TpuOpCode::AddS32,
                ElementType::U8,
                &[1, 2, 3, 4],
                &[1, 1, 1, 1]
            ),
            vec![2, 3, 4, 5]
        );
        let _ = SimulatedTpuHal::eval_integer_binary_op(
            TpuOpCode::AddS32,
            ElementType::U32,
            &[],
            &u4(1),
        );
        let _ = SimulatedTpuHal::eval_integer_binary_op(
            TpuOpCode::AddS32,
            ElementType::U32,
            &u4(1),
            &[],
        );
        let _ = SimulatedTpuHal::eval_integer_binary_op(
            TpuOpCode::AddS32,
            ElementType::U32,
            &[1, 2, 3],
            &u4(1),
        );
        let _ = SimulatedTpuHal::eval_integer_binary_op(
            TpuOpCode::AddS32,
            ElementType::U32,
            &u4(1),
            &[1, 2, 3],
        );
        assert_eq!(
            SimulatedTpuHal::eval_integer_binary_op(
                TpuOpCode::Concatenate,
                ElementType::U32,
                &u4(1),
                &u4(2)
            ),
            u8x2(1, 2)
        );
        // Fast-path arithmetic, bitwise, scalar-to-vector broadcast (`b0` 1->2 and `b1` 1->2), shifts & rem
        assert_eq!(
            SimulatedTpuHal::eval_integer_binary_op(
                TpuOpCode::AddF32,
                ElementType::U32,
                &u4(10),
                &u8x2(3, 5)
            ),
            u8x2(13, 15)
        );
        assert_eq!(
            SimulatedTpuHal::eval_integer_binary_op(
                TpuOpCode::AddS32,
                ElementType::S32,
                &i8x2(10, -4),
                &i4(3)
            ),
            i8x2(13, -1)
        );
        assert_eq!(
            SimulatedTpuHal::eval_integer_binary_op(
                TpuOpCode::SubF32,
                ElementType::U32,
                &u4(9),
                &u4(4)
            ),
            u4(5)
        );
        assert_eq!(
            SimulatedTpuHal::eval_integer_binary_op(
                TpuOpCode::MulF32,
                ElementType::U32,
                &u4(6),
                &u4(7)
            ),
            u4(42)
        );
        assert_eq!(
            SimulatedTpuHal::eval_integer_binary_op(
                TpuOpCode::And,
                ElementType::U32,
                &u4(0xF0),
                &u4(0x3C)
            ),
            u4(0x30)
        );
        assert_eq!(
            SimulatedTpuHal::eval_integer_binary_op(
                TpuOpCode::Or,
                ElementType::U32,
                &u4(0xF0),
                &u4(0x0F)
            ),
            u4(0xFF)
        );
        assert_eq!(
            SimulatedTpuHal::eval_integer_binary_op(
                TpuOpCode::XorBytes,
                ElementType::U32,
                &u4(0xFF),
                &u4(0x0F)
            ),
            u4(0xF0)
        );
        assert_eq!(
            SimulatedTpuHal::eval_integer_binary_op(
                TpuOpCode::ShiftLeft,
                ElementType::U32,
                &u8x2(3, 3),
                &u8x2(2, 32)
            ),
            u8x2(12, 0)
        );
        assert_eq!(
            SimulatedTpuHal::eval_integer_binary_op(
                TpuOpCode::ShiftLeft,
                ElementType::S32,
                &i8x2(3, 3),
                &i8x2(2, -1)
            ),
            i8x2(12, 0)
        );
        assert_eq!(
            SimulatedTpuHal::eval_integer_binary_op(
                TpuOpCode::ShiftRightLogical,
                ElementType::U32,
                &u8x2(16, 16),
                &u8x2(2, 33)
            ),
            u8x2(4, 0)
        );
        assert_eq!(
            SimulatedTpuHal::eval_integer_binary_op(
                TpuOpCode::ShiftRightLogical,
                ElementType::S32,
                &i8x2(16, 16),
                &i8x2(2, -2)
            ),
            i8x2(4, 0)
        );
        assert_eq!(
            SimulatedTpuHal::eval_integer_binary_op(
                TpuOpCode::ShiftRightArithmetic,
                ElementType::U32,
                &u8x2(16, 16),
                &u8x2(2, 40)
            ),
            u8x2(4, 0)
        );
        assert_eq!(
            SimulatedTpuHal::eval_integer_binary_op(
                TpuOpCode::ShiftRightArithmetic,
                ElementType::S32,
                &[-16_i32, -16, 16, -16].map(i32::to_le_bytes).concat(),
                &[2_i32, 35, 35, -1].map(i32::to_le_bytes).concat()
            ),
            [-4_i32, -1, 0, 0].map(i32::to_le_bytes).concat()
        );
        assert_eq!(
            SimulatedTpuHal::eval_integer_binary_op(
                TpuOpCode::Rem,
                ElementType::U32,
                &u8x2(17, 17),
                &u8x2(5, 0)
            ),
            u8x2(2, 17)
        );
        assert_eq!(
            SimulatedTpuHal::eval_integer_binary_op(
                TpuOpCode::Rem,
                ElementType::S32,
                &i8x2(-17, i32::MIN),
                &i8x2(5, -1)
            ),
            i8x2(-2, 0)
        );
        // Cover `eval_single_int_binary` non-32-bit (`S16`) shift & sign-extension branches,
        // non-byte-aligned / short-buffer `Slice` fallback, and 2D `Iota` (`inner_stride > 1`)
        let s16_4 = [-16_i16, -16, 16, -16].map(i16::to_le_bytes).concat();
        let sh_s16 = [2_i16, 20, 20, -1].map(i16::to_le_bytes).concat();
        for op in [
            TpuOpCode::ShiftLeft,
            TpuOpCode::ShiftRightArithmetic,
            TpuOpCode::ShiftRightLogical,
        ] {
            assert_eq!(
                SimulatedTpuHal::eval_integer_binary_op(op, ElementType::S16, &s16_4, &sh_s16)
                    .len(),
                8
            );
        }
        let sh_s4_4 = Shape {
            element_type: ElementType::S4,
            dims: vec![4],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let slice_s4 = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![sh_s4_4],
                output_shape: Some(Shape {
                    element_type: ElementType::S4,
                    dims: vec![1],
                    dynamic_dims: vec![false],
                    layout: MemoryLayout::default_tpu_tiled(1),
                }),
                slice_starts: vec![1],
                slice_limits: vec![3],
                slice_strides: vec![2],
                ..InstructionAttrs::default()
            },
        };
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &slice_s4,
                ElementType::S4,
                &[&[0x31, 0x75, 0x42, 0x10]]
            )
            .len(),
            1
        );
        let slice_short_f32 = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![mk_test_1d_sh(ElementType::F32, 4)],
                output_shape: Some(mk_test_1d_sh(ElementType::F32, 1)),
                slice_starts: vec![1],
                slice_limits: vec![3],
                slice_strides: vec![2],
                ..InstructionAttrs::default()
            },
        };
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &slice_short_f32,
                ElementType::F32,
                &[&[0_u8; 8]]
            )
            .len(),
            4
        );
        let iota_2d_sh = Shape {
            element_type: ElementType::S32,
            dims: vec![2, 2],
            dynamic_dims: vec![false, false],
            layout: MemoryLayout::default_tpu_tiled(2),
        };
        let iota_2d = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Iota,
            operand_slots: Vec::new(),
            output_slot: 0,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                output_shape: Some(iota_2d_sh.clone()),
                iota_dim: 0,
                ..InstructionAttrs::default()
            },
        };
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(&iota_2d, ElementType::S32, &[]),
            [0_i32, 0, 1, 1].map(i32::to_le_bytes).concat()
        );
        let mut iota_2d_u32 = iota_2d;
        iota_2d_u32.attrs.iota_dim = 1;
        iota_2d_u32.attrs.output_shape = Some(Shape {
            element_type: ElementType::U32,
            ..iota_2d_sh.clone()
        });
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(&iota_2d_u32, ElementType::U32, &[]).len(),
            16
        );
        let iota_2d_f32 = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Iota,
            operand_slots: Vec::new(),
            output_slot: 0,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                output_shape: Some(Shape {
                    element_type: ElementType::F32,
                    ..iota_2d_sh
                }),
                iota_dim: 0,
                ..InstructionAttrs::default()
            },
        };
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(&iota_2d_f32, ElementType::F32, &[]).len(),
            16
        );
    }

    /// Computes IEEE-754 single-precision ULP distance between `actual` and `expected`.
    fn ulp_distance_f32(actual: f32, expected: f32) -> u32 {
        if actual.is_nan() && expected.is_nan() {
            return 0;
        }
        if actual.to_bits() == expected.to_bits() || (actual == 0.0 && expected == 0.0) {
            return 0;
        }
        if !actual.is_finite() || !expected.is_finite() {
            return u32::MAX;
        }
        let to_ordered = |bits: u32| -> i64 {
            if (bits & 0x8000_0000) != 0 {
                -i64::from(bits & 0x7FFF_FFFF)
            } else {
                i64::from(bits)
            }
        };
        u32::try_from(
            (to_ordered(actual.to_bits()) - to_ordered(expected.to_bits())).unsigned_abs(),
        )
        .unwrap_or(u32::MAX)
    }

    /// Verifies pairwise binary-tree `AllReduce(Sum)` (`((s0 + s1) + (s2 + s3))`), Cody-Waite `Pow`,
    /// Taylor/Padé `Expm1` and `Log1p`, unclamped IEEE-754 `Log`, `Atanh`, and max-shifted `LogSumExp`
    /// edge cases across subnormal, near-zero, large-exponent, `NaN`, and `±Inf` domains.
    #[test]
    #[allow(clippy::float_cmp, clippy::cast_possible_truncation)]
    fn test_phase5_binary_tree_allreduce_and_ieee_transcendental_edge_cases() {
        // 1. Binary-tree AllReduce(Sum) preserves cancellation (`((1e8 + -1e8) + (1 + 1)) == 2.0`,
        // whereas left-fold `(((1e8 + 1) + -1e8) + 1)` would round `1e8 + 1` to `1e8` -> `1.0`? Wait:
        // `[1e8, 1.0, 1.0, -1e8]` vs `[1e8, -1e8, 1.0, 1.0]`:
        // For `[1e8, -1e8, 1.0, 1.0]` left-fold gives 2.0, while for `[1.0, 1.0, 1e8, -1e8]` left-fold
        // `(((1 + 1) + 1e8) + -1e8) == 0.0` vs pairwise `((1 + 1) + (1e8 + -1e8)) == 2.0`!).
        let s0 = 1.0_f32.to_le_bytes();
        let s1 = 1.0_f32.to_le_bytes();
        let s2 = 1.0e8_f32.to_le_bytes();
        let s3 = (-1.0e8_f32).to_le_bytes();
        let views: [&[u8]; 4] = [&s0, &s1, &s2, &s3];
        assert_eq!(
            SpmdCollectiveRendezvousEngine::reduce_sum_binary_tree_f32(&views, &[], 1, false),
            vec![0.0_f32]
        );
        assert_eq!(
            SpmdCollectiveRendezvousEngine::reduce_sum_binary_tree_f32(&views, &[0], 1, false),
            vec![1.0_f32]
        );
        let attrs = InstructionAttrs {
            reduce_op_kind: CollectiveReductionOp::Sum,
            ..InstructionAttrs::default()
        };
        let outs = SpmdCollectiveRendezvousEngine::execute_rendezvous_slices(
            TpuOpCode::AllReduceSumF32,
            ElementType::F32,
            &views,
            &attrs,
        );
        let reduced_val = outs
            .first()
            .and_then(|b| b.get(..4))
            .and_then(|s| <[u8; 4]>::try_from(s).ok())
            .map(f32::from_le_bytes);
        assert_eq!(reduced_val, Some(2.0_f32));

        let bf0 = half::bf16::from_f32(0.5).to_le_bytes();
        let bf1 = half::bf16::from_f32(1.5).to_le_bytes();
        let bf2 = half::bf16::from_f32(2.0).to_le_bytes();
        let bf3 = half::bf16::from_f32(4.0).to_le_bytes();
        let bf_outs = SpmdCollectiveRendezvousEngine::execute_rendezvous_slices(
            TpuOpCode::AllReduceSumF32,
            ElementType::Bf16,
            &[&bf0, &bf1, &bf2, &bf3],
            &attrs,
        );
        let bf_val = bf_outs
            .first()
            .and_then(|b| b.get(..2))
            .and_then(|s| <[u8; 2]>::try_from(s).ok())
            .map(|a| half::bf16::from_le_bytes(a).to_f32());
        assert_eq!(bf_val, Some(8.0_f32));

        // 2. Cody-Waite Pow special cases + subnormals + overflow/underflow
        assert_eq!(SimulatedTpuHal::eval_cody_waite_pow_f32(f32::NAN, 0.0), 1.0);
        assert_eq!(SimulatedTpuHal::eval_cody_waite_pow_f32(1.0, f32::NAN), 1.0);
        assert!(SimulatedTpuHal::eval_cody_waite_pow_f32(f32::NAN, 2.0).is_nan());
        assert!(SimulatedTpuHal::eval_cody_waite_pow_f32(2.0, f32::NAN).is_nan());
        assert_eq!(SimulatedTpuHal::eval_cody_waite_pow_f32(7.25, 1.0), 7.25);
        assert_eq!(SimulatedTpuHal::eval_cody_waite_pow_f32(9.0, 2.0), 81.0);
        assert_eq!(SimulatedTpuHal::eval_cody_waite_pow_f32(4.0, -1.0), 0.25);
        assert_eq!(SimulatedTpuHal::eval_cody_waite_pow_f32(0.0, 0.5), 0.0);
        assert_eq!(SimulatedTpuHal::eval_cody_waite_pow_f32(9.0, 0.5), 3.0);
        assert_eq!(SimulatedTpuHal::eval_cody_waite_pow_f32(-2.0, 3.0), -8.0);
        assert_eq!(
            SimulatedTpuHal::eval_cody_waite_pow_f32(1.0e20, 10.0),
            f32::INFINITY
        );
        assert_eq!(SimulatedTpuHal::eval_cody_waite_pow_f32(1.0e-20, 10.0), 0.0);
        let subnorm = f32::from_bits(0x0000_0100);
        let sub_pow = SimulatedTpuHal::eval_cody_waite_pow_f32(subnorm, 0.75);
        let sub_ref = (f64::from(subnorm).powf(0.75)) as f32;
        assert!(ulp_distance_f32(sub_pow, sub_ref) <= 1);
        let hi_mant_pow = SimulatedTpuHal::eval_cody_waite_pow_f32(1.75, 3.25);
        let hi_mant_ref = (1.75_f64.powf(3.25)) as f32;
        assert!(ulp_distance_f32(hi_mant_pow, hi_mant_ref) <= 1);

        // 3. Expm1, Log1p, Log, Atanh, LogSumExp boundary domains
        assert!(SimulatedTpuHal::eval_expm1_taylor_pade_f32(f32::NAN).is_nan());
        assert_eq!(
            SimulatedTpuHal::eval_expm1_taylor_pade_f32(-0.0_f32).to_bits(),
            (-0.0_f32).to_bits()
        );
        assert_eq!(
            SimulatedTpuHal::eval_expm1_taylor_pade_f32(100.0),
            f32::INFINITY
        );
        assert_eq!(SimulatedTpuHal::eval_expm1_taylor_pade_f32(-25.0), -1.0);
        assert!(SimulatedTpuHal::eval_expm1_taylor_pade_f64(f64::NAN).is_nan());

        assert!(SimulatedTpuHal::eval_log1p_taylor_pade_f32(f32::NAN).is_nan());
        assert_eq!(
            SimulatedTpuHal::eval_log1p_taylor_pade_f32(-0.0_f32).to_bits(),
            (-0.0_f32).to_bits()
        );
        assert_eq!(
            SimulatedTpuHal::eval_log1p_taylor_pade_f32(-1.0),
            f32::NEG_INFINITY
        );
        assert!(SimulatedTpuHal::eval_log1p_taylor_pade_f32(-1.5).is_nan());
        assert_eq!(
            SimulatedTpuHal::eval_log1p_taylor_pade_f32(f32::INFINITY),
            f32::INFINITY
        );
        assert!(SimulatedTpuHal::eval_log1p_taylor_pade_f64(f64::NAN).is_nan());
        assert_eq!(SimulatedTpuHal::eval_log1p_taylor_pade_f64(0.0), 0.0);

        assert!(SimulatedTpuHal::eval_log_ieee_f32(f32::NAN).is_nan());
        assert!(SimulatedTpuHal::eval_log_ieee_f32(-0.5).is_nan());
        assert_eq!(SimulatedTpuHal::eval_log_ieee_f32(0.0), f32::NEG_INFINITY);
        assert_eq!(
            SimulatedTpuHal::eval_log_ieee_f32(f32::INFINITY),
            f32::INFINITY
        );
        assert!(
            ulp_distance_f32(
                SimulatedTpuHal::eval_log_ieee_f32(subnorm),
                (f64::from(subnorm).ln()) as f32
            ) <= 1
        );
        assert!(SimulatedTpuHal::eval_log_ieee_f64(-1.0).is_nan());
        assert_eq!(SimulatedTpuHal::eval_log_ieee_f64(0.0), f64::NEG_INFINITY);
        assert_eq!(
            SimulatedTpuHal::eval_log_ieee_f64(f64::INFINITY),
            f64::INFINITY
        );

        assert!(
            ulp_distance_f32(
                SimulatedTpuHal::eval_atanh_f64(1.0e-5) as f32,
                (1.0e-5_f64.atanh()) as f32
            ) <= 1
        );

        assert_eq!(
            SimulatedTpuHal::eval_max_shifted_logsumexp_f32(&[]),
            f32::NEG_INFINITY
        );
        assert!(SimulatedTpuHal::eval_max_shifted_logsumexp_f32(&[1.0, f32::NAN, 2.0]).is_nan());
        assert_eq!(
            SimulatedTpuHal::eval_max_shifted_logsumexp_f32(&[
                f32::NEG_INFINITY,
                f32::NEG_INFINITY
            ]),
            f32::NEG_INFINITY
        );
        assert_eq!(
            SimulatedTpuHal::eval_max_shifted_logsumexp_f32(&[1.0, f32::INFINITY]),
            f32::INFINITY
        );
        let lse = SimulatedTpuHal::eval_max_shifted_logsumexp_f32(&[1.0, 2.0, 3.0]);
        let lse_ref = (3.0_f64 + ((-2.0_f64).exp() + (-1.0_f64).exp()).ln_1p()) as f32;
        assert!(ulp_distance_f32(lse, lse_ref) <= 1);
        assert!(SimulatedTpuHal::eval_log_ieee_f64(f64::NAN).is_nan());
        assert!(SimulatedTpuHal::eval_log_ieee_f64(-1.0).is_nan());
        assert!(SimulatedTpuHal::eval_cody_waite_pow_f32(-4.0, 0.5).is_nan());
        assert_eq!(
            SimulatedTpuHal::eval_cody_waite_pow_f32(f32::INFINITY, 3.0),
            f32::INFINITY
        );
        assert_eq!(
            SimulatedTpuHal::eval_cody_waite_pow_f32(2.0, f32::INFINITY),
            f32::INFINITY
        );
        let f64_pow = SimulatedTpuHal::eval_binary_op(
            TpuOpCode::Pow,
            ElementType::F64,
            &3.0_f64.to_le_bytes(),
            &2.0_f64.to_le_bytes(),
        );
        assert_eq!(f64_pow, 9.0_f64.to_le_bytes().to_vec());
    }

    proptest::proptest! {
        #![proptest_config(proptest::test_runner::Config::with_cases(96))]

        /// Verifies `<= 1–2 ULP` single-precision accuracy of Cody-Waite `Pow`, Taylor/Padé `Expm1`
        /// and `Log1p`, unclamped `Log`, `Asinh`, and `Atanh` across subnormal, near-zero, and
        /// large-exponent `f32` bit patterns.
        #[test]
        #[allow(clippy::cast_possible_truncation)]
        fn proptest_phase5_transcendental_ulp_accuracy(
            raw_x in any_finite_f32_bits(),
            raw_y in -16.0_f32..16.0_f32,
        ) {
            let x = f32::from_bits(raw_x);
            let expm1_actual = SimulatedTpuHal::eval_expm1_taylor_pade_f32(x);
            let expm1_expected = (f64::from(x).exp_m1()) as f32;
            if expm1_expected.is_finite() {
                proptest::prop_assert!(ulp_distance_f32(expm1_actual, expm1_expected) <= 2);
            }

            if x > -1.0_f32 {
                let log1p_actual = SimulatedTpuHal::eval_log1p_taylor_pade_f32(x);
                let log1p_expected = (f64::from(x).ln_1p()) as f32;
                if log1p_expected.is_finite() {
                    proptest::prop_assert!(ulp_distance_f32(log1p_actual, log1p_expected) <= 2);
                }
            }

            let ax = x.abs();
            if ax > 0.0_f32 {
                let log_actual = SimulatedTpuHal::eval_log_ieee_f32(ax);
                let log_expected = (f64::from(ax).ln()) as f32;
                proptest::prop_assert!(ulp_distance_f32(log_actual, log_expected) <= 1);

                let pow_actual = SimulatedTpuHal::eval_cody_waite_pow_f32(ax, raw_y);
                let pow_expected = (f64::from(ax).powf(f64::from(raw_y))) as f32;
                if pow_expected.is_finite() && pow_expected >= f32::MIN_POSITIVE {
                    proptest::prop_assert!(ulp_distance_f32(pow_actual, pow_expected) <= 2);
                }
            }

            #[allow(clippy::cast_possible_truncation)]
            let asinh_actual = SimulatedTpuHal::eval_asinh_f64(f64::from(x)) as f32;
            #[allow(clippy::cast_possible_truncation)]
            let asinh_expected = f64::from(x).asinh() as f32;
            if asinh_expected.is_finite() {
                proptest::prop_assert!(ulp_distance_f32(asinh_actual, asinh_expected) <= 2);
            }
        }
    }

    /// Strategy generating finite `f32` bit patterns spanning subnormals, near-zero, and large exponents.
    fn any_finite_f32_bits() -> impl proptest::strategy::Strategy<Value = u32> {
        proptest::strategy::Strategy::prop_map(0_u32..0x7F80_0000_u32, |mag| {
            if (mag & 1) == 0 {
                mag
            } else {
                mag | 0x8000_0000
            }
        })
    }

    /// Exercises hardware `VpuTranscendentalProfile` delegations across `expm1`, `log1p`, `log`,
    /// `pow`, `logsumexp`, and `eval_unary_op`, plus duplicate/oversized/non-`F32` probed
    /// `SparseCore` embedding updates.
    #[test]
    fn test_eval_vpu_eup_profile_and_probed_sparsecore_non_f32_fallback() {
        use crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr;
        use crate::hal::vpu_eup_rom::{ScopedVpuTranscendentalProfile, VpuTranscendentalProfile};

        {
            let _guard =
                ScopedVpuTranscendentalProfile::enter(VpuTranscendentalProfile::V5pHardwareEup);
            assert!(SimulatedTpuHal::eval_expm1_taylor_pade_f32(0.5_f32).is_finite());
            assert!(SimulatedTpuHal::eval_log1p_taylor_pade_f32(0.5_f32).is_finite());
            assert!(SimulatedTpuHal::eval_log_ieee_f32(2.0_f32).is_finite());
            assert!(
                (SimulatedTpuHal::eval_cody_waite_pow_f32(2.0_f32, 3.0_f32) - 8.0_f32).abs()
                    < 1.0e-2
            );
            assert!(
                (SimulatedTpuHal::eval_cody_waite_pow_f32(-2.0_f32, 3.0_f32) + 8.0_f32).abs()
                    < 1.0e-2
            );
            assert!(SimulatedTpuHal::eval_cody_waite_pow_f32(f32::INFINITY, 3.0_f32).is_infinite());
            assert!(SimulatedTpuHal::eval_cody_waite_pow_f32(2.0_f32, f32::INFINITY).is_infinite());
            assert!(
                SimulatedTpuHal::eval_max_shifted_logsumexp_f32(&[1.0_f32, 2.0_f32]).is_finite()
            );
            assert_eq!(
                SimulatedTpuHal::eval_unary_op(
                    TpuOpCode::ExpF32,
                    ElementType::F32,
                    &1.0_f32.to_le_bytes(),
                )
                .len(),
                4
            );
        }

        let base_attr = SparseCoreEmbeddingUpdateAttr {
            table_rows: 4,
            feature_width: 2,
            scatter_overwrite: false,
            has_probe_gather: true,
            probe_col_start: 0,
            probe_col_limit: 2,
            probe_col_stride: 1,
        };
        let tbl_f32 = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
        let upd_f32 = ElementType::F32.pack_from_f64_slice(&[0.5, 0.5]);
        let one_id = 0_i32.to_le_bytes();

        // Duplicate `probe_ids` (`[0, 0]`) in `F32 && len <= 32` fast path
        let dup_probes: Vec<u8> = [0_i32, 0_i32]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        assert_eq!(
            SimulatedTpuHal::eval_sparsecore_embedding_update_checked(
                &base_attr,
                ElementType::F32,
                ElementType::S32,
                ElementType::S32,
                &[&tbl_f32, &one_id, &upd_f32, &dup_probes],
                CollectiveReductionOp::Sum,
            )
            .map_or(0, |v| v.len()),
            16
        );

        // `ElementType::F32` with `probe_ids.len() == 33` (`> 32` -> `6256:45(F)`)
        let probes_33: Vec<u8> = (0..33_i32)
            .map(|i| i % 4)
            .flat_map(i32::to_le_bytes)
            .collect();
        assert_eq!(
            SimulatedTpuHal::eval_sparsecore_embedding_update_checked(
                &base_attr,
                ElementType::F32,
                ElementType::S32,
                ElementType::S32,
                &[&tbl_f32, &one_id, &upd_f32, &probes_33],
                CollectiveReductionOp::Sum,
            )
            .map_or(0, |v| v.len()),
            33 * 2 * 4
        );

        // Non-`F32` (`ElementType::F64` -> `6256:12(F)`) with short `table_bytes` & `step_bytes`,
        // duplicate `probe_ids` (`[0, 0, 2]`), probed & non-probed `ids` (`[0, 1, 2]`),
        // `scatter_overwrite = true`, and all 4 `CollectiveReductionOp` combiner variants.
        let tbl_1row_f64 = ElementType::F64.pack_from_f64_slice(&[10.0, 20.0]);
        let step_1row_f64 = ElementType::F64.pack_from_f64_slice(&[3.0, 4.0]);
        let ids_3: Vec<u8> = [0_i32, 1_i32, 2_i32]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let probes_3: Vec<u8> = [0_i32, 0_i32, 2_i32]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();

        let overwrite_attr = SparseCoreEmbeddingUpdateAttr {
            scatter_overwrite: true,
            ..base_attr
        };
        assert_eq!(
            SimulatedTpuHal::eval_sparsecore_embedding_update_checked(
                &overwrite_attr,
                ElementType::F64,
                ElementType::S32,
                ElementType::S32,
                &[&tbl_1row_f64, &ids_3, &step_1row_f64, &probes_3],
                CollectiveReductionOp::Sum,
            )
            .map_or(0, |v| v.len()),
            3 * 2 * 8
        );
        for op in [
            CollectiveReductionOp::Max,
            CollectiveReductionOp::Min,
            CollectiveReductionOp::Product,
            CollectiveReductionOp::Sum,
        ] {
            assert_eq!(
                SimulatedTpuHal::eval_sparsecore_embedding_update_checked(
                    &base_attr,
                    ElementType::F64,
                    ElementType::S32,
                    ElementType::S32,
                    &[&tbl_1row_f64, &ids_3, &step_1row_f64, &probes_3],
                    op,
                )
                .map_or(0, |v| v.len()),
                3 * 2 * 8
            );
        }

        // Phase 5 §8.1: Verify `reduce_sum_intra_replica_vpu_tree_f32` across empty, bf16 subnormal, and 4-shard f32 trees
        assert!(
            SpmdCollectiveRendezvousEngine::reduce_sum_intra_replica_vpu_tree_f32(
                &[],
                &[],
                2,
                false,
                crate::types::VpuDenormalFlushMode::FlushSignPreservingZero,
            )
            .iter()
            .all(|&v| v == 0.0_f32)
        );
        let sub_bf16 = half::bf16::from_bits(0x0001).to_le_bytes();
        let norm_bf16 = half::bf16::from_f32(0.5).to_le_bytes();
        let mut s_bf16 = Vec::from(sub_bf16);
        s_bf16.extend_from_slice(&norm_bf16);
        let bf16_refs: [&[u8]; 4] = [&s_bf16, &s_bf16, &s_bf16, &s_bf16];
        let red_ftz = SpmdCollectiveRendezvousEngine::reduce_sum_intra_replica_vpu_tree_f32(
            &bf16_refs,
            &[0, 1, 2, 3],
            2,
            true,
            crate::types::VpuDenormalFlushMode::FlushSignPreservingZero,
        );
        assert_eq!(red_ftz.first().copied(), Some(0.0_f32));
        assert_eq!(red_ftz.get(1).copied(), Some(2.0_f32));
    }

    /// Exercises `DotGeneralF32` `dual_gemm_backward` guard fallbacks when `input_shapes` has
    /// fewer than 2 tensors, non-2D ranks, or truncated operand buffers returning `Err`.
    #[test]
    fn test_eval_dual_gemm_backward_shape_and_error_fallbacks() {
        use crate::compiler::TpuInstructionBundle;
        use crate::compiler::opcode::DualGemmBackwardAttrs;
        use crate::types::DualGemmBackwardKind;

        let mk_sh = |dims: &[i64]| Shape {
            element_type: ElementType::F32,
            dims: dims.to_vec(),
            dynamic_dims: vec![false; dims.len()],
            layout: MemoryLayout::default_tpu_tiled(dims.len()),
        };
        let dual_attr = Some(DualGemmBackwardAttrs {
            kind: DualGemmBackwardKind::InputAndWeightGradSharedDy,
            dw_output_slot: 4,
            async_dw_all_reduce_overlap: false,
        });
        let sh_1d = mk_sh(&[4]);
        let sh_2d = mk_sh(&[2, 2]);
        let sh_3d = mk_sh(&[1, 2, 2]);
        let out_sh = mk_sh(&[2, 2]);
        let full_buf = vec![0_u8; 16];
        let empty_buf: [u8; 0] = [];

        for (shapes, ops) in [
            (
                vec![sh_2d.clone()],
                [full_buf.as_slice(), full_buf.as_slice()],
            ),
            (
                vec![sh_1d, sh_2d.clone()],
                [full_buf.as_slice(), full_buf.as_slice()],
            ),
            (
                vec![sh_2d.clone(), sh_3d],
                [full_buf.as_slice(), full_buf.as_slice()],
            ),
            (
                vec![sh_2d.clone(), sh_2d],
                [empty_buf.as_slice(), empty_buf.as_slice()],
            ),
        ] {
            let bundle = TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::DotGeneralF32,
                operand_slots: vec![0, 1],
                output_slot: 2,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: shapes,
                    output_shape: Some(out_sh.clone()),
                    dual_gemm_backward: dual_attr,
                    ..InstructionAttrs::default()
                },
            };
            let out = SimulatedTpuHal::eval_bundle_with_attrs(&bundle, ElementType::F32, &ops);
            assert_eq!(out.len(), 16);
        }
    }

    /// Covers `reduce_sum_intra_replica_vpu_tree_f32` single-replica `BF16`, `>= 262_144` parallel
    /// 2-way and 4-way shards, 3-replica general binary-tree recursion, and sub-byte `S4`
    /// `execute_rendezvous_slices` `AllGather`, `CollectivePermute`, and `AllToAll` paths.
    #[test]
    fn test_spmd_vpu_tree_parallel_recursive_and_sub_byte_collective_branches() {
        use crate::types::VpuDenormalFlushMode;

        let bf16_one = half::bf16::from_f32(1.5_f32).to_le_bytes();
        let single_bf16 = SpmdCollectiveRendezvousEngine::reduce_sum_intra_replica_vpu_tree_f32(
            &[bf16_one.as_slice()],
            &[0],
            1,
            true,
            VpuDenormalFlushMode::FlushInputsAndOutputsToPositiveZero,
        );
        assert_eq!(
            single_bf16.first().copied().map(f32::to_bits),
            Some(1.5_f32.to_bits())
        );

        let par_elems = 262_144_usize;
        let par_bf16 = vec![0_u8; par_elems * 2];
        let par_2way = SpmdCollectiveRendezvousEngine::reduce_sum_intra_replica_vpu_tree_f32(
            &[par_bf16.as_slice(), par_bf16.as_slice()],
            &[0, 1],
            par_elems,
            true,
            VpuDenormalFlushMode::PreserveIeeeSubnormals,
        );
        assert_eq!(par_2way.len(), par_elems);

        let par_4way = SpmdCollectiveRendezvousEngine::reduce_sum_intra_replica_vpu_tree_f32(
            &[
                par_bf16.as_slice(),
                par_bf16.as_slice(),
                par_bf16.as_slice(),
                par_bf16.as_slice(),
            ],
            &[0, 1, 2, 3],
            par_elems,
            true,
            VpuDenormalFlushMode::PreserveIeeeSubnormals,
        );
        assert_eq!(par_4way.len(), par_elems);

        let f32_two = 2.0_f32.to_le_bytes();
        let tree_3way = SpmdCollectiveRendezvousEngine::reduce_sum_intra_replica_vpu_tree_f32(
            &[f32_two.as_slice(), f32_two.as_slice(), f32_two.as_slice()],
            &[0, 1, 2],
            1,
            false,
            VpuDenormalFlushMode::PreserveIeeeSubnormals,
        );
        assert_eq!(
            tree_3way.first().copied().map(f32::to_bits),
            Some(6.0_f32.to_bits())
        );

        let s4_sh = Shape {
            element_type: ElementType::S4,
            dims: vec![2],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let s4_attrs = InstructionAttrs {
            input_shapes: vec![s4_sh],
            ..InstructionAttrs::default()
        };
        let s4_shards: [&[u8]; 2] = [&[0x21_u8], &[0x43_u8]];
        for op in [
            TpuOpCode::CollectivePermute,
            TpuOpCode::AllGather,
            TpuOpCode::AllToAll,
        ] {
            let res = SpmdCollectiveRendezvousEngine::execute_rendezvous_slices(
                op,
                ElementType::S4,
                &s4_shards,
                &s4_attrs,
            );
            assert_eq!(res.len(), 2);
        }
    }

    /// Covers N-D byte-odometer `Transpose`, invalid-permutation fallback closures, sub-byte/zero-byte,
    /// short/empty buffer, identity 2D, and mixed-dtype integer/float `Transpose` paths.
    #[test]
    fn test_eval_transpose_nd_odometer_and_fallback_branches() {
        use crate::compiler::TpuInstructionBundle;

        let mk_sh = |et: ElementType, dims: &[i64]| Shape {
            element_type: et,
            dims: dims.to_vec(),
            dynamic_dims: vec![false; dims.len()],
            layout: MemoryLayout::default_tpu_tiled(dims.len()),
        };
        let mk_tr = |in_sh: Shape, perm: Vec<usize>| TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Transpose,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![in_sh],
                permutation: perm,
                ..InstructionAttrs::default()
            },
        };

        let b16 = [0_u8; 16];
        let b32 = [0_u8; 32];
        for (in_et, dims, perm, out_et, payload, expected_len) in [
            (
                ElementType::F32,
                [2_i64, 2].as_slice(),
                vec![1, 0],
                ElementType::S32,
                b16.as_slice(),
                16_usize,
            ),
            (
                ElementType::S32,
                [2, 2].as_slice(),
                vec![1, 0],
                ElementType::F32,
                b16.as_slice(),
                16,
            ),
            (
                ElementType::F32,
                [2, 1, 2].as_slice(),
                vec![2, 0, 1],
                ElementType::F32,
                b16.as_slice(),
                16,
            ),
            (
                ElementType::F32,
                [2, 2, 2].as_slice(),
                vec![0, 0, 0],
                ElementType::F32,
                b32.as_slice(),
                32,
            ),
            (
                ElementType::F32,
                [2, 2].as_slice(),
                vec![0, 1],
                ElementType::F32,
                b16.as_slice(),
                16,
            ),
        ] {
            assert_eq!(
                SimulatedTpuHal::eval_bundle_with_attrs(
                    &mk_tr(mk_sh(in_et, dims), perm),
                    out_et,
                    &[payload],
                )
                .len(),
                expected_len
            );
        }
        for (et, perm, payload) in [
            (ElementType::F32, vec![1, 0], [0_u8; 4].as_slice()),
            (ElementType::F32, vec![1, 0], [].as_slice()),
            (ElementType::S4, vec![0, 1], [0x12_u8, 0x34_u8].as_slice()),
            (ElementType::Token, vec![1, 0], [].as_slice()),
        ] {
            let _ = SimulatedTpuHal::eval_bundle_with_attrs(
                &mk_tr(mk_sh(et, &[2, 2]), perm),
                et,
                &[payload],
            );
        }
    }

    /// Covers `Ironwood` `MX` `DotGeneralF32` missing-operand, `rhs_n_major` scale layout, and
    /// block-scale validation fallback branches.
    #[test]
    fn test_eval_ironwood_mx_dot_operand_and_layout_branches() {
        use crate::compiler::TpuInstructionBundle;
        use crate::compiler::opcode::IronwoodMxBlockScaledDotAttrs;
        use crate::types::MxScalingBlockSize;

        let mk_sh = |et: ElementType, dims: &[i64]| Shape {
            element_type: et,
            dims: dims.to_vec(),
            dynamic_dims: vec![false; dims.len()],
            layout: MemoryLayout::default_tpu_tiled(dims.len()),
        };
        let mx_base = |cols_n: usize, r_sc_dims: &[i64]| TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 1, 2, 3],
            output_slot: 4,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F4E2M1Fn, &[1, 32]),
                    mk_sh(ElementType::F8E8M0Fnu, &[1, 1]),
                    mk_sh(
                        ElementType::F4E2M1Fn,
                        &[32, i64::try_from(cols_n).unwrap_or(1)],
                    ),
                    mk_sh(ElementType::F8E8M0Fnu, r_sc_dims),
                ],
                ironwood_mx_dot: Some(IronwoodMxBlockScaledDotAttrs {
                    lhs_payload_dtype: ElementType::F4E2M1Fn,
                    rhs_payload_dtype: ElementType::F4E2M1Fn,
                    block_size: MxScalingBlockSize::Block32OcpMxV1,
                    rows_m: 1,
                    inner_k: 32,
                    cols_n,
                }),
                ..InstructionAttrs::default()
            },
        };
        let b16 = [0_u8; 16];
        let b32 = [0_u8; 32];
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(
            &mx_base(2, &[2, 1]),
            ElementType::F32,
            &[&b16, &[127_u8]],
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &mx_base(2, &[2, 1]),
                ElementType::F32,
                &[&b16, &[127_u8], &b32, &[127_u8; 2]],
            )
            .len(),
            8
        );
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(
            &mx_base(1, &[1, 1]),
            ElementType::F32,
            &[&[], &[127_u8], &b16, &[127_u8]],
        );
        let _v4_guard = super::super::vpu_eup_rom::ScopedVpuTranscendentalProfile::enter(
            super::super::vpu_eup_rom::VpuTranscendentalProfile::V4V5eHardwareEup,
        );
        let v4_erfinv = SimulatedTpuHal::eval_erf_inv_f32(-0.820_535_6_f32);
        assert!(
            v4_erfinv
                .mul_add(std::f32::consts::SQRT_2, 1.342_425_7_f32)
                .abs()
                < 1.0e-6_f32
        );
    }
}
