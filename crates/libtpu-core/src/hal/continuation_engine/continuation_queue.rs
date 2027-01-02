//! Circular HBM `ContinuationQueue` ring dispatcher and `SyncFlag` completion tracker
//! (`ContinuationQueue::Enqueue` @ `0x11a31b80` & `RealProgramContinuator::CompletionLoop` @ `0x11a274f0`,
//! `REAL_1_TODO_PLAN.md` §8.1).

use std::time::{Duration, Instant};

use super::bootloader_loader::{
    ContinuationDescriptorRequest, default_xla_user_reserved_top_smem_blocks,
    encode_continuation_descriptor, max_entry_point_bytes_for_generation,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::chip_config::hbm_word_and_dma_granule_bytes;
use crate::hal::physical_chip_dma::{PhysicalChipDmaSession, PhysicalChipQueueDriver};
use crate::proto::generated_prost_schemas::tpu::tpu_chip_config_proto;
use crate::proto::TpuChipConfigProto;
use crate::types::{DeviceId, TpuGeneration};

/// Per-core circular HBM continuation-descriptor ring state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreContinuationRingSpec {
    /// Physical HBM base byte offset of this core's circular continuation ring.
    pub ring_base_hbm_bytes: u64,
    /// Circular ring capacity in bytes (`word_count * 4`, e.g. `8 KiB` on `v4`/`v5e`, `128 KiB` on `v5p`/`v6e`/`v7x`).
    pub ring_capacity_bytes: usize,
    /// Current write cursor in bytes within `[0..ring_capacity_bytes)`.
    pub write_cursor_bytes: usize,
    /// Last dispatched `64`-bit `program_fingerprint` on this core (`SAME_AS_LAST_PROGRAM` tracking).
    pub last_program_fingerprint: Option<u64>,
    /// Monotonic `30`-bit `run_id` counter on this core (`1..0x3FFF_FFFF`).
    pub next_run_id: u64,
    /// Cumulative `QueuedHostCommandDispatcher` prologue entries (`1` per launch when `PROGRAM_SHARED_REGISTRY_OFFSET == 0`) emitted on this core.
    pub host_cmd_entries_emitted: u32,
}

/// Extracted `TpuChipConfigProto::ContinuationQueue` metadata for one core family (`TensorCore` or `SparseCore`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueueFamilySpec {
    /// `ConvertSyncFlagCore` target (`1 = TensorCore`, `2 = SparseCore`).
    pub sflag_core_id: u8,
    /// `completion_state_sync_flag_word_offset` (`507` on `v4`, `505` on `v5e`/`v5p`/`v6e`, `4089` on `v7x`, `7161` on `SC`).
    pub completion_sync_flag: u16,
    /// `error_ack_sync_flag_word_offset`.
    pub error_ack_sync_flag: u16,
    /// `overwritten_error_sync_flag_word_offset`.
    pub overwritten_error_sync_flag: u16,
    /// `producer_sync_flag_min_descriptor_word_offset` (`509` on `v4`, `507` on `v5e`/`v5p`/`v6e`, `4046` on `v7x`, `1` on `SC`).
    pub producer_sync_flag_base: u16,
    /// Number of rotating producer `SyncFlag`s (`1` on `v4`–`v6e`, `32` on `v7x`).
    pub producer_sync_flag_count: u16,
    /// `HostCommand::Queue::consumer_sync_flag_word_offset` (`504` on `v4`, `502` on `v5e`–`v6e`, `4086` on `v7x`).
    pub host_cmd_consumer_sync_flag: u16,
    /// Per-core circular HBM rings.
    pub per_core_rings: Vec<CoreContinuationRingSpec>,
}

/// Receipt returned after a `ContinuationDescriptor` is enqueued and completes on physical silicon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContinuationDispatchReceipt {
    /// Monotonic `run_id` assigned to this launch.
    pub run_id: u64,
    /// Physical HBM byte offset inside the continuation ring where the descriptor was written.
    pub ring_hbm_offset: u64,
    /// Padded descriptor byte size transferred to HBM.
    pub descriptor_bytes: usize,
    /// Observed `completion_state_sync_flag` counter value upon completion.
    pub observed_completion_sync: u32,
}

/// Runtime `ContinuationQueue` dispatcher driving `TensorCore` (and optional `SparseCore`) rings.
#[derive(Debug, Clone)]
pub struct ContinuationQueueEngine {
    /// Logical owning [`DeviceId`].
    pub device_id: DeviceId,
    /// Hardware [`TpuGeneration`].
    pub generation: TpuGeneration,
    /// Hardware HBM word size in bytes from `TpuChipPartsProto` (`512` on `v4`/`v5e`, `32` on `v5p`/`v6e`/`v7x`).
    pub hbm_bytes_per_word: u64,
    /// Hardware DMA granule size in bytes from `TpuChipPartsProto` (`512` on `v4`/`v5e`, `32` on `v5p`/`v6e`/`v7x`).
    pub dma_granule_bytes: usize,
    /// Primary `TensorCore` continuation queue specification.
    pub tensor_core_queue: QueueFamilySpec,
    /// Optional `SparseCore` continuation queue specification (`v5p`, `v6e`, `v7x`).
    pub sparse_core_queue: Option<QueueFamilySpec>,
}

impl ContinuationQueueEngine {
    /// Extracts [`ContinuationQueueEngine`] ring coordinates and `SyncFlag` offsets directly from `chip_cfg`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Owning [`DeviceId`].
    /// * `generation` - Target [`TpuGeneration`].
    /// * `chip_cfg` - Decoded [`TpuChipConfigProto`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `chip_cfg` lacks a `TensorCore` `ContinuationQueue`.
    pub fn from_chip_config(
        device_id: DeviceId,
        generation: TpuGeneration,
        chip_cfg: &TpuChipConfigProto,
    ) -> LibTpuResult<Self> {
        let (hbm_bytes_per_word, dma_granule_bytes) = hbm_word_and_dma_granule_bytes(generation);
        let hbm_word_usize = usize::try_from(hbm_bytes_per_word).unwrap_or(512);
        let default_tc_hc_sf: u16 = match generation {
            TpuGeneration::V4 | TpuGeneration::V4Lite => 504,
            TpuGeneration::V7x => 4086,
            TpuGeneration::V2
            | TpuGeneration::V3
            | TpuGeneration::V5e
            | TpuGeneration::V5p
            | TpuGeneration::V6e => 502,
        };
        let tc_host_cmd_sf = chip_cfg
            .host_commands
            .iter()
            .find(|hc| hc.core_type == 1)
            .and_then(|hc| match &hc.subtype {
                Some(tpu_chip_config_proto::host_command::Subtype::Queue(q)) => {
                    u16::try_from(q.consumer_sync_flag_word_offset.max(0)).ok()
                }
                _ => None,
            })
            .filter(|&sf| sf > 0)
            .unwrap_or(default_tc_hc_sf);
        let mut tc_q = None;
        let mut sc_q = None;
        for cq in &chip_cfg.continuation_queues {
            let sflag_core_id = if cq.core_type == 3 { 2_u8 } else { 1_u8 };
            let mut rings = Vec::with_capacity(cq.per_core.len().max(1));
            for pc in &cq.per_core {
                if let Some(smr) = &pc.shared_memory_region {
                    let base_bytes = u64::try_from(smr.word_offset.max(0))
                        .unwrap_or(0)
                        .saturating_mul(hbm_bytes_per_word);
                    let cap_bytes = usize::try_from(smr.word_count.max(64))
                        .unwrap_or(2048)
                        .saturating_mul(hbm_word_usize);
                    rings.push(CoreContinuationRingSpec {
                        ring_base_hbm_bytes: base_bytes,
                        ring_capacity_bytes: cap_bytes.max(2048),
                        write_cursor_bytes: 0,
                        last_program_fingerprint: None,
                        next_run_id: 1,
                        host_cmd_entries_emitted: 0,
                    });
                }
            }
            if rings.is_empty() {
                continue;
            }
            let spec = QueueFamilySpec {
                sflag_core_id,
                completion_sync_flag: u16::try_from(
                    cq.completion_state_sync_flag_word_offset.max(0),
                )
                .unwrap_or(505),
                error_ack_sync_flag: u16::try_from(cq.error_ack_sync_flag_word_offset.max(0))
                    .unwrap_or(504),
                overwritten_error_sync_flag: u16::try_from(
                    cq.overwritten_error_sync_flag_word_offset.max(0),
                )
                .unwrap_or(503),
                producer_sync_flag_base: u16::try_from(
                    cq.producer_sync_flag_min_descriptor_word_offset.max(0),
                )
                .unwrap_or(507),
                producer_sync_flag_count: u16::try_from(cq.producer_sync_flag_count.max(1))
                    .unwrap_or(1),
                host_cmd_consumer_sync_flag: tc_host_cmd_sf,
                per_core_rings: rings,
            };
            if cq.core_type == 1 && tc_q.is_none() {
                tc_q = Some(spec);
            } else if cq.core_type == 3 && sc_q.is_none() {
                sc_q = Some(spec);
            }
        }
        let tensor_core_queue = tc_q.ok_or_else(|| LibTpuError::InvalidArgument {
            parameter: "chip_cfg",
            reason: format!("TpuChipConfigProto for {generation} has no TensorCore ContinuationQueue"),
        })?;
        Ok(Self {
            device_id,
            generation,
            hbm_bytes_per_word,
            dma_granule_bytes,
            tensor_core_queue,
            sparse_core_queue: sc_q,
        })
    }

    /// Enqueues a `TensorCore` `ContinuationDescriptor` into `core_index`'s circular HBM ring,
    /// triggers `producer_sync_flag`, and awaits `completion_state_sync_flag >= run_id`.
    ///
    /// # Arguments
    ///
    /// * `dma_session` - Active [`PhysicalChipDmaSession`].
    /// * `core_index` - Target `TensorCore` index (`0` or `1`).
    /// * `program_fingerprint` - `64`-bit `HighwayHash64` program fingerprint.
    /// * `program_imem_hbm_addr` - Physical HBM byte address of the resident `IMEM` (`CODE`) segment.
    /// * `program_imem_bytes` - Byte length of the `IMEM` (`CODE`) segment.
    /// * `cmem_hbm_addr` - Physical HBM byte address of the `CMEM` (`DATA`) segment.
    /// * `hbm_stack_addr` - Physical HBM byte address of the core's scratch stack.
    /// * `parameter_hbm_addrs` - Ordered input/output/temp physical HBM byte addresses.
    /// * `timeout` - Completion poll timeout.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] (`ContinuationQueueDispatchError` on trap or timeout) if descriptor
    /// encoding, HBM ring DMA, or kernel completion fails.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn enqueue_tensorcore_and_await(
        &mut self,
        dma_session: &mut PhysicalChipDmaSession,
        core_index: u8,
        program_fingerprint: u64,
        program_imem_hbm_addr: u64,
        program_imem_bytes: usize,
        cmem_hbm_addr: u64,
        hbm_stack_addr: u64,
        parameter_hbm_addrs: &[u64],
        timeout: Duration,
    ) -> LibTpuResult<ContinuationDispatchReceipt> {
        let q = &mut self.tensor_core_queue;
        let ring_count = q.per_core_rings.len();
        let comp_sf_u32 = u32::from(q.completion_sync_flag);
        let ring = q
            .per_core_rings
            .get_mut(core_index as usize)
            .ok_or_else(|| {
                LibTpuError::continuation_queue_dispatch_error(
                    self.device_id.0,
                    core_index,
                    program_fingerprint,
                    comp_sf_u32,
                    0,
                    0,
                    format!(
                        "TensorCore index {core_index} exceeds ContinuationQueue ring count ({ring_count})"
                    ),
                )
            })?;

        let run_id = ring.next_run_id;
        let same_as_last = ring.last_program_fingerprint == Some(program_fingerprint);
        let cmem_word_opt = (cmem_hbm_addr != 0).then(|| (cmem_hbm_addr / self.hbm_bytes_per_word.max(4)) as u32);
        let root_out_word = parameter_hbm_addrs
            .first()
            .map_or(0_u32, |&addr| (addr / self.hbm_bytes_per_word.max(4)) as u32);
        let xla_hdr = default_xla_user_reserved_top_smem_blocks(
            0,
            0,
            u32::from(core_index),
            0,
            root_out_word,
            cmem_word_opt,
            0,
        );
        let encoded = encode_continuation_descriptor(&ContinuationDescriptorRequest {
            program_imem_hbm_addr,
            program_imem_bytes,
            max_entry_point_bytes: max_entry_point_bytes_for_generation(self.generation),
            cmem_hbm_addr,
            hbm_stack_addr,
            parameter_hbm_addrs,
            run_id,
            program_fingerprint,
            descriptor_state: 1,
            same_as_last_program: same_as_last,
            hbm_bytes_per_word: self.hbm_bytes_per_word,
            dma_granule_bytes: self.dma_granule_bytes,
            xla_top_smem_header: Some(xla_hdr),
        })?;

        if encoded.bytes.len() > ring.ring_capacity_bytes {
            return Err(LibTpuError::continuation_queue_dispatch_error(
                self.device_id.0,
                core_index,
                program_fingerprint,
                u32::from(q.completion_sync_flag),
                run_id,
                0,
                format!(
                    "ContinuationDescriptor ({} B) exceeds ring capacity ({} B)",
                    encoded.bytes.len(),
                    ring.ring_capacity_bytes
                ),
            ));
        }
        if ring.write_cursor_bytes + encoded.bytes.len() > ring.ring_capacity_bytes {
            ring.write_cursor_bytes = 0;
        }
        let dst_ring_hbm = ring
            .ring_base_hbm_bytes
            .saturating_add(ring.write_cursor_bytes as u64);
        ring.write_cursor_bytes += encoded.bytes.len();
        if ring.write_cursor_bytes >= ring.ring_capacity_bytes {
            ring.write_cursor_bytes = 0;
        }

        let prod_slot = ((run_id - 1) % u64::from(q.producer_sync_flag_count.max(1))) as u16;
        let producer_sf = q.producer_sync_flag_base.saturating_add(prod_slot);

        dma_session.write_hbm_with_sync_flag(
            dst_ring_hbm,
            &encoded.bytes,
            Some((core_index, producer_sf)),
        )?;

        let expected_low30 = (run_id & 0x3FFF_FFFF) as u32;
        let comp_sf = q.completion_sync_flag;
        let sflag_core_id = q.sflag_core_id;
        let observed = Self::await_core_completion_sync_flag(
            self.device_id,
            dma_session,
            sflag_core_id,
            core_index,
            program_fingerprint,
            comp_sf,
            expected_low30,
            timeout,
        )?;
        let hc_sf = self.tensor_core_queue.host_cmd_consumer_sync_flag;
        let mut advance_hc_to = None;
        if let Some(ring_after) = self
            .tensor_core_queue
            .per_core_rings
            .get_mut(core_index as usize)
        {
            ring_after.last_program_fingerprint = Some(program_fingerprint);
            ring_after.next_run_id = if run_id >= 0x3FFF_FFFE { 1 } else { run_id + 1 };
            ring_after.host_cmd_entries_emitted =
                ring_after.host_cmd_entries_emitted.wrapping_add(1);
            if ring_after.host_cmd_entries_emitted.trailing_zeros() >= 6 {
                advance_hc_to = Some(ring_after.host_cmd_entries_emitted & 0x3FF);
            }
        }
        if let Some(new_hc_head) = advance_hc_to {
            Self::update_host_cmd_consumer_sync_flag(
                dma_session,
                sflag_core_id,
                core_index,
                hc_sf,
                new_hc_head,
            );
        }
        Ok(ContinuationDispatchReceipt {
            run_id,
            ring_hbm_offset: dst_ring_hbm,
            descriptor_bytes: encoded.bytes.len(),
            observed_completion_sync: observed,
        })
    }

    /// Enqueues lockstep Megacore `ContinuationDescriptor`s onto all `TensorCore` rings (`TC0` + `TC1`)
    /// before awaiting `completion_state_sync_flag >= run_id` on every participating `TensorCore`
    /// (required for `core_to_core_move` / `pop_ccrf_result` cross-core synchronization on `v4` and `v5p`).
    ///
    /// # Arguments
    ///
    /// * `dma_session` - Active [`PhysicalChipDmaSession`].
    /// * `program_fingerprint` - `64`-bit `HighwayHash64` program fingerprint.
    /// * `program_imem_hbm_addr` - Physical HBM byte address of the shared `IMEM` (`CODE`) segment.
    /// * `program_imem_bytes` - Byte length of the `IMEM` (`CODE`) segment.
    /// * `cmem_hbm_addr` - Physical HBM byte address of the `CMEM` (`DATA`) segment.
    /// * `hbm_stack_base_addr` - Base physical HBM byte address of `TC0`'s scratch stack.
    /// * `stack_stride_bytes` - Per-core scratch stack byte stride (`64 KiB`).
    /// * `parameter_hbm_addrs` - Ordered `[outputs[0], inputs..., outputs[1..]]` physical HBM byte addresses.
    /// * `timeout` - Completion poll timeout across all participating `TensorCore`s.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if descriptor encoding, HBM ring DMA, or completion polling fails on any core.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn enqueue_megacore_tensorcores_and_await(
        &mut self,
        dma_session: &mut PhysicalChipDmaSession,
        program_fingerprint: u64,
        program_imem_hbm_addr: u64,
        program_imem_bytes: usize,
        cmem_hbm_addr: u64,
        hbm_stack_base_addr: u64,
        stack_stride_bytes: u64,
        parameter_hbm_addrs: &[u64],
        timeout: Duration,
    ) -> LibTpuResult<ContinuationDispatchReceipt> {
        let core_count = self.tensor_core_queue.per_core_rings.len().clamp(1, 2);
        let cmem_word_opt = (cmem_hbm_addr != 0)
            .then(|| (cmem_hbm_addr / self.hbm_bytes_per_word.max(4)) as u32);
        let root_out_word = parameter_hbm_addrs
            .first()
            .map_or(0_u32, |&addr| (addr / self.hbm_bytes_per_word.max(4)) as u32);
        let comp_sf = self.tensor_core_queue.completion_sync_flag;
        let sflag_core_id = self.tensor_core_queue.sflag_core_id;
        let prod_base = self.tensor_core_queue.producer_sync_flag_base;
        let prod_cnt = self.tensor_core_queue.producer_sync_flag_count.max(1);

        let mut staged: smallvec::SmallVec<[(u8, u64, u64, usize); 2]> =
            smallvec::SmallVec::new();
        for c_idx in 0..core_count {
            let core_u8 = c_idx as u8;
            let Some(ring) = self.tensor_core_queue.per_core_rings.get_mut(c_idx) else {
                continue;
            };
            let run_id = ring.next_run_id;
            let same_as_last = ring.last_program_fingerprint == Some(program_fingerprint);
            let xla_hdr = default_xla_user_reserved_top_smem_blocks(
                0,
                0,
                u32::from(core_u8),
                0,
                root_out_word,
                cmem_word_opt,
                0,
            );
            let encoded = encode_continuation_descriptor(&ContinuationDescriptorRequest {
                program_imem_hbm_addr,
                program_imem_bytes,
                max_entry_point_bytes: max_entry_point_bytes_for_generation(self.generation),
                cmem_hbm_addr,
                hbm_stack_addr: hbm_stack_base_addr
                    .saturating_add(u64::from(core_u8) * stack_stride_bytes),
                parameter_hbm_addrs,
                run_id,
                program_fingerprint,
                descriptor_state: 1,
                same_as_last_program: same_as_last,
                hbm_bytes_per_word: self.hbm_bytes_per_word,
                dma_granule_bytes: self.dma_granule_bytes,
                xla_top_smem_header: Some(xla_hdr),
            })?;
            if encoded.bytes.len() > ring.ring_capacity_bytes {
                return Err(LibTpuError::continuation_queue_dispatch_error(
                    self.device_id.0,
                    core_u8,
                    program_fingerprint,
                    u32::from(comp_sf),
                    run_id,
                    0,
                    format!(
                        "ContinuationDescriptor ({} B) exceeds ring capacity ({} B)",
                        encoded.bytes.len(),
                        ring.ring_capacity_bytes
                    ),
                ));
            }
            if ring.write_cursor_bytes + encoded.bytes.len() > ring.ring_capacity_bytes {
                ring.write_cursor_bytes = 0;
            }
            let dst_ring_hbm = ring
                .ring_base_hbm_bytes
                .saturating_add(ring.write_cursor_bytes as u64);
            ring.write_cursor_bytes += encoded.bytes.len();
            if ring.write_cursor_bytes >= ring.ring_capacity_bytes {
                ring.write_cursor_bytes = 0;
            }
            let prod_slot = ((run_id - 1) % u64::from(prod_cnt)) as u16;
            let producer_sf = prod_base.saturating_add(prod_slot);
            dma_session.write_hbm_with_sync_flag(
                dst_ring_hbm,
                &encoded.bytes,
                Some((core_u8, producer_sf)),
            )?;
            staged.push((core_u8, run_id, dst_ring_hbm, encoded.bytes.len()));
        }

        let mut primary_receipt = ContinuationDispatchReceipt {
            run_id: 1,
            ring_hbm_offset: 0,
            descriptor_bytes: 0,
            observed_completion_sync: 0,
        };
        for (idx, &(core_u8, run_id, dst_ring_hbm, desc_len)) in staged.iter().enumerate() {
            let expected_low30 = (run_id & 0x3FFF_FFFF) as u32;
            let observed = Self::await_core_completion_sync_flag(
                self.device_id,
                dma_session,
                sflag_core_id,
                core_u8,
                program_fingerprint,
                comp_sf,
                expected_low30,
                timeout,
            )?;
            let hc_sf = self.tensor_core_queue.host_cmd_consumer_sync_flag;
            let mut advance_hc_to = None;
            if let Some(ring_after) = self
                .tensor_core_queue
                .per_core_rings
                .get_mut(core_u8 as usize)
            {
                ring_after.last_program_fingerprint = Some(program_fingerprint);
                ring_after.next_run_id = if run_id >= 0x3FFF_FFFE { 1 } else { run_id + 1 };
                ring_after.host_cmd_entries_emitted =
                    ring_after.host_cmd_entries_emitted.wrapping_add(2);
                if ring_after.host_cmd_entries_emitted.trailing_zeros() >= 8 {
                    advance_hc_to = Some(ring_after.host_cmd_entries_emitted & 0x3FF);
                }
            }
            if let Some(new_hc_head) = advance_hc_to {
                Self::update_host_cmd_consumer_sync_flag(
                    dma_session,
                    sflag_core_id,
                    core_u8,
                    hc_sf,
                    new_hc_head,
                );
            }
            if idx == 0 {
                primary_receipt = ContinuationDispatchReceipt {
                    run_id,
                    ring_hbm_offset: dst_ring_hbm,
                    descriptor_bytes: desc_len,
                    observed_completion_sync: observed,
                };
            }
        }
        Ok(primary_receipt)
    }

    /// Polls `completion_state_sync_flag` on `core_index` until `obs >= expected_low30`, trap bit
    /// `0x4000_0000` is asserted, or `timeout` expires.
    #[allow(clippy::too_many_arguments)]
    fn await_core_completion_sync_flag(
        device_id: DeviceId,
        dma_session: &mut PhysicalChipDmaSession,
        sflag_core_id: u8,
        core_index: u8,
        program_fingerprint: u64,
        comp_sf: u16,
        expected_low30: u32,
        timeout: Duration,
    ) -> LibTpuResult<u32> {
        let deadline = Instant::now() + timeout;
        let mut spins = 0_u32;
        loop {
            let observed =
                Self::read_completion_sync_flag(dma_session, sflag_core_id, core_index, comp_sf)?;
            if (observed & 0x4000_0000) != 0 {
                let hw_diag = Self::capture_and_halt_wedged_core(dma_session, core_index);
                return Err(LibTpuError::continuation_queue_dispatch_error(
                    device_id.0,
                    core_index,
                    program_fingerprint,
                    u32::from(comp_sf),
                    u64::from(expected_low30),
                    u64::from(observed),
                    format!(
                        "Hardware continuation trap bit (0x40000000) asserted in completion SyncFlag ({observed:#010x}); {hw_diag}"
                    ),
                ));
            }
            let obs_count = observed & 0x3FFF_FFFF;
            if obs_count >= expected_low30 {
                return Ok(observed);
            }
            if Instant::now() >= deadline {
                let hw_diag = Self::capture_and_halt_wedged_core(dma_session, core_index);
                return Err(LibTpuError::continuation_queue_dispatch_error(
                    device_id.0,
                    core_index,
                    program_fingerprint,
                    u32::from(comp_sf),
                    u64::from(expected_low30),
                    u64::from(observed),
                    format!(
                        "Timed out after {} ms waiting for completion SyncFlag {comp_sf} >= {expected_low30} (observed {obs_count}); {hw_diag}",
                        timeout.as_millis()
                    ),
                ));
            }
            spins = spins.saturating_add(1);
            if spins < 8 {
                std::hint::spin_loop();
            } else if spins < 24 {
                std::thread::sleep(Duration::from_micros(10));
            } else if spins < 64 {
                std::thread::sleep(Duration::from_micros(50));
            } else {
                std::thread::sleep(Duration::from_micros(250));
            }
        }
    }

    /// Advances `HostCommand::Queue::consumer_sync_flag_word_offset` (`502` / `504` / `4086`)
    /// matching `QueuedHostCommandDispatcher::UpdateConsumerHead` (`0x11a20090`) so
    /// `ContinuationEnvelope` `DELAY_UNTIL_NOT_EQUAL` (`PC = 284`) never fills the `1,024`-entry ring.
    fn update_host_cmd_consumer_sync_flag(
        dma_session: &mut PhysicalChipDmaSession,
        sflag_core_id: u8,
        core_index: u8,
        word_offset: u16,
        new_consumer_head: u32,
    ) {
        use crate::hal::vf_firmware_queue::FwSyncFlagOp;
        match &mut dma_session.driver {
            PhysicalChipQueueDriver::Vf(fwq) => {
                let _ = fwq.mutate_sync_flag(
                    sflag_core_id,
                    core_index,
                    word_offset,
                    FwSyncFlagOp::Write,
                    new_consumer_head,
                    false,
                );
            }
            PhysicalChipQueueDriver::PxcUhi(pxc) => {
                let _ = pxc.write_uhi_sync_flag(
                    u32::from(word_offset),
                    new_consumer_head,
                    false,
                    true,
                );
            }
        }
    }

    /// Captures live sequencer `RunStatus` diagnostics on timeout/trap and halts the wedged core cleanly.
    fn capture_and_halt_wedged_core(
        dma_session: &mut PhysicalChipDmaSession,
        core_index: u8,
    ) -> String {
        use crate::hal::vf_firmware_queue::FwRunControlAction;
        use crate::types::DeepseaFwCoreType;
        match &mut dma_session.driver {
            PhysicalChipQueueDriver::Vf(fwq) => {
                let core = if core_index == 1 {
                    DeepseaFwCoreType::TensorCore1
                } else {
                    DeepseaFwCoreType::TensorCore0
                };
                let status_diag = match fwq.query_core_run_status_with_raw(core) {
                    Ok((running, raw_lo)) => {
                        format!("tc{core_index}_running={running}, raw_run_status={raw_lo:#018x}")
                    }
                    Err(err) => format!("tc{core_index}_run_status_err={err}"),
                };
                let _ = fwq.control_core(core, FwRunControlAction::Halt, true, 0);
                status_diag
            }
            PhysicalChipQueueDriver::PxcUhi(pxc) => {
                let core = if core_index == 1 {
                    crate::hal::pxc_uhi_driver::PxcCoreId::TensorCore1
                } else {
                    crate::hal::pxc_uhi_driver::PxcCoreId::TensorCore0
                };
                let (run_st, pc) = pxc.query_and_halt_core(core);
                format!("pxc_tc{core_index}_run_status={run_st:#x}, pc={pc:#x}")
            }
        }
    }

    /// Reads the `32`-bit counter of `completion_state_sync_flag` via VF `SyncFlagCommand` or `v4` `UhiSyncFlag`.
    fn read_completion_sync_flag(
        dma_session: &mut PhysicalChipDmaSession,
        sflag_core_id: u8,
        core_index: u8,
        word_offset: u16,
    ) -> LibTpuResult<u32> {
        use crate::hal::vf_firmware_queue::FwSyncFlagOp;
        match &mut dma_session.driver {
            PhysicalChipQueueDriver::Vf(fwq) => {
                let (val, _done) = fwq.mutate_sync_flag(
                    sflag_core_id,
                    core_index,
                    word_offset,
                    FwSyncFlagOp::Read,
                    0,
                    false,
                )?;
                Ok(val)
            }
            PhysicalChipQueueDriver::PxcUhi(pxc) => {
                let (val, _done) = pxc.read_uhi_sync_flag(u32::from(word_offset))?;
                Ok(val)
            }
        }
    }
}
