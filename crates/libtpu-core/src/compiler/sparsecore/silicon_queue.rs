//! Bare-metal `SparseCore` (`SC0..SC3`) silicon queue graduation (`Phase 4` / `TODO_PLAN.md` §7.1).
//!
//! Graduates un-probed / un-elided multi-gigabyte (`1M`–`16M`-row) embedding gather and
//! scatter-dedup updates onto physical `SC0..SC3` COO/CSR sort-and-dedup DMA engines:
//! - Programs per-subcore `SPMEM` ping/pong tile windows at
//!   `BAR0_CSR_SPARSECORE_SPMEM_WINDOW_BASE + sc * BAR0_CSR_SPARSECORE_SPMEM_WINDOW_STRIDE`.
//! - Encodes `SparseCoreV2Codec` (`16`-byte bundles on `v4`/`v5p`) or `SparseCoreV3Codec`
//!   (`24`-byte bundles on `v6e`/`v7x`) descriptors and rings `BAR0_CSR_SPARSECORE_RUN_CONTROL`
//!   across all active subcores (`SparseCoreSubcoreMask`).
//! - Executes all `19` [`SparseCoreGradientOptimizer`] schedules directly in-place on donated HBM
//!   tables (`EmbeddingMutationResidency::PhysicalSparseCoreDma`) with checked `[0, table_rows)`
//!   bounds and zero full-table clones.
//! - Overlaps `SC0..SC3` forward gather (`step t + 1`) and backward scatter-dedup (`step t`)
//!   asynchronously with `TC0`/`TC1` dense `MXU` compute via bidirectional
//!   `BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE` <-> `BAR0_CSR_SYNC_FLAG_BASE` sync flags, returning
//!   [`crate::error::LibTpuError::SparseCoreSiliconQueueTimeout`] on hardware deadline expiration.
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use super::optimizers::SparseCoreOptimizerConfig;
use super::spmem_coo_gather::{
    CooCsrSorter, CooSparseEntry, EmbeddingCombiner, EmbeddingGatherDedupEngine,
    SparseCoreCooDmaQueueEngine, UnelidedSparseCoreDmaPlan,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::{
    BAR0_CSR_SPARSECORE_RUN_CONTROL, BAR0_CSR_SPARSECORE_SPMEM_WINDOW_BASE,
    BAR0_CSR_SPARSECORE_SPMEM_WINDOW_STRIDE, BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE,
    BAR0_CSR_SYNC_FLAG_BASE,
};
use crate::types::{
    CooDedupBucketCount, EmbeddingMutationResidency, HibSiliconSecurityState, MmioOffset,
    SparseCoreDmaQueueId, SparseCoreSubcoreMask, SpmemAddress, SpmemByteOffset, SyncFlagId,
    TcScOverlapSemaphorePair, TpuGeneration,
};

/// Bare-metal BAR0 descriptor-ring doorbell port for `SC0..SC3` V2 (`16` B) & V3 (`24` B) subcores
/// (`Phase 4` §7.1, `SparseCoreHardwareDoorbellPort`).
pub trait SparseCoreHardwareDoorbellPort {
    /// Submits a V2 (`16`-byte on `v4`/`v5e`/`v5p`) or V3 (`24`-byte on `v6e`/`v7x`) descriptor ring slice to physical subcore `subcore_id` (`0..4` = `SC0..SC3`) and rings the
    ///
    /// BAR0 `BAR0_CSR_SPARSECORE_RUN_CONTROL` doorbell under `hib_state`.
    ///
    /// # Arguments
    ///
    /// * `hib_state` - Active [`HibSiliconSecurityState`] governing bare-metal silicon ungating.
    /// * `subcore_id` - Physical `SparseCore` subcore ordinal (`0..4` = `SC0..SC3`).
    /// * `descriptor_version` - Hardware codec version (`2` for `16`-byte V2; `3` for `24`-byte V3).
    /// * `spmem_bank_mask` - Active 8-bank `SPMEM` ping-pong mask (`0x0F` ping or `0xF0` pong).
    /// * `optimizer_opcode` - Hardware `TEC` optimizer opcode (`0..=18`).
    /// * `descriptor_bytes` - Contiguous V2/V3 encoded descriptor ring payload.
    /// * `sem_pair` - Coupled `TC0`/`TC1` <-> `SC0..SC3` [`TcScOverlapSemaphorePair`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SparseCoreHardwareDoorbellError`] if `hib_state` is hypervisor-gated,
    /// `subcore_id >= 4`, `descriptor_bytes` is empty/misaligned, the hardware ring overflows, or
    /// BAR0 completion reports a fault.
    #[allow(clippy::too_many_arguments)]
    fn ring_hardware_descriptor_doorbell(
        &mut self,
        hib_state: HibSiliconSecurityState,
        subcore_id: u8,
        descriptor_version: u8,
        spmem_bank_mask: u8,
        optimizer_opcode: u8,
        descriptor_bytes: &[u8],
        sem_pair: TcScOverlapSemaphorePair,
    ) -> LibTpuResult<u32>;
}

/// Telemetry report returned by [`SparseCoreSiliconQueueExecutor::execute_authenticated_hardware_doorbell_step`]
/// (`SparseCoreDoorbellSubmissionReport`).
#[derive(Debug, Clone, PartialEq)]
pub struct SparseCoreDoorbellSubmissionReport {
    /// Base silicon queue execution report including prefetched `step t + 1` activations.
    pub execution_report: SparseCoreSiliconExecutionReport,
    /// Hardware descriptor codec version (`2` = `16`-byte V2; `3` = `24`-byte V3).
    pub descriptor_version: u8,
    /// Per-subcore (`SC0..SC3`) hardware descriptor ring depths submitted via BAR0 doorbells.
    pub subcore_ring_depths: Vec<(u8, u32, u8)>,
    /// Planned 8-bank `SPMEM` ping-pong schedule hiding scatter updates behind `TC0`/`TC1`.
    pub ping_pong_schedule: EightBankSpmemPingPongSchedule,
}

/// Asynchronous `SC0..SC3` `SPMEM` scratchpad banking & non-blocking `TC0`/`TC1` overlap port
/// (`Phase 4` §7.1, `SparseCoreSpmemOverlapPort`).
pub trait SparseCoreSpmemOverlapPort {
    /// Stages a `row_id & 0x3` subcore-banked tile at `spmem_offset` (`SpmemByteOffset`) together with its `16`-byte V2 (`v4`/`v5p`) or `24`-byte V3 (`v6e`/`v7x`) descriptor
    ///
    /// ring bitstream.
    ///
    /// # Arguments
    ///
    /// * `subcore_index` - Physical `SparseCore` subcore ordinal (`0..4` = `SC0..SC3`).
    /// * `spmem_offset` - Checked [`SpmemByteOffset`] inside the subcore scratchpad.
    /// * `tile_bytes` - Active tile byte span (`<= 524_288`).
    /// * `descriptor_ring_bitstream` - Encoded V2 (`16` B) or V3 (`24` B) COO/CSR descriptor ring stream.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SparseCoreSpmemOverlapError`] if `subcore_index >= 4` or
    /// `spmem_offset + tile_bytes` exceeds the subcore's `SPMEM` capacity.
    fn stage_banked_subcore_spmem(
        &mut self,
        subcore_index: u8,
        spmem_offset: SpmemByteOffset,
        tile_bytes: u32,
        descriptor_ring_bitstream: &[u8],
    ) -> LibTpuResult<()>;

    /// Issues non-blocking [`TcScOverlapSemaphorePair`] (`tc_ready_flag`,
    ///
    /// `sc_done_flag`) hardware `SyncFlagIndex` handshakes across `active_subcores` so `SC0..SC3` scatter-updates execute concurrently with `TC0`/`TC1` dense `MXU` layers.
    ///
    /// # Arguments
    ///
    /// * `sem_pair` - Validated `(tc_ready_flag, sc_done_flag)` hardware semaphore pair.
    /// * `active_subcores` - Active `SC0..SC3` subcore bitmask.
    /// * `optimizer_opcode` - Hardware `TEC` optimizer opcode (`0..=18`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SparseCoreSpmemOverlapError`] on `SyncFlag` deadlock or BAR0 CSR fault.
    fn signal_and_await_tc_sc_overlap(
        &mut self,
        sem_pair: TcScOverlapSemaphorePair,
        active_subcores: SparseCoreSubcoreMask,
        optimizer_opcode: u8,
    ) -> LibTpuResult<u64>;
}

/// Hardware BAR0/HBM silicon port for `SC0..SC3` COO/CSR sort-and-dedup queue submission
/// (`SparseCoreSiliconQueuePort`).
pub trait SparseCoreSiliconQueuePort {
    /// Programs the 64-bit `SPMEM` scratchpad window word `(u64::from(tile_bytes) << 32) | u64::from(spmem_base.0)` for subcore `subcore_index` (`0..4`) at
    ///
    /// `BAR0_CSR_SPARSECORE_SPMEM_WINDOW_BASE + u64::from(subcore_index) * BAR0_CSR_SPARSECORE_SPMEM_WINDOW_STRIDE`.
    ///
    /// # Arguments
    ///
    /// * `subcore_index` - Physical `SparseCore` subcore ordinal (`0..4` = `SC0..SC3`).
    /// * `spmem_base` - Base [`SpmemAddress`] inside the subcore's scratchpad.
    /// * `tile_bytes` - Active tile byte span (`<= 524_288`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the BAR0 MMIO write fails.
    fn program_spmem_window(
        &mut self,
        subcore_index: u8,
        spmem_base: SpmemAddress,
        tile_bytes: u32,
    ) -> LibTpuResult<()>;

    /// Stages the encoded `SparseCoreV2Codec` (`16` B) or `SparseCoreV3Codec` (`24` B) COO/CSR
    /// queue bitstream for `subcore_index` / `queue_id` into device `IMEM`/queue memory.
    ///
    /// # Arguments
    ///
    /// * `subcore_index` - Physical `SparseCore` subcore ordinal (`0..4`).
    /// * `queue_id` - Hardware [`SparseCoreDmaQueueId`] (`0..8`).
    /// * `encoded_bitstream` - Binary `SparseCore` V2/V3 bundle stream.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if staging the descriptor bitstream fails.
    fn stage_subcore_bitstream(
        &mut self,
        subcore_index: u8,
        queue_id: SparseCoreDmaQueueId,
        encoded_bitstream: &[u8],
    ) -> LibTpuResult<()>;

    /// Writes the coupled `SparseCore` <-> `TensorCore` bidirectional handshake word into
    /// `BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE` (`0x4060`).
    ///
    /// # Arguments
    ///
    /// * `fwd_tc_flag` - [`SyncFlagId`] signaled when `step t + 1` forward gather reaches `VMEM`.
    /// * `bwd_sc_flag` - [`SyncFlagId`] signaled when `step t` `TensorCore` upstream gradients arrive.
    /// * `done_flag` - [`SyncFlagId`] signaled when `step t` deduplicated scatter writeback retires.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if writing `BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE` fails.
    fn write_sync_handshake(
        &mut self,
        fwd_tc_flag: SyncFlagId,
        bwd_sc_flag: SyncFlagId,
        done_flag: SyncFlagId,
    ) -> LibTpuResult<u64>;

    /// Rings `BAR0_CSR_SPARSECORE_RUN_CONTROL` (`0x4000`) across `active_subcores` and `base_queue`.
    ///
    /// # Arguments
    ///
    /// * `active_subcores` - Bitmask of `SC0..SC3` subcores (`SparseCoreSubcoreMask`) to launch.
    /// * `base_queue` - Base [`SparseCoreDmaQueueId`] (`0..8`).
    /// * `optimizer_opcode` - Hardware `TEC` optimizer opcode (`0..=18`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if writing `BAR0_CSR_SPARSECORE_RUN_CONTROL` fails.
    fn ring_subcore_run_control(
        &mut self,
        active_subcores: SparseCoreSubcoreMask,
        base_queue: SparseCoreDmaQueueId,
        optimizer_opcode: u8,
    ) -> LibTpuResult<u64>;

    /// Polls `BAR0_CSR_SYNC_FLAG_BASE + u64::from(target_flag.0) * 8` up to `timeout_us` microseconds,
    ///
    /// returning `Ok(true)` when the hardware completion flag reaches `expected_seq` or `Ok(false)` on deadline expiration.
    ///
    /// # Arguments
    ///
    /// * `target_flag` - Completion [`SyncFlagId`] to observe.
    /// * `expected_seq` - Target monotonic sequence value (`>= 1`).
    /// * `timeout_us` - Hardware completion deadline in microseconds.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if reading the BAR0 `SyncFlag` CSR faults.
    fn poll_completion_sync_flag(
        &mut self,
        target_flag: SyncFlagId,
        expected_seq: u64,
        timeout_us: u64,
    ) -> LibTpuResult<bool>;
}

/// Deterministic in-memory [`SparseCoreSiliconQueuePort`] recording every BAR0 CSR write and
/// simulating hardware completion or timeout (`RecordedSparseCoreSiliconPort`).
#[derive(Debug, Clone, Default)]
pub struct RecordedSparseCoreSiliconPort {
    /// Recorded `(csr_offset, csr_word)` BAR0 MMIO writes in program order.
    pub bar0_writes: Vec<(MmioOffset, u64)>,
    /// Recorded `(subcore_index, queue_id, byte_len)` staged V2/V3 bitstreams.
    pub staged_bitstreams: Vec<(u8, SparseCoreDmaQueueId, usize)>,
    /// Last written `BAR0_CSR_SPARSECORE_RUN_CONTROL` word.
    pub last_run_control_word: u64,
    /// Last written `BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE` word.
    pub last_sync_handshake_word: u64,
    /// When `true`, `poll_completion_sync_flag` simulates a hung subcore queue returning `Ok(false)`.
    pub simulate_queue_timeout: bool,
    /// When `true`, `SparseCoreSpmemOverlapPort::signal_and_await_tc_sc_overlap` simulates a `SyncFlag` deadlock.
    pub simulate_sync_deadlock: bool,
    /// Maximum hardware descriptor ring capacity (`0` uses default `4096` descriptors).
    pub max_doorbell_ring_depth: u32,
    /// When `true`, `ring_hardware_descriptor_doorbell` simulates a BAR0 completion fault.
    pub simulate_doorbell_completion_fault: bool,
    /// Recorded `(subcore_id, descriptor_version, queue_depth, spmem_bank_mask)` hardware doorbells.
    pub recorded_doorbells: Vec<(u8, u8, u32, u8)>,
}

impl RecordedSparseCoreSiliconPort {
    /// Creates a healthy [`RecordedSparseCoreSiliconPort`] whose `SyncFlag` completions settle immediately.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Configures whether `poll_completion_sync_flag` simulates a hardware deadline timeout.
    ///
    /// # Arguments
    ///
    /// * `simulate_timeout` - `true` to trigger [`LibTpuError::SparseCoreSiliconQueueTimeout`].
    #[must_use]
    pub const fn with_simulated_timeout(mut self, simulate_timeout: bool) -> Self {
        self.simulate_queue_timeout = simulate_timeout;
        self
    }

    /// Configures whether [`SparseCoreSpmemOverlapPort::signal_and_await_tc_sc_overlap`] simulates a `SyncFlag` deadlock.
    ///
    /// # Arguments
    ///
    /// * `simulate_deadlock` - `true` to trigger [`LibTpuError::SparseCoreSpmemOverlapError`].
    #[must_use]
    pub const fn with_simulated_sync_deadlock(mut self, simulate_deadlock: bool) -> Self {
        self.simulate_sync_deadlock = simulate_deadlock;
        self
    }

    /// Configures maximum BAR0 hardware descriptor ring depth and optional completion fault injection.
    ///
    /// # Arguments
    ///
    /// * `max_depth` - Maximum descriptors accepted per subcore ring before overflow.
    /// * `simulate_fault` - `true` to simulate a BAR0 subcore completion fault.
    #[must_use]
    pub const fn with_doorbell_limits(mut self, max_depth: u32, simulate_fault: bool) -> Self {
        self.max_doorbell_ring_depth = max_depth;
        self.simulate_doorbell_completion_fault = simulate_fault;
        self
    }

    /// Records a subcore `SPMEM` window BAR0 CSR write infallibly.
    ///
    /// # Arguments
    ///
    /// * `subcore_index` - Physical subcore ordinal (`0..4`).
    /// * `spmem_base` - Base `SPMEM` window address.
    /// * `tile_bytes` - Active window byte span.
    pub(super) fn record_spmem_window(
        &mut self,
        subcore_index: u8,
        spmem_base: SpmemAddress,
        tile_bytes: u32,
    ) {
        let offset = MmioOffset(
            BAR0_CSR_SPARSECORE_SPMEM_WINDOW_BASE
                + u64::from(subcore_index) * BAR0_CSR_SPARSECORE_SPMEM_WINDOW_STRIDE,
        );
        let word = (u64::from(tile_bytes) << 32) | u64::from(spmem_base.0);
        self.bar0_writes.push((offset, word));
    }

    /// Records a `TC`/`SC` `SyncFlag` handshake BAR0 CSR write infallibly and returns the packed CSR word.
    ///
    /// # Arguments
    ///
    /// * `fwd_tc_flag` - Forward `TensorCore`-ready `SyncFlag`.
    /// * `bwd_sc_flag` - Backward `SparseCore`-done `SyncFlag`.
    /// * `done_flag` - Next-step prefetch completion `SyncFlag`.
    pub(super) fn record_sync_handshake(
        &mut self,
        fwd_tc_flag: SyncFlagId,
        bwd_sc_flag: SyncFlagId,
        done_flag: SyncFlagId,
    ) -> u64 {
        let word = u64::from(fwd_tc_flag.0 & 0xFFFF)
            | (u64::from(bwd_sc_flag.0 & 0xFFFF) << 16)
            | (u64::from(done_flag.0 & 0xFFFF) << 32);
        self.last_sync_handshake_word = word;
        self.bar0_writes
            .push((MmioOffset(BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE), word));
        word
    }

    /// Records a subcore run-control doorbell BAR0 CSR write infallibly and returns the packed CSR word.
    ///
    /// # Arguments
    ///
    /// * `active_subcores` - Bitmask of active subcores (`SC0..SC3`).
    /// * `base_queue` - Base hardware DMA queue ordinal.
    /// * `optimizer_opcode` - Hardware optimizer opcode (`0..19`).
    pub(super) fn record_subcore_run_control(
        &mut self,
        active_subcores: SparseCoreSubcoreMask,
        base_queue: SparseCoreDmaQueueId,
        optimizer_opcode: u8,
    ) -> u64 {
        let word = 1_u64
            | (u64::from(active_subcores.bits()) << 8)
            | (u64::from(base_queue.as_u8()) << 16)
            | (u64::from(optimizer_opcode) << 24);
        self.last_run_control_word = word;
        self.bar0_writes
            .push((MmioOffset(BAR0_CSR_SPARSECORE_RUN_CONTROL), word));
        word
    }
}

impl SparseCoreHardwareDoorbellPort for RecordedSparseCoreSiliconPort {
    fn ring_hardware_descriptor_doorbell(
        &mut self,
        hib_state: HibSiliconSecurityState,
        subcore_id: u8,
        descriptor_version: u8,
        spmem_bank_mask: u8,
        optimizer_opcode: u8,
        descriptor_bytes: &[u8],
        sem_pair: TcScOverlapSemaphorePair,
    ) -> LibTpuResult<u32> {
        let stride = match descriptor_version {
            2 => 16_usize,
            3 => 24_usize,
            _ => 0_usize,
        };
        if !hib_state.is_silicon_ungated()
            || subcore_id >= 4
            || stride == 0
            || descriptor_bytes.is_empty()
            || (descriptor_bytes.len() % stride) != 0
        {
            return Err(LibTpuError::sparse_core_hardware_doorbell_error(
                0,
                subcore_id,
                descriptor_version,
                u32::try_from(descriptor_bytes.len() / stride.max(1)).unwrap_or(u32::MAX),
                spmem_bank_mask,
                format!(
                    "Invalid SC{subcore_id} BAR0 doorbell submission (hib_state={hib_state}, \
                     ver={descriptor_version}, bytes={})",
                    descriptor_bytes.len()
                ),
            ));
        }
        let depth = u32::try_from(descriptor_bytes.len() / stride).unwrap_or(u32::MAX);
        let max_depth = if self.max_doorbell_ring_depth == 0 {
            4096
        } else {
            self.max_doorbell_ring_depth
        };
        if depth > max_depth || self.simulate_doorbell_completion_fault {
            return Err(LibTpuError::sparse_core_hardware_doorbell_error(
                0,
                subcore_id,
                descriptor_version,
                depth,
                spmem_bank_mask,
                format!(
                    "SC{subcore_id} BAR0 descriptor ring overflow or completion fault \
                     (depth={depth}, max_depth={max_depth}, fault={})",
                    self.simulate_doorbell_completion_fault
                ),
            ));
        }
        let prefetch_flag = SyncFlagId(sem_pair.sc_done_flag.0.saturating_add(1));
        let _ = self.record_sync_handshake(
            sem_pair.tc_ready_flag,
            sem_pair.sc_done_flag,
            prefetch_flag,
        );
        let _ = self.record_subcore_run_control(
            SparseCoreSubcoreMask::from_bits_truncate(1_u8 << subcore_id),
            SparseCoreDmaQueueId(subcore_id),
            optimizer_opcode,
        );
        self.recorded_doorbells
            .push((subcore_id, descriptor_version, depth, spmem_bank_mask));
        Ok(depth)
    }
}

impl SparseCoreSpmemOverlapPort for RecordedSparseCoreSiliconPort {
    fn stage_banked_subcore_spmem(
        &mut self,
        subcore_index: u8,
        spmem_offset: SpmemByteOffset,
        tile_bytes: u32,
        descriptor_ring_bitstream: &[u8],
    ) -> LibTpuResult<()> {
        if subcore_index >= 4 || spmem_offset.as_u32().saturating_add(tile_bytes) > 524_288 {
            return Err(LibTpuError::sparse_core_spmem_overlap_error(
                0,
                1_u8 << (subcore_index & 3),
                u64::from(spmem_offset.as_u32()),
                0,
                0,
                0,
                format!(
                    "Subcore {subcore_index} SPMEM stage overflow: offset={:#x}, tile_bytes={tile_bytes}",
                    spmem_offset.as_u32()
                ),
            ));
        }
        self.record_spmem_window(
            subcore_index,
            SpmemAddress(spmem_offset.as_u32()),
            tile_bytes,
        );
        self.stage_subcore_bitstream(
            subcore_index,
            SparseCoreDmaQueueId(subcore_index),
            descriptor_ring_bitstream,
        )
    }

    fn signal_and_await_tc_sc_overlap(
        &mut self,
        sem_pair: TcScOverlapSemaphorePair,
        active_subcores: SparseCoreSubcoreMask,
        optimizer_opcode: u8,
    ) -> LibTpuResult<u64> {
        if self.simulate_sync_deadlock {
            return Err(LibTpuError::sparse_core_spmem_overlap_error(
                0,
                active_subcores.bits(),
                0,
                sem_pair.tc_ready_flag.0,
                sem_pair.sc_done_flag.0,
                0,
                format!("TC/SC overlap SyncFlag deadlock on {sem_pair}"),
            ));
        }
        let prefetch_flag = SyncFlagId(sem_pair.sc_done_flag.0.saturating_add(1));
        let hs = self.record_sync_handshake(
            sem_pair.tc_ready_flag,
            sem_pair.sc_done_flag,
            prefetch_flag,
        );
        let _ = self.record_subcore_run_control(
            active_subcores,
            SparseCoreDmaQueueId(0),
            optimizer_opcode,
        );
        Ok(hs)
    }
}

impl SparseCoreSiliconQueuePort for RecordedSparseCoreSiliconPort {
    fn program_spmem_window(
        &mut self,
        subcore_index: u8,
        spmem_base: SpmemAddress,
        tile_bytes: u32,
    ) -> LibTpuResult<()> {
        self.record_spmem_window(subcore_index, spmem_base, tile_bytes);
        Ok(())
    }

    fn stage_subcore_bitstream(
        &mut self,
        subcore_index: u8,
        queue_id: SparseCoreDmaQueueId,
        encoded_bitstream: &[u8],
    ) -> LibTpuResult<()> {
        self.staged_bitstreams
            .push((subcore_index, queue_id, encoded_bitstream.len()));
        Ok(())
    }

    fn write_sync_handshake(
        &mut self,
        fwd_tc_flag: SyncFlagId,
        bwd_sc_flag: SyncFlagId,
        done_flag: SyncFlagId,
    ) -> LibTpuResult<u64> {
        Ok(self.record_sync_handshake(fwd_tc_flag, bwd_sc_flag, done_flag))
    }

    fn ring_subcore_run_control(
        &mut self,
        active_subcores: SparseCoreSubcoreMask,
        base_queue: SparseCoreDmaQueueId,
        optimizer_opcode: u8,
    ) -> LibTpuResult<u64> {
        Ok(self.record_subcore_run_control(active_subcores, base_queue, optimizer_opcode))
    }

    fn poll_completion_sync_flag(
        &mut self,
        target_flag: SyncFlagId,
        expected_seq: u64,
        _timeout_us: u64,
    ) -> LibTpuResult<bool> {
        let flag_csr = MmioOffset(BAR0_CSR_SYNC_FLAG_BASE + u64::from(target_flag.0 & 0xFF) * 8);
        if self.simulate_queue_timeout {
            return Ok(false);
        }
        self.bar0_writes.push((flag_csr, expected_seq));
        Ok(true)
    }
}

/// `SparseCoreSiliconQueueExecutor` async `TC`/`SC` overlap and 16M-row `Adagrad` driver.
///
mod queue_executor;
pub use self::queue_executor::*;

/// Unit tests for `SC0..SC3` silicon queue ports, 16M-row `SPMEM` overlap, and timeouts.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
