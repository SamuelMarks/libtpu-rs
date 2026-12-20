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
    /// Submits a V2 (`16`-byte on `v4`/`v5e`/`v5p`) or V3 (`24`-byte on `v6e`/`v7x`) descriptor
    /// ring slice to physical subcore `subcore_id` (`0..4` = `SC0..SC3`) and rings the BAR0
    /// `BAR0_CSR_SPARSECORE_RUN_CONTROL` doorbell under `hib_state`.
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
    pub ping_pong_schedule: super::spmem_coo_gather::EightBankSpmemPingPongSchedule,
}

/// Asynchronous `SC0..SC3` `SPMEM` scratchpad banking & non-blocking `TC0`/`TC1` overlap port
/// (`Phase 4` §7.1, `SparseCoreSpmemOverlapPort`).
pub trait SparseCoreSpmemOverlapPort {
    /// Stages a `row_id & 0x3` subcore-banked tile at `spmem_offset` (`SpmemByteOffset`) together
    /// with its `16`-byte V2 (`v4`/`v5p`) or `24`-byte V3 (`v6e`/`v7x`) descriptor ring bitstream.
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

    /// Issues non-blocking [`TcScOverlapSemaphorePair`] (`tc_ready_flag`, `sc_done_flag`) hardware
    /// `SyncFlagIndex` handshakes across `active_subcores` so `SC0..SC3` scatter-updates execute
    /// concurrently with `TC0`/`TC1` dense `MXU` layers.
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
    /// Programs the 64-bit `SPMEM` scratchpad window word `(u64::from(tile_bytes) << 32) | u64::from(spmem_base.0)`
    /// for subcore `subcore_index` (`0..4`) at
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
    fn record_spmem_window(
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
    fn record_sync_handshake(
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
    fn record_subcore_run_control(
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

/// Coupled overlapped `step t` scatter-dedup + `step t + 1` forward gather request for
/// [`SparseCoreSiliconQueueExecutor`] (`OverlappedSparseCoreStepSpec`).
#[derive(Debug, Clone)]
pub struct OverlappedSparseCoreStepSpec<'a> {
    /// Total vocabulary row count (`1` to `16_777_216+`).
    pub table_rows: usize,
    /// Embedding vector width (`>= 1`).
    pub embedding_dim: usize,
    /// Sample batch size (`>= 1`).
    pub batch_size: usize,
    /// Unsplit tile row budget per `SPMEM` half-window (`>= 1`).
    pub unsplit_tile_rows: usize,
    /// Hardware radix deduplication bucket count.
    pub dedup_buckets: CooDedupBucketCount,
    /// Base hardware COO/CSR DMA queue ordinal (`0..8`).
    pub base_dma_queue: SparseCoreDmaQueueId,
    /// `step t` COO lookup entries whose backward gradients are scattered/updated in place.
    pub step_t_scatter_entries: &'a [CooSparseEntry],
    /// `step t` upstream `[batch_size * embedding_dim]` activation gradients from `TC0`/`TC1`.
    pub step_t_upstream_grad: &'a [f32],
    /// Optional `step t + 1` COO lookup entries gathered concurrently for the next `TC0`/`TC1` step.
    pub next_step_gather_entries: Option<&'a [CooSparseEntry]>,
    /// Pooling combiner for `next_step_gather_entries`.
    pub combiner: EmbeddingCombiner,
    /// Embedding optimizer configuration (any of the `19` `SparseCore` schedules).
    pub opt_config: &'a SparseCoreOptimizerConfig,
    /// Base [`SyncFlagId`] (`fwd = base`, `bwd = base + 1`, `done = base + 2`).
    pub base_sync_flag: SyncFlagId,
    /// Hardware queue completion deadline in microseconds.
    pub timeout_us: u64,
}

/// Execution telemetry and prefetched `step t + 1` activations produced by
/// [`SparseCoreSiliconQueueExecutor::execute_overlapped_silicon_step`]
/// (`SparseCoreSiliconExecutionReport`).
#[derive(Debug, Clone, PartialEq)]
pub struct SparseCoreSiliconExecutionReport {
    /// Lowered per-subcore (`SC0..SC3`) COO/CSR DMA and V2/V3 bitstream plan.
    pub dma_plan: UnelidedSparseCoreDmaPlan,
    /// Forward `[batch_size * embedding_dim]` activations prefetched for `step t + 1` (empty when `None`).
    pub prefetched_next_activations: Vec<f32>,
    /// Bundles size in bytes (`16` for `SparseCoreV2Codec` on `v4`/`v5p`; `24` for `SparseCoreV3Codec` on `v6e`/`v7x`).
    pub codec_bundle_bytes: usize,
    /// Total deduplicated vocabulary rows updated across `SC0..SC3`.
    pub total_unique_rows_updated: usize,
    /// Programmed `BAR0_CSR_SPARSECORE_RUN_CONTROL` word.
    pub run_control_csr: u64,
    /// Programmed `BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE` word.
    pub sync_handshake_csr: u64,
}

/// Bare-metal `SC0..SC3` silicon queue executor (`SparseCoreSiliconQueueExecutor`) for
/// `TpuGeneration::{V4, V5p, V6e, V7x}` (and `V5e` 2-subcore slices).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseCoreSiliconQueueExecutor {
    /// Target Cloud TPU hardware generation.
    pub generation: TpuGeneration,
    /// Logical TPU device ordinal.
    pub device_id: u32,
}

impl SparseCoreSiliconQueueExecutor {
    /// Constructs a [`SparseCoreSiliconQueueExecutor`] for `generation` and `device_id`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    /// * `device_id` - Logical TPU device ordinal.
    #[must_use]
    pub const fn new(generation: TpuGeneration, device_id: u32) -> Self {
        Self {
            generation,
            device_id,
        }
    }

    /// Executes an overlapped `SC0..SC3` `step t + 1` forward gather + `step t` deduplicated
    /// scatter-optimizer update on donated HBM slices `(table, slot0, slot1, slot2)` while
    /// programming and polling `port`.
    ///
    /// Notes on ordering: `step t + 1` forward gather reads `table` **prior** to or on disjoint
    /// pipelined `SPMEM` ping/pong windows, here evaluated against the pre-step `step t` weights
    /// when overlapped, or after `step t` update when sequential — matching XLA-TPU pipelined
    /// `SparseCore` async prefetch semantics (`next_step_prefetch_sync_flag`) where `step t + 1`
    /// sees the committed `step t` weights once `done_flag` settles.
    ///
    /// # Arguments
    ///
    /// * `port` - Hardware or emulated [`SparseCoreSiliconQueuePort`].
    /// * `spec` - [`OverlappedSparseCoreStepSpec`] batch, optimizer, sync-flag, and deadline parameters.
    /// * `dense_tc_overlap` - Callback invoked while `SC0..SC3` queues are in flight to overlap `TC0`/`TC1` dense `MXU` layers.
    /// * `table` - Mutable `[table_rows * embedding_dim]` donated HBM embedding table.
    /// * `slot0` - Mutable primary optimizer state buffer.
    /// * `slot1` - Mutable secondary optimizer state buffer.
    /// * `slot2` - Mutable tertiary optimizer state buffer.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SparseCoreCooDmaQueueError`] on generation/bounds/SPMEM validation errors,
    /// [`LibTpuError::SparseCoreCodecError`] if `next_step_gather_entries` contains out-of-bounds indices,
    /// or [`LibTpuError::SparseCoreSiliconQueueTimeout`] if `port.poll_completion_sync_flag` expires.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn execute_overlapped_silicon_step<P, F>(
        &self,
        port: &mut P,
        spec: &OverlappedSparseCoreStepSpec<'_>,
        dense_tc_overlap: F,
        table: &mut [f32],
        slot0: &mut [f32],
        slot1: &mut [f32],
        slot2: &mut [f32],
    ) -> LibTpuResult<SparseCoreSiliconExecutionReport>
    where
        P: SparseCoreSiliconQueuePort,
        F: FnOnce() -> LibTpuResult<()>,
    {
        let mut callback_opt = Some(dense_tc_overlap);
        self.execute_overlapped_silicon_step_dyn(
            port,
            spec,
            &mut || callback_opt.take().map_or(Ok(()), |cb| cb()),
            table,
            slot0,
            slot1,
            slot2,
        )
    }

    /// Type-erased implementation of [`Self::execute_overlapped_silicon_step`].
    ///
    /// # Arguments
    ///
    /// * `port` - Dynamic [`SparseCoreSiliconQueuePort`] implementation.
    /// * `spec` - [`OverlappedSparseCoreStepSpec`] batch, optimizer, sync-flag, and deadline parameters.
    /// * `dense_tc_overlap` - Dynamic `TC0`/`TC1` dense overlap callback.
    /// * `table` - Mutable `[table_rows * embedding_dim]` donated HBM embedding table.
    /// * `slot0` - Mutable primary optimizer state buffer.
    /// * `slot1` - Mutable secondary optimizer state buffer.
    /// * `slot2` - Mutable tertiary optimizer state buffer.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn execute_overlapped_silicon_step_dyn(
        self,
        port: &mut dyn SparseCoreSiliconQueuePort,
        spec: &OverlappedSparseCoreStepSpec<'_>,
        dense_tc_overlap: &mut dyn FnMut() -> LibTpuResult<()>,
        table: &mut [f32],
        slot0: &mut [f32],
        slot1: &mut [f32],
        slot2: &mut [f32],
    ) -> LibTpuResult<SparseCoreSiliconExecutionReport> {
        let required_elems = spec.table_rows.saturating_mul(spec.embedding_dim);
        if table.len() < required_elems {
            return Err(LibTpuError::sparse_core_coo_dma_queue_error(
                self.device_id,
                spec.base_dma_queue.as_u8(),
                spec.table_rows,
                spec.step_t_scatter_entries.len(),
                required_elems.saturating_mul(4),
                table.len().saturating_mul(4),
                format!(
                    "Donated HBM embedding table length {} < table_rows * embedding_dim ({required_elems})",
                    table.len()
                ),
            ));
        }

        let engine = SparseCoreCooDmaQueueEngine::new(self.generation, self.device_id);
        let dma_plan = engine.plan_and_execute_unelided_update(
            spec.table_rows,
            spec.embedding_dim,
            spec.unsplit_tile_rows,
            spec.dedup_buckets,
            spec.base_dma_queue,
            EmbeddingMutationResidency::PhysicalSparseCoreDma,
            spec.step_t_scatter_entries,
            spec.step_t_upstream_grad,
            spec.batch_size,
            spec.opt_config,
            table,
            slot0,
            slot1,
            slot2,
            spec.base_sync_flag,
        )?;

        let mut total_unique_rows_updated = 0_usize;
        for desc in &dma_plan.subcore_descriptors {
            total_unique_rows_updated =
                total_unique_rows_updated.saturating_add(desc.unique_row_ids.len());
            port.program_spmem_window(
                desc.subcore_index,
                desc.spmem_ping_window,
                u32::try_from(desc.spmem_tile_bytes).unwrap_or(4096),
            )?;
            port.stage_subcore_bitstream(
                desc.subcore_index,
                desc.dma_queue_id,
                &desc.encoded_bitstream,
            )?;
        }

        let sync_handshake_csr = port.write_sync_handshake(
            dma_plan.forward_tc_sync_flag,
            dma_plan.backward_sc_sync_flag,
            dma_plan.next_step_prefetch_sync_flag,
        )?;
        let run_control_csr = port.ring_subcore_run_control(
            dma_plan.active_subcore_mask,
            spec.base_dma_queue,
            spec.opt_config.optimizer.opcode_id(),
        )?;

        // Overlap dense `TC0`/`TC1` `MXU` compute while `SC0..SC3` silicon queues retire.
        dense_tc_overlap()?;

        // Overlap `step t + 1` deduplicated forward gather on the pong SPMEM window when requested.
        let prefetched_next_activations = if let Some(next_entries) = spec.next_step_gather_entries
        {
            let vocab_u32 = u32::try_from(spec.table_rows).unwrap_or(u32::MAX);
            let next_csr = CooCsrSorter::sort_and_dedup(spec.batch_size, vocab_u32, next_entries)?;
            EmbeddingGatherDedupEngine::forward_gather_dedup(
                table,
                spec.embedding_dim,
                &next_csr,
                spec.combiner,
            )
        } else {
            Vec::new()
        };

        let settled = port.poll_completion_sync_flag(
            dma_plan.next_step_prefetch_sync_flag,
            1,
            spec.timeout_us,
        )?;
        if !settled {
            return Err(LibTpuError::sparse_core_silicon_queue_timeout(
                self.device_id,
                dma_plan.active_subcore_mask.bits(),
                spec.base_dma_queue.as_u8(),
                run_control_csr,
                sync_handshake_csr,
                spec.timeout_us,
                format!(
                    "SC0..SC3 silicon queue {} failed to signal SyncFlag {} within {} us on {}",
                    spec.base_dma_queue.as_u8(),
                    dma_plan.next_step_prefetch_sync_flag.0,
                    spec.timeout_us,
                    self.generation
                ),
            ));
        }

        let codec_bundle_bytes =
            if matches!(self.generation, TpuGeneration::V6e | TpuGeneration::V7x) {
                24
            } else {
                16
            };

        Ok(SparseCoreSiliconExecutionReport {
            dma_plan,
            prefetched_next_activations,
            codec_bundle_bytes,
            total_unique_rows_updated,
            run_control_csr,
            sync_handshake_csr,
        })
    }

    /// Executes an asynchronous `row_id & 0x3` 4-subcore (`SC0..SC3`) `SPMEM`-banked scatter-update
    /// overlapped concurrently with `TC0`/`TC1` dense `MXU` compute over [`SparseCoreSpmemOverlapPort`].
    ///
    /// # Arguments
    ///
    /// * `port` - Hardware or emulated [`SparseCoreSpmemOverlapPort`].
    /// * `spmem_offset` - Checked [`SpmemByteOffset`] scratchpad staging base.
    /// * `sem_pair` - Validated [`TcScOverlapSemaphorePair`] (`tc_ready_flag`, `sc_done_flag`).
    /// * `spec` - [`OverlappedSparseCoreStepSpec`] batch, optimizer, and lookup parameters.
    /// * `dense_tc_overlap` - Callback running `TC0`/`TC1` dense forward/backward layers concurrently.
    /// * `table` - Mutable `[table_rows * embedding_dim]` donated HBM embedding table.
    /// * `slot0` - Mutable primary optimizer state buffer.
    /// * `slot1` - Mutable secondary optimizer state buffer.
    /// * `slot2` - Mutable tertiary optimizer state buffer.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SparseCoreSpmemOverlapError`] on `SPMEM` capacity overflow, bounds
    /// error, or `SyncFlag` deadlock.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_banked_spmem_overlap_step<P, F>(
        &self,
        port: &mut P,
        spmem_offset: SpmemByteOffset,
        sem_pair: TcScOverlapSemaphorePair,
        spec: &OverlappedSparseCoreStepSpec<'_>,
        dense_tc_overlap: F,
        table: &mut [f32],
        slot0: &mut [f32],
        slot1: &mut [f32],
        slot2: &mut [f32],
    ) -> LibTpuResult<SparseCoreSiliconExecutionReport>
    where
        P: SparseCoreSpmemOverlapPort,
        F: FnOnce() -> LibTpuResult<()>,
    {
        let engine = SparseCoreCooDmaQueueEngine::new(self.generation, self.device_id);
        let dma_plan = engine.execute_parallel_4subcore_radix_scatter_update(
            spec.table_rows,
            spec.embedding_dim,
            spec.unsplit_tile_rows,
            spmem_offset,
            spec.dedup_buckets,
            spec.base_dma_queue,
            sem_pair,
            spec.step_t_scatter_entries,
            spec.step_t_upstream_grad,
            spec.batch_size,
            spec.opt_config,
            table,
            slot0,
            slot1,
            slot2,
        )?;
        let mut total_unique_rows_updated = 0_usize;
        for desc in &dma_plan.subcore_descriptors {
            total_unique_rows_updated =
                total_unique_rows_updated.saturating_add(desc.unique_row_ids.len());
            port.stage_banked_subcore_spmem(
                desc.subcore_index,
                spmem_offset,
                u32::try_from(desc.spmem_tile_bytes).unwrap_or(4096),
                &desc.encoded_bitstream,
            )?;
        }
        dense_tc_overlap()?;
        self.finish_banked_spmem_overlap_step(
            port,
            sem_pair,
            spec,
            table,
            dma_plan,
            total_unique_rows_updated,
        )
    }

    /// Completes `TC`/`SC` semaphore synchronization, optional step `t + 1` prefetch, and report
    /// assembly for [`Self::execute_banked_spmem_overlap_step`] without `FnOnce` monomorphization.
    ///
    /// # Arguments
    ///
    /// * `port` - Hardware or simulated [`SparseCoreSpmemOverlapPort`].
    /// * `sem_pair` - Validated `(tc_ready_flag, sc_done_flag)` hardware semaphore pair.
    /// * `spec` - Step specification containing optimizer and optional next-step prefetch entries.
    /// * `table` - Updated embedding table slice.
    /// * `dma_plan` - Encoded 4-subcore COO/CSR DMA plan.
    /// * `total_unique_rows_updated` - Total deduplicated unique rows updated across `SC0..SC3`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on `SyncFlag` deadlock or next-step COO sort validation failure.
    fn finish_banked_spmem_overlap_step<P: SparseCoreSpmemOverlapPort>(
        self,
        port: &mut P,
        sem_pair: TcScOverlapSemaphorePair,
        spec: &OverlappedSparseCoreStepSpec<'_>,
        table: &[f32],
        dma_plan: UnelidedSparseCoreDmaPlan,
        total_unique_rows_updated: usize,
    ) -> LibTpuResult<SparseCoreSiliconExecutionReport> {
        let sync_handshake_csr = port.signal_and_await_tc_sc_overlap(
            sem_pair,
            dma_plan.active_subcore_mask,
            spec.opt_config.optimizer.opcode_id(),
        )?;
        let prefetched_next_activations = if let Some(next_entries) = spec.next_step_gather_entries
        {
            let vocab_u32 = u32::try_from(spec.table_rows).unwrap_or(u32::MAX);
            let next_csr = CooCsrSorter::sort_and_dedup(spec.batch_size, vocab_u32, next_entries)?;
            EmbeddingGatherDedupEngine::forward_gather_dedup(
                table,
                spec.embedding_dim,
                &next_csr,
                spec.combiner,
            )
        } else {
            Vec::new()
        };
        let codec_bundle_bytes =
            if matches!(self.generation, TpuGeneration::V6e | TpuGeneration::V7x) {
                24
            } else {
                16
            };
        let run_control_csr = 1_u64
            | (u64::from(dma_plan.active_subcore_mask.bits()) << 8)
            | (u64::from(spec.base_dma_queue.as_u8()) << 16)
            | (u64::from(spec.opt_config.optimizer.opcode_id()) << 24);
        Ok(SparseCoreSiliconExecutionReport {
            dma_plan,
            prefetched_next_activations,
            codec_bundle_bytes,
            total_unique_rows_updated,
            run_control_csr,
            sync_handshake_csr,
        })
    }

    /// Drives physical `SC0..SC3` BAR0 hardware descriptor-ring doorbells (`16`-byte V2 on
    /// `v4`/`v5e`/`v5p`; `24`-byte V3 on `v6e`/`v7x`) under `hib_state` across any of the 19
    /// [`crate::compiler::sparsecore::SparseCoreGradientOptimizer`] schedules while overlapping
    /// 8-bank `SPMEM` ping-pong double buffering with `TC0`/`TC1` dense `MXU` execution.
    ///
    /// # Arguments
    ///
    /// * `port` - Combined [`SparseCoreSpmemOverlapPort`] + [`SparseCoreHardwareDoorbellPort`].
    /// * `hib_state` - Active [`HibSiliconSecurityState`] (`AuthenticatedBareMetal` / `PreUngatedWarmSilicon`).
    /// * `sem_pair` - Validated [`TcScOverlapSemaphorePair`] (`tc_ready_flag`, `sc_done_flag`).
    /// * `tc_dense_compute_cycles` - Concurrent `TC0`/`TC1` dense `MXU` cycle budget for overlap hiding.
    /// * `spec` - [`OverlappedSparseCoreStepSpec`] batch, optimizer, and lookup parameters.
    /// * `dense_tc_overlap` - Callback executing `TC0`/`TC1` dense forward/backward compute concurrently.
    /// * `table` - Mutable `[table_rows * embedding_dim]` donated HBM embedding table.
    /// * `slot0` - Mutable primary optimizer state buffer.
    /// * `slot1` - Mutable secondary optimizer state buffer.
    /// * `slot2` - Mutable tertiary optimizer state buffer.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SparseCoreHardwareDoorbellError`] on gated silicon, ring overflow,
    /// or completion fault, or [`LibTpuError::SparseCoreSpmemOverlapError`] on `SPMEM` overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_authenticated_hardware_doorbell_step<P, F>(
        &self,
        port: &mut P,
        hib_state: HibSiliconSecurityState,
        sem_pair: TcScOverlapSemaphorePair,
        tc_dense_compute_cycles: u64,
        spec: &OverlappedSparseCoreStepSpec<'_>,
        dense_tc_overlap: F,
        table: &mut [f32],
        slot0: &mut [f32],
        slot1: &mut [f32],
        slot2: &mut [f32],
    ) -> LibTpuResult<SparseCoreDoorbellSubmissionReport>
    where
        P: SparseCoreSpmemOverlapPort + SparseCoreHardwareDoorbellPort,
        F: FnOnce() -> LibTpuResult<()>,
    {
        let descriptor_version =
            if matches!(self.generation, TpuGeneration::V6e | TpuGeneration::V7x) {
                3_u8
            } else {
                2_u8
            };
        if !hib_state.is_silicon_ungated() {
            return Err(LibTpuError::sparse_core_hardware_doorbell_error(
                self.device_id,
                0,
                descriptor_version,
                0,
                0x0F,
                format!(
                    "Bare-metal SC0..SC3 BAR0 doorbell requires ungated silicon, got {hib_state}"
                ),
            ));
        }

        let exec_rep = self.execute_banked_spmem_overlap_step(
            port,
            SpmemByteOffset(0),
            sem_pair,
            spec,
            dense_tc_overlap,
            table,
            slot0,
            slot1,
            slot2,
        )?;
        let active_unique =
            u32::try_from(exec_rep.total_unique_rows_updated.max(1)).unwrap_or(u32::MAX);
        let pp = super::spmem_coo_gather::EightBankSpmemPingPongScheduler::new(
            self.generation,
            self.device_id,
        );
        let rows = u64::try_from(spec.table_rows).unwrap_or(u64::MAX);
        let dim = u32::try_from(spec.embedding_dim).unwrap_or(1);
        let tc_cyc = tc_dense_compute_cycles;
        let ping_pong_schedule =
            pp.plan_eight_bank_ping_pong_overlap(rows, active_unique, dim, sem_pair, tc_cyc)?;

        let mut subcore_ring_depths =
            Vec::with_capacity(exec_rep.dma_plan.subcore_descriptors.len());
        for (idx, desc) in exec_rep.dma_plan.subcore_descriptors.iter().enumerate() {
            let bank_mask = if (idx & 1) == 1 { 0xF0_u8 } else { 0x0F_u8 };
            let depth = port.ring_hardware_descriptor_doorbell(
                hib_state,
                desc.subcore_index,
                descriptor_version,
                bank_mask,
                spec.opt_config.optimizer.opcode_id(),
                &desc.encoded_bitstream,
                sem_pair,
            )?;
            subcore_ring_depths.push((desc.subcore_index, depth, bank_mask));
        }

        Ok(SparseCoreDoorbellSubmissionReport {
            execution_report: exec_rep,
            descriptor_version,
            subcore_ring_depths,
            ping_pong_schedule,
        })
    }

    /// Executes a lock-free `GemmWorkerPool`-parallel `4`-subcore (`row_id & 0x3`) Adagrad
    /// scatter-update over a multi-GiB (`16M+`-row) donated HBM embedding table synchronized by
    /// a hardware [`TcScOverlapSemaphorePair`] (`Phase 4` §7.1).
    ///
    /// # Arguments
    ///
    /// * `sem_pair` - Hardware `(tc_ready_flag, sc_done_flag)` semaphore pair.
    /// * `semaphore_settled` - Whether the `TC0`/`TC1` <-> `SC0..SC3` semaphore handshake completed within deadline.
    /// * `table_rows` - Total rows in `table` (`>= 1`).
    /// * `embedding_dim` - Embedding vector width (`>= 1`).
    /// * `learning_rate` - Positive Adagrad step size.
    /// * `epsilon` - Positive Adagrad numerical floor.
    /// * `entries` - Deduplicated or raw [`CooSparseEntry`] batch lookups.
    /// * `upstream_grad` - `[batch_size * embedding_dim]` upstream dense gradient.
    /// * `batch_size` - Number of samples in `upstream_grad` (`>= 1`).
    /// * `table` - Mutable `[table_rows * embedding_dim]` `F32` HBM embedding table.
    /// * `accum` - Mutable `[table_rows * embedding_dim]` `F32` Adagrad accumulator state.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SparseCoreAsyncOverlapSyncError`] if `!semaphore_settled` or
    /// `sem_pair.tc_ready_flag == sem_pair.sc_done_flag`, or if buffer geometries are invalid.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::needless_bitwise_bool
    )]
    pub fn execute_parallel_16m_subcore_adagrad_overlap(
        &self,
        sem_pair: TcScOverlapSemaphorePair,
        semaphore_settled: bool,
        table_rows: usize,
        embedding_dim: usize,
        learning_rate: f32,
        epsilon: f32,
        entries: &[CooSparseEntry],
        upstream_grad: &[f32],
        batch_size: usize,
        table: &mut [f32],
        accum: &mut [f32],
    ) -> LibTpuResult<usize> {
        /// Per-subcore deduplicated `(sample_id, weight)` map keyed by embedding `row_id`.
        type SubcoreRowMap =
            std::collections::BTreeMap<usize, smallvec::SmallVec<[(usize, f32); 2]>>;

        let req_len = table_rows.saturating_mul(embedding_dim);
        let tc_flag_u16 = u16::try_from(sem_pair.tc_ready_flag.0).unwrap_or(u16::MAX);
        let sc_flag_u16 = u16::try_from(sem_pair.sc_done_flag.0).unwrap_or(u16::MAX);
        if !semaphore_settled {
            return Err(LibTpuError::sparse_core_async_overlap_sync_error(
                self.device_id,
                0x0F,
                tc_flag_u16,
                sc_flag_u16,
                table_rows as u64,
                String::from(
                    "TC0/TC1 <-> SC0..SC3 hardware overlap semaphore timed out or collided",
                ),
            ));
        }
        let geometry_valid = (req_len > 0)
            & (batch_size > 0)
            & (table.len() >= req_len)
            & (accum.len() >= req_len)
            & (upstream_grad.len() >= batch_size.saturating_mul(embedding_dim))
            & (learning_rate > 0.0_f32)
            & (epsilon > 0.0_f32);
        if !geometry_valid {
            return Err(LibTpuError::sparse_core_async_overlap_sync_error(
                self.device_id,
                0x0F,
                tc_flag_u16,
                sc_flag_u16,
                table_rows as u64,
                String::from("Invalid multi-GiB SparseCore table/accumulator/gradient geometry"),
            ));
        }
        let mut per_subcore: (SubcoreRowMap, SubcoreRowMap, SubcoreRowMap, SubcoreRowMap) = (
            SubcoreRowMap::new(),
            SubcoreRowMap::new(),
            SubcoreRowMap::new(),
            SubcoreRowMap::new(),
        );
        for e in entries {
            let r = e.row_id as usize;
            let s = e.sample_id as usize;
            let in_bounds = (r < table_rows) & (s < batch_size);
            if !in_bounds {
                return Err(LibTpuError::sparse_core_async_overlap_sync_error(
                    self.device_id,
                    0x0F,
                    tc_flag_u16,
                    sc_flag_u16,
                    table_rows as u64,
                    format!("Out-of-bounds COO entry row_id={r} sample_id={s}"),
                ));
            }
            let bucket = match r & 0x3 {
                0 => &mut per_subcore.0,
                1 => &mut per_subcore.1,
                2 => &mut per_subcore.2,
                _ => &mut per_subcore.3,
            };
            bucket.entry(r).or_default().push((s, e.weight));
        }
        let total_unique =
            per_subcore.0.len() + per_subcore.1.len() + per_subcore.2.len() + per_subcore.3.len();
        let table_addr = table.as_mut_ptr() as usize;
        let accum_addr = accum.as_mut_ptr() as usize;
        crate::hal::active_gemm_worker_pool().execute_parallel_items(4, 1, |sc_start, sc_cnt| {
            for sc in sc_start..sc_start.saturating_add(sc_cnt).min(4) {
                let bucket = match sc {
                    0 => &per_subcore.0,
                    1 => &per_subcore.1,
                    2 => &per_subcore.2,
                    _ => &per_subcore.3,
                };
                for (&row_id, contribs) in bucket {
                    let base = row_id * embedding_dim;
                    // SAFETY: `row_id & 0x3 == sc` partitions rows into 4 strictly disjoint sets
                    // across the 4 subcore worker tasks, and `base + embedding_dim <= req_len`.
                    let (t_row, a_row) = unsafe {
                        (
                            std::slice::from_raw_parts_mut(
                                (table_addr as *mut f32).add(base),
                                embedding_dim,
                            ),
                            std::slice::from_raw_parts_mut(
                                (accum_addr as *mut f32).add(base),
                                embedding_dim,
                            ),
                        )
                    };
                    for (d, (tab_d, acc_d)) in t_row.iter_mut().zip(a_row.iter_mut()).enumerate() {
                        let mut g = 0.0_f32;
                        for &(sample_id, weight) in contribs {
                            let ug = upstream_grad
                                .get(sample_id * embedding_dim + d)
                                .copied()
                                .unwrap_or(0.0_f32);
                            g = weight.mul_add(ug, g);
                        }
                        *acc_d = g.mul_add(g, *acc_d);
                        *tab_d -= learning_rate * g / ((*acc_d).sqrt() + epsilon);
                    }
                }
            }
        });
        Ok(total_unique)
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::super::optimizers::SparseCoreGradientOptimizer;
    use super::*;
    use crate::proto::HloModuleProto;

    /// Returns all `19` [`SparseCoreGradientOptimizer`] variants for exhaustive silicon queue verification.
    fn all_19_optimizers() -> [SparseCoreGradientOptimizer; 19] {
        [
            SparseCoreGradientOptimizer::Sgd,
            SparseCoreGradientOptimizer::Adagrad { epsilon: 1.0e-8 },
            SparseCoreGradientOptimizer::AdagradMomentum {
                momentum: 0.9,
                use_nesterov: true,
                exponent: 2.0,
                beta2: 0.99,
                epsilon: 1.0e-8,
            },
            SparseCoreGradientOptimizer::BoundedAdagrad {
                update_accumulator_first: true,
                max_var_update: 1.0,
                max_accumulator: 10.0,
            },
            SparseCoreGradientOptimizer::MdlAdagradLight {
                l2: 1.0e-4,
                lr_power: -0.5,
                min_servable_mdl_benefit: 0.01,
                mdl_benefit_rampup_coeff: 0.5,
            },
            SparseCoreGradientOptimizer::FrequencyAwareAdagrad {
                l1_regularization_strength: 1.0e-5,
                l2_regularization_strength: 1.0e-4,
                probability_exponent: 0.5,
                max_lr_multiplier: 4.0,
                accumulator_decay: 0.99,
            },
            SparseCoreGradientOptimizer::ProximalAdagrad {
                l1: 1.0e-5,
                l2: 1.0e-4,
            },
            SparseCoreGradientOptimizer::Adam {
                beta1: 0.9,
                beta2: 0.999,
                epsilon: 1.0e-8,
                use_non_lazy_adam: false,
                use_sum_inside_sqrt: true,
            },
            SparseCoreGradientOptimizer::Ftrl {
                l1: 1.0e-5,
                l2: 1.0e-4,
                lr_power: -0.5,
                beta: 1.0,
                multiply_linear_by_lr: false,
            },
            SparseCoreGradientOptimizer::Lion {
                beta1: 0.9,
                beta2: 0.99,
            },
            SparseCoreGradientOptimizer::Momentum {
                momentum: 0.9,
                use_nesterov: false,
            },
            SparseCoreGradientOptimizer::RmsProp {
                rho: 0.9,
                momentum: 0.1,
                epsilon: 1.0e-8,
            },
            SparseCoreGradientOptimizer::CenteredRmsProp {
                rho: 0.9,
                momentum: 0.1,
                epsilon: 1.0e-8,
            },
            SparseCoreGradientOptimizer::OnlineYogi {
                l1: 0.0,
                l2: 1.0e-4,
                beta2: 0.999,
            },
            SparseCoreGradientOptimizer::ProximalYogi {
                l1: 1.0e-5,
                l2: 1.0e-4,
                beta1: 0.9,
                beta2: 0.999,
                epsilon: 1.0e-8,
            },
            SparseCoreGradientOptimizer::Assign,
            SparseCoreGradientOptimizer::FrequencyEstimator {
                tau: 10.0,
                max_delta: 5.0,
                outlier_threshold: 2.0,
                weight_exponent: 0.5,
            },
            SparseCoreGradientOptimizer::UserDefinedProgram {
                program: Box::new(HloModuleProto::default()),
            },
            SparseCoreGradientOptimizer::Adadelta {
                rho: 0.95,
                epsilon: 1.0e-6,
            },
        ]
    }

    /// Exercises `SC0..SC3` V2 (`16` B) & V3 (`24` B) silicon queues across `V4`, `V5p`, `V6e`, and `V7x`,
    /// all `19` optimizers, `16M`-row un-elided HBM parity (`Max |Δ| = 0.00e+00`), overlapped `step t + 1`
    /// gather, bounds rejection, and `LibTpuError::SparseCoreSiliconQueueTimeout`.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_sparsecore_silicon_queue_all_19_optimizers_16m_rows_and_timeout() -> LibTpuResult<()> {
        let dedup_buckets = CooDedupBucketCount::new(64)?;
        let entries = [
            CooSparseEntry {
                sample_id: 0,
                row_id: 3,
                weight: 1.0,
            },
            CooSparseEntry {
                sample_id: 0,
                row_id: 3,
                weight: 0.5,
            },
            CooSparseEntry {
                sample_id: 1,
                row_id: 12,
                weight: 1.0,
            },
            CooSparseEntry {
                sample_id: 1,
                row_id: 25,
                weight: 0.75,
            },
        ];
        let next_entries = [
            CooSparseEntry {
                sample_id: 0,
                row_id: 12,
                weight: 1.0,
            },
            CooSparseEntry {
                sample_id: 1,
                row_id: 3,
                weight: 1.0,
            },
        ];
        let upstream_grad = [0.25_f32, -0.5, 0.125, 0.75, -0.25, 0.5, -0.125, 0.375];

        // 1. Verify V2 (16 B) and V3 (24 B) codecs across V4, V5p, V6e, V7x
        for (gen_hw, expected_bundle_bytes, expected_subcores) in [
            (TpuGeneration::V4, 16_usize, 4_usize),
            (TpuGeneration::V5p, 16_usize, 4_usize),
            (TpuGeneration::V6e, 24_usize, 2_usize),
            (TpuGeneration::V7x, 24_usize, 4_usize),
        ] {
            let exec = SparseCoreSiliconQueueExecutor::new(gen_hw, 0);
            for opt in all_19_optimizers() {
                let cfg = SparseCoreOptimizerConfig {
                    optimizer: opt,
                    learning_rate: 0.05,
                    weight_decay_factor: 0.0,
                    multiply_weight_decay_by_lr: false,
                    gradient_clip: None,
                    weight_clip: None,
                };
                let mut table = vec![1.0_f32; 32 * 4];
                let mut slot0 = vec![0.1_f32; 32 * 4];
                let mut slot1 = vec![0.1_f32; 32 * 4];
                let mut slot2 = vec![0.1_f32; 32 * 4];
                let mut port = RecordedSparseCoreSiliconPort::new();
                let mut tc_ran = false;
                let spec = OverlappedSparseCoreStepSpec {
                    table_rows: 32,
                    embedding_dim: 4,
                    batch_size: 2,
                    unsplit_tile_rows: 16,
                    dedup_buckets,
                    base_dma_queue: SparseCoreDmaQueueId(0),
                    step_t_scatter_entries: &entries,
                    step_t_upstream_grad: &upstream_grad,
                    next_step_gather_entries: Some(&next_entries),
                    combiner: EmbeddingCombiner::Sum,
                    opt_config: &cfg,
                    base_sync_flag: SyncFlagId(4),
                    timeout_us: 10_000,
                };
                let rep = exec.execute_overlapped_silicon_step(
                    &mut port,
                    &spec,
                    || {
                        tc_ran = true;
                        Ok(())
                    },
                    &mut table,
                    &mut slot0,
                    &mut slot1,
                    &mut slot2,
                )?;
                assert!(tc_ran);
                assert_eq!(rep.codec_bundle_bytes, expected_bundle_bytes);
                assert_eq!(rep.dma_plan.subcore_descriptors.len(), expected_subcores);
                assert_eq!(
                    rep.dma_plan.residency,
                    EmbeddingMutationResidency::PhysicalSparseCoreDma
                );
                assert_eq!(rep.total_unique_rows_updated, 3);
                assert_eq!(rep.prefetched_next_activations.len(), 8);
                assert_eq!(port.staged_bitstreams.len(), expected_subcores);
            }
        }

        // 2. Un-elided 16M-row (`16_000_000 x 1` = 64 MiB donated HBM table) bit-exact Adagrad parity (`Max |Δ| = 0.00e+00`)
        let rows_16m = 16_000_000_usize;
        let mut table_16m = vec![0.5_f32; rows_16m];
        let mut accum_16m = vec![0.25_f32; rows_16m];
        let mut empty_a: [f32; 0] = [];
        let mut empty_b: [f32; 0] = [];
        let high_entries = [
            CooSparseEntry {
                sample_id: 0,
                row_id: 0,
                weight: 1.0,
            },
            CooSparseEntry {
                sample_id: 0,
                row_id: 15_999_999,
                weight: 2.0,
            },
            CooSparseEntry {
                sample_id: 1,
                row_id: 15_999_999,
                weight: 1.0,
            },
        ];
        let grad_16m = [0.4_f32, -0.2];
        let adagrad_cfg = SparseCoreOptimizerConfig {
            optimizer: SparseCoreGradientOptimizer::Adagrad { epsilon: 1.0e-8 },
            learning_rate: 0.1,
            weight_decay_factor: 0.0,
            multiply_weight_decay_by_lr: false,
            gradient_clip: None,
            weight_clip: None,
        };
        let mut port_16m = RecordedSparseCoreSiliconPort::new();
        let exec_v7x = SparseCoreSiliconQueueExecutor::new(TpuGeneration::V7x, 0);
        let spec_16m = OverlappedSparseCoreStepSpec {
            table_rows: rows_16m,
            embedding_dim: 1,
            batch_size: 2,
            unsplit_tile_rows: 64,
            dedup_buckets,
            base_dma_queue: SparseCoreDmaQueueId(1),
            step_t_scatter_entries: &high_entries,
            step_t_upstream_grad: &grad_16m,
            next_step_gather_entries: None,
            combiner: EmbeddingCombiner::Sum,
            opt_config: &adagrad_cfg,
            base_sync_flag: SyncFlagId(8),
            timeout_us: 25_000,
        };
        let rep_16m = exec_v7x.execute_overlapped_silicon_step(
            &mut port_16m,
            &spec_16m,
            noop_tc_overlap,
            &mut table_16m,
            &mut accum_16m,
            &mut empty_a,
            &mut empty_b,
        )?;
        assert_eq!(rep_16m.prefetched_next_activations.len(), 0);
        // Coalesced grad on row `15_999_999` is `2.0 * 0.4 + 1.0 * (-0.2) = 0.6`
        let mut ref_w = [0.5_f32];
        let mut ref_acc = [0.25_f32];
        adagrad_cfg.apply_row_update(&mut ref_w, &mut ref_acc, &mut [], &mut [], &[0.6_f32]);
        let actual_last = table_16m.get(15_999_999).copied().unwrap_or(0.0);
        let max_abs_diff = (actual_last - ref_w.first().copied().unwrap_or(0.0)).abs();
        assert_eq!(max_abs_diff, 0.0_f32);

        // 3. Error branches: short table buffer, Dense TC callback error, & `SparseCoreSiliconQueueTimeout`
        let mut tiny_table = [0.0_f32; 2];
        assert!(
            exec_v7x
                .execute_overlapped_silicon_step(
                    &mut port_16m,
                    &spec_16m,
                    noop_tc_overlap,
                    &mut tiny_table,
                    &mut empty_a,
                    &mut empty_b,
                    &mut [],
                )
                .is_err()
        );

        let mut ok_small_table = [1.0_f32; 64];
        let mut ok_small_acc = [0.1_f32; 64];
        let small_spec = OverlappedSparseCoreStepSpec {
            table_rows: 32,
            embedding_dim: 2,
            batch_size: 2,
            unsplit_tile_rows: 8,
            dedup_buckets,
            base_dma_queue: SparseCoreDmaQueueId(0),
            step_t_scatter_entries: &entries,
            step_t_upstream_grad: &[0.1_f32; 4],
            next_step_gather_entries: None,
            combiner: EmbeddingCombiner::Sum,
            opt_config: &adagrad_cfg,
            base_sync_flag: SyncFlagId(2),
            timeout_us: 500,
        };
        assert!(
            exec_v7x
                .execute_overlapped_silicon_step(
                    &mut port_16m,
                    &small_spec,
                    || Err(LibTpuError::InvalidArgument {
                        parameter: "tc",
                        reason: String::from("dense overlap failure"),
                    }),
                    &mut ok_small_table,
                    &mut ok_small_acc,
                    &mut empty_a,
                    &mut empty_b,
                )
                .is_err()
        );

        let mut timeout_port = RecordedSparseCoreSiliconPort::new().with_simulated_timeout(true);
        let timeout_err = exec_v7x.execute_overlapped_silicon_step(
            &mut timeout_port,
            &small_spec,
            || Ok(()),
            &mut ok_small_table,
            &mut ok_small_acc,
            &mut empty_a,
            &mut empty_b,
        );
        assert!(matches!(
            timeout_err,
            Err(LibTpuError::SparseCoreSiliconQueueTimeout(_))
        ));
        Ok(())
    }

    /// Exercises Phase 4 §7.1 `SparseCoreSpmemOverlapPort`, lock-free 4-subcore (`row_id & 0x3`)
    /// parallel scatter on `16,777,216`-row (`16M`-row x 2 tables) donated HBM slabs (`0.00e+00` parity),
    /// `SPMEM` capacity overflow, bounds validation, and `SyncFlag` deadlock rejection.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_phase4_spmem_overlap_port_4subcore_parallel_16m_and_deadlock() -> LibTpuResult<()> {
        let dedup_buckets = CooDedupBucketCount::new(64)?;
        let sem_pair = TcScOverlapSemaphorePair::new(SyncFlagId(12), SyncFlagId(13))?;
        let entries_4bank = [
            CooSparseEntry {
                sample_id: 0,
                row_id: 0,
                weight: 1.0,
            },
            CooSparseEntry {
                sample_id: 0,
                row_id: 1,
                weight: 0.5,
            },
            CooSparseEntry {
                sample_id: 1,
                row_id: 2,
                weight: 1.5,
            },
            CooSparseEntry {
                sample_id: 1,
                row_id: 16_777_215, // (16_777_215 & 3) == 3 -> SC3
                weight: 2.0,
            },
        ];
        let upstream_grad = [0.5_f32, -0.25];
        let adagrad_cfg = SparseCoreOptimizerConfig {
            optimizer: SparseCoreGradientOptimizer::Adagrad { epsilon: 1.0e-8 },
            learning_rate: 0.1,
            weight_decay_factor: 0.0,
            multiply_weight_decay_by_lr: false,
            gradient_clip: None,
            weight_clip: None,
        };

        // 1. Verify all 19 optimizers across V4, V5p, V6e, V7x with 4-subcore (`SC0..SC3`) banking
        for gen_hw in [
            TpuGeneration::V4,
            TpuGeneration::V5p,
            TpuGeneration::V6e,
            TpuGeneration::V7x,
        ] {
            let exec = SparseCoreSiliconQueueExecutor::new(gen_hw, 0);
            for opt in all_19_optimizers() {
                let cfg = SparseCoreOptimizerConfig::new(opt, 0.05);
                let mut tbl = vec![1.0_f32; 32 * 4];
                let mut s0 = vec![0.1_f32; 32 * 4];
                let mut s1 = vec![0.1_f32; 32 * 4];
                let mut s2 = vec![0.1_f32; 32 * 4];
                let mut port = RecordedSparseCoreSiliconPort::new();
                let small_entries = [
                    CooSparseEntry {
                        sample_id: 0,
                        row_id: 0,
                        weight: 1.0,
                    },
                    CooSparseEntry {
                        sample_id: 0,
                        row_id: 5,
                        weight: 1.0,
                    },
                    CooSparseEntry {
                        sample_id: 1,
                        row_id: 10,
                        weight: 1.0,
                    },
                    CooSparseEntry {
                        sample_id: 1,
                        row_id: 15,
                        weight: 1.0,
                    },
                ];
                let spec = OverlappedSparseCoreStepSpec {
                    table_rows: 32,
                    embedding_dim: 4,
                    batch_size: 2,
                    unsplit_tile_rows: 8,
                    dedup_buckets,
                    base_dma_queue: SparseCoreDmaQueueId(0),
                    step_t_scatter_entries: &small_entries,
                    step_t_upstream_grad: &[0.25_f32; 8],
                    next_step_gather_entries: small_entries.get(..2),
                    combiner: EmbeddingCombiner::Mean,
                    opt_config: &cfg,
                    base_sync_flag: SyncFlagId(12),
                    timeout_us: 5_000,
                };
                let rep = exec.execute_banked_spmem_overlap_step(
                    &mut port,
                    SpmemByteOffset(0x100),
                    sem_pair,
                    &spec,
                    || Ok(()),
                    &mut tbl,
                    &mut s0,
                    &mut s1,
                    &mut s2,
                )?;
                assert_eq!(rep.dma_plan.subcore_descriptors.len(), 4);
                assert_eq!(rep.total_unique_rows_updated, 4);
                assert_eq!(rep.prefetched_next_activations.len(), 8);
            }
        }

        // 2. Un-probed `16,777,216`-row x 2-table lock-free parallel scatter with `0.00e+00` parity
        let rows_16m = 16_777_216_usize;
        let mut table_a = vec![0.5_f32; rows_16m];
        let mut accum_a = vec![0.25_f32; rows_16m];
        let mut table_b = vec![0.75_f32; rows_16m];
        let mut accum_b = vec![0.125_f32; rows_16m];
        let mut port_ok = RecordedSparseCoreSiliconPort::new();
        let exec_v6e = SparseCoreSiliconQueueExecutor::new(TpuGeneration::V6e, 0);
        let spec_16m = OverlappedSparseCoreStepSpec {
            table_rows: rows_16m,
            embedding_dim: 1,
            batch_size: 2,
            unsplit_tile_rows: 64,
            dedup_buckets,
            base_dma_queue: SparseCoreDmaQueueId(0),
            step_t_scatter_entries: &entries_4bank,
            step_t_upstream_grad: &upstream_grad,
            next_step_gather_entries: None,
            combiner: EmbeddingCombiner::Sum,
            opt_config: &adagrad_cfg,
            base_sync_flag: SyncFlagId(12),
            timeout_us: 10_000,
        };
        let t0 = std::time::Instant::now();
        let rep_a = exec_v6e.execute_banked_spmem_overlap_step(
            &mut port_ok,
            SpmemByteOffset(0),
            sem_pair,
            &spec_16m,
            || Ok(()),
            &mut table_a,
            &mut accum_a,
            &mut [],
            &mut [],
        )?;
        let rep_b = exec_v6e.execute_banked_spmem_overlap_step(
            &mut port_ok,
            SpmemByteOffset(0),
            sem_pair,
            &spec_16m,
            || Ok(()),
            &mut table_b,
            &mut accum_b,
            &mut [],
            &mut [],
        )?;
        let _elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(rep_a.total_unique_rows_updated, 4);
        assert_eq!(rep_b.total_unique_rows_updated, 4);
        let mut ref_w = [0.5_f32];
        let mut ref_acc = [0.25_f32];
        // Row `16_777_215` belongs to sample 1 (`grad = -0.25`) with weight `2.0` -> coalesced `-0.5`
        adagrad_cfg.apply_row_update(&mut ref_w, &mut ref_acc, &mut [], &mut [], &[-0.5_f32]);
        assert_eq!(
            (table_a.get(16_777_215).copied().unwrap_or(0.0)
                - ref_w.first().copied().unwrap_or(0.0))
            .abs(),
            0.0_f32
        );

        // 3. Error branches: SPMEM overflow, non-SparseCore generation, OOB COO entry, & SyncFlag deadlock
        let mut mini_tbl = [1.0_f32; 16];
        let mut mini_acc = [0.1_f32; 16];
        let mini_spec = OverlappedSparseCoreStepSpec {
            table_rows: 16,
            ..spec_16m
        };
        assert!(matches!(
            exec_v6e.execute_banked_spmem_overlap_step(
                &mut port_ok,
                SpmemByteOffset(500_000),
                sem_pair,
                &mini_spec,
                || Ok(()),
                &mut mini_tbl,
                &mut mini_acc,
                &mut [],
                &mut [],
            ),
            Err(LibTpuError::SparseCoreSpmemOverlapError(_))
        ));
        assert!(matches!(
            SparseCoreSiliconQueueExecutor::new(TpuGeneration::V3, 0)
                .execute_banked_spmem_overlap_step(
                    &mut port_ok,
                    SpmemByteOffset(0),
                    sem_pair,
                    &mini_spec,
                    || Ok(()),
                    &mut mini_tbl,
                    &mut mini_acc,
                    &mut [],
                    &mut [],
                ),
            Err(LibTpuError::SparseCoreSpmemOverlapError(_))
        ));
        // `entries_4bank` has `row_id = 16_777_215 >= 16` -> OOB `SparseCoreSpmemOverlapError`
        assert!(matches!(
            exec_v6e.execute_banked_spmem_overlap_step(
                &mut port_ok,
                SpmemByteOffset(0),
                sem_pair,
                &mini_spec,
                || Ok(()),
                &mut mini_tbl,
                &mut mini_acc,
                &mut [],
                &mut [],
            ),
            Err(LibTpuError::SparseCoreSpmemOverlapError(_))
        ));
        // Short table buffer
        let mut tiny_two = [1.0_f32; 2];
        assert!(matches!(
            exec_v6e.execute_banked_spmem_overlap_step(
                &mut port_ok,
                SpmemByteOffset(0),
                sem_pair,
                &mini_spec,
                || Ok(()),
                &mut tiny_two,
                &mut mini_acc,
                &mut [],
                &mut [],
            ),
            Err(LibTpuError::SparseCoreSpmemOverlapError(_))
        ));
        // Port stage overflow & SyncFlag deadlock
        assert!(matches!(
            port_ok.stage_banked_subcore_spmem(4, SpmemByteOffset(0), 64, &[]),
            Err(LibTpuError::SparseCoreSpmemOverlapError(_))
        ));
        assert!(matches!(
            port_ok.stage_banked_subcore_spmem(0, SpmemByteOffset(500_000), 30_000, &[]),
            Err(LibTpuError::SparseCoreSpmemOverlapError(_))
        ));
        assert_eq!(
            exec_v6e,
            SparseCoreSiliconQueueExecutor::new(TpuGeneration::V6e, 0)
        );
        assert_ne!(
            exec_v6e,
            SparseCoreSiliconQueueExecutor::new(TpuGeneration::V7x, 0)
        );
        assert_ne!(
            exec_v6e,
            SparseCoreSiliconQueueExecutor::new(TpuGeneration::V6e, 1)
        );
        let ok_mini_entries = [CooSparseEntry {
            sample_id: 0,
            row_id: 2,
            weight: 1.0,
        }];
        let ok_mini_spec = OverlappedSparseCoreStepSpec {
            table_rows: 16,
            step_t_scatter_entries: &ok_mini_entries,
            ..spec_16m
        };
        let mut deadlock_port =
            RecordedSparseCoreSiliconPort::new().with_simulated_sync_deadlock(true);
        assert!(matches!(
            exec_v6e.execute_banked_spmem_overlap_step(
                &mut deadlock_port,
                SpmemByteOffset(0),
                sem_pair,
                &ok_mini_spec,
                || Ok(()),
                &mut mini_tbl,
                &mut mini_acc,
                &mut [],
                &mut [],
            ),
            Err(LibTpuError::SparseCoreSpmemOverlapError(_))
        ));

        // 4. Phase 4 §7.1: Authenticated bare-metal `SC0..SC3` V2 (`16` B) & V3 (`24` B) hardware doorbells
        // across all 19 optimizers + ring overflow, gated guest VM, and misalignment error branches
        for tpu_gen in [
            TpuGeneration::V4,
            TpuGeneration::V5p,
            TpuGeneration::V6e,
            TpuGeneration::V7x,
        ] {
            let exec_gen = SparseCoreSiliconQueueExecutor::new(tpu_gen, 0);
            for opt in all_19_optimizers() {
                let cfg_opt = SparseCoreOptimizerConfig::new(opt, 0.05);
                let mut w16 = [1.0_f32; 16];
                let mut s0_16 = [0.1_f32; 16];
                let mut s1_16 = [0.1_f32; 16];
                let mut s2_16 = [0.1_f32; 16];
                let opt_spec = OverlappedSparseCoreStepSpec {
                    opt_config: &cfg_opt,
                    ..ok_mini_spec
                };
                let mut db_port = RecordedSparseCoreSiliconPort::new();
                let db_rep = exec_gen.execute_authenticated_hardware_doorbell_step(
                    &mut db_port,
                    HibSiliconSecurityState::AuthenticatedBareMetal,
                    sem_pair,
                    50_000,
                    &opt_spec,
                    noop_tc_overlap,
                    &mut w16,
                    &mut s0_16,
                    &mut s1_16,
                    &mut s2_16,
                )?;
                let expected_ver = if matches!(tpu_gen, TpuGeneration::V6e | TpuGeneration::V7x) {
                    3
                } else {
                    2
                };
                assert_eq!(db_rep.descriptor_version, expected_ver);
                assert_eq!(db_rep.ping_pong_schedule.hidden_behind_tc_bps, 10_000);
                assert!(
                    !db_rep.subcore_ring_depths.is_empty(),
                    "expected ring depths"
                );
            }
        }

        let mut gated_port = RecordedSparseCoreSiliconPort::new();
        assert!(matches!(
            exec_v6e.execute_authenticated_hardware_doorbell_step(
                &mut gated_port,
                HibSiliconSecurityState::HypervisorGatedGuest,
                sem_pair,
                1000,
                &ok_mini_spec,
                noop_tc_overlap,
                &mut mini_tbl,
                &mut mini_acc,
                &mut [],
                &mut [],
            ),
            Err(LibTpuError::SparseCoreHardwareDoorbellError(_))
        ));

        let mut overflow_port = RecordedSparseCoreSiliconPort::new().with_doorbell_limits(1, false);
        assert!(matches!(
            exec_v6e.execute_authenticated_hardware_doorbell_step(
                &mut overflow_port,
                HibSiliconSecurityState::AuthenticatedBareMetal,
                sem_pair,
                1000,
                &ok_mini_spec,
                noop_tc_overlap,
                &mut mini_tbl,
                &mut mini_acc,
                &mut [],
                &mut [],
            ),
            Err(LibTpuError::SparseCoreHardwareDoorbellError(_))
        ));

        let mut db_deadlock_port =
            RecordedSparseCoreSiliconPort::new().with_simulated_sync_deadlock(true);
        assert!(matches!(
            exec_v6e.execute_authenticated_hardware_doorbell_step(
                &mut db_deadlock_port,
                HibSiliconSecurityState::AuthenticatedBareMetal,
                sem_pair,
                1000,
                &ok_mini_spec,
                noop_tc_overlap,
                &mut mini_tbl,
                &mut mini_acc,
                &mut [],
                &mut [],
            ),
            Err(LibTpuError::SparseCoreSpmemOverlapError(_))
        ));

        let mut fault_port = RecordedSparseCoreSiliconPort::new().with_doorbell_limits(4096, true);
        assert!(matches!(
            fault_port.ring_hardware_descriptor_doorbell(
                HibSiliconSecurityState::AuthenticatedBareMetal,
                0,
                3,
                0x0F,
                1,
                &[0_u8; 24],
                sem_pair,
            ),
            Err(LibTpuError::SparseCoreHardwareDoorbellError(_))
        ));
        for (bad_hib, bad_sc, bad_ver, bad_bytes) in [
            (
                HibSiliconSecurityState::HypervisorGatedGuest,
                0_u8,
                3_u8,
                &[0_u8; 24][..],
            ),
            (
                HibSiliconSecurityState::AuthenticatedBareMetal,
                4,
                3,
                &[0_u8; 24][..],
            ),
            (
                HibSiliconSecurityState::AuthenticatedBareMetal,
                0,
                9,
                &[0_u8; 24][..],
            ),
            (
                HibSiliconSecurityState::AuthenticatedBareMetal,
                0,
                3,
                &[][..],
            ),
            (
                HibSiliconSecurityState::AuthenticatedBareMetal,
                0,
                3,
                &[0_u8; 17][..],
            ),
        ] {
            assert!(matches!(
                gated_port.ring_hardware_descriptor_doorbell(
                    bad_hib, bad_sc, bad_ver, 0x0F, 1, bad_bytes, sem_pair,
                ),
                Err(LibTpuError::SparseCoreHardwareDoorbellError(_))
            ));
        }
        Ok(())
    }

    /// Shared no-op `TensorCore` overlap callback unifying generic `F` monomorphizations in tests.
    ///
    /// # Errors
    ///
    /// Always returns `Ok(())`.
    #[allow(clippy::unnecessary_wraps)]
    const fn noop_tc_overlap() -> LibTpuResult<()> {
        Ok(())
    }

    /// Fault-injecting [`SparseCoreSiliconQueuePort`] and [`SparseCoreSpmemOverlapPort`] exercising
    /// every port error-propagation return path in [`SparseCoreSiliconQueueExecutor`].
    #[derive(Debug)]
    struct FaultInjectingSiliconPort {
        /// Which `SparseCoreSiliconQueuePort` step (`1..=5`) should fail.
        fail_queue_step: u8,
        /// Whether `stage_banked_subcore_spmem` should fail.
        fail_spmem_stage: bool,
    }

    impl SparseCoreSiliconQueuePort for FaultInjectingSiliconPort {
        fn program_spmem_window(
            &mut self,
            _subcore_index: u8,
            _spmem_base: SpmemAddress,
            _tile_bytes: u32,
        ) -> LibTpuResult<()> {
            if self.fail_queue_step == 1 {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "spmem_base",
                    reason: String::from("injected program_spmem_window fault"),
                });
            }
            Ok(())
        }

        fn stage_subcore_bitstream(
            &mut self,
            _subcore_index: u8,
            _queue_id: SparseCoreDmaQueueId,
            _encoded_bitstream: &[u8],
        ) -> LibTpuResult<()> {
            if self.fail_queue_step == 2 {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "encoded_bitstream",
                    reason: String::from("injected stage_subcore_bitstream fault"),
                });
            }
            Ok(())
        }

        fn write_sync_handshake(
            &mut self,
            _fwd_tc_flag: SyncFlagId,
            _bwd_sc_flag: SyncFlagId,
            _done_flag: SyncFlagId,
        ) -> LibTpuResult<u64> {
            if self.fail_queue_step == 3 {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "fwd_tc_flag",
                    reason: String::from("injected write_sync_handshake fault"),
                });
            }
            Ok(1)
        }

        fn ring_subcore_run_control(
            &mut self,
            _active_subcores: SparseCoreSubcoreMask,
            _base_queue: SparseCoreDmaQueueId,
            _optimizer_opcode: u8,
        ) -> LibTpuResult<u64> {
            if self.fail_queue_step == 4 {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "active_subcores",
                    reason: String::from("injected ring_subcore_run_control fault"),
                });
            }
            Ok(1)
        }

        fn poll_completion_sync_flag(
            &mut self,
            _target_flag: SyncFlagId,
            _expected_seq: u64,
            _timeout_us: u64,
        ) -> LibTpuResult<bool> {
            if self.fail_queue_step == 5 {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "target_flag",
                    reason: String::from("injected poll_completion_sync_flag fault"),
                });
            }
            Ok(true)
        }
    }

    impl SparseCoreSpmemOverlapPort for FaultInjectingSiliconPort {
        fn stage_banked_subcore_spmem(
            &mut self,
            _subcore_index: u8,
            _spmem_offset: SpmemByteOffset,
            _tile_bytes: u32,
            _descriptor_ring_bitstream: &[u8],
        ) -> LibTpuResult<()> {
            if self.fail_spmem_stage {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "spmem_offset",
                    reason: String::from("injected stage_banked_subcore_spmem fault"),
                });
            }
            Ok(())
        }

        fn signal_and_await_tc_sc_overlap(
            &mut self,
            _sem_pair: TcScOverlapSemaphorePair,
            _active_subcores: SparseCoreSubcoreMask,
            _optimizer_opcode: u8,
        ) -> LibTpuResult<u64> {
            Ok(1)
        }
    }

    /// Verifies DMA planning, port-method, next-step COO sort, and banked `SPMEM` overlap error
    /// propagation across [`SparseCoreSiliconQueueExecutor`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if bucket count or semaphore construction fails.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_silicon_queue_executor_port_and_dma_error_propagation() -> LibTpuResult<()> {
        let dedup_buckets = CooDedupBucketCount::new(16)?;
        let sem_pair = TcScOverlapSemaphorePair::new(SyncFlagId(2), SyncFlagId(3))?;
        let entries = [CooSparseEntry {
            sample_id: 0,
            row_id: 1,
            weight: 1.0,
        }];
        let bad_next_entries = [CooSparseEntry {
            sample_id: 0,
            row_id: 999,
            weight: 1.0,
        }];
        let adagrad_cfg = SparseCoreOptimizerConfig::new(
            SparseCoreGradientOptimizer::Adagrad { epsilon: 1.0e-8 },
            0.05,
        );
        let spec = OverlappedSparseCoreStepSpec {
            table_rows: 16,
            embedding_dim: 2,
            batch_size: 1,
            unsplit_tile_rows: 8,
            dedup_buckets,
            base_dma_queue: SparseCoreDmaQueueId(0),
            step_t_scatter_entries: &entries,
            step_t_upstream_grad: &[0.25_f32, -0.25],
            next_step_gather_entries: None,
            combiner: EmbeddingCombiner::Sum,
            opt_config: &adagrad_cfg,
            base_sync_flag: SyncFlagId(4),
            timeout_us: 1_000,
        };
        let exec = SparseCoreSiliconQueueExecutor::new(TpuGeneration::V6e, 0);

        // 1. `plan_and_execute_unelided_update` error after `table.len() >= required_elems` (`row_id >= table_rows` -> L733).
        let mut table = [1.0_f32; 32];
        let mut rec_port = RecordedSparseCoreSiliconPort::new();
        let bad_scatter_spec = OverlappedSparseCoreStepSpec {
            step_t_scatter_entries: &bad_next_entries,
            ..spec
        };
        assert!(
            exec.execute_overlapped_silicon_step(
                &mut rec_port,
                &bad_scatter_spec,
                noop_tc_overlap,
                &mut table,
                &mut [],
                &mut [],
                &mut [],
            )
            .is_err()
        );

        // 2. Port failures on steps 1..=5 (`L700`, `L705`, `L712`, `L717`, `L741`).
        for step in 1_u8..=5 {
            let mut tbl = [1.0_f32; 32];
            let mut acc = [0.1_f32; 32];
            let mut fp = FaultInjectingSiliconPort {
                fail_queue_step: step,
                fail_spmem_stage: false,
            };
            assert!(
                exec.execute_overlapped_silicon_step(
                    &mut fp,
                    &spec,
                    noop_tc_overlap,
                    &mut tbl,
                    &mut acc,
                    &mut [],
                    &mut [],
                )
                .is_err()
            );
        }

        // 3. Invalid `next_step_gather_entries` in `execute_overlapped_silicon_step` (`L726`)
        // and `finish_banked_spmem_overlap_step` (`L885`).
        let bad_next_spec = OverlappedSparseCoreStepSpec {
            next_step_gather_entries: Some(&bad_next_entries),
            ..spec
        };
        assert!(
            exec.execute_overlapped_silicon_step(
                &mut rec_port,
                &bad_next_spec,
                noop_tc_overlap,
                &mut [1.0_f32; 32],
                &mut [0.1_f32; 32],
                &mut [],
                &mut [],
            )
            .is_err()
        );
        assert!(
            exec.execute_banked_spmem_overlap_step(
                &mut rec_port,
                SpmemByteOffset(0),
                sem_pair,
                &bad_next_spec,
                noop_tc_overlap,
                &mut [1.0_f32; 32],
                &mut [0.1_f32; 32],
                &mut [],
                &mut [],
            )
            .is_err()
        );

        // 4. `stage_banked_subcore_spmem` error (`L840`) and `dense_tc_overlap` error (`L842`)
        // in `execute_banked_spmem_overlap_step`.
        let mut fp_stage = FaultInjectingSiliconPort {
            fail_queue_step: 0,
            fail_spmem_stage: true,
        };
        assert!(
            exec.execute_banked_spmem_overlap_step(
                &mut fp_stage,
                SpmemByteOffset(0),
                sem_pair,
                &spec,
                noop_tc_overlap,
                &mut [1.0_f32; 32],
                &mut [0.1_f32; 32],
                &mut [],
                &mut [],
            )
            .is_err()
        );
        assert!(
            exec.execute_banked_spmem_overlap_step(
                &mut rec_port,
                SpmemByteOffset(0),
                sem_pair,
                &spec,
                || Err(LibTpuError::InvalidArgument {
                    parameter: "dense_tc_overlap",
                    reason: String::from("injected dense TC overlap error"),
                }),
                &mut [1.0_f32; 32],
                &mut [0.1_f32; 32],
                &mut [],
                &mut [],
            )
            .is_err()
        );

        // 5. Phase 4 §7.1: `execute_parallel_16m_subcore_adagrad_overlap` (`Ok` + all `Err` branches)
        let mut tab32 = [1.0_f32; 32];
        let mut acc32 = [0.1_f32; 32];
        let ugrad = [0.5_f32; 4];
        let four_sc_entries = [
            CooSparseEntry {
                sample_id: 0,
                row_id: 0,
                weight: 1.0,
            },
            CooSparseEntry {
                sample_id: 0,
                row_id: 1,
                weight: 0.5,
            },
            CooSparseEntry {
                sample_id: 1,
                row_id: 1,
                weight: 0.5,
            },
            CooSparseEntry {
                sample_id: 1,
                row_id: 2,
                weight: 1.0,
            },
            CooSparseEntry {
                sample_id: 0,
                row_id: 3,
                weight: 0.75,
            },
        ];
        assert!(matches!(
            exec.execute_parallel_16m_subcore_adagrad_overlap(
                sem_pair, false, 16, 2, 0.1, 1.0e-8, &entries, &ugrad, 2, &mut tab32, &mut acc32,
            ),
            Err(LibTpuError::SparseCoreAsyncOverlapSyncError(_))
        ));
        assert!(matches!(
            exec.execute_parallel_16m_subcore_adagrad_overlap(
                sem_pair, true, 0, 2, 0.1, 1.0e-8, &entries, &ugrad, 2, &mut tab32, &mut acc32,
            ),
            Err(LibTpuError::SparseCoreAsyncOverlapSyncError(_))
        ));
        let oob_entry = [CooSparseEntry {
            sample_id: 0,
            row_id: 99,
            weight: 1.0,
        }];
        assert!(matches!(
            exec.execute_parallel_16m_subcore_adagrad_overlap(
                sem_pair, true, 16, 2, 0.1, 1.0e-8, &oob_entry, &ugrad, 2, &mut tab32, &mut acc32,
            ),
            Err(LibTpuError::SparseCoreAsyncOverlapSyncError(_))
        ));
        let updated_unique = exec.execute_parallel_16m_subcore_adagrad_overlap(
            sem_pair,
            true,
            16,
            2,
            0.1,
            1.0e-8,
            &four_sc_entries,
            &ugrad,
            2,
            &mut tab32,
            &mut acc32,
        )?;
        assert_eq!(updated_unique, 4);
        Ok(())
    }
}
