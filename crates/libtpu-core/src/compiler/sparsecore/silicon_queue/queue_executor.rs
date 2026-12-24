//! `SparseCoreSiliconQueueExecutor` async `TC`/`SC` overlap and 16M-row `Adagrad` driver.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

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

/// Execution telemetry and prefetched `step t + 1` activations produced by [`SparseCoreSiliconQueueExecutor::execute_overlapped_silicon_step`]
///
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

    /// Executes an overlapped `SC0..SC3` `step t + 1` forward gather + `step t` deduplicated scatter-optimizer update on donated HBM slices `(table, slot0, slot1, slot2)`
    ///
    /// while programming and polling `port`.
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
    pub(super) fn execute_overlapped_silicon_step_dyn(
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

    /// Executes an asynchronous `row_id & 0x3` 4-subcore (`SC0..SC3`) `SPMEM`-banked scatter-update overlapped concurrently with `TC0`/`TC1` dense `MXU` compute over
    ///
    /// [`SparseCoreSpmemOverlapPort`].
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

    /// Completes `TC`/`SC` semaphore synchronization, optional step `t + 1` prefetch,
    ///
    /// and report assembly for [`Self::execute_banked_spmem_overlap_step`] without `FnOnce` monomorphization.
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
    pub(super) fn finish_banked_spmem_overlap_step<P: SparseCoreSpmemOverlapPort>(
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

    /// Drives physical `SC0..SC3` BAR0 hardware descriptor-ring doorbells (`16`-byte V2 on `v4`/`v5e`/`v5p`;
    ///
    /// `24`-byte V3 on `v6e`/`v7x`) under `hib_state` across any of the 19 [`crate::compiler::sparsecore::SparseCoreGradientOptimizer`] schedules while overlapping 8-bank `SPMEM` ping-pong double buffering with `TC0`/`TC1` dense `MXU` execution.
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
        let pp = EightBankSpmemPingPongScheduler::new(self.generation, self.device_id);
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

    /// Executes a lock-free `GemmWorkerPool`-parallel `4`-subcore (`row_id & 0x3`) Adagrad scatter-update over a multi-GiB (`16M+`-row) donated HBM embedding table
    ///
    /// synchronized by a hardware [`TcScOverlapSemaphorePair`] (`Phase 4` §7.1).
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
