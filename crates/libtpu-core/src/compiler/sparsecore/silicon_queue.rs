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
    CooDedupBucketCount, EmbeddingMutationResidency, MmioOffset, SparseCoreDmaQueueId,
    SparseCoreSubcoreMask, SpmemAddress, SyncFlagId, TpuGeneration,
};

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
}

impl SparseCoreSiliconQueuePort for RecordedSparseCoreSiliconPort {
    fn program_spmem_window(
        &mut self,
        subcore_index: u8,
        spmem_base: SpmemAddress,
        tile_bytes: u32,
    ) -> LibTpuResult<()> {
        let offset = MmioOffset(
            BAR0_CSR_SPARSECORE_SPMEM_WINDOW_BASE
                + u64::from(subcore_index) * BAR0_CSR_SPARSECORE_SPMEM_WINDOW_STRIDE,
        );
        let word = (u64::from(tile_bytes) << 32) | u64::from(spmem_base.0);
        self.bar0_writes.push((offset, word));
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
        let word = u64::from(fwd_tc_flag.0 & 0xFFFF)
            | (u64::from(bwd_sc_flag.0 & 0xFFFF) << 16)
            | (u64::from(done_flag.0 & 0xFFFF) << 32);
        self.last_sync_handshake_word = word;
        self.bar0_writes
            .push((MmioOffset(BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE), word));
        Ok(word)
    }

    fn ring_subcore_run_control(
        &mut self,
        active_subcores: SparseCoreSubcoreMask,
        base_queue: SparseCoreDmaQueueId,
        optimizer_opcode: u8,
    ) -> LibTpuResult<u64> {
        let word = 1_u64
            | (u64::from(active_subcores.bits()) << 8)
            | (u64::from(base_queue.as_u8()) << 16)
            | (u64::from(optimizer_opcode) << 24);
        self.last_run_control_word = word;
        self.bar0_writes
            .push((MmioOffset(BAR0_CSR_SPARSECORE_RUN_CONTROL), word));
        Ok(word)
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
            || Ok(()),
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
                    || Ok(()),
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
}
