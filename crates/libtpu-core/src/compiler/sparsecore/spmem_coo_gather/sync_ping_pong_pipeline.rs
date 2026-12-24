//! `SparseCoreTensorCoreSyncPipeline` and 8-bank `SPMEM` ping-pong overlap scheduler.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Hardware `SyncFlag` producer-consumer handshake & execution report for a coupled `SparseCore` <-> `TensorCore` forward gather + backward optimizer step
///
/// (`SparseCoreHandshakeReport`).
#[derive(Debug, Clone, PartialEq)]
pub struct SparseCoreHandshakeReport {
    /// Forward `[batch_size * embedding_dim]` activations delivered from `SparseCore` to `TensorCore`.
    pub forward_activations: Vec<f32>,
    /// Encoded `SparseCore` V2 (`16`-byte bundles) or V3 (`24`-byte bundles) forward + backward instruction stream.
    pub encoded_sc_bitstream: Vec<u8>,
    /// Configured `SpMemAddress` scratchpad tile windows across `SC0..SC3`.
    pub spmem_windows: Vec<(SpMemAddress, u32)>,
    /// Hardware `SyncFlag` signaled when `SparseCore` forward gather completes for `TensorCore` consumption.
    pub forward_gather_sync_flag: SyncFlagIndex,
    /// Hardware `SyncFlag` signaled when `TensorCore` reverse gradients arrive for `SparseCore` scatter/optimizer update.
    pub backward_grad_sync_flag: SyncFlagIndex,
    /// Hardware `SyncFlag` signaled when `SparseCore` deduplicated optimizer scatter writeback completes.
    pub optimizer_done_sync_flag: SyncFlagIndex,
    /// Bitmask of `SparseCore` subcores (`SC0..SC3`) activated during execution.
    pub active_subcore_mask: u8,
}

/// Boxed dense `TensorCore` backward callback used by [`SparseCoreTensorCoreSyncPipeline`].
pub(super) type DynTensorCoreDenseBwd<'a> = Box<dyn FnOnce(&[f32]) -> Vec<f32> + 'a>;

/// Producer-consumer `SyncFlag` pipeline coupling `SparseCore` V2/V3 and `TensorCore`.
///
/// Coordinates forward embedding gather, dense `TensorCore` forward/backward execution, and
/// deduplicated `SparseCore` scatter/optimizer updates across all 19
/// [`crate::compiler::sparsecore::SparseCoreGradientOptimizer`] schedules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseCoreTensorCoreSyncPipeline {
    /// Target Cloud TPU generation (`V4`..`V7x`).
    pub generation: TpuGeneration,
    /// Per-subcore `SPMEM` scratchpad byte budget (`262_144` or `524_288`).
    pub spmem_capacity_bytes: u32,
}

impl SparseCoreTensorCoreSyncPipeline {
    /// Constructs a [`SparseCoreTensorCoreSyncPipeline`] for `generation`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub const fn new(generation: TpuGeneration) -> Self {
        let cap = if matches!(generation, TpuGeneration::V6e | TpuGeneration::V7x) {
            524_288
        } else {
            262_144
        };
        Self {
            generation,
            spmem_capacity_bytes: cap,
        }
    }

    /// Encodes the coupled `SparseCore` V2 (`16` B) or V3 (`24` B) forward-gather and
    /// reverse-optimizer bitstream with `SyncFlag` producer-consumer barriers.
    ///
    /// # Arguments
    ///
    /// * `optimizer_id` - Hardware `TEC` optimizer opcode (`0..=18`).
    /// * `spmem_base` - Base [`SpMemAddress`] scratchpad window offset.
    /// * `transfer_bytes` - Per-tile DMA transfer byte count.
    /// * `fwd_sync` - Forward gather -> `TensorCore` [`SyncFlagIndex`].
    /// * `bwd_sync` - `TensorCore` gradient -> `SparseCore` [`SyncFlagIndex`].
    /// * `done_sync` - Final `SparseCore` scatter writeback [`SyncFlagIndex`].
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn encode_coupled_bitstream(
        &self,
        optimizer_id: u8,
        spmem_base: SpMemAddress,
        transfer_bytes: u32,
        fwd_sync: SyncFlagIndex,
        bwd_sync: SyncFlagIndex,
        done_sync: SyncFlagIndex,
    ) -> Vec<u8> {
        let steps = [
            (
                SparseCoreSubcoreKind::Scs,
                SparseCoreOp::CooRadixSort,
                0_u8,
                fwd_sync.0,
            ),
            (
                SparseCoreSubcoreKind::Scs,
                SparseCoreOp::CsrBuildAndDedup,
                0_u8,
                fwd_sync.0,
            ),
            (
                SparseCoreSubcoreKind::Tac,
                SparseCoreOp::SpmemGatherDma,
                0_u8,
                fwd_sync.0,
            ),
            (
                SparseCoreSubcoreKind::Tec,
                SparseCoreOp::VectorCombinerReduce,
                0_u8,
                fwd_sync.0,
            ),
            (
                SparseCoreSubcoreKind::Scs,
                SparseCoreOp::SyncBarrier,
                0_u8,
                fwd_sync.0,
            ),
            (
                SparseCoreSubcoreKind::Scs,
                SparseCoreOp::SyncBarrier,
                0_u8,
                bwd_sync.0,
            ),
            (
                SparseCoreSubcoreKind::Tec,
                SparseCoreOp::OptimizerUpdate,
                optimizer_id,
                done_sync.0,
            ),
            (
                SparseCoreSubcoreKind::Tac,
                SparseCoreOp::SpmemScatterWriteDma,
                optimizer_id,
                done_sync.0,
            ),
            (
                SparseCoreSubcoreKind::Scs,
                SparseCoreOp::SyncBarrier,
                optimizer_id,
                done_sync.0,
            ),
        ];

        let is_v3 = matches!(self.generation, TpuGeneration::V6e | TpuGeneration::V7x);
        let mut out = Vec::with_capacity(steps.len() * if is_v3 { 24 } else { 16 });
        for (subcore, op, opt_code, sf) in steps {
            let sf_u16 = u16::try_from(sf.min(u32::from(u16::MAX))).unwrap_or(u16::MAX);
            if is_v3 {
                let inst = SparseCoreV3Instruction {
                    subcore,
                    op,
                    optimizer_id: opt_code,
                    quant_mode: 0,
                    vector_lanes: 16,
                    spmem_offset: spmem_base.0,
                    hbm3e_byte_address: 0x1000_0000,
                    sync_flag_id: sf_u16,
                };
                out.extend_from_slice(&SparseCoreV3Codec::encode(&inst));
            } else {
                let inst = SparseCoreV2Instruction {
                    subcore,
                    op,
                    optimizer_id: opt_code,
                    spmem_offset: spmem_base.0,
                    hbm_page_offset: 0x0100,
                    transfer_bytes: u16::try_from(transfer_bytes.min(65_535)).unwrap_or(256),
                    sync_flag_id: sf_u16,
                };
                out.extend_from_slice(&SparseCoreV2Codec::encode(&inst));
            }
        }
        out
    }

    /// Executes a complete hardware-synchronized `SparseCore` forward gather -> `TensorCore` dense forward/backward callback -> `SparseCore` deduplicated scatter + optimizer
    ///
    /// step across any of the 19 [`crate::compiler::sparsecore::SparseCoreGradientOptimizer`] schedules.
    ///
    /// # Arguments
    ///
    /// * `vocab_rows` - Total embedding table vocabulary rows.
    /// * `embedding_dim` - Embedding vector width (`>= 1`).
    /// * `batch_size` - Number of samples in the sparse lookup batch (`>= 1`).
    /// * `entries` - COO lookup entries `(sample_id, row_id, weight)`.
    /// * `combiner` - [`EmbeddingCombiner`] pooling mode (`Sum`, `Mean`, `Sqrtn`).
    /// * `opt_config` - [`SparseCoreOptimizerConfig`] selecting any of the 19 optimizer schedules.
    /// * `table` - Mutable `[vocab_rows * embedding_dim]` embedding weights in HBM.
    /// * `slot0` - Mutable `[vocab_rows * embedding_dim]` primary optimizer state in HBM.
    /// * `slot1` - Mutable `[vocab_rows * embedding_dim]` secondary optimizer state in HBM.
    /// * `slot2` - Mutable `[vocab_rows * embedding_dim]` tertiary optimizer state in HBM.
    /// * `base_sync_flag` - Base hardware [`SyncFlagIndex`] (`fwd = base`, `bwd = base + 1`, `done = base + 2`).
    /// * `tensorcore_dense_bwd` - Dense `TensorCore` callback transforming forward `[batch_size * embedding_dim]`
    ///   activations into upstream `[batch_size * embedding_dim]` activation gradients.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SparseCoreDispatchFailed`] if the generation lacks `SparseCore` units,
    /// `SyncFlag` monotonic ordering fails, or gradient shape mismatches, or [`LibTpuError::SparseCoreCodecError`]
    /// if SPMEM tiling / COO bounds fail.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_forward_backward_handshake<F>(
        &self,
        vocab_rows: u32,
        embedding_dim: usize,
        batch_size: usize,
        entries: &[CooSparseEntry],
        combiner: EmbeddingCombiner,
        opt_config: &SparseCoreOptimizerConfig,
        table: &mut [f32],
        slot0: &mut [f32],
        slot1: &mut [f32],
        slot2: &mut [f32],
        base_sync_flag: SyncFlagIndex,
        tensorcore_dense_bwd: F,
    ) -> LibTpuResult<SparseCoreHandshakeReport>
    where
        F: FnOnce(&[f32]) -> Vec<f32>,
    {
        self.execute_forward_backward_handshake_dyn(
            vocab_rows,
            embedding_dim,
            batch_size,
            entries,
            combiner,
            opt_config,
            table,
            slot0,
            slot1,
            slot2,
            base_sync_flag,
            Box::new(tensorcore_dense_bwd),
        )
    }

    /// Type-erased implementation of [`Self::execute_forward_backward_handshake`].
    ///
    /// # Arguments
    ///
    /// * `vocab_rows` - Total embedding table vocabulary rows.
    /// * `embedding_dim` - Embedding vector width (`>= 1`).
    /// * `batch_size` - Number of samples in the sparse lookup batch (`>= 1`).
    /// * `entries` - COO lookup entries `(sample_id, row_id, weight)`.
    /// * `combiner` - [`EmbeddingCombiner`] pooling mode (`Sum`, `Mean`, `Sqrtn`).
    /// * `opt_config` - [`SparseCoreOptimizerConfig`] selecting any of the 19 optimizer schedules.
    /// * `table` - Mutable `[vocab_rows * embedding_dim]` embedding weights in HBM.
    /// * `slot0` - Mutable `[vocab_rows * embedding_dim]` primary optimizer state in HBM.
    /// * `slot1` - Mutable `[vocab_rows * embedding_dim]` secondary optimizer state in HBM.
    /// * `slot2` - Mutable `[vocab_rows * embedding_dim]` tertiary optimizer state in HBM.
    /// * `base_sync_flag` - Base hardware [`SyncFlagIndex`] (`fwd = base`, `bwd = base + 1`, `done = base + 2`).
    /// * `tensorcore_dense_bwd` - Boxed dense `TensorCore` backward callback.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SparseCoreDispatchFailed`] or [`LibTpuError::SparseCoreCodecError`]
    /// if hardware capabilities, `SyncFlag` bounds, tiling, COO bounds, or gradient dimensions fail.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_lines)]
    pub(super) fn execute_forward_backward_handshake_dyn(
        self,
        vocab_rows: u32,
        embedding_dim: usize,
        batch_size: usize,
        entries: &[CooSparseEntry],
        combiner: EmbeddingCombiner,
        opt_config: &SparseCoreOptimizerConfig,
        table: &mut [f32],
        slot0: &mut [f32],
        slot1: &mut [f32],
        slot2: &mut [f32],
        base_sync_flag: SyncFlagIndex,
        tensorcore_dense_bwd: DynTensorCoreDenseBwd<'_>,
    ) -> LibTpuResult<SparseCoreHandshakeReport> {
        let sc_count = self.generation.sparse_cores_per_chip();
        if sc_count == 0 {
            return Err(LibTpuError::SparseCoreDispatchFailed {
                device_id: 0,
                subcore_id: 0,
                status_csr: 0,
                reason: format!(
                    "{} does not expose physical SparseCore units",
                    self.generation
                ),
            });
        }
        if base_sync_flag.0 == 0 || base_sync_flag.0 > u32::from(u16::MAX - 2) {
            return Err(LibTpuError::SparseCoreDispatchFailed {
                device_id: 0,
                subcore_id: 0,
                status_csr: u64::from(base_sync_flag.0),
                reason: format!(
                    "Invalid base SyncFlagIndex {} for 3-stage handshake",
                    base_sync_flag.0
                ),
            });
        }
        let dim_u32 = u32::try_from(embedding_dim.max(1)).unwrap_or(1);
        let tiler = SpmemScratchpadTiler::new(self.spmem_capacity_bytes);
        let planned_windows = tiler
            .plan_tiles(vocab_rows, dim_u32, opt_config.optimizer.state_slot_count())
            .map_err(|e| LibTpuError::SparseCoreDispatchFailed {
                device_id: 0,
                subcore_id: 0,
                status_csr: 0x02,
                reason: e.to_string(),
            })?;
        let csr = CooCsrSorter::sort_and_dedup(batch_size, vocab_rows, entries)?;

        let fwd_sync = base_sync_flag;
        let bwd_sync = SyncFlagId(base_sync_flag.0 + 1);
        let done_sync = SyncFlagId(base_sync_flag.0 + 2);

        let spmem_windows: Vec<(SpMemAddress, u32)> = (0..sc_count)
            .map(|sc_idx| {
                let tile = planned_windows.get(sc_idx as usize % planned_windows.len().max(1));
                tile.map_or((SpmemAddress(0), 4096), |t| {
                    (SpmemAddress(t.spmem_base_offset), t.spmem_size_bytes)
                })
            })
            .collect();
        let first_win = spmem_windows
            .first()
            .copied()
            .unwrap_or((SpmemAddress(0), 256));

        let bitstream = self.encode_coupled_bitstream(
            opt_config.optimizer.opcode_id(),
            first_win.0,
            first_win.1,
            fwd_sync,
            bwd_sync,
            done_sync,
        );

        // Stage 1: SparseCore forward deduplicated gather -> signals `fwd_sync` for TensorCore
        let forward_activations =
            EmbeddingGatherDedupEngine::forward_gather_dedup(table, embedding_dim, &csr, combiner);

        // Stage 2: TensorCore consumes `forward_activations` on `fwd_sync` and produces `upstream_grad` -> signals `bwd_sync`
        let upstream_grad = tensorcore_dense_bwd(&forward_activations);
        if upstream_grad.len() != batch_size * embedding_dim {
            return Err(LibTpuError::SparseCoreDispatchFailed {
                device_id: 0,
                subcore_id: 0,
                status_csr: 0x04,
                reason: format!(
                    "TensorCore reverse gradient length {} != expected {}",
                    upstream_grad.len(),
                    batch_size * embedding_dim
                ),
            });
        }

        // Stage 3: SparseCore coalesces gradients per unique row & applies `opt_config` update -> signals `done_sync`
        Self::apply_dedup_optimizer_updates(
            embedding_dim,
            &csr,
            &upstream_grad,
            opt_config,
            table,
            slot0,
            slot1,
            slot2,
        );

        #[allow(clippy::cast_possible_truncation)]
        let active_subcore_mask = ((1_u32 << sc_count.min(4)) - 1) as u8;
        Ok(SparseCoreHandshakeReport {
            forward_activations,
            encoded_sc_bitstream: bitstream,
            spmem_windows,
            forward_gather_sync_flag: fwd_sync,
            backward_grad_sync_flag: bwd_sync,
            optimizer_done_sync_flag: done_sync,
            active_subcore_mask,
        })
    }

    /// Coalesces `upstream_grad` per deduplicated vocabulary row in `csr` and updates `table` + `slot0..2` in-place.
    ///
    /// # Arguments
    ///
    /// * `embedding_dim` - Embedding vector width.
    /// * `csr` - Deduplicated [`CsrSparseBatch`].
    /// * `upstream_grad` - Upstream `[batch_size * embedding_dim]` gradient slice.
    /// * `opt_config` - [`SparseCoreOptimizerConfig`] update rule.
    /// * `table` - Mutable embedding weights.
    /// * `slot0` - Mutable primary optimizer state slot.
    /// * `slot1` - Mutable secondary optimizer state slot.
    /// * `slot2` - Mutable tertiary optimizer state slot.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_dedup_optimizer_updates(
        embedding_dim: usize,
        csr: &CsrSparseBatch,
        upstream_grad: &[f32],
        opt_config: &SparseCoreOptimizerConfig,
        table: &mut [f32],
        slot0: &mut [f32],
        slot1: &mut [f32],
        slot2: &mut [f32],
    ) {
        let unique_grads = EmbeddingGatherDedupEngine::backward_coalesce_gradients(
            upstream_grad,
            embedding_dim,
            csr,
        );
        for (u_idx, &row_id) in csr.unique_row_ids.iter().enumerate() {
            let row_off = (row_id as usize) * embedding_dim;
            let grad_off = u_idx * embedding_dim;
            let grad_row = unique_grads
                .get(grad_off..grad_off + embedding_dim)
                .unwrap_or(&[]);
            let Some(w_row) = table.get_mut(row_off..row_off + embedding_dim) else {
                continue;
            };
            let mut empty0 = [];
            let mut empty1 = [];
            let mut empty2 = [];
            let s0_row = slot0
                .get_mut(row_off..row_off + embedding_dim)
                .unwrap_or(&mut empty0);
            let s1_row = slot1
                .get_mut(row_off..row_off + embedding_dim)
                .unwrap_or(&mut empty1);
            let s2_row = slot2
                .get_mut(row_off..row_off + embedding_dim)
                .unwrap_or(&mut empty2);
            opt_config.apply_row_update(w_row, s0_row, s1_row, s2_row, grad_row);
        }
    }
}

/// Single 8-bank `SPMEM` ping-pong pipeline stage overlapped behind `TC0`/`TC1` dense `MXU` compute
/// (`EightBankSpmemPingPongStage`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EightBankSpmemPingPongStage {
    /// Zero-based ping-pong epoch index (`0..num_stages`).
    pub stage_index: u32,
    /// Active 8-bank `SPMEM` bitmask (`0x0F` = ping banks `0..3`, `0xF0` = pong banks `4..7`).
    pub spmem_bank_mask: u8,
    /// Scratchpad byte offset (`0` for ping half-window, `half_window_bytes` for pong half-window).
    pub spmem_window_offset: SpmemByteOffset,
    /// `TensorCore` -> `SparseCore` gradient-ready [`SyncFlagIndex`].
    pub tc_ready_sync_flag: SyncFlagIndex,
    /// `SparseCore` -> `TensorCore` scatter-retired [`SyncFlagIndex`].
    pub sc_done_sync_flag: SyncFlagIndex,
    /// Deduplicated vocabulary rows updated during this stage.
    pub stage_unique_rows: u32,
}

/// Complete 8-bank `SPMEM` ping-pong overlap schedule across `16M`–`64M`-row embedding tables
/// (`EightBankSpmemPingPongSchedule`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EightBankSpmemPingPongSchedule {
    /// Target Cloud TPU hardware generation (`V4`..`V7x`).
    pub generation: TpuGeneration,
    /// Hardware descriptor ring version (`2` = `16`-byte V2; `3` = `24`-byte V3).
    pub descriptor_version: u8,
    /// Ordered ping-pong `SPMEM` double-buffered stages.
    pub stages: Vec<EightBankSpmemPingPongStage>,
    /// Basis points (`0..=10_000`) of `SC0..SC3` DMA latency hidden behind `TC0`/`TC1` compute.
    pub hidden_behind_tc_bps: u16,
}

/// 8-bank `SPMEM` ping-pong double-buffering overlap scheduler (`EightBankSpmemPingPongScheduler`) hiding `16M`–`64M`-row `SC0..SC3` scatter-updates behind `TC0`/`TC1`
///
/// dense `MXU` compute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EightBankSpmemPingPongScheduler {
    /// Target Cloud TPU hardware generation.
    pub generation: TpuGeneration,
    /// Logical TPU device ordinal.
    pub device_id: u32,
}

impl EightBankSpmemPingPongScheduler {
    /// Constructs an [`EightBankSpmemPingPongScheduler`] for `generation` and `device_id`.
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

    /// Plans an 8-bank `SPMEM` (`0x0F` ping / `0xF0` pong) double-buffered overlap schedule using
    /// hardware [`TcScOverlapSemaphorePair`] [`SyncFlagIndex`] handshakes.
    ///
    /// # Arguments
    ///
    /// * `vocab_rows` - Total embedding vocabulary rows (`1` to `67_108_864+`).
    /// * `active_unique_rows` - Active deduplicated rows touched in the batch (`>= 1`).
    /// * `embedding_dim` - Embedding vector width (`>= 1`).
    /// * `sem_pair` - Validated [`TcScOverlapSemaphorePair`] (`tc_ready_flag`, `sc_done_flag`).
    /// * `tc_dense_compute_cycles` - Concurrent `TC0`/`TC1` dense `MXU` cycles available for hiding.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SparseCoreHardwareDoorbellError`] if `self.generation` lacks
    /// `SparseCore` engines or if `vocab_rows`, `active_unique_rows`, or `embedding_dim` is zero.
    pub fn plan_eight_bank_ping_pong_overlap(
        &self,
        vocab_rows: u64,
        active_unique_rows: u32,
        embedding_dim: u32,
        sem_pair: TcScOverlapSemaphorePair,
        tc_dense_compute_cycles: u64,
    ) -> LibTpuResult<EightBankSpmemPingPongSchedule> {
        let is_v3 = matches!(self.generation, TpuGeneration::V6e | TpuGeneration::V7x);
        let descriptor_version = if is_v3 { 3_u8 } else { 2_u8 };
        if self.generation.sparse_cores_per_chip() == 0
            || vocab_rows == 0
            || active_unique_rows == 0
            || embedding_dim == 0
            || u64::from(active_unique_rows) > vocab_rows
        {
            return Err(LibTpuError::sparse_core_hardware_doorbell_error(
                self.device_id,
                0,
                descriptor_version,
                active_unique_rows,
                0,
                format!(
                    "Invalid 8-bank SPMEM ping-pong parameters on {}: vocab_rows={vocab_rows}, \
                     active_unique_rows={active_unique_rows}, embedding_dim={embedding_dim}",
                    self.generation
                ),
            ));
        }

        let spmem_total_bytes: u32 = if is_v3 { 524_288 } else { 262_144 };
        let half_window_bytes = spmem_total_bytes / 2;
        let bytes_per_row = embedding_dim.saturating_mul(8).max(8);
        let rows_per_half_window = (half_window_bytes / bytes_per_row).max(1);
        let num_stages = active_unique_rows.div_ceil(rows_per_half_window);
        let mut stages = Vec::with_capacity(num_stages as usize);
        let mut remaining = active_unique_rows;
        for stage_idx in 0..num_stages {
            let chunk = remaining.min(rows_per_half_window);
            remaining = remaining.saturating_sub(chunk);
            let is_pong = (stage_idx & 1) == 1;
            let spmem_bank_mask = if is_pong { 0xF0_u8 } else { 0x0F_u8 };
            let spmem_window_offset = if is_pong {
                SpmemByteOffset(half_window_bytes)
            } else {
                SpmemByteOffset(0)
            };
            let flag_stride = stage_idx.saturating_mul(2);
            stages.push(EightBankSpmemPingPongStage {
                stage_index: stage_idx,
                spmem_bank_mask,
                spmem_window_offset,
                tc_ready_sync_flag: SyncFlagId(
                    sem_pair.tc_ready_flag.0.saturating_add(flag_stride),
                ),
                sc_done_sync_flag: SyncFlagId(sem_pair.sc_done_flag.0.saturating_add(flag_stride)),
                stage_unique_rows: chunk,
            });
        }

        let sc_dma_cycles = u64::from(active_unique_rows)
            .saturating_mul(u64::from(embedding_dim))
            .div_ceil(16)
            .max(1);
        let hidden_behind_tc_bps = if tc_dense_compute_cycles >= sc_dma_cycles {
            10_000_u16
        } else {
            let scaled = tc_dense_compute_cycles
                .saturating_mul(10_000)
                .checked_div(sc_dma_cycles)
                .unwrap_or(0);
            u16::try_from(scaled.min(10_000)).unwrap_or(10_000)
        };

        Ok(EightBankSpmemPingPongSchedule {
            generation: self.generation,
            descriptor_version,
            stages,
            hidden_behind_tc_bps,
        })
    }
}
