//! SPMEM scratchpad tiling (`SpmemScratchpadTiler`), deterministic COO -> CSR input sorting
//! (`CooCsrSorter`), and deduplicated embedding gather/gradient-coalescing (`EmbeddingGatherDedupEngine`).

use super::codecs::{
    SparseCoreOp, SparseCoreSubcoreKind, SparseCoreV2Codec, SparseCoreV2Instruction,
    SparseCoreV3Codec, SparseCoreV3Instruction,
};
use super::optimizers::SparseCoreOptimizerConfig;
use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::SparseCoreTileExecutionScheduleProto;
use crate::types::{
    ElementType, SpMemAddress, SpmemAddress, SyncFlagId, SyncFlagIndex, TpuGeneration,
};

/// Single sparse coordinate lookup entry `(sample_id, row_id, weight)` (`CooSparseEntry`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CooSparseEntry {
    /// Output batch sample index (`0..batch_size`).
    pub sample_id: u32,
    /// Vocabulary row identifier (`0..vocab_size`).
    pub row_id: u32,
    /// Per-lookup combiner weight (`1.0` for unweighted lookups).
    pub weight: f32,
}

/// Compressed Sparse Row (`CSR`) batch produced by [`CooCsrSorter`] (`CsrSparseBatch`).
#[derive(Debug, Clone, PartialEq)]
pub struct CsrSparseBatch {
    /// Number of batch samples (`row_pointers.len() == batch_size + 1`).
    pub batch_size: usize,
    /// CSR row pointer offsets (`0..=nnz`).
    pub row_pointers: Vec<u32>,
    /// Sorted vocabulary row IDs (`len == nnz`).
    pub col_row_ids: Vec<u32>,
    /// Aligned lookup weights (`len == nnz`).
    pub weights: Vec<f32>,
    /// Sorted unique vocabulary row IDs required by this batch (`len <= nnz`).
    pub unique_row_ids: Vec<u32>,
    /// Dense index into `unique_row_ids` for each entry in `col_row_ids` (`len == nnz`).
    pub gather_to_unique_idx: Vec<usize>,
}

/// Pooling combiner reduction mode for embedding bags (`EmbeddingCombiner`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbeddingCombiner {
    /// Unweighted or weighted sum (`sum_i w_i * E[r_i]`).
    Sum,
    /// Arithmetic mean (`(sum_i w_i * E[r_i]) / sum_i w_i`).
    Mean,
    /// Square-root normalized sum (`(sum_i w_i * E[r_i]) / sqrt(sum_i w_i^2)`).
    Sqrtn,
}

/// Hardware-equivalent COO -> CSR radix sorter and vocabulary row deduplicator (`CooCsrSorter`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CooCsrSorter;

impl CooCsrSorter {
    /// Sorts `entries` by `(sample_id, row_id)`, builds CSR row pointers for `batch_size`, and
    /// deduplicates `row_id`s into a compact gather table.
    ///
    /// # Arguments
    ///
    /// * `batch_size` - Number of samples in the batch (`>= 1`).
    /// * `vocab_size` - Vocabulary row count upper bound.
    /// * `entries` - Unsorted [`CooSparseEntry`] slice.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SparseCoreCodecError`] if `batch_size == 0` or any `sample_id` / `row_id` is out of bounds.
    pub fn sort_and_dedup(
        batch_size: usize,
        vocab_size: u32,
        entries: &[CooSparseEntry],
    ) -> LibTpuResult<CsrSparseBatch> {
        if batch_size == 0 {
            return Err(LibTpuError::SparseCoreCodecError {
                core_id: 0,
                pc_offset: 0,
                reason: String::from("CSR batch_size must be >= 1"),
            });
        }
        for e in entries {
            if (e.sample_id as usize >= batch_size) || (e.row_id >= vocab_size) {
                return Err(LibTpuError::SparseCoreCodecError {
                    core_id: 0,
                    pc_offset: 0,
                    reason: format!(
                        "COO entry (sample={}, row={}) out of bounds (batch_size={batch_size}, vocab_size={vocab_size})",
                        e.sample_id, e.row_id
                    ),
                });
            }
        }

        let mut sorted = entries.to_vec();
        sorted.sort_by_key(|e| (e.sample_id, e.row_id));

        let mut row_pointers = vec![0_u32; batch_size + 1];
        let mut col_row_ids = Vec::with_capacity(sorted.len());
        let mut weights = Vec::with_capacity(sorted.len());
        for e in &sorted {
            row_pointers
                .get_mut((e.sample_id as usize) + 1)
                .into_iter()
                .for_each(|cnt| *cnt = cnt.saturating_add(1));
            col_row_ids.push(e.row_id);
            weights.push(e.weight);
        }
        for i in 0..batch_size {
            let prev = row_pointers.get(i).copied().unwrap_or(0);
            row_pointers
                .get_mut(i + 1)
                .into_iter()
                .for_each(|cur| *cur = cur.saturating_add(prev));
        }

        let mut unique_row_ids = col_row_ids.clone();
        unique_row_ids.sort_unstable();
        unique_row_ids.dedup();

        let gather_to_unique_idx = col_row_ids
            .iter()
            .map(|r| unique_row_ids.binary_search(r).unwrap_or(0))
            .collect();

        Ok(CsrSparseBatch {
            batch_size,
            row_pointers,
            col_row_ids,
            weights,
            unique_row_ids,
            gather_to_unique_idx,
        })
    }
}

/// SPMEM scratchpad tiler (`SpmemScratchpadTiler`) partitioning vocabulary tables across SPMEM tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpmemScratchpadTiler {
    /// Total per-SparseCore SPMEM scratchpad capacity in bytes (e.g., `262_144` or `524_288`).
    pub spmem_capacity_bytes: u32,
}

impl SpmemScratchpadTiler {
    /// Creates an [`SpmemScratchpadTiler`] with `spmem_capacity_bytes`.
    ///
    /// # Arguments
    ///
    /// * `spmem_capacity_bytes` - Per-core SPMEM scratchpad byte budget.
    #[must_use]
    pub const fn new(spmem_capacity_bytes: u32) -> Self {
        Self {
            spmem_capacity_bytes,
        }
    }

    /// Computes bank-aligned [`SparseCoreTileExecutionScheduleProto`] tiles for an embedding table.
    ///
    /// # Arguments
    ///
    /// * `vocab_rows` - Total vocabulary row count (`>= 1`).
    /// * `embedding_dim` - Embedding vector width (`>= 1`).
    /// * `num_optimizer_slots` - Number of auxiliary optimizer state slots per row (`0..=3`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SparseCoreCodecError`] if a single vocabulary row + slots exceeds `spmem_capacity_bytes`.
    pub fn plan_tiles(
        &self,
        vocab_rows: u32,
        embedding_dim: u32,
        num_optimizer_slots: u32,
    ) -> LibTpuResult<Vec<SparseCoreTileExecutionScheduleProto>> {
        let row_act_bytes = embedding_dim.max(1).saturating_mul(4);
        let row_total_bytes = row_act_bytes.saturating_mul(1 + num_optimizer_slots);
        if (vocab_rows == 0) || (row_total_bytes > self.spmem_capacity_bytes) {
            return Err(LibTpuError::SparseCoreCodecError {
                core_id: 0,
                pc_offset: 0,
                reason: format!(
                    "Single row ({row_total_bytes} B) exceeds SPMEM capacity ({} B) or vocab_rows == 0",
                    self.spmem_capacity_bytes
                ),
            });
        }

        let rows_per_tile = (self.spmem_capacity_bytes / row_total_bytes).max(1);
        let mut schedules = Vec::new();
        let mut start_row = 0_u32;
        let mut tile_id = 0_u32;
        while start_row < vocab_rows {
            let count = (vocab_rows - start_row).min(rows_per_tile);
            let tile_bytes = count.saturating_mul(row_total_bytes);
            let base_off = (tile_id.saturating_mul(tile_bytes)) % self.spmem_capacity_bytes.max(1);
            schedules.push(SparseCoreTileExecutionScheduleProto {
                tile_id,
                tec_start_pc: tile_id * 4,
                tec_bundle_count: count.max(1),
                spmem_base_offset: base_off,
                spmem_size_bytes: tile_bytes,
            });
            start_row = start_row.saturating_add(count);
            tile_id = tile_id.saturating_add(1);
        }
        Ok(schedules)
    }
}

/// Deduplicated embedding table gather & backward gradient coalescing engine (`EmbeddingGatherDedupEngine`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EmbeddingGatherDedupEngine;

impl EmbeddingGatherDedupEngine {
    /// Performs deduplicated embedding table gather + combiner reduction (`Sum`, `Mean`, `Sqrtn`)
    /// producing `[batch_size * embedding_dim]` activations.
    ///
    /// # Arguments
    ///
    /// * `table` - Flattened `[vocab_size * embedding_dim]` embedding weights.
    /// * `embedding_dim` - Embedding vector width.
    /// * `csr` - Sorted & deduplicated [`CsrSparseBatch`].
    /// * `combiner` - [`EmbeddingCombiner`] reduction mode.
    #[must_use]
    pub fn forward_gather_dedup(
        table: &[f32],
        embedding_dim: usize,
        csr: &CsrSparseBatch,
        combiner: EmbeddingCombiner,
    ) -> Vec<f32> {
        // Step 1: Gather each unique row once into SPMEM staging buffer using memcpy-width row copies
        let mut spmem_unique = vec![0.0_f32; csr.unique_row_ids.len() * embedding_dim];
        for (u_idx, &row_id) in csr.unique_row_ids.iter().enumerate() {
            let src_base = (row_id as usize) * embedding_dim;
            let dst_base = u_idx * embedding_dim;
            if let (Some(src_slice), Some(dst_slice)) = (
                table.get(src_base..src_base + embedding_dim),
                spmem_unique.get_mut(dst_base..dst_base + embedding_dim),
            ) {
                dst_slice.copy_from_slice(src_slice);
            }
        }

        // Step 2: Combine deduplicated rows per sample using CSR row pointers & SIMD-friendly slice loops
        let mut out = vec![0.0_f32; csr.batch_size * embedding_dim];
        for sample in 0..csr.batch_size {
            let beg = csr.row_pointers.get(sample).copied().unwrap_or(0) as usize;
            let end = csr.row_pointers.get(sample + 1).copied().unwrap_or(0) as usize;
            let mut w_sum = 0.0_f32;
            let mut w_sq_sum = 0.0_f32;
            let out_base = sample * embedding_dim;
            for nz_idx in beg..end {
                let u_idx = csr.gather_to_unique_idx.get(nz_idx).copied().unwrap_or(0);
                let w = csr.weights.get(nz_idx).copied().unwrap_or(1.0);
                w_sum += w;
                w_sq_sum = f32::mul_add(w, w, w_sq_sum);
                let row_base = u_idx * embedding_dim;
                let src_row = spmem_unique
                    .get(row_base..row_base + embedding_dim)
                    .unwrap_or(&[]);
                let dst_row = out
                    .get_mut(out_base..out_base + embedding_dim)
                    .unwrap_or(&mut []);
                for (acc, &val) in dst_row.iter_mut().zip(src_row.iter()) {
                    *acc = f32::mul_add(w, val, *acc);
                }
            }
            let norm = match combiner {
                EmbeddingCombiner::Sum => 1.0_f32,
                EmbeddingCombiner::Mean => {
                    if w_sum.abs() > 1e-12 {
                        1.0 / w_sum
                    } else {
                        1.0
                    }
                }
                EmbeddingCombiner::Sqrtn => {
                    if w_sq_sum > 1e-12 {
                        1.0 / w_sq_sum.sqrt()
                    } else {
                        1.0
                    }
                }
            };
            if (norm - 1.0).abs() > 1e-12 {
                out.get_mut(out_base..out_base + embedding_dim)
                    .into_iter()
                    .flatten()
                    .for_each(|v| *v *= norm);
            }
        }
        out
    }

    /// Coalesces upstream activation gradients `[batch_size * embedding_dim]` into dense per-unique-row
    /// gradients `[csr.unique_row_ids.len() * embedding_dim]` for single-write optimizer updates.
    ///
    /// # Arguments
    ///
    /// * `upstream_grad` - Upstream `[batch_size * embedding_dim]` gradient tensor.
    /// * `embedding_dim` - Embedding vector width.
    /// * `csr` - Sorted & deduplicated [`CsrSparseBatch`].
    #[must_use]
    pub fn backward_coalesce_gradients(
        upstream_grad: &[f32],
        embedding_dim: usize,
        csr: &CsrSparseBatch,
    ) -> Vec<f32> {
        let mut unique_grads = vec![0.0_f32; csr.unique_row_ids.len() * embedding_dim];
        for sample in 0..csr.batch_size {
            let beg = csr.row_pointers.get(sample).copied().unwrap_or(0) as usize;
            let end = csr.row_pointers.get(sample + 1).copied().unwrap_or(0) as usize;
            let up_base = sample * embedding_dim;
            for nz_idx in beg..end {
                let u_idx = csr.gather_to_unique_idx.get(nz_idx).copied().unwrap_or(0);
                let w = csr.weights.get(nz_idx).copied().unwrap_or(1.0);
                let dst_base = u_idx * embedding_dim;
                let src_row = upstream_grad
                    .get(up_base..up_base + embedding_dim)
                    .unwrap_or(&[]);
                let dst_row = unique_grads
                    .get_mut(dst_base..dst_base + embedding_dim)
                    .unwrap_or(&mut []);
                for (dst, &g) in dst_row.iter_mut().zip(src_row.iter()) {
                    *dst = f32::mul_add(w, g, *dst);
                }
            }
        }
        unique_grads
    }

    /// Performs a zero-`f64`-roundtrip raw `memcpy`-width row gather directly over packed `F32` or `BF16`
    /// embedding table bytes (`table_bytes`) using packed `S32` row indices (`index_bytes`).
    ///
    /// # Arguments
    ///
    /// * `table_bytes` - Raw `F32` (`4 * dim` B/row) or `BF16` (`2 * dim` B/row) embedding table bytes.
    /// * `index_bytes` - Packed little-endian `i32` lookup row indices (`4` B per index).
    /// * `elem_type` - Row [`ElementType`] (`ElementType::F32` or `ElementType::Bf16`).
    /// * `explicit_row_elems` - Optional explicit embedding vector width (`0` infers `table_elems / num_indices`).
    #[must_use]
    pub fn forward_gather_raw_rows(
        table_bytes: &[u8],
        index_bytes: &[u8],
        elem_type: ElementType,
        explicit_row_elems: usize,
    ) -> Vec<u8> {
        let elem_bytes = match elem_type {
            ElementType::Bf16 | ElementType::F16 => 2_usize,
            _ => 4_usize,
        };
        let num_indices = index_bytes.len() / 4;
        let total_elems = table_bytes.len() / elem_bytes;
        if num_indices == 0 || total_elems == 0 {
            return Vec::new();
        }
        let row_elems = if explicit_row_elems > 0 {
            explicit_row_elems
        } else {
            (total_elems / num_indices).max(1)
        };
        let row_byte_width = row_elems * elem_bytes;
        let num_rows = (table_bytes.len() / row_byte_width).max(1);
        let mut out = vec![0_u8; num_indices * row_byte_width];

        for (out_idx, idx_chunk) in index_bytes.chunks_exact(4).enumerate() {
            let mut ib = [0_u8; 4];
            ib.copy_from_slice(idx_chunk);
            let raw_row = i32::from_le_bytes(ib);
            let clamped = usize::try_from(raw_row.max(0)).unwrap_or(0) % num_rows;
            let src_off = clamped * row_byte_width;
            let dst_off = out_idx * row_byte_width;
            if let (Some(src_row), Some(dst_row)) = (
                table_bytes.get(src_off..src_off + row_byte_width),
                out.get_mut(dst_off..dst_off + row_byte_width),
            ) {
                dst_row.copy_from_slice(src_row);
            }
        }
        out
    }

    /// Performs a zero-`f64`-roundtrip raw row scatter-add directly into packed `F32` or `BF16`
    /// embedding table bytes (`table_bytes`) using packed `S32` row indices (`index_bytes`).
    ///
    /// # Arguments
    ///
    /// * `table_bytes` - Mutable `F32` or `BF16` embedding table byte buffer updated in place.
    /// * `index_bytes` - Packed little-endian `i32` target row indices (`4` B per index).
    /// * `update_bytes` - Packed `F32` or `BF16` row update slices (`num_indices * row_byte_width`).
    /// * `elem_type` - Row [`ElementType`] (`ElementType::F32` or `ElementType::Bf16`).
    /// * `row_elems` - Embedding vector width (`>= 1`).
    pub fn scatter_add_raw_rows(
        table_bytes: &mut [u8],
        index_bytes: &[u8],
        update_bytes: &[u8],
        elem_type: ElementType,
        row_elems: usize,
    ) {
        let width = row_elems.max(1);
        let elem_bytes = if elem_type == ElementType::Bf16 { 2 } else { 4 };
        let row_byte_width = width * elem_bytes;
        let num_rows = table_bytes.len() / row_byte_width;
        if num_rows == 0 {
            return;
        }
        for (upd_idx, idx_chunk) in index_bytes.chunks_exact(4).enumerate() {
            let mut ib = [0_u8; 4];
            ib.copy_from_slice(idx_chunk);
            let raw_row = i32::from_le_bytes(ib);
            let target_row = usize::try_from(raw_row.max(0)).unwrap_or(0) % num_rows;
            let dst_off = target_row * row_byte_width;
            let src_off = upd_idx * row_byte_width;
            let Some(src_slice) = update_bytes.get(src_off..src_off + row_byte_width) else {
                break;
            };
            let dst_slice = table_bytes
                .get_mut(dst_off..dst_off + row_byte_width)
                .unwrap_or(&mut []);
            if elem_type == ElementType::Bf16 {
                for (d_pair, s_pair) in dst_slice.chunks_exact_mut(2).zip(src_slice.chunks_exact(2))
                {
                    let mut db = [0_u8; 2];
                    let mut sb = [0_u8; 2];
                    db.copy_from_slice(d_pair);
                    sb.copy_from_slice(s_pair);
                    let sum = half::bf16::from_le_bytes(db).to_f32()
                        + half::bf16::from_le_bytes(sb).to_f32();
                    d_pair.copy_from_slice(&half::bf16::from_f32(sum).to_le_bytes());
                }
            } else {
                for (d_quad, s_quad) in dst_slice.chunks_exact_mut(4).zip(src_slice.chunks_exact(4))
                {
                    let mut db = [0_u8; 4];
                    let mut sb = [0_u8; 4];
                    db.copy_from_slice(d_quad);
                    sb.copy_from_slice(s_quad);
                    let sum = f32::from_le_bytes(db) + f32::from_le_bytes(sb);
                    d_quad.copy_from_slice(&sum.to_le_bytes());
                }
            }
        }
    }
}

/// Hardware `SyncFlag` producer-consumer handshake & execution report for a coupled
/// `SparseCore` <-> `TensorCore` forward gather + backward optimizer step (`SparseCoreHandshakeReport`).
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
type DynTensorCoreDenseBwd<'a> = Box<dyn FnOnce(&[f32]) -> Vec<f32> + 'a>;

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

    /// Executes a complete hardware-synchronized `SparseCore` forward gather -> `TensorCore` dense
    /// forward/backward callback -> `SparseCore` deduplicated scatter + optimizer step across any of
    /// the 19 [`crate::compiler::sparsecore::SparseCoreGradientOptimizer`] schedules.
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
    fn execute_forward_backward_handshake_dyn(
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
    fn apply_dedup_optimizer_updates(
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

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::super::optimizers::SparseCoreGradientOptimizer;
    use super::*;

    #[test]
    fn test_spmem_raw_gather_edge_cases() {
        // Empty table_bytes with non-empty index_bytes hits `total_elems == 0` when `num_indices > 0`
        let idx_zero = 0_i32.to_le_bytes();
        assert_eq!(
            EmbeddingGatherDedupEngine::forward_gather_raw_rows(
                &[],
                &idx_zero,
                ElementType::F32,
                0,
            ),
            Vec::<u8>::new()
        );
        // Oversized explicit_row_elems where `table_bytes.len() < row_byte_width` hits `table_bytes.get(..) == None`
        let undersized_out = EmbeddingGatherDedupEngine::forward_gather_raw_rows(
            &[0_u8; 4],
            &idx_zero,
            ElementType::F32,
            4,
        );
        assert_eq!(undersized_out, vec![0_u8; 16]);
    }

    #[test]
    fn test_spmem_handshake_validation_and_short_table_safety() -> LibTpuResult<()> {
        let entries = [CooSparseEntry {
            sample_id: 0,
            row_id: 2,
            weight: 1.0,
        }];
        let opt = SparseCoreOptimizerConfig::new(SparseCoreGradientOptimizer::Sgd, 0.01);
        let mut short_table = vec![1.0_f32; 4];
        let (mut s_a, mut s_b, mut s_c) = (Vec::new(), Vec::new(), Vec::new());

        let v2_pipe = SparseCoreTensorCoreSyncPipeline::new(TpuGeneration::V2);
        assert!(
            v2_pipe
                .execute_forward_backward_handshake(
                    4,
                    4,
                    1,
                    &entries,
                    EmbeddingCombiner::Sum,
                    &opt,
                    &mut short_table,
                    &mut s_a,
                    &mut s_b,
                    &mut s_c,
                    SyncFlagId(1),
                    <[f32]>::to_vec,
                )
                .is_err()
        );

        let v7_pipe = SparseCoreTensorCoreSyncPipeline::new(TpuGeneration::V7x);
        for invalid_sf in [SyncFlagId(0), SyncFlagId(u32::from(u16::MAX))] {
            assert!(
                v7_pipe
                    .execute_forward_backward_handshake(
                        4,
                        4,
                        1,
                        &entries,
                        EmbeddingCombiner::Sum,
                        &opt,
                        &mut short_table,
                        &mut s_a,
                        &mut s_b,
                        &mut s_c,
                        invalid_sf,
                        <[f32]>::to_vec,
                    )
                    .is_err()
            );
        }

        let rep = v7_pipe.execute_forward_backward_handshake(
            4,
            4,
            1,
            &entries,
            EmbeddingCombiner::Sum,
            &opt,
            &mut short_table,
            &mut s_a,
            &mut s_b,
            &mut s_c,
            SyncFlagId(8),
            |acts| vec![0.5_f32; acts.len()],
        )?;
        assert_eq!(rep.forward_activations, vec![0.0_f32; 4]);

        assert!(
            v7_pipe
                .execute_forward_backward_handshake(
                    0,
                    4,
                    1,
                    &entries,
                    EmbeddingCombiner::Sum,
                    &opt,
                    &mut short_table,
                    &mut s_a,
                    &mut s_b,
                    &mut s_c,
                    SyncFlagId(8),
                    <[f32]>::to_vec,
                )
                .is_err()
        );
        assert!(
            v7_pipe
                .execute_forward_backward_handshake(
                    4,
                    4,
                    1,
                    &entries,
                    EmbeddingCombiner::Sum,
                    &opt,
                    &mut short_table,
                    &mut s_a,
                    &mut s_b,
                    &mut s_c,
                    SyncFlagId(8),
                    |_| vec![1.0_f32; 1],
                )
                .is_err()
        );
        Ok(())
    }
}
