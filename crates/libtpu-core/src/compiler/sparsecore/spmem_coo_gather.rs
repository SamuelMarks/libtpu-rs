//! SPMEM scratchpad tiling (`SpmemScratchpadTiler`), deterministic COO -> CSR input sorting
//!
//! (`CooCsrSorter`), and deduplicated embedding gather/gradient-coalescing (`EmbeddingGatherDedupEngine`).
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use super::codecs::{
    SparseCoreOp, SparseCoreSubcoreKind, SparseCoreV2Codec, SparseCoreV2Instruction,
    SparseCoreV3Codec, SparseCoreV3Instruction,
};
use super::optimizers::SparseCoreOptimizerConfig;
use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::SparseCoreTileExecutionScheduleProto;
use crate::types::{
    CooDedupBucketCount, ElementType, EmbeddingMutationResidency, SpMemAddress,
    SparseCoreDmaQueueId, SparseCoreSubcoreMask, SpmemAddress, SpmemByteOffset, SyncFlagId,
    SyncFlagIndex, TcScOverlapSemaphorePair, TpuGeneration,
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

    /// Coalesces upstream activation gradients `[batch_size * embedding_dim]` into dense per-unique-row gradients `[csr.unique_row_ids.len() * embedding_dim]` for single-write
    ///
    /// optimizer updates.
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

    /// Performs a zero-`f64`-roundtrip raw `memcpy`-width row gather directly over packed `F32` or `BF16` embedding table bytes (`table_bytes`) using packed `S32` row indices
    ///
    /// (`index_bytes`).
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

/// Per-subcore (`SC0..SC3`) hardware COO/CSR bucket-sort, key-dedup, and double-buffered `SPMEM`
/// DMA descriptor (`SubcoreCooDmaDescriptor`).
#[derive(Debug, Clone, PartialEq)]
pub struct SubcoreCooDmaDescriptor {
    /// Physical `SparseCore` subcore index (`0..4`, sharded via `row_id % active_subcores`).
    pub subcore_index: u8,
    /// Hardware COO/CSR DMA queue identifier (`0..8`).
    pub dma_queue_id: SparseCoreDmaQueueId,
    /// Primary (`ping`) scratchpad `SPMEM` window base offset.
    pub spmem_ping_window: SpmemAddress,
    /// Secondary (`pong`) scratchpad `SPMEM` window base offset for double-buffered overlap.
    pub spmem_pong_window: SpmemAddress,
    /// Active `SPMEM` byte requirement per double-buffered tile on this subcore.
    pub spmem_tile_bytes: usize,
    /// Hardware radix/hash bucket count used for COO key deduplication.
    pub dedup_bucket_count: CooDedupBucketCount,
    /// Sorted unique vocabulary row IDs assigned to this subcore (`row_id % active_subcores == subcore_index`).
    pub unique_row_ids: Vec<u32>,
    /// Coalesced `[unique_row_ids.len() * embedding_dim]` gradient slice for single-write optimizer updates.
    pub coalesced_gradients: Vec<f32>,
    /// Binary `SparseCoreV2Codec` (`16` B) or `SparseCoreV3Codec` (`24` B) instruction bundle stream.
    pub encoded_bitstream: Vec<u8>,
}

/// Complete multi-subcore (`SC0..SC3`) un-elided `1M+`-row embedding mutation & `SyncFlag` overlap
/// schedule (`UnelidedSparseCoreDmaPlan`).
#[derive(Debug, Clone, PartialEq)]
pub struct UnelidedSparseCoreDmaPlan {
    /// Target Cloud TPU generation (`V4`, `V5e`, `V5p`, `V6e`, `V7x`).
    pub generation: TpuGeneration,
    /// Table mutation residency mode (`InPlaceDonatedHbm` or `PhysicalSparseCoreDma`).
    pub residency: EmbeddingMutationResidency,
    /// Active `SC0..SC3` subcore bitmask.
    pub active_subcore_mask: SparseCoreSubcoreMask,
    /// Per-subcore COO/CSR sort-and-dedup DMA descriptors (`SC0..SC3`).
    pub subcore_descriptors: Vec<SubcoreCooDmaDescriptor>,
    /// Hardware `SyncFlag` signaled when `SparseCore` forward gather completes for `TC0`/`TC1`.
    pub forward_tc_sync_flag: SyncFlagIndex,
    /// Hardware `SyncFlag` signaled when `TC0`/`TC1` dense backward gradients arrive for `SC0..SC3`.
    pub backward_sc_sync_flag: SyncFlagIndex,
    /// Hardware `SyncFlag` enabling step `t + 1` embedding lookup prefetch overlap with step `t` scatter.
    pub next_step_prefetch_sync_flag: SyncFlagIndex,
    /// Total full-table clone bytes allocated (`0` for un-elided donated / physical DMA mutations).
    pub cloned_table_bytes: usize,
}

/// Bare-metal `SC0..SC3` COO/CSR bucket-sort, key-deduplication, and double-buffered `SPMEM`
/// optimizer update engine (`SparseCoreCooDmaQueueEngine`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseCoreCooDmaQueueEngine {
    /// Target Cloud TPU generation (`V4`..`V7x`).
    pub generation: TpuGeneration,
    /// Logical TPU device ordinal for diagnostic attribution.
    pub device_id: u32,
    /// Per-subcore `SPMEM` scratchpad capacity in bytes (`262_144` or `524_288`).
    pub spmem_capacity_bytes: usize,
}

impl SparseCoreCooDmaQueueEngine {
    /// Constructs a [`SparseCoreCooDmaQueueEngine`] for `generation` and `device_id`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    /// * `device_id` - Logical TPU device ordinal.
    #[must_use]
    pub const fn new(generation: TpuGeneration, device_id: u32) -> Self {
        let cap = if matches!(generation, TpuGeneration::V6e | TpuGeneration::V7x) {
            524_288
        } else {
            262_144
        };
        Self {
            generation,
            device_id,
            spmem_capacity_bytes: cap,
        }
    }

    /// Partitions `entries` across physical subcores `SC0..SC3` (`row_id % num_subcores`),
    ///
    /// performs hardware-equivalent COO bucket-sort and key deduplication (`dedup_buckets`), double-buffers ping/pong `SpmemAddress` scratchpad windows across any of the 19 [`crate::compiler::sparsecore::SparseCoreGradientOptimizer`] schedules, emits `16`-byte V2 or `24`-byte V3 descriptors with bidirectional `SyncFlag` overlap, and mutates `table` + `slot0..2` directly in-place with **zero** full-table clones.
    ///
    /// # Arguments
    ///
    /// * `table_rows` - Total vocabulary row count (`>= 1`, e.g., `1_000_000+`).
    /// * `embedding_dim` - Embedding vector width (`>= 1`).
    /// * `unsplit_tile_rows` - Requested unsplit tile row count prior to `SpmemScratchpadTiler` splitting (`>= 1`).
    /// * `dedup_buckets` - Validated [`CooDedupBucketCount`] power-of-two bucket count.
    /// * `base_dma_queue` - Base [`SparseCoreDmaQueueId`] (`0..8`).
    /// * `residency` - [`EmbeddingMutationResidency`] (`InPlaceDonatedHbm` or `PhysicalSparseCoreDma`).
    /// * `entries` - COO sparse lookup/update entries `(sample_id, row_id, weight)`.
    /// * `upstream_grad` - Upstream `[batch_size * embedding_dim]` activation gradients.
    /// * `batch_size` - Number of samples in `upstream_grad` (`>= 1`).
    /// * `opt_config` - [`SparseCoreOptimizerConfig`] selecting any of the 19 optimizer schedules.
    /// * `table` - Mutable `[table_rows * embedding_dim]` HBM embedding table updated in place.
    /// * `slot0` - Mutable primary optimizer state buffer updated in place.
    /// * `slot1` - Mutable secondary optimizer state buffer updated in place.
    /// * `slot2` - Mutable tertiary optimizer state buffer updated in place.
    /// * `base_sync_flag` - Base [`SyncFlagIndex`] (`fwd = base`, `bwd = base + 1`, `prefetch_next = base + 2`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SparseCoreCooDmaQueueError`] if `generation` lacks `SparseCore` units,
    /// `table_rows == 0`, `embedding_dim == 0`, `batch_size == 0`, any COO entry is out of bounds,
    /// `base_sync_flag` is invalid, or the unsplit tile `spmem_required_bytes` exceeds the subcore's
    /// double-buffered `spmem_capacity_bytes`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn plan_and_execute_unelided_update(
        &self,
        table_rows: usize,
        embedding_dim: usize,
        unsplit_tile_rows: usize,
        dedup_buckets: CooDedupBucketCount,
        base_dma_queue: SparseCoreDmaQueueId,
        residency: EmbeddingMutationResidency,
        entries: &[CooSparseEntry],
        upstream_grad: &[f32],
        batch_size: usize,
        opt_config: &SparseCoreOptimizerConfig,
        table: &mut [f32],
        slot0: &mut [f32],
        slot1: &mut [f32],
        slot2: &mut [f32],
        base_sync_flag: SyncFlagIndex,
    ) -> LibTpuResult<UnelidedSparseCoreDmaPlan> {
        let sc_per_chip = self.generation.sparse_cores_per_chip();
        if sc_per_chip == 0 {
            return Err(LibTpuError::sparse_core_coo_dma_queue_error(
                self.device_id,
                0,
                table_rows,
                entries.len(),
                0,
                self.spmem_capacity_bytes,
                format!("Generation {} has zero SparseCore units", self.generation),
            ));
        }
        if table_rows == 0 || embedding_dim == 0 || batch_size == 0 {
            return Err(LibTpuError::sparse_core_coo_dma_queue_error(
                self.device_id,
                0,
                table_rows,
                entries.len(),
                0,
                self.spmem_capacity_bytes,
                String::from("table_rows, embedding_dim, and batch_size must all be >= 1"),
            ));
        }
        if base_sync_flag.0 == 0 || base_sync_flag.0 > u32::from(u16::MAX - 2) {
            return Err(LibTpuError::sparse_core_coo_dma_queue_error(
                self.device_id,
                0,
                table_rows,
                entries.len(),
                0,
                self.spmem_capacity_bytes,
                format!("Invalid base SyncFlagIndex {}", base_sync_flag.0),
            ));
        }
        if upstream_grad.len() < batch_size.saturating_mul(embedding_dim) {
            return Err(LibTpuError::sparse_core_coo_dma_queue_error(
                self.device_id,
                0,
                table_rows,
                entries.len(),
                0,
                self.spmem_capacity_bytes,
                format!(
                    "upstream_grad length {} < batch_size * embedding_dim ({})",
                    upstream_grad.len(),
                    batch_size.saturating_mul(embedding_dim)
                ),
            ));
        }

        let opt_slots = opt_config.optimizer.state_slot_count() as usize;
        let bytes_per_row = embedding_dim
            .saturating_mul(4)
            .saturating_mul(1_usize.saturating_add(opt_slots));
        // Double-buffering reserves half of `spmem_capacity_bytes` for `ping` and half for `pong`.
        let half_spmem_cap = (self.spmem_capacity_bytes / 2).max(1);
        let spmem_required_bytes = unsplit_tile_rows.max(1).saturating_mul(bytes_per_row);
        if spmem_required_bytes > half_spmem_cap {
            return Err(LibTpuError::sparse_core_coo_dma_queue_error(
                self.device_id,
                0,
                table_rows,
                entries.len(),
                spmem_required_bytes,
                half_spmem_cap,
                format!(
                    "Unsplit tile ({unsplit_tile_rows} rows x {bytes_per_row} B = {spmem_required_bytes} B) exceeds double-buffered SPMEM window ({half_spmem_cap} B) before SpmemScratchpadTiler splitting"
                ),
            ));
        }

        // Physical SparseCore architectures partition across `SC0..SC3` (4 subcores on V4/V5p/V7x, 2 on V5e/V6e -> up to 4 subcore queues).
        let num_subcores = if sc_per_chip >= 4 { 4_usize } else { 2_usize };
        let mut sharded_entries: Vec<Vec<CooSparseEntry>> = vec![Vec::new(); num_subcores];
        for entry in entries {
            if (entry.sample_id as usize) >= batch_size || (entry.row_id as usize) >= table_rows {
                return Err(LibTpuError::sparse_core_coo_dma_queue_error(
                    self.device_id,
                    0,
                    table_rows,
                    entries.len(),
                    spmem_required_bytes,
                    half_spmem_cap,
                    format!(
                        "COO entry (sample={}, row={}) out of bounds (batch_size={batch_size}, table_rows={table_rows})",
                        entry.sample_id, entry.row_id
                    ),
                ));
            }
            let sc_slot = (entry.row_id as usize) % num_subcores;
            sharded_entries
                .get_mut(sc_slot)
                .into_iter()
                .for_each(|bucket| bucket.push(*entry));
        }

        let fwd_sync = base_sync_flag;
        let bwd_sync = SyncFlagId(base_sync_flag.0 + 1);
        let prefetch_sync = SyncFlagId(base_sync_flag.0 + 2);
        let pipe = SparseCoreTensorCoreSyncPipeline::new(self.generation);
        let vocab_u32 = u32::try_from(table_rows).unwrap_or(u32::MAX);
        let pong_offset_u32 = u32::try_from(half_spmem_cap).unwrap_or(131_072);

        let mut active_mask = SparseCoreSubcoreMask::empty();
        let mut descriptors = Vec::with_capacity(num_subcores);

        for (sc_idx, sub_entries) in sharded_entries.iter().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let sc_u8 = sc_idx as u8;
            let mask_bit = match sc_idx {
                0 => SparseCoreSubcoreMask::SC0,
                1 => SparseCoreSubcoreMask::SC1,
                2 => SparseCoreSubcoreMask::SC2,
                _ => SparseCoreSubcoreMask::SC3,
            };
            active_mask |= mask_bit;
            let q_raw = (base_dma_queue.as_u8().saturating_add(sc_u8)) % 8;
            let dma_q = SparseCoreDmaQueueId(q_raw);

            // Bucket-sort by `(row_id % dedup_buckets, row_id, sample_id)` then build CSR & coalesce
            let bucket_mod = dedup_buckets.0;
            let mut bucketed = sub_entries.clone();
            bucketed.sort_by_key(|e| (e.row_id % bucket_mod, e.row_id, e.sample_id));
            let csr = CooCsrSorter::sort_and_dedup(batch_size, vocab_u32, &bucketed)?;
            let coalesced = EmbeddingGatherDedupEngine::backward_coalesce_gradients(
                upstream_grad,
                embedding_dim,
                &csr,
            );

            SparseCoreTensorCoreSyncPipeline::apply_dedup_optimizer_updates(
                embedding_dim,
                &csr,
                upstream_grad,
                opt_config,
                table,
                slot0,
                slot1,
                slot2,
            );

            let tile_bytes = csr
                .unique_row_ids
                .len()
                .max(1)
                .saturating_mul(bytes_per_row)
                .min(half_spmem_cap);
            let spmem_window_a = SpmemAddress(0);
            let spmem_window_b = SpmemAddress(pong_offset_u32);
            let bitstream = pipe.encode_coupled_bitstream(
                opt_config.optimizer.opcode_id(),
                spmem_window_a,
                u32::try_from(tile_bytes).unwrap_or(4096),
                fwd_sync,
                bwd_sync,
                prefetch_sync,
            );

            descriptors.push(SubcoreCooDmaDescriptor {
                subcore_index: sc_u8,
                dma_queue_id: dma_q,
                spmem_ping_window: spmem_window_a,
                spmem_pong_window: spmem_window_b,
                spmem_tile_bytes: tile_bytes,
                dedup_bucket_count: dedup_buckets,
                unique_row_ids: csr.unique_row_ids,
                coalesced_gradients: coalesced,
                encoded_bitstream: bitstream,
            });
        }

        let effective_residency = match residency {
            EmbeddingMutationResidency::ProbedDeltaElided => {
                EmbeddingMutationResidency::InPlaceDonatedHbm
            }
            other => other,
        };

        Ok(UnelidedSparseCoreDmaPlan {
            generation: self.generation,
            residency: effective_residency,
            active_subcore_mask: active_mask,
            subcore_descriptors: descriptors,
            forward_tc_sync_flag: fwd_sync,
            backward_sc_sync_flag: bwd_sync,
            next_step_prefetch_sync_flag: prefetch_sync,
            cloned_table_bytes: 0,
        })
    }

    /// Lock-free 4-subcore (`SC0..SC3`, `row_id & 0x3` interleaved subcore banking) parallel radix COO sort, deduplication, `SPMEM` (`SpmemByteOffset`) window staging,
    ///
    /// and in-place donated HBM scatter-optimizer update across all 19 [`super::optimizers::SparseCoreGradientOptimizer`]s.
    ///
    /// Because subcore `sc_idx` (`0..4`) mutates strictly rows satisfying `(row_id & 3) == sc_idx`,
    /// all 4 subcore worker tasks execute concurrently on [`crate::hal::emulator::tiled_gemm::global_gemm_worker_pool`]
    /// without locks, atomic contention, or full-table clones.
    ///
    /// # Arguments
    ///
    /// * `table_rows` - Total vocabulary row count (`1` to `67_108_864+`).
    /// * `embedding_dim` - Embedding vector width (`>= 1`).
    /// * `unsplit_tile_rows` - Unsplit tile row budget per `SPMEM` half-window (`>= 1`).
    /// * `spmem_base_offset` - Starting [`SpmemByteOffset`] inside each subcore's scratchpad.
    /// * `dedup_buckets` - Validated power-of-two [`CooDedupBucketCount`].
    /// * `base_dma_queue` - Base [`SparseCoreDmaQueueId`] (`0..8`).
    /// * `sem_pair` - Validated [`TcScOverlapSemaphorePair`] (`tc_ready_flag`, `sc_done_flag`).
    /// * `entries` - COO sparse lookup/update entries `(sample_id, row_id, weight)`.
    /// * `upstream_grad` - Upstream `[batch_size * embedding_dim]` activation gradients.
    /// * `batch_size` - Number of samples in `upstream_grad` (`>= 1`).
    /// * `opt_config` - [`SparseCoreOptimizerConfig`] selecting any of the 19 optimizer schedules.
    /// * `table` - Mutable `[table_rows * embedding_dim]` donated HBM embedding table.
    /// * `slot0` - Mutable primary optimizer state buffer.
    /// * `slot1` - Mutable secondary optimizer state buffer.
    /// * `slot2` - Mutable tertiary optimizer state buffer.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SparseCoreSpmemOverlapError`] if `generation` lacks `SparseCore` units,
    /// dimensions/buffers are invalid, any COO entry is out of bounds, or `spmem_base_offset + spmem_required_bytes`
    /// overflows the subcore's double-buffered `SPMEM` window.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn execute_parallel_4subcore_radix_scatter_update(
        &self,
        table_rows: usize,
        embedding_dim: usize,
        unsplit_tile_rows: usize,
        spmem_base_offset: SpmemByteOffset,
        dedup_buckets: CooDedupBucketCount,
        base_dma_queue: SparseCoreDmaQueueId,
        sem_pair: TcScOverlapSemaphorePair,
        entries: &[CooSparseEntry],
        upstream_grad: &[f32],
        batch_size: usize,
        opt_config: &SparseCoreOptimizerConfig,
        table: &mut [f32],
        slot0: &mut [f32],
        slot1: &mut [f32],
        slot2: &mut [f32],
    ) -> LibTpuResult<UnelidedSparseCoreDmaPlan> {
        let full_mask = SparseCoreSubcoreMask::ALL_FOUR.bits();
        if self.generation.sparse_cores_per_chip() == 0 {
            return Err(LibTpuError::sparse_core_spmem_overlap_error(
                self.device_id,
                full_mask,
                u64::from(spmem_base_offset.as_u32()),
                sem_pair.tc_ready_flag.0,
                sem_pair.sc_done_flag.0,
                table_rows,
                format!("Generation {} has zero SparseCore units", self.generation),
            ));
        }
        let required_elems = table_rows.saturating_mul(embedding_dim);
        if table_rows == 0
            || embedding_dim == 0
            || batch_size == 0
            || table.len() < required_elems
            || upstream_grad.len() < batch_size.saturating_mul(embedding_dim)
        {
            return Err(LibTpuError::sparse_core_spmem_overlap_error(
                self.device_id,
                full_mask,
                u64::from(spmem_base_offset.as_u32()),
                sem_pair.tc_ready_flag.0,
                sem_pair.sc_done_flag.0,
                table_rows,
                String::from(
                    "Invalid dimensions or truncated donated HBM / upstream gradient buffer for SC0..SC3 scatter",
                ),
            ));
        }

        let opt_slots = opt_config.optimizer.state_slot_count() as usize;
        let bytes_per_row = embedding_dim
            .saturating_mul(4)
            .saturating_mul(1_usize.saturating_add(opt_slots));
        let half_spmem_cap = (self.spmem_capacity_bytes / 2).max(1);
        let spmem_required_bytes = unsplit_tile_rows.max(1).saturating_mul(bytes_per_row);
        let end_spmem = (spmem_base_offset.as_u32() as usize).saturating_add(spmem_required_bytes);
        if end_spmem > half_spmem_cap {
            return Err(LibTpuError::sparse_core_spmem_overlap_error(
                self.device_id,
                full_mask,
                u64::from(spmem_base_offset.as_u32()),
                sem_pair.tc_ready_flag.0,
                sem_pair.sc_done_flag.0,
                table_rows,
                format!(
                    "SPMEM window overflow: offset {:#x} + tile {} B = {} B > half-window {} B",
                    spmem_base_offset.as_u32(),
                    spmem_required_bytes,
                    end_spmem,
                    half_spmem_cap
                ),
            ));
        }

        // Single-pass `row_id & 0x3` radix partition into `SC0..SC3` subcore banks
        let mut banked_entries: [Vec<CooSparseEntry>; 4] = [
            Vec::with_capacity(entries.len() / 4 + 4),
            Vec::with_capacity(entries.len() / 4 + 4),
            Vec::with_capacity(entries.len() / 4 + 4),
            Vec::with_capacity(entries.len() / 4 + 4),
        ];
        for entry in entries {
            if (entry.sample_id as usize) >= batch_size || (entry.row_id as usize) >= table_rows {
                return Err(LibTpuError::sparse_core_spmem_overlap_error(
                    self.device_id,
                    full_mask,
                    u64::from(spmem_base_offset.as_u32()),
                    sem_pair.tc_ready_flag.0,
                    sem_pair.sc_done_flag.0,
                    table_rows,
                    format!(
                        "COO entry (sample={}, row={}) out of bounds (batch_size={batch_size}, table_rows={table_rows})",
                        entry.sample_id, entry.row_id
                    ),
                ));
            }
            let bank = (entry.row_id & 0x3) as usize;
            banked_entries
                .get_mut(bank)
                .into_iter()
                .for_each(|dst_bank| dst_bank.push(*entry));
        }

        let table_addr = table.as_mut_ptr() as usize;
        let table_len = table.len();
        let slot0_addr = slot0.as_mut_ptr() as usize;
        let slot0_len = slot0.len();
        let slot1_addr = slot1.as_mut_ptr() as usize;
        let slot1_len = slot1.len();
        let slot2_addr = slot2.as_mut_ptr() as usize;
        let slot2_len = slot2.len();

        let vocab_u32 = u32::try_from(table_rows).unwrap_or(u32::MAX);
        let pong_offset_u32 = spmem_base_offset
            .as_u32()
            .saturating_add(u32::try_from(half_spmem_cap).unwrap_or(131_072));
        let pipe = SparseCoreTensorCoreSyncPipeline::new(self.generation);
        let prefetch_sync = SyncFlagId(sem_pair.sc_done_flag.0.saturating_add(1));

        let mut built_descs: [Option<SubcoreCooDmaDescriptor>; 4] = [None, None, None, None];
        let descs_addr = built_descs.as_mut_ptr() as usize;

        crate::hal::emulator::tiled_gemm::global_gemm_worker_pool().execute_parallel_items(
            4,
            1,
            |sc_start, sc_cnt| {
                for (sc_idx, sub_entries) in banked_entries
                    .iter()
                    .enumerate()
                    .skip(sc_start)
                    .take(sc_cnt)
                {
                    #[allow(clippy::cast_possible_truncation)]
                    let sc_u8 = sc_idx as u8;
                    let q_raw = (base_dma_queue.as_u8().saturating_add(sc_u8)) % 8;
                    let dma_q = SparseCoreDmaQueueId(q_raw);
                    let bucket_mod = dedup_buckets.0;
                    let mut bucketed = sub_entries.clone();
                    bucketed
                        .sort_unstable_by_key(|e| (e.row_id % bucket_mod, e.row_id, e.sample_id));
                    CooCsrSorter::sort_and_dedup(batch_size, vocab_u32, &bucketed)
                        .ok()
                        .into_iter()
                        .for_each(|csr| {
                            let coalesced = EmbeddingGatherDedupEngine::backward_coalesce_gradients(
                                upstream_grad,
                                embedding_dim,
                                &csr,
                            );

                            if !csr.unique_row_ids.is_empty() {
                                // SAFETY: Every `row_id` in `csr.unique_row_ids` satisfies `(row_id & 3) == sc_idx`,
                                // so the `[row_id * embedding_dim .. (row_id + 1) * embedding_dim)` slices touched
                                // by subcores `0, 1, 2, 3` are strictly pairwise disjoint across `(table, slot0, slot1, slot2)`.
                                let (t_slice, s0_slice, s1_slice, s2_slice) = unsafe {
                                    (
                                        std::slice::from_raw_parts_mut(
                                            table_addr as *mut f32,
                                            table_len,
                                        ),
                                        std::slice::from_raw_parts_mut(
                                            slot0_addr as *mut f32,
                                            slot0_len,
                                        ),
                                        std::slice::from_raw_parts_mut(
                                            slot1_addr as *mut f32,
                                            slot1_len,
                                        ),
                                        std::slice::from_raw_parts_mut(
                                            slot2_addr as *mut f32,
                                            slot2_len,
                                        ),
                                    )
                                };
                                SparseCoreTensorCoreSyncPipeline::apply_dedup_optimizer_updates(
                                    embedding_dim,
                                    &csr,
                                    upstream_grad,
                                    opt_config,
                                    t_slice,
                                    s0_slice,
                                    s1_slice,
                                    s2_slice,
                                );
                            }

                            let tile_bytes = csr
                                .unique_row_ids
                                .len()
                                .max(1)
                                .saturating_mul(bytes_per_row)
                                .min(half_spmem_cap);
                            let primary_spmem_win = SpmemAddress(spmem_base_offset.as_u32());
                            let secondary_spmem_win = SpmemAddress(pong_offset_u32);
                            let bitstream = pipe.encode_coupled_bitstream(
                                opt_config.optimizer.opcode_id(),
                                primary_spmem_win,
                                u32::try_from(tile_bytes).unwrap_or(4096),
                                sem_pair.tc_ready_flag,
                                sem_pair.sc_done_flag,
                                prefetch_sync,
                            );
                            let desc = SubcoreCooDmaDescriptor {
                                subcore_index: sc_u8,
                                dma_queue_id: dma_q,
                                spmem_ping_window: primary_spmem_win,
                                spmem_pong_window: secondary_spmem_win,
                                spmem_tile_bytes: tile_bytes,
                                dedup_bucket_count: dedup_buckets,
                                unique_row_ids: csr.unique_row_ids,
                                coalesced_gradients: coalesced,
                                encoded_bitstream: bitstream,
                            };
                            // SAFETY: Each `sc_idx` (`0..4`) writes exclusively to `built_descs[sc_idx]`.
                            unsafe {
                                *(descs_addr as *mut Option<SubcoreCooDmaDescriptor>).add(sc_idx) =
                                    Some(desc);
                            }
                        });
                }
            },
        );

        let descriptors: Vec<SubcoreCooDmaDescriptor> = built_descs.into_iter().flatten().collect();
        Ok(UnelidedSparseCoreDmaPlan {
            generation: self.generation,
            residency: EmbeddingMutationResidency::PhysicalSparseCoreDma,
            active_subcore_mask: SparseCoreSubcoreMask::ALL_FOUR,
            subcore_descriptors: descriptors,
            forward_tc_sync_flag: sem_pair.tc_ready_flag,
            backward_sc_sync_flag: sem_pair.sc_done_flag,
            next_step_prefetch_sync_flag: prefetch_sync,
            cloned_table_bytes: 0,
        })
    }
}

/// `SparseCoreTensorCoreSyncPipeline` and 8-bank `SPMEM` ping-pong overlap scheduler.
///
mod sync_ping_pong_pipeline;
pub use self::sync_ping_pong_pipeline::*;

/// Unit tests for `SPMEM` COO->CSR sorting, 4-subcore radix scatter, and 8-bank overlap.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
