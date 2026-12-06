//! High-throughput cache-blocked (`64x64x64`) host GEMM and convolution kernels.
//!
//! Uses `std::thread::scope` multi-core parallelism while eliminating scalar `f64` inner-loop
//! coordinate heap allocations with zero external dependencies and zero `unsafe` blocks.

#![allow(clippy::indexing_slicing)]

use crate::compiler::InstructionAttrs;
use crate::types::{ElementType, Shape};
use std::borrow::Cow;

/// Square L1/L2 cache-blocking micro-kernel tile edge dimension (`64x64x64`).
pub const GEMM_TILE_DIM: usize = 64;

/// Minimum multiply-accumulate work (`B * M * N * K >= 65_536`) before partitioning rows across
/// `std::thread::scope` worker threads.
pub const GEMM_PARALLEL_THRESHOLD: usize = 65_536;

/// Unpacks raw little-endian tensor bytes directly into `f32` lanes.
///
/// Handles `F32` and `BF16` natively and delegates remaining types to
/// [`ElementType::unpack_to_f64_vec`].
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`] of `bytes`.
/// * `bytes` - Raw little-endian tensor payload bytes.
#[must_use]
pub fn unpack_bytes_to_f32(elem_type: ElementType, bytes: &[u8]) -> Vec<f32> {
    match elem_type {
        ElementType::F32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        ElementType::Bf16 => bytes
            .chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect(),
        #[allow(clippy::cast_possible_truncation)]
        _ => elem_type
            .unpack_to_f64_vec(bytes)
            .into_iter()
            .map(|v| v as f32)
            .collect(),
    }
}

/// Packs native `f32` accumulation results directly into raw little-endian tensor bytes.
///
/// Handles `F32` and IEEE-754 round-to-nearest-even `BF16` natively and delegates remaining
/// types to [`ElementType::pack_from_f64_slice`].
///
/// # Arguments
///
/// * `elem_type` - Destination [`ElementType`].
/// * `values` - Slice of native `f32` output elements.
#[must_use]
pub fn pack_f32_to_bytes(elem_type: ElementType, values: &[f32]) -> Vec<u8> {
    match elem_type {
        ElementType::F32 => {
            let mut out = Vec::with_capacity(values.len() * 4);
            for &v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
        ElementType::Bf16 => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for &v in values {
                let bits = v.to_bits();
                let bf16_bits = if v.is_nan() {
                    0x7FC0_u16
                } else {
                    let round_bias = 0x7FFF_u32.wrapping_add((bits >> 16) & 1);
                    #[allow(clippy::cast_possible_truncation)]
                    let hi = (bits.wrapping_add(round_bias) >> 16) as u16;
                    hi
                };
                out.extend_from_slice(&bf16_bits.to_le_bytes());
            }
            out
        }
        _ => {
            let vals_f64: Vec<f64> = values.iter().map(|&v| f64::from(v)).collect();
            elem_type.pack_from_f64_slice(&vals_f64)
        }
    }
}

/// Computes row-major element strides for an N-dimensional tensor shape.
///
/// # Arguments
///
/// * `dims` - Positive dimension extents along each axis `0..rank`.
#[must_use]
pub fn compute_row_major_strides(dims: &[usize]) -> Vec<usize> {
    let mut strides = vec![1_usize; dims.len()];
    let mut running = 1_usize;
    for idx in (0..dims.len()).rev() {
        strides[idx] = running;
        running = running.saturating_mul(dims[idx].max(1));
    }
    strides
}

/// Executes a `64x64x64` cache-blocked `f32` GEMM micro-kernel over a row range.
///
/// Evaluates global rows `start_bm .. start_bm + row_count` of the flattened `(batch * m, n)`
/// output matrix.
///
/// # Arguments
///
/// * `lhs` - Contiguous `[batch, m, k]` left-hand operand slice.
/// * `rhs` - Contiguous `[batch, k, n]` right-hand operand slice.
/// * `m` - Rows per batch item.
/// * `k` - Contracting inner dimension.
/// * `n` - Columns per batch item.
/// * `start_bm` - Starting global `(b * m + row)` index for `out_slice`.
/// * `out_slice` - Mutable output slice of length `row_count * n` initialized to `0.0`.
#[allow(clippy::suboptimal_flops)]
fn compute_gemm_rows_f32(
    lhs: &[f32],
    rhs: &[f32],
    m: usize,
    k: usize,
    n: usize,
    start_bm: usize,
    out_slice: &mut [f32],
) {
    let row_count = out_slice.len() / n.max(1);
    let mut local_row = 0_usize;
    while local_row < row_count {
        let global_bm = start_bm + local_row;
        let b_idx = global_bm / m;
        let m0 = global_bm % m;
        let rows_in_tile = (m - m0).min(row_count - local_row).min(GEMM_TILE_DIM);
        let lhs_batch_base = b_idx * m * k;
        let rhs_batch_base = b_idx * k * n;

        let mut n0 = 0_usize;
        while n0 < n {
            let n_len = (n - n0).min(GEMM_TILE_DIM);
            let mut k0 = 0_usize;
            while k0 < k {
                let k_len = (k - k0).min(GEMM_TILE_DIM);
                for r_off in 0..rows_in_tile {
                    let lhs_off = lhs_batch_base + (m0 + r_off) * k + k0;
                    let out_off = (local_row + r_off) * n + n0;
                    let lhs_k_slice = &lhs[lhs_off..lhs_off + k_len];
                    let out_tile = &mut out_slice[out_off..out_off + n_len];
                    for (ki, &a_val) in lhs_k_slice.iter().enumerate() {
                        let rhs_off = rhs_batch_base + (k0 + ki) * n + n0;
                        let rhs_tile = &rhs[rhs_off..rhs_off + n_len];
                        for (c_slot, &b_val) in out_tile.iter_mut().zip(rhs_tile.iter()) {
                            *c_slot += a_val * b_val;
                        }
                    }
                }
                k0 += GEMM_TILE_DIM;
            }
            n0 += GEMM_TILE_DIM;
        }
        local_row += rows_in_tile;
    }
}

/// Executes a `64x64x64` cache-blocked `f64` GEMM micro-kernel over a row range.
///
/// Evaluates global rows `start_bm .. start_bm + row_count` of the flattened `(batch * m, n)`
/// output matrix.
///
/// # Arguments
///
/// * `lhs` - Contiguous `[batch, m, k]` left-hand `f64` operand slice.
/// * `rhs` - Contiguous `[batch, k, n]` right-hand `f64` operand slice.
/// * `m` - Rows per batch item.
/// * `k` - Contracting inner dimension.
/// * `n` - Columns per batch item.
/// * `start_bm` - Starting global `(b * m + row)` index for `out_slice`.
/// * `out_slice` - Mutable output slice of length `row_count * n` initialized to `0.0`.
#[allow(clippy::suboptimal_flops)]
fn compute_gemm_rows_f64(
    lhs: &[f64],
    rhs: &[f64],
    m: usize,
    k: usize,
    n: usize,
    start_bm: usize,
    out_slice: &mut [f64],
) {
    let row_count = out_slice.len() / n.max(1);
    let mut local_row = 0_usize;
    while local_row < row_count {
        let global_bm = start_bm + local_row;
        let b_idx = global_bm / m;
        let m0 = global_bm % m;
        let rows_in_tile = (m - m0).min(row_count - local_row).min(GEMM_TILE_DIM);
        let lhs_batch_base = b_idx * m * k;
        let rhs_batch_base = b_idx * k * n;

        let mut n0 = 0_usize;
        while n0 < n {
            let n_len = (n - n0).min(GEMM_TILE_DIM);
            let mut k0 = 0_usize;
            while k0 < k {
                let k_len = (k - k0).min(GEMM_TILE_DIM);
                for r_off in 0..rows_in_tile {
                    let lhs_off = lhs_batch_base + (m0 + r_off) * k + k0;
                    let out_off = (local_row + r_off) * n + n0;
                    let lhs_k_slice = &lhs[lhs_off..lhs_off + k_len];
                    let out_tile = &mut out_slice[out_off..out_off + n_len];
                    for (ki, &a_val) in lhs_k_slice.iter().enumerate() {
                        let rhs_off = rhs_batch_base + (k0 + ki) * n + n0;
                        let rhs_tile = &rhs[rhs_off..rhs_off + n_len];
                        for (c_slot, &b_val) in out_tile.iter_mut().zip(rhs_tile.iter()) {
                            *c_slot += a_val * b_val;
                        }
                    }
                }
                k0 += GEMM_TILE_DIM;
            }
            n0 += GEMM_TILE_DIM;
        }
        local_row += rows_in_tile;
    }
}

/// Computes batched `f32` matrix multiplication `C[b, m, n] = sum_k A[b, m, k] * B[b, k, n]`.
///
/// Uses `64x64x64` cache blocking and partitions rows across `std::thread::scope` worker threads
/// when `batch * m * n * k >= 65_536`.
///
/// # Arguments
///
/// * `lhs` - Contiguous `[batch, m, k]` `f32` slice (zero-padded if shorter than `batch * m * k`).
/// * `rhs` - Contiguous `[batch, k, n]` `f32` slice (zero-padded if shorter than `batch * k * n`).
/// * `batch` - Number of independent batch matrices.
/// * `m` - Number of LHS rows per batch matrix.
/// * `k` - Contracting inner dimension.
/// * `n` - Number of RHS columns per batch matrix.
#[must_use]
pub fn batched_tiled_gemm_f32(
    lhs: &[f32],
    rhs: &[f32],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    let out_len = batch.saturating_mul(m).saturating_mul(n);
    let mut out = vec![0.0_f32; out_len];
    if out_len == 0 || k == 0 {
        return out;
    }

    let req_lhs = batch.saturating_mul(m).saturating_mul(k);
    let lhs_buf: Cow<'_, [f32]> = lhs.get(..req_lhs).map_or_else(
        || {
            let mut padded = vec![0.0_f32; req_lhs];
            padded[..lhs.len()].copy_from_slice(lhs);
            Cow::Owned(padded)
        },
        Cow::Borrowed,
    );
    let req_rhs = batch.saturating_mul(k).saturating_mul(n);
    let rhs_buf: Cow<'_, [f32]> = rhs.get(..req_rhs).map_or_else(
        || {
            let mut padded = vec![0.0_f32; req_rhs];
            padded[..rhs.len()].copy_from_slice(rhs);
            Cow::Owned(padded)
        },
        Cow::Borrowed,
    );

    let total_rows = batch.saturating_mul(m);
    let total_work = out_len.saturating_mul(k);
    if total_work >= GEMM_PARALLEL_THRESHOLD && total_rows >= 2 {
        let max_workers = (total_work / 4_194_304).clamp(2, 16);
        let workers = std::thread::available_parallelism()
            .map_or(4, std::num::NonZeroUsize::get)
            .clamp(2, max_workers)
            .min(total_rows);
        let rows_per_worker = total_rows.div_ceil(workers);
        let chunk_elems = rows_per_worker.saturating_mul(n);
        let lhs_ref: &[f32] = &lhs_buf;
        let rhs_ref: &[f32] = &rhs_buf;
        std::thread::scope(|scope| {
            let mut start_bm = 0_usize;
            for chunk in out.chunks_mut(chunk_elems) {
                let chunk_rows = chunk.len() / n;
                let row_offset = start_bm;
                start_bm += chunk_rows;
                scope.spawn(move || {
                    compute_gemm_rows_f32(lhs_ref, rhs_ref, m, k, n, row_offset, chunk);
                });
            }
        });
    } else {
        compute_gemm_rows_f32(&lhs_buf, &rhs_buf, m, k, n, 0, &mut out);
    }
    out
}

/// Computes batched `f64` matrix multiplication `C[b, m, n] = sum_k A[b, m, k] * B[b, k, n]`.
///
/// Uses `64x64x64` cache blocking and partitions rows across `std::thread::scope` worker threads
/// when `batch * m * n * k >= 65_536`.
///
/// # Arguments
///
/// * `lhs` - Contiguous `[batch, m, k]` `f64` slice (zero-padded if shorter than `batch * m * k`).
/// * `rhs` - Contiguous `[batch, k, n]` `f64` slice (zero-padded if shorter than `batch * k * n`).
/// * `batch` - Number of independent batch matrices.
/// * `m` - Number of LHS rows per batch matrix.
/// * `k` - Contracting inner dimension.
/// * `n` - Number of RHS columns per batch matrix.
#[must_use]
pub fn batched_tiled_gemm_f64(
    lhs: &[f64],
    rhs: &[f64],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f64> {
    let out_len = batch.saturating_mul(m).saturating_mul(n);
    let mut out = vec![0.0_f64; out_len];
    if out_len == 0 || k == 0 {
        return out;
    }

    let req_lhs = batch.saturating_mul(m).saturating_mul(k);
    let lhs_buf: Cow<'_, [f64]> = lhs.get(..req_lhs).map_or_else(
        || {
            let mut padded = vec![0.0_f64; req_lhs];
            padded[..lhs.len()].copy_from_slice(lhs);
            Cow::Owned(padded)
        },
        Cow::Borrowed,
    );
    let req_rhs = batch.saturating_mul(k).saturating_mul(n);
    let rhs_buf: Cow<'_, [f64]> = rhs.get(..req_rhs).map_or_else(
        || {
            let mut padded = vec![0.0_f64; req_rhs];
            padded[..rhs.len()].copy_from_slice(rhs);
            Cow::Owned(padded)
        },
        Cow::Borrowed,
    );

    let total_rows = batch.saturating_mul(m);
    let total_work = out_len.saturating_mul(k);
    if total_work >= GEMM_PARALLEL_THRESHOLD && total_rows >= 2 {
        let max_workers = (total_work / 4_194_304).clamp(2, 16);
        let workers = std::thread::available_parallelism()
            .map_or(4, std::num::NonZeroUsize::get)
            .clamp(2, max_workers)
            .min(total_rows);
        let rows_per_worker = total_rows.div_ceil(workers);
        let chunk_elems = rows_per_worker.saturating_mul(n);
        let lhs_ref: &[f64] = &lhs_buf;
        let rhs_ref: &[f64] = &rhs_buf;
        std::thread::scope(|scope| {
            let mut start_bm = 0_usize;
            for chunk in out.chunks_mut(chunk_elems) {
                let chunk_rows = chunk.len() / n;
                let row_offset = start_bm;
                start_bm += chunk_rows;
                scope.spawn(move || {
                    compute_gemm_rows_f64(lhs_ref, rhs_ref, m, k, n, row_offset, chunk);
                });
            }
        });
    } else {
        compute_gemm_rows_f64(&lhs_buf, &rhs_buf, m, k, n, 0, &mut out);
    }
    out
}

/// Permutes and packs an N-dimensional slice into canonical contiguous `axis_order`.
///
/// Steps coordinates via an odometer without inner-loop divisions or heap allocations.
///
/// # Arguments
///
/// * `src` - Source row-major tensor slice.
/// * `src_dims` - Extent of each axis `0..rank` in `src`.
/// * `axis_order` - Permutation of `0..rank` defining the destination row-major layout.
#[must_use]
pub fn pack_permuted_nd<T: Copy + Default>(
    src: &[T],
    src_dims: &[usize],
    axis_order: &[usize],
) -> Vec<T> {
    let total: usize = axis_order
        .iter()
        .map(|&ax| src_dims.get(ax).copied().unwrap_or(1))
        .product();
    if total == 0 {
        return Vec::new();
    }
    if axis_order.iter().copied().eq(0..src_dims.len())
        && let Some(prefix) = src.get(..total)
    {
        return prefix.to_vec();
    }
    let src_strides = compute_row_major_strides(src_dims);
    let perm_dims: Vec<usize> = axis_order
        .iter()
        .map(|&ax| src_dims.get(ax).copied().unwrap_or(1).max(1))
        .collect();
    let perm_strides: Vec<usize> = axis_order
        .iter()
        .map(|&ax| src_strides.get(ax).copied().unwrap_or(0))
        .collect();

    let p_rank = perm_dims.len();
    let mut coords = vec![0_usize; p_rank];
    let mut out = Vec::with_capacity(total);
    let mut src_idx = 0_usize;
    for _ in 0..total {
        out.push(src.get(src_idx).copied().unwrap_or_default());
        for d in (0..p_rank).rev() {
            let stride_d = perm_strides[d];
            let dim_d = perm_dims[d];
            coords[d] += 1;
            src_idx = src_idx.saturating_add(stride_d);
            if coords[d] < dim_d {
                break;
            }
            src_idx = src_idx.saturating_sub(coords[d].saturating_mul(stride_d));
            coords[d] = 0;
        }
    }
    out
}

/// Evaluates an N-dimensional `dot_general` contraction via tiled multi-threaded GEMM.
///
/// Lowers arbitrary batch, free, and contracting axes into `[B, M, K] x [B, K, N]` using native
/// `f32` accumulation (or `f64` when `elem_type == ElementType::F64`).
///
/// # Arguments
///
/// * `elem_type` - Output [`ElementType`].
/// * `v0` - Unpacked LHS elements as `f64`.
/// * `v1` - Unpacked RHS elements as `f64`.
/// * `lhs_sh` - LHS [`Shape`].
/// * `rhs_sh` - RHS [`Shape`].
/// * `attrs` - [`InstructionAttrs`] specifying batch and contracting dimensions.
#[must_use]
pub fn eval_dot_general_nd_tiled(
    elem_type: ElementType,
    v0: &[f64],
    v1: &[f64],
    lhs_sh: &Shape,
    rhs_sh: &Shape,
    attrs: &InstructionAttrs,
) -> Vec<u8> {
    let l_batch = &attrs.dot_lhs_batch_dims;
    let r_batch = &attrs.dot_rhs_batch_dims;
    let l_cont = &attrs.dot_lhs_contracting_dims;
    let r_cont = &attrs.dot_rhs_contracting_dims;

    let l_free: Vec<usize> = (0..lhs_sh.rank())
        .filter(|d| !l_batch.contains(d) && !l_cont.contains(d))
        .collect();
    let r_free: Vec<usize> = (0..rhs_sh.rank())
        .filter(|d| !r_batch.contains(d) && !r_cont.contains(d))
        .collect();

    let lhs_dims: Vec<usize> = lhs_sh
        .dims
        .iter()
        .map(|&d| usize::try_from(d).unwrap_or(0))
        .collect();
    let rhs_dims: Vec<usize> = rhs_sh
        .dims
        .iter()
        .map(|&d| usize::try_from(d).unwrap_or(0))
        .collect();

    let batch: usize = l_batch
        .iter()
        .map(|&ax| lhs_dims.get(ax).copied().unwrap_or(1))
        .product::<usize>()
        .max(usize::from(l_batch.is_empty()));
    let m: usize = l_free
        .iter()
        .map(|&ax| lhs_dims.get(ax).copied().unwrap_or(1))
        .product::<usize>()
        .max(usize::from(l_free.is_empty()));
    let k: usize = l_cont
        .iter()
        .map(|&ax| lhs_dims.get(ax).copied().unwrap_or(1))
        .product::<usize>()
        .max(usize::from(l_cont.is_empty()));
    let n: usize = r_free
        .iter()
        .map(|&ax| rhs_dims.get(ax).copied().unwrap_or(1))
        .product::<usize>()
        .max(usize::from(r_free.is_empty()));

    let mut lhs_order = Vec::with_capacity(lhs_sh.rank());
    lhs_order.extend_from_slice(l_batch);
    lhs_order.extend_from_slice(&l_free);
    lhs_order.extend_from_slice(l_cont);

    let mut rhs_order = Vec::with_capacity(rhs_sh.rank());
    rhs_order.extend_from_slice(r_batch);
    rhs_order.extend_from_slice(r_cont);
    rhs_order.extend_from_slice(&r_free);

    if elem_type == ElementType::F64 {
        let a_packed = pack_permuted_nd(v0, &lhs_dims, &lhs_order);
        let b_packed = pack_permuted_nd(v1, &rhs_dims, &rhs_order);
        let c_vals = batched_tiled_gemm_f64(&a_packed, &b_packed, batch, m, k, n);
        return elem_type.pack_from_f64_slice(&c_vals);
    }

    #[allow(clippy::cast_possible_truncation)]
    let v0_f32: Vec<f32> = v0.iter().map(|&x| x as f32).collect();
    #[allow(clippy::cast_possible_truncation)]
    let v1_f32: Vec<f32> = v1.iter().map(|&x| x as f32).collect();
    let a_packed = pack_permuted_nd(&v0_f32, &lhs_dims, &lhs_order);
    let b_packed = pack_permuted_nd(&v1_f32, &rhs_dims, &rhs_order);
    let c_vals = batched_tiled_gemm_f32(&a_packed, &b_packed, batch, m, k, n);
    pack_f32_to_bytes(elem_type, &c_vals)
}

/// Evaluates raw-byte `DotGeneralF32` directly in native `f32` without intermediate `Vec<f64>`.
///
/// Returns `None` for `F64`, `C64`, `C128`, or unannotated contractions so callers fall back to
/// [`eval_dot_general_nd_tiled`].
///
/// # Arguments
///
/// * `in_elem_type` - Input operand [`ElementType`].
/// * `out_elem_type` - Output result [`ElementType`].
/// * `b0` - Raw little-endian LHS tensor bytes.
/// * `b1` - Raw little-endian RHS tensor bytes.
/// * `attrs` - [`InstructionAttrs`] specifying shapes and contracting/batching dimensions.
#[must_use]
pub fn eval_dot_general_bytes_fast(
    in_elem_type: ElementType,
    out_elem_type: ElementType,
    b0: &[u8],
    b1: &[u8],
    attrs: &InstructionAttrs,
) -> Option<Vec<u8>> {
    if matches!(
        in_elem_type,
        ElementType::F64 | ElementType::C64 | ElementType::C128
    ) || matches!(
        out_elem_type,
        ElementType::F64 | ElementType::C64 | ElementType::C128
    ) {
        return None;
    }

    if let (Some(lhs_sh), Some(rhs_sh)) = (attrs.input_shapes.first(), attrs.input_shapes.get(1))
        && !attrs.dot_lhs_contracting_dims.is_empty()
    {
        let v0 = unpack_bytes_to_f32(in_elem_type, b0);
        let v1 = unpack_bytes_to_f32(in_elem_type, b1);
        let l_batch = &attrs.dot_lhs_batch_dims;
        let r_batch = &attrs.dot_rhs_batch_dims;
        let l_cont = &attrs.dot_lhs_contracting_dims;
        let r_cont = &attrs.dot_rhs_contracting_dims;
        let l_free: Vec<usize> = (0..lhs_sh.rank())
            .filter(|d| !l_batch.contains(d) && !l_cont.contains(d))
            .collect();
        let r_free: Vec<usize> = (0..rhs_sh.rank())
            .filter(|d| !r_batch.contains(d) && !r_cont.contains(d))
            .collect();
        let lhs_dims: Vec<usize> = lhs_sh
            .dims
            .iter()
            .map(|&d| usize::try_from(d).unwrap_or(0))
            .collect();
        let rhs_dims: Vec<usize> = rhs_sh
            .dims
            .iter()
            .map(|&d| usize::try_from(d).unwrap_or(0))
            .collect();
        let batch: usize = l_batch
            .iter()
            .map(|&ax| lhs_dims.get(ax).copied().unwrap_or(1))
            .product::<usize>()
            .max(usize::from(l_batch.is_empty()));
        let m: usize = l_free
            .iter()
            .map(|&ax| lhs_dims.get(ax).copied().unwrap_or(1))
            .product::<usize>()
            .max(usize::from(l_free.is_empty()));
        let k: usize = l_cont
            .iter()
            .map(|&ax| lhs_dims.get(ax).copied().unwrap_or(1))
            .product::<usize>()
            .max(usize::from(l_cont.is_empty()));
        let n: usize = r_free
            .iter()
            .map(|&ax| rhs_dims.get(ax).copied().unwrap_or(1))
            .product::<usize>()
            .max(usize::from(r_free.is_empty()));

        let mut lhs_order = Vec::with_capacity(lhs_sh.rank());
        lhs_order.extend_from_slice(l_batch);
        lhs_order.extend_from_slice(&l_free);
        lhs_order.extend_from_slice(l_cont);

        let mut rhs_order = Vec::with_capacity(rhs_sh.rank());
        rhs_order.extend_from_slice(r_batch);
        rhs_order.extend_from_slice(r_cont);
        rhs_order.extend_from_slice(&r_free);

        let a_packed = pack_permuted_nd(&v0, &lhs_dims, &lhs_order);
        let b_packed = pack_permuted_nd(&v1, &rhs_dims, &rhs_order);
        let c_vals = batched_tiled_gemm_f32(&a_packed, &b_packed, batch, m, k, n);
        return Some(pack_f32_to_bytes(out_elem_type, &c_vals));
    }

    None
}

/// Evaluates N-dimensional `stablehlo.convolution` via `im2col` + tiled multi-threaded GEMM.
///
/// Precomputes spatial stride look-up tables once and dispatches per-group contractions through
/// [`batched_tiled_gemm_f32`] / [`batched_tiled_gemm_f64`].
///
/// # Arguments
///
/// * `out_elem_type` - Output [`ElementType`].
/// * `v0` - Unpacked LHS activation tensor elements.
/// * `v1` - Unpacked RHS kernel weight tensor elements.
/// * `lhs_sh` - LHS activation [`Shape`].
/// * `rhs_sh` - RHS kernel [`Shape`].
/// * `attrs` - [`InstructionAttrs`] describing convolution dimension numbers, strides, padding, and dilations.
#[must_use]
#[allow(clippy::too_many_lines, clippy::similar_names)]
pub fn eval_convolution_nd_tiled(
    out_elem_type: ElementType,
    v0: &[f64],
    v1: &[f64],
    lhs_sh: &Shape,
    rhs_sh: &Shape,
    attrs: &InstructionAttrs,
) -> Vec<u8> {
    let rank = lhs_sh.rank();
    let max_lhs_ax = rank.saturating_sub(1);
    let max_rhs_ax = rhs_sh.rank().saturating_sub(1);
    let spatial_rank = rank.saturating_sub(2);
    let [raw_lb, raw_lc, raw_ri, raw_ro, raw_db, raw_dc] =
        attrs.conv_dim_numbers.unwrap_or_else(|| {
            [
                0,
                max_lhs_ax,
                max_rhs_ax.saturating_sub(1),
                max_rhs_ax,
                0,
                max_lhs_ax,
            ]
        });
    let lhs_batch_axis = raw_lb.min(max_lhs_ax);
    let lhs_channel_axis = raw_lc.min(max_lhs_ax);
    let rhs_input_axis = raw_ri.min(max_rhs_ax);
    let rhs_output_axis = raw_ro.min(max_rhs_ax);
    let dst_batch_axis = raw_db.min(max_lhs_ax);
    let dst_channel_axis = raw_dc.min(max_lhs_ax);
    let in_sp_dims: Vec<usize> = if attrs.conv_input_spatial_dims.len() == spatial_rank {
        attrs
            .conv_input_spatial_dims
            .iter()
            .map(|&d| d.min(max_lhs_ax))
            .collect()
    } else {
        (1..=spatial_rank).collect()
    };
    let ker_sp_dims: Vec<usize> = if attrs.conv_kernel_spatial_dims.len() == spatial_rank {
        attrs
            .conv_kernel_spatial_dims
            .iter()
            .map(|&d| d.min(max_rhs_ax))
            .collect()
    } else {
        (0..spatial_rank).collect()
    };
    let out_sp_dims: Vec<usize> = if attrs.conv_output_spatial_dims.len() == spatial_rank {
        attrs
            .conv_output_spatial_dims
            .iter()
            .map(|&d| d.min(max_lhs_ax))
            .collect()
    } else {
        (1..=spatial_rank).collect()
    };

    let lhs_dims: Vec<usize> = lhs_sh
        .dims
        .iter()
        .map(|&d| usize::try_from(d).unwrap_or(1).max(1))
        .collect();
    let rhs_dims: Vec<usize> = rhs_sh
        .dims
        .iter()
        .map(|&d| usize::try_from(d).unwrap_or(1).max(1))
        .collect();

    let batch = lhs_dims.get(lhs_batch_axis).copied().unwrap_or(1);
    let c_in = lhs_dims.get(lhs_channel_axis).copied().unwrap_or(1);
    let k_c_in = rhs_dims.get(rhs_input_axis).copied().unwrap_or(1);
    let c_out = rhs_dims.get(rhs_output_axis).copied().unwrap_or(1);
    let f_groups = attrs.feature_group_count.max(1);
    let b_groups = attrs.batch_group_count.max(1);

    let out_dims: Vec<usize> = attrs.output_shape.as_ref().map_or_else(
        || {
            let mut o_dims = vec![1_usize; rank];
            o_dims[dst_batch_axis] = (batch / b_groups).max(1);
            o_dims[dst_channel_axis] = c_out;
            for s in 0..spatial_rank {
                let in_ax = in_sp_dims[s];
                let ker_ax = ker_sp_dims[s];
                let out_ax = out_sp_dims[s];
                let in_d = lhs_dims[in_ax];
                let k_d = rhs_dims[ker_ax];
                let stride = attrs.window_strides.get(s).copied().unwrap_or(1).max(1);
                let p_low = attrs.pad_edge_low.get(s).copied().unwrap_or(0);
                let p_high = attrs.pad_edge_high.get(s).copied().unwrap_or(0);
                let l_dil = attrs.lhs_dilation.get(s).copied().unwrap_or(1).max(1);
                let r_dil = attrs.rhs_dilation.get(s).copied().unwrap_or(1).max(1);
                let eff_in = (in_d - 1) * l_dil + 1 + p_low + p_high;
                let eff_k = (k_d - 1) * r_dil + 1;
                let out_d = (eff_in.saturating_sub(eff_k) / stride + 1).max(1);
                o_dims[out_ax] = out_d;
            }
            o_dims
        },
        |explicit_out| {
            explicit_out
                .dims
                .iter()
                .map(|&d| usize::try_from(d).unwrap_or(1).max(1))
                .collect()
        },
    );

    let lhs_strides = compute_row_major_strides(&lhs_dims);
    let rhs_strides = compute_row_major_strides(&rhs_dims);
    let out_strides = compute_row_major_strides(&out_dims);

    let out_batch = out_dims[dst_batch_axis];
    let out_sp_extents: Vec<usize> = out_sp_dims.iter().map(|&ax| out_dims[ax]).collect();
    let ker_sp_extents: Vec<usize> = ker_sp_dims.iter().map(|&ax| rhs_dims[ax]).collect();
    let out_sp_strides = compute_row_major_strides(&out_sp_extents);
    let ker_sp_strides = compute_row_major_strides(&ker_sp_extents);
    let out_spatial_count: usize = out_sp_extents.iter().product::<usize>().max(1);
    let ker_spatial_count: usize = ker_sp_extents.iter().product::<usize>().max(1);

    let mut spatial_luts: Vec<Vec<Option<usize>>> = Vec::with_capacity(spatial_rank);
    for s in 0..spatial_rank {
        let in_ax = in_sp_dims[s];
        let in_d = lhs_dims[in_ax];
        let in_stride = lhs_strides[in_ax];
        let out_d = out_sp_extents[s];
        let k_d = ker_sp_extents[s];
        let stride = attrs.window_strides.get(s).copied().unwrap_or(1).max(1);
        let p_low = attrs.pad_edge_low.get(s).copied().unwrap_or(0);
        let l_dil = attrs.lhs_dilation.get(s).copied().unwrap_or(1).max(1);
        let r_dil = attrs.rhs_dilation.get(s).copied().unwrap_or(1).max(1);

        let mut lut = Vec::with_capacity(out_d * k_d);
        for oc in 0..out_d {
            for kc in 0..k_d {
                let dilated_pos = oc * stride + kc * r_dil;
                if dilated_pos >= p_low {
                    let unpadded = dilated_pos - p_low;
                    if unpadded % l_dil == 0 {
                        let in_pos = unpadded / l_dil;
                        if in_pos < in_d {
                            lut.push(Some(in_pos * in_stride));
                        } else {
                            lut.push(None);
                        }
                    } else {
                        lut.push(None);
                    }
                } else {
                    lut.push(None);
                }
            }
        }
        spatial_luts.push(lut);
    }

    let groups = f_groups.max(b_groups).max(1);
    let c_out_per_group = (c_out / groups).max(1);
    let k_col = ker_spatial_count.saturating_mul(k_c_in);
    let m_rows = out_batch.saturating_mul(out_spatial_count);
    let lhs_b_stride = lhs_strides[lhs_batch_axis];
    let lhs_c_stride = lhs_strides[lhs_channel_axis];
    let rhs_ci_stride = rhs_strides[rhs_input_axis];
    let rhs_co_stride = rhs_strides[rhs_output_axis];
    let dst_b_stride = out_strides[dst_batch_axis];
    let dst_c_stride = out_strides[dst_channel_axis];
    let total_out_elems: usize = out_dims.iter().product();

    let mut out_sp_linear_offsets = Vec::with_capacity(out_spatial_count);
    for osp in 0..out_spatial_count {
        let mut off = 0_usize;
        for s in 0..spatial_rank {
            let sp_stride = out_sp_strides[s].max(1);
            let sp_ext = out_sp_extents[s].max(1);
            let coord = (osp / sp_stride) % sp_ext;
            off += coord * out_strides[out_sp_dims[s]];
        }
        out_sp_linear_offsets.push(off);
    }

    let mut rhs_sp_linear_offsets = Vec::with_capacity(ker_spatial_count);
    for ksp in 0..ker_spatial_count {
        let mut off = 0_usize;
        for s in 0..spatial_rank {
            let sp_stride = ker_sp_strides[s].max(1);
            let sp_ext = ker_sp_extents[s].max(1);
            let coord = (ksp / sp_stride) % sp_ext;
            off += coord * rhs_strides[ker_sp_dims[s]];
        }
        rhs_sp_linear_offsets.push(off);
    }

    let mut patch_in_offsets = Vec::with_capacity(out_spatial_count * ker_spatial_count);
    for osp in 0..out_spatial_count {
        for ksp in 0..ker_spatial_count {
            let mut sum_off = 0_usize;
            let mut valid = true;
            for s in 0..spatial_rank {
                let oc = (osp / out_sp_strides[s].max(1)) % out_sp_extents[s].max(1);
                let kc = (ksp / ker_sp_strides[s].max(1)) % ker_sp_extents[s].max(1);
                if let Some(ax_off) = spatial_luts[s][oc * ker_sp_extents[s].max(1) + kc] {
                    sum_off += ax_off;
                } else {
                    valid = false;
                    break;
                }
            }
            patch_in_offsets.push(if valid { Some(sum_off) } else { None });
        }
    }

    if out_elem_type == ElementType::F64 {
        let mut out_f64 = vec![0.0_f64; total_out_elems];
        for g in 0..groups {
            let fg = if f_groups > 1 { g % f_groups } else { 0 };
            let bg = if b_groups > 1 { g % b_groups } else { 0 };
            let ci_base = (fg * k_c_in) % c_in;
            let co_base = g * c_out_per_group;

            let mut col = vec![0.0_f64; m_rows * k_col];
            for ob in 0..out_batch {
                let in_b = (bg * out_batch + ob) % batch;
                let b_off = in_b * lhs_b_stride;
                for osp in 0..out_spatial_count {
                    let row_base = (ob * out_spatial_count + osp) * k_col;
                    let patch_row =
                        &patch_in_offsets[osp * ker_spatial_count..(osp + 1) * ker_spatial_count];
                    for (ksp, &opt_sp_off) in patch_row.iter().enumerate() {
                        if let Some(sp_off) = opt_sp_off {
                            let base_in = b_off + sp_off;
                            let col_base = row_base + ksp * k_c_in;
                            for ci in 0..k_c_in {
                                let in_ci = (ci_base + ci) % c_in;
                                col[col_base + ci] = v0
                                    .get(base_in + in_ci * lhs_c_stride)
                                    .copied()
                                    .unwrap_or(0.0);
                            }
                        }
                    }
                }
            }

            let mut ker_mat = vec![0.0_f64; k_col * c_out_per_group];
            for (ksp, &ksp_off) in rhs_sp_linear_offsets.iter().enumerate() {
                for ci in 0..k_c_in {
                    let k_row = (ksp * k_c_in + ci) * c_out_per_group;
                    let r_base = ksp_off + ci * rhs_ci_stride;
                    for co_local in 0..c_out_per_group {
                        let out_co = (co_base + co_local).min(c_out - 1);
                        ker_mat[k_row + co_local] = v1
                            .get(r_base + out_co * rhs_co_stride)
                            .copied()
                            .unwrap_or(0.0);
                    }
                }
            }

            let group_out =
                batched_tiled_gemm_f64(&col, &ker_mat, 1, m_rows, k_col, c_out_per_group);
            for ob in 0..out_batch {
                let ob_off = ob * dst_b_stride;
                for (osp, &sp_lin_off) in out_sp_linear_offsets.iter().enumerate() {
                    let dst_sp_off = ob_off + sp_lin_off;
                    let src_row = (ob * out_spatial_count + osp) * c_out_per_group;
                    for co_local in 0..c_out_per_group {
                        let out_co = co_base + co_local;
                        if out_co < c_out {
                            let dst_idx =
                                (dst_sp_off + out_co * dst_c_stride).min(total_out_elems - 1);
                            out_f64[dst_idx] = group_out[src_row + co_local];
                        }
                    }
                }
            }
        }
        return out_elem_type.pack_from_f64_slice(&out_f64);
    }

    #[allow(clippy::cast_possible_truncation)]
    let v0_f32: Vec<f32> = v0.iter().map(|&x| x as f32).collect();
    #[allow(clippy::cast_possible_truncation)]
    let v1_f32: Vec<f32> = v1.iter().map(|&x| x as f32).collect();
    let mut out_f32 = vec![0.0_f32; total_out_elems];

    for g in 0..groups {
        let fg = if f_groups > 1 { g % f_groups } else { 0 };
        let bg = if b_groups > 1 { g % b_groups } else { 0 };
        let ci_base = (fg * k_c_in) % c_in;
        let co_base = g * c_out_per_group;

        let mut col = vec![0.0_f32; m_rows * k_col];
        for ob in 0..out_batch {
            let in_b = (bg * out_batch + ob) % batch;
            let b_off = in_b * lhs_b_stride;
            for osp in 0..out_spatial_count {
                let row_base = (ob * out_spatial_count + osp) * k_col;
                let patch_row =
                    &patch_in_offsets[osp * ker_spatial_count..(osp + 1) * ker_spatial_count];
                for (ksp, &opt_sp_off) in patch_row.iter().enumerate() {
                    if let Some(sp_off) = opt_sp_off {
                        let base_in = b_off + sp_off;
                        let col_base = row_base + ksp * k_c_in;
                        for ci in 0..k_c_in {
                            let in_ci = (ci_base + ci) % c_in;
                            col[col_base + ci] = v0_f32
                                .get(base_in + in_ci * lhs_c_stride)
                                .copied()
                                .unwrap_or(0.0);
                        }
                    }
                }
            }
        }

        let mut ker_mat = vec![0.0_f32; k_col * c_out_per_group];
        for (ksp, &ksp_off) in rhs_sp_linear_offsets.iter().enumerate() {
            for ci in 0..k_c_in {
                let k_row = (ksp * k_c_in + ci) * c_out_per_group;
                let r_base = ksp_off + ci * rhs_ci_stride;
                for co_local in 0..c_out_per_group {
                    let out_co = (co_base + co_local).min(c_out - 1);
                    ker_mat[k_row + co_local] = v1_f32
                        .get(r_base + out_co * rhs_co_stride)
                        .copied()
                        .unwrap_or(0.0);
                }
            }
        }

        let group_out = batched_tiled_gemm_f32(&col, &ker_mat, 1, m_rows, k_col, c_out_per_group);
        for ob in 0..out_batch {
            let ob_off = ob * dst_b_stride;
            for (osp, &sp_lin_off) in out_sp_linear_offsets.iter().enumerate() {
                let dst_sp_off = ob_off + sp_lin_off;
                let src_row = (ob * out_spatial_count + osp) * c_out_per_group;
                for co_local in 0..c_out_per_group {
                    let out_co = co_base + co_local;
                    if out_co < c_out {
                        let dst_idx = (dst_sp_off + out_co * dst_c_stride).min(total_out_elems - 1);
                        out_f32[dst_idx] = group_out[src_row + co_local];
                    }
                }
            }
        }
    }
    pack_f32_to_bytes(out_elem_type, &out_f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::MemoryLayout;

    #[test]
    fn test_tiled_gemm_f32_and_f64_edge_cases_and_throughput() {
        assert_eq!(batched_tiled_gemm_f32(&[], &[], 0, 4, 4, 4), [] as [f32; 0]);
        assert_eq!(batched_tiled_gemm_f32(&[], &[], 1, 2, 0, 2), vec![0.0; 4]);
        assert_eq!(batched_tiled_gemm_f64(&[], &[], 0, 4, 4, 4), [] as [f64; 0]);
        assert_eq!(batched_tiled_gemm_f64(&[], &[], 1, 2, 0, 2), vec![0.0; 4]);
        assert_eq!(
            pack_permuted_nd::<f32>(&[], &[0, 4], &[1, 0]),
            [] as [f32; 0]
        );

        let short_f32 = batched_tiled_gemm_f32(&[1.0, 2.0], &[3.0], 1, 2, 2, 2);
        assert_eq!(short_f32, vec![3.0, 0.0, 0.0, 0.0]);
        let short_f64 = batched_tiled_gemm_f64(&[1.0, 2.0], &[3.0], 1, 2, 2, 2);
        assert_eq!(short_f64, vec![3.0, 0.0, 0.0, 0.0]);

        let a64: Vec<f64> = (0..(67 * 69)).map(|i| f64::from(i % 7) * 0.25).collect();
        let b64: Vec<f64> = (0..(69 * 71)).map(|i| f64::from(i % 5) * 0.5).collect();
        let c64 = batched_tiled_gemm_f64(&a64, &b64, 1, 67, 69, 71);
        assert_eq!(c64.len(), 67 * 71);
        let c64_par = batched_tiled_gemm_f64(
            &vec![1.0_f64; 65_536],
            &vec![0.5_f64; 65_536],
            1,
            256,
            256,
            256,
        );
        assert!(c64_par.first().is_some_and(|&v| (v - 128.0).abs() < 1e-6));
        assert_eq!(
            batched_tiled_gemm_f32(&vec![1.0_f32; 256], &vec![1.0_f32; 65_536], 1, 1, 256, 256)
                .len(),
            256
        );
        assert_eq!(
            batched_tiled_gemm_f64(&vec![1.0_f64; 256], &vec![1.0_f64; 65_536], 1, 1, 256, 256)
                .len(),
            256
        );
        assert_eq!(
            pack_permuted_nd(&[1.0_f32], &[2, 2], &[0, 1]),
            vec![1.0, 0.0, 0.0, 0.0]
        );

        let bf_bytes = pack_f32_to_bytes(ElementType::Bf16, &[f32::NAN, 1.5, -2.25]);
        let bf_unpacked = unpack_bytes_to_f32(ElementType::Bf16, &bf_bytes);
        assert!(bf_unpacked.first().is_some_and(|v| v.is_nan()));
        assert!(bf_unpacked.get(1).is_some_and(|&v| (v - 1.5).abs() < 1e-3));
        let s32_bytes = pack_f32_to_bytes(ElementType::S32, &[3.0, -4.0]);
        assert_eq!(
            unpack_bytes_to_f32(ElementType::S32, &s32_bytes),
            vec![3.0, -4.0]
        );

        let n256 = 256_usize;
        let lhs_256: Vec<f32> = (0_u32..65_536)
            .map(|i| f32::from(u16::try_from(i % 13).unwrap_or(0)) * 0.1)
            .collect();
        let rhs_256: Vec<f32> = (0_u32..65_536)
            .map(|i| f32::from(u16::try_from(i % 11).unwrap_or(0)) * 0.1)
            .collect();
        let out_256 = batched_tiled_gemm_f32(&lhs_256, &rhs_256, 1, n256, n256, n256);
        let mut ref_00 = 0.0_f32;
        for ki in 0..n256 {
            let lv = lhs_256.get(ki).copied().unwrap_or(0.0);
            let rv = rhs_256.get(ki * n256).copied().unwrap_or(0.0);
            ref_00 = lv.mul_add(rv, ref_00);
        }
        assert!(out_256.first().is_some_and(|&v| (v - ref_00).abs() < 1e-3));

        let n1024 = 1024_usize;
        let lhs_1024 = vec![1.0_f32; n1024 * n1024];
        let rhs_1024 = vec![0.5_f32; n1024 * n1024];
        let out_1024 = batched_tiled_gemm_f32(&lhs_1024, &rhs_1024, 1, n1024, n1024, n1024);
        assert!(out_1024.first().is_some_and(|&v| (v - 512.0).abs() < 1e-3));
        assert!(out_1024.last().is_some_and(|&v| (v - 512.0).abs() < 1e-3));
    }

    #[test]
    fn test_eval_dot_general_bytes_fast_and_permuted_axes() {
        let sh_a = Shape {
            element_type: ElementType::F32,
            dims: vec![2, 3, 4],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let sh_b = Shape {
            element_type: ElementType::F32,
            dims: vec![2, 5, 4],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let attrs = InstructionAttrs {
            input_shapes: vec![sh_a.clone(), sh_b.clone()],
            dot_lhs_batch_dims: vec![0],
            dot_rhs_batch_dims: vec![0],
            dot_lhs_contracting_dims: vec![2],
            dot_rhs_contracting_dims: vec![2],
            ..InstructionAttrs::default()
        };
        let a_f32: Vec<f32> = (0_u16..24).map(f32::from).collect();
        let b_f32: Vec<f32> = (0_u16..40).map(|i| f32::from(i % 7)).collect();
        let a_bytes = pack_f32_to_bytes(ElementType::F32, &a_f32);
        let b_bytes = pack_f32_to_bytes(ElementType::F32, &b_f32);

        assert!(
            eval_dot_general_bytes_fast(
                ElementType::F64,
                ElementType::F64,
                &a_bytes,
                &b_bytes,
                &attrs
            )
            .is_none()
        );
        assert!(
            eval_dot_general_bytes_fast(
                ElementType::F32,
                ElementType::F64,
                &a_bytes,
                &b_bytes,
                &attrs
            )
            .is_none()
        );
        let empty_attrs = InstructionAttrs::default();
        assert!(
            eval_dot_general_bytes_fast(
                ElementType::F32,
                ElementType::F32,
                &a_bytes,
                &b_bytes,
                &empty_attrs
            )
            .is_none()
        );

        let fast_out = eval_dot_general_bytes_fast(
            ElementType::F32,
            ElementType::F32,
            &a_bytes,
            &b_bytes,
            &attrs,
        );
        assert!(fast_out.is_some());
        let a_f64: Vec<f64> = a_f32.iter().map(|&v| f64::from(v)).collect();
        let b_f64: Vec<f64> = b_f32.iter().map(|&v| f64::from(v)).collect();
        let nd_f32 =
            eval_dot_general_nd_tiled(ElementType::F32, &a_f64, &b_f64, &sh_a, &sh_b, &attrs);
        assert_eq!(fast_out.as_deref(), Some(nd_f32.as_slice()));

        let nd_f64 =
            eval_dot_general_nd_tiled(ElementType::F64, &a_f64, &b_f64, &sh_a, &sh_b, &attrs);
        assert_eq!(nd_f64.len(), 2 * 3 * 5 * 8);
    }

    #[test]
    #[allow(clippy::similar_names)]
    fn test_eval_convolution_nd_tiled_f32_and_f64_groups_dilation_reversal() {
        let lhs_sh = Shape {
            element_type: ElementType::F32,
            dims: vec![2, 4, 4],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let rhs_sh = Shape {
            element_type: ElementType::F32,
            dims: vec![2, 2, 4],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let attrs_fg = InstructionAttrs {
            input_shapes: vec![lhs_sh.clone(), rhs_sh.clone()],
            pad_edge_low: vec![1],
            pad_edge_high: vec![1],
            lhs_dilation: vec![2],
            rhs_dilation: vec![2],
            window_strides: vec![1],
            feature_group_count: 2,
            batch_group_count: 1,
            conv_dim_numbers: Some([0, 2, 1, 2, 0, 2]),
            conv_input_spatial_dims: vec![1],
            conv_kernel_spatial_dims: vec![0],
            conv_output_spatial_dims: vec![1],
            ..InstructionAttrs::default()
        };
        let v0: Vec<f64> = (0..32).map(|i| f64::from(i) * 0.25).collect();
        let v1: Vec<f64> = (0..16).map(|i| f64::from(i + 1) * 0.5).collect();
        let out_f32 =
            eval_convolution_nd_tiled(ElementType::F32, &v0, &v1, &lhs_sh, &rhs_sh, &attrs_fg);
        let out_f64 =
            eval_convolution_nd_tiled(ElementType::F64, &v0, &v1, &lhs_sh, &rhs_sh, &attrs_fg);
        let u32_vals = ElementType::F32.unpack_to_f64_vec(&out_f32);
        let u64_vals = ElementType::F64.unpack_to_f64_vec(&out_f64);
        assert_eq!(u32_vals.len(), u64_vals.len());
        for (a, b) in u32_vals.iter().zip(u64_vals.iter()) {
            assert!((a - b).abs() < 1e-4);
        }

        let rhs_bg_sh = Shape {
            element_type: ElementType::F32,
            dims: vec![2, 4, 2],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let attrs_bg = InstructionAttrs {
            input_shapes: vec![lhs_sh.clone(), rhs_bg_sh.clone()],
            output_shape: Some(Shape {
                element_type: ElementType::F32,
                dims: vec![1, 3, 2],
                dynamic_dims: vec![false; 3],
                layout: MemoryLayout::default_tpu_tiled(3),
            }),
            feature_group_count: 1,
            batch_group_count: 2,
            ..InstructionAttrs::default()
        };
        let out_bg_f32 =
            eval_convolution_nd_tiled(ElementType::F32, &v0, &v1, &lhs_sh, &rhs_bg_sh, &attrs_bg);
        let out_bg_f64 =
            eval_convolution_nd_tiled(ElementType::F64, &v0, &v1, &lhs_sh, &rhs_bg_sh, &attrs_bg);
        assert_eq!(out_bg_f32.len() * 2, out_bg_f64.len());

        // Exercise out_co >= c_out when c_out (1) < groups (2)
        let rhs_c1 = Shape {
            element_type: ElementType::F32,
            dims: vec![2, 2, 1],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let attrs_c1 = InstructionAttrs {
            input_shapes: vec![lhs_sh.clone(), rhs_c1.clone()],
            feature_group_count: 2,
            batch_group_count: 1,
            ..InstructionAttrs::default()
        };
        let _ = eval_convolution_nd_tiled(ElementType::F32, &v0, &v1, &lhs_sh, &rhs_c1, &attrs_c1);
        let _ = eval_convolution_nd_tiled(ElementType::F64, &v0, &v1, &lhs_sh, &rhs_c1, &attrs_c1);
    }
}
