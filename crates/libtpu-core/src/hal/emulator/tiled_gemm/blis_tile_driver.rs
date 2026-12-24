//! Cache-blocked 2D byte transpose and `F32` GotoBLAS/BLIS batched tiled GEMM driver.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Transposes a row-major `rows x cols` matrix with fixed `elem_bytes` (`1`, `2`, `4`, or `8` B/elem).
///
/// Writes into a newly allocated (or recycled large-HBM-slab) `cols x rows` byte buffer using
/// `32 x 32` L1-cache-blocked tiles and [`global_gemm_worker_pool`] parallelism.
///
/// # Arguments
///
/// * `src` - Source little-endian byte slice (`src.len() >= rows * cols * elem_bytes`).
/// * `rows` - Source row count.
/// * `cols` - Source column count.
/// * `elem_bytes` - Element width in bytes (`1`, `2`, `4`, or `8`).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn transpose_2d_fixed_elem_bytes(
    src: &[u8],
    rows: usize,
    cols: usize,
    elem_bytes: usize,
) -> Option<Vec<u8>> {
    const TILE: usize = 32;
    if !matches!(elem_bytes, 1 | 2 | 4 | 8) {
        return None;
    }
    let elems = rows.checked_mul(cols)?;
    let byte_total = elems.checked_mul(elem_bytes)?;
    if src.len() < byte_total {
        return None;
    }
    if elems == 0 {
        return Some(Vec::new());
    }
    let mut out = take_uninit_large_hbm_slab_capacity(byte_total);
    let out_addr = out.as_mut_ptr() as usize;
    let src_addr = src.as_ptr() as usize;
    let dst_row_tiles = cols.div_ceil(TILE);
    let transpose_tile_rows = |tile_start: usize, tile_cnt: usize| {
        let c_tile_end = (tile_start + tile_cnt).min(dst_row_tiles);
        for ct in tile_start..c_tile_end {
            let c0 = ct * TILE;
            let c_end = (c0 + TILE).min(cols);
            let mut r0 = 0_usize;
            while r0 < rows {
                let r_end = (r0 + TILE).min(rows);
                match elem_bytes {
                    1 => {
                        for r in r0..r_end {
                            let s_base = r * cols;
                            for c in c0..c_end {
                                // SAFETY: `s_base + c < elems` and `c * rows + r < elems`; each worker owns disjoint `c`.
                                unsafe {
                                    let v = *(src_addr as *const u8).add(s_base + c);
                                    *(out_addr as *mut u8).add(c * rows + r) = v;
                                }
                            }
                        }
                    }
                    2 => {
                        for r in r0..r_end {
                            let s_base = r * cols;
                            for c in c0..c_end {
                                // SAFETY: `2`-byte unaligned read/write within `[0 .. byte_total)`, disjoint `c` per worker.
                                unsafe {
                                    let v =
                                        (src_addr as *const u16).add(s_base + c).read_unaligned();
                                    (out_addr as *mut u16).add(c * rows + r).write_unaligned(v);
                                }
                            }
                        }
                    }
                    4 => {
                        for r in r0..r_end {
                            let s_base = r * cols;
                            for c in c0..c_end {
                                // SAFETY: `4`-byte unaligned read/write within `[0 .. byte_total)`, disjoint `c` per worker.
                                unsafe {
                                    let v =
                                        (src_addr as *const u32).add(s_base + c).read_unaligned();
                                    (out_addr as *mut u32).add(c * rows + r).write_unaligned(v);
                                }
                            }
                        }
                    }
                    _ => {
                        for r in r0..r_end {
                            let s_base = r * cols;
                            for c in c0..c_end {
                                // SAFETY: `8`-byte unaligned read/write within `[0 .. byte_total)`, disjoint `c` per worker.
                                unsafe {
                                    let v =
                                        (src_addr as *const u64).add(s_base + c).read_unaligned();
                                    (out_addr as *mut u64).add(c * rows + r).write_unaligned(v);
                                }
                            }
                        }
                    }
                }
                r0 += TILE;
            }
        }
    };
    if elems >= 65_536 && dst_row_tiles >= 2 {
        active_gemm_worker_pool().execute_parallel_items(dst_row_tiles, 1, transpose_tile_rows);
    } else {
        transpose_tile_rows(0, dst_row_tiles);
    }
    // SAFETY: Every element `[0 .. elems)` (`byte_total` bytes) was written across `0..dst_row_tiles`.
    unsafe {
        out.set_len(byte_total);
    }
    Some(out)
}

/// Packs native `f32` accumulation results directly into raw little-endian tensor bytes.
///
/// Handles `F32` and IEEE-754 round-to-nearest-even `BF16` natively (parallelizing large outputs
/// across [`global_gemm_worker_pool`]) and delegates remaining types to [`ElementType::pack_from_f64_slice`].
///
/// # Arguments
///
/// * `elem_type` - Destination [`ElementType`].
/// * `values` - Slice of native `f32` output elements.
#[must_use]
pub fn pack_f32_to_bytes(elem_type: ElementType, values: &[f32]) -> Vec<u8> {
    match elem_type {
        ElementType::F32 => bytemuck::cast_slice::<f32, u8>(values).to_vec(),
        ElementType::Bf16 => {
            let isa = SimdIsaLevel::detect_host();
            let out_total = values.len().saturating_mul(2);
            if values.len() >= 32_768 {
                let mut out = take_uninit_large_hbm_slab_capacity(out_total);
                let out_addr = out.as_mut_ptr() as usize;
                active_gemm_worker_pool().execute_parallel_items(
                    values.len(),
                    32_768,
                    |start, len| {
                        let src_sub = values.get(start..start + len).unwrap_or(&[]);
                        let byte_start = start * 2;
                        let byte_len = src_sub.len() * 2;
                        // SAFETY: `src_sub` is a sub-slice `[start .. start + src_sub.len())` of
                        // `values`, and `out` has capacity `>= values.len() * 2`, so each shard
                        // writes to a strictly disjoint `[start * 2 .. (start + src_sub.len()) * 2)`
                        // sub-slice of `out`.
                        let dst_sub = unsafe {
                            std::slice::from_raw_parts_mut(
                                (out_addr as *mut u8).add(byte_start),
                                byte_len,
                            )
                        };
                        quantize_f32_slice_to_bf16_bytes_with_isa(src_sub, dst_sub, isa);
                    },
                );
                // SAFETY: Every byte in `[0 .. out_total)` was written across disjoint worker shards.
                unsafe {
                    out.set_len(out_total);
                }
                out
            } else {
                let mut out = vec![0_u8; out_total];
                quantize_f32_slice_to_bf16_bytes_with_isa(values, &mut out, isa);
                out
            }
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
    for (&dim, stride_slot) in dims.iter().rev().zip(strides.iter_mut().rev()) {
        *stride_slot = running;
        running = running.saturating_mul(dim.max(1));
    }
    strides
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
pub(super) fn compute_gemm_rows_f64(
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
                    let lhs_k_slice = lhs.get(lhs_off..lhs_off + k_len).unwrap_or(&[]);
                    let out_tile = out_slice
                        .get_mut(out_off..out_off + n_len)
                        .unwrap_or(&mut []);
                    for (ki, &a_val) in lhs_k_slice.iter().enumerate() {
                        let rhs_off = rhs_batch_base + (k0 + ki) * n + n0;
                        let rhs_tile = rhs.get(rhs_off..rhs_off + n_len).unwrap_or(&[]);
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
/// Uses GotoBLAS/BLIS panel packing, [`SimdIsaLevel`] register-blocked FMA micro-kernels, and
/// partitions rows across the persistent [`GemmWorkerPool`] when `batch * m * n * k >= 65_536`.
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
    batched_tiled_gemm_f32_with_isa(lhs, rhs, batch, m, k, n, None)
}

/// Computes batched `f32` matrix multiplication `C[b, m, n] = sum_k A[b, m, k] * B[b, k, n]`
/// with an optional deterministic [`SimdIsaLevel`] override.
///
/// # Arguments
///
/// * `lhs` - Contiguous `[batch, m, k]` `f32` slice (zero-padded if shorter than `batch * m * k`).
/// * `rhs` - Contiguous `[batch, k, n]` `f32` slice (zero-padded if shorter than `batch * k * n`).
/// * `batch` - Number of independent batch matrices.
/// * `m` - Number of LHS rows per batch matrix.
/// * `k` - Contracting inner dimension.
/// * `n` - Number of RHS columns per batch matrix.
/// * `isa_override` - Optional [`SimdIsaLevel`] override (`None` selects [`SimdIsaLevel::detect_host`]).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn batched_tiled_gemm_f32_with_isa(
    lhs: &[f32],
    rhs: &[f32],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    isa_override: Option<SimdIsaLevel>,
) -> Vec<f32> {
    let isa = SimdIsaLevel::detect_with_override(isa_override);
    let out_len = batch.saturating_mul(m).saturating_mul(n);
    let mut out = vec![0.0_f32; out_len];
    if out_len == 0 || k == 0 {
        return out;
    }

    let req_lhs = batch.saturating_mul(m).saturating_mul(k);
    let lhs_buf: Cow<'_, [f32]> = lhs.get(..req_lhs).map_or_else(
        || {
            let mut padded = vec![0.0_f32; req_lhs];
            padded
                .get_mut(..lhs.len())
                .into_iter()
                .for_each(|sub| sub.copy_from_slice(lhs));
            Cow::Owned(padded)
        },
        Cow::Borrowed,
    );
    let req_rhs = batch.saturating_mul(k).saturating_mul(n);
    let rhs_buf: Cow<'_, [f32]> = rhs.get(..req_rhs).map_or_else(
        || {
            let mut padded = vec![0.0_f32; req_rhs];
            padded
                .get_mut(..rhs.len())
                .into_iter()
                .for_each(|sub| sub.copy_from_slice(rhs));
            Cow::Owned(padded)
        },
        Cow::Borrowed,
    );

    let total_rows = batch.saturating_mul(m);
    let total_work = out_len.saturating_mul(k);
    let pool = active_gemm_worker_pool();
    if total_work >= effective_gemm_parallel_threshold() && total_rows >= 2 {
        let (mr, _nr) = isa.microkernel_tile_mr_nr();
        let max_shards = (total_work / 2_097_152)
            .clamp(2, pool.worker_count() + 1)
            .min(total_rows);
        let raw_rps = total_rows.div_ceil(max_shards);
        let rows_per_shard = (raw_rps.div_ceil(mr) * mr).min(total_rows).max(1);
        let active_shards = total_rows.div_ceil(rows_per_shard);

        if batch == 1 && active_shards >= 2 {
            return batched_strided_gemm_bytes_with_precision(
                ElementType::F32,
                bytemuck::cast_slice(&lhs_buf),
                bytemuck::cast_slice(&rhs_buf),
                1,
                m,
                k,
                n,
                [m.saturating_mul(k), k, 1],
                [k.saturating_mul(n), n, 1],
                PrecisionMode::HighestF32,
                Some(isa),
            );
        }

        let desc = GemmWorkDescriptor {
            kind: GemmWorkKind::PackedF32,
            in_elem_type_raw: ElementType::F32.as_raw(),
            isa,
            round_f32_to_bf16: false,
            lhs_addr: lhs_buf.as_ptr() as usize,
            lhs_len: lhs_buf.len(),
            rhs_addr: rhs_buf.as_ptr() as usize,
            rhs_len: rhs_buf.len(),
            out_addr: out.as_mut_ptr() as usize,
            m,
            k,
            n,
            jc_offset: 0,
            nc_strip_len: 0,
            lhs_batch_stride: m * k,
            lhs_row_stride: k,
            lhs_col_stride: 1,
            rhs_batch_stride: k * n,
            rhs_row_stride: n,
            rhs_col_stride: 1,
            total_rows,
            rows_per_shard,
            shard_count: active_shards,
            callback_fn: None,
        };
        pool.dispatch_descriptor(desc);
    } else {
        compute_packed_gemm_rows_f32(&lhs_buf, &rhs_buf, m, k, n, 0, isa, &mut out);
    }
    out
}

/// Computes batched `f32` matrix multiplication honoring XLA-TPU [`PrecisionMode`] rounding semantics:
///
/// - [`PrecisionMode::DefaultBf16`]: rounds `F32` inputs to IEEE-754 RNE `BF16` prior to `F32` accumulation.
/// - [`PrecisionMode::HighBf16ThreePass`]: decomposes `F32` inputs into `hi_bf16 + lo_bf16` and sums
///   `GEMM(A_hi, B_hi) + GEMM(A_hi, B_lo) + GEMM(A_lo, B_hi)` in `F32`.
/// - [`PrecisionMode::HighestF32`]: full IEEE-754 `F32` FMA accumulation.
/// - [`PrecisionMode::ExactF64`]: full IEEE-754 `F64` accumulation narrowed back to `F32`.
///
/// # Arguments
///
/// * `lhs` - Contiguous `[batch, m, k]` `f32` slice.
/// * `rhs` - Contiguous `[batch, k, n]` `f32` slice.
/// * `batch` - Number of independent batch matrices.
/// * `m` - Number of LHS rows per batch matrix.
/// * `k` - Contracting inner dimension.
/// * `n` - Number of RHS columns per batch matrix.
/// * `precision_mode` - Requested XLA-TPU [`PrecisionMode`].
/// * `isa_override` - Optional [`SimdIsaLevel`] override (`None` selects [`SimdIsaLevel::detect_host`]).
#[must_use]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_lines)]
pub fn batched_tiled_gemm_f32_with_precision(
    lhs: &[f32],
    rhs: &[f32],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    precision_mode: PrecisionMode,
    isa_override: Option<SimdIsaLevel>,
) -> Vec<f32> {
    let lhs_needed = batch.saturating_mul(m).saturating_mul(k);
    let rhs_needed = batch.saturating_mul(k).saturating_mul(n);
    let total_work = batch.saturating_mul(m).saturating_mul(n).saturating_mul(k);
    match precision_mode {
        PrecisionMode::HighestF32 => {
            if total_work >= effective_gemm_parallel_threshold()
                && lhs.len() >= lhs_needed
                && rhs.len() >= rhs_needed
            {
                return batched_strided_gemm_bytes_with_precision(
                    ElementType::F32,
                    bytemuck::cast_slice(lhs),
                    bytemuck::cast_slice(rhs),
                    batch,
                    m,
                    k,
                    n,
                    [m.saturating_mul(k), k, 1],
                    [k.saturating_mul(n), n, 1],
                    PrecisionMode::HighestF32,
                    isa_override,
                );
            }
            batched_tiled_gemm_f32_with_isa(lhs, rhs, batch, m, k, n, isa_override)
        }
        PrecisionMode::DefaultBf16 => {
            if k <= 1 {
                return batched_tiled_gemm_f32_with_isa(lhs, rhs, batch, m, k, n, isa_override);
            }
            if lhs.len() >= lhs_needed && rhs.len() >= rhs_needed {
                return batched_strided_gemm_bytes_with_precision(
                    ElementType::F32,
                    bytemuck::cast_slice(lhs),
                    bytemuck::cast_slice(rhs),
                    batch,
                    m,
                    k,
                    n,
                    [m.saturating_mul(k), k, 1],
                    [k.saturating_mul(n), n, 1],
                    PrecisionMode::DefaultBf16,
                    isa_override,
                );
            }
            let lhs_bf16: Vec<f32> = lhs.iter().copied().map(round_f32_to_bf16_rne).collect();
            let rhs_bf16: Vec<f32> = rhs.iter().copied().map(round_f32_to_bf16_rne).collect();
            batched_tiled_gemm_f32_with_isa(&lhs_bf16, &rhs_bf16, batch, m, k, n, isa_override)
        }
        PrecisionMode::HighBf16ThreePass => {
            let mut a_hi = Vec::with_capacity(lhs.len());
            let mut a_lo = Vec::with_capacity(lhs.len());
            for &v in lhs {
                let (hi, lo) = split_f32_to_bf16_hi_lo(v);
                a_hi.push(hi);
                a_lo.push(lo);
            }
            let mut b_hi = Vec::with_capacity(rhs.len());
            let mut b_lo = Vec::with_capacity(rhs.len());
            for &v in rhs {
                let (hi, lo) = split_f32_to_bf16_hi_lo(v);
                b_hi.push(hi);
                b_lo.push(lo);
            }
            let mut acc =
                batched_tiled_gemm_f32_with_isa(&a_hi, &b_hi, batch, m, k, n, isa_override);
            let hl = batched_tiled_gemm_f32_with_isa(&a_hi, &b_lo, batch, m, k, n, isa_override);
            let lh = batched_tiled_gemm_f32_with_isa(&a_lo, &b_hi, batch, m, k, n, isa_override);
            for ((dst, &v_hl), &v_lh) in acc.iter_mut().zip(&hl).zip(&lh) {
                *dst = (*dst + v_hl) + v_lh;
            }
            acc
        }
        PrecisionMode::ExactF64 => {
            let lhs_f64: Vec<f64> = lhs.iter().copied().map(f64::from).collect();
            let rhs_f64: Vec<f64> = rhs.iter().copied().map(f64::from).collect();
            #[allow(clippy::cast_possible_truncation)]
            batched_tiled_gemm_f64(&lhs_f64, &rhs_f64, batch, m, k, n)
                .into_iter()
                .map(|v| v as f32)
                .collect()
        }
    }
}

/// Streams a strided `[batch, m, k] x [batch, k, n]` GEMM directly from raw `&[u8]` HBM slices.
///
/// Unpacks `F32`, `Bf16`, `F16`, `F8E4M3Fn`, `F8E5M2`, and `S8` operands on the fly into `f32`
/// micro-panels without allocating whole-matrix unpacked or transposed intermediate vectors.
///
/// # Arguments
///
/// * `in_elem_type` - Source [`ElementType`] of `lhs_bytes` and `rhs_bytes`.
/// * `lhs_bytes` - Raw little-endian LHS tensor bytes.
/// * `rhs_bytes` - Raw little-endian RHS tensor bytes.
/// * `batch` - Batch dimension `B`.
/// * `m` - Rows per batch matrix `M`.
/// * `k` - Contracting inner dimension `K`.
/// * `n` - Columns per batch matrix `N`.
/// * `lhs_strides` - `[batch_stride, row_stride, col_stride]` of LHS in elements.
/// * `rhs_strides` - `[batch_stride, row_stride, col_stride]` of RHS in elements.
/// * `isa_override` - Optional [`SimdIsaLevel`] override.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn batched_strided_gemm_bytes_with_isa(
    in_elem_type: ElementType,
    lhs_bytes: &[u8],
    rhs_bytes: &[u8],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    lhs_strides: [usize; 3],
    rhs_strides: [usize; 3],
    isa_override: Option<SimdIsaLevel>,
) -> Vec<f32> {
    batched_strided_gemm_bytes_with_precision(
        in_elem_type,
        lhs_bytes,
        rhs_bytes,
        batch,
        m,
        k,
        n,
        lhs_strides,
        rhs_strides,
        PrecisionMode::HighestF32,
        isa_override,
    )
}

/// Streams a strided `[batch, m, k] x [batch, k, n]` GEMM directly from raw `&[u8]` HBM slices.
///
/// Honors XLA-TPU [`PrecisionMode::DefaultBf16`] in-stream `F32 -> BF16` RNE rounding and shared
/// L3 `B`-strip parallel packing.
///
/// # Arguments
///
/// * `in_elem_type` - Source [`ElementType`] of `lhs_bytes` and `rhs_bytes`.
/// * `lhs_bytes` - Raw little-endian LHS tensor bytes.
/// * `rhs_bytes` - Raw little-endian RHS tensor bytes.
/// * `batch` - Batch dimension `B`.
/// * `m` - Rows per batch matrix `M`.
/// * `k` - Contracting inner dimension `K`.
/// * `n` - Columns per batch matrix `N`.
/// * `lhs_strides` - `[batch_stride, row_stride, col_stride]` of LHS in elements.
/// * `rhs_strides` - `[batch_stride, row_stride, col_stride]` of RHS in elements.
/// * `precision_mode` - Contraction [`PrecisionMode`] (`DefaultBf16` rounds `F32` inputs in-stream).
/// * `isa_override` - Optional [`SimdIsaLevel`] override.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn batched_strided_gemm_bytes_with_precision(
    in_elem_type: ElementType,
    lhs_bytes: &[u8],
    rhs_bytes: &[u8],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    lhs_strides: [usize; 3],
    rhs_strides: [usize; 3],
    precision_mode: PrecisionMode,
    isa_override: Option<SimdIsaLevel>,
) -> Vec<f32> {
    let out_len = batch.saturating_mul(m).saturating_mul(n);
    let mut out = vec![0.0_f32; out_len];
    batched_strided_gemm_bytes_into_f32(
        in_elem_type,
        lhs_bytes,
        rhs_bytes,
        batch,
        m,
        k,
        n,
        lhs_strides,
        rhs_strides,
        precision_mode,
        isa_override,
        &mut out,
    );
    out
}

/// Decodes a single `BF16`, `F8E4M3FN`, or `F8E5M2` element at `elem_idx` in `raw` into raw `bf16` (`u16`) bits.
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`] (`Bf16`, `F8E4M3Fn`, or `F8E5M2`).
/// * `raw` - Raw little-endian byte slice.
/// * `elem_idx` - Zero-based logical element index.
#[inline]
pub(super) fn decode_raw_elem_to_bf16_bits(
    elem_type: ElementType,
    raw: &[u8],
    elem_idx: usize,
) -> u16 {
    match elem_type {
        ElementType::Bf16 => {
            let off = elem_idx * 2;
            raw.get(off..)
                .and_then(|s| s.first_chunk::<2>())
                .copied()
                .map_or(0_u16, u16::from_le_bytes)
        }
        ElementType::F32 => {
            let off = elem_idx * 4;
            let val = raw
                .get(off..)
                .and_then(|s| s.first_chunk::<4>())
                .copied()
                .map_or(0.0_f32, f32::from_le_bytes);
            (round_f32_to_bf16_rne(val).to_bits() >> 16) as u16
        }
        ElementType::F16 => {
            let off = elem_idx * 2;
            let val = raw
                .get(off..)
                .and_then(|s| s.first_chunk::<2>())
                .copied()
                .map_or(0.0_f32, |b| {
                    half::f16::from_bits(u16::from_le_bytes(b)).to_f32()
                });
            (round_f32_to_bf16_rne(val).to_bits() >> 16) as u16
        }
        ElementType::F8E4M3Fn => raw
            .get(elem_idx)
            .and_then(|&b| f8e4m3fn_to_bf16_u16_lut().get(usize::from(b)).copied())
            .unwrap_or(0_u16),
        _ => raw
            .get(elem_idx)
            .and_then(|&b| f8e5m2_to_bf16_u16_lut().get(usize::from(b)).copied())
            .unwrap_or(0_u16),
    }
}

/// Packs an `mc_len x kc_len` LHS block (`Bf16`, `F8E4M3Fn`,
///
/// or `F8E5M2`) directly into a caller-owned `[ceil(mc_len / mr_width), ceil(kc_len / 2), mr_width]` `bf16x2` (`u32`) slice.
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`] (`Bf16`, `F8E4M3Fn`, or `F8E5M2`).
/// * `raw` - Raw little-endian LHS tensor bytes.
/// * `base_elem` - Starting element offset in `raw`.
/// * `row_stride` - Element stride between `M` rows.
/// * `col_stride` - Element stride between `K` columns.
/// * `mc_len` - Valid row count in this `MC` block.
/// * `kc_len` - Contracting `K` depth in this `KC` block.
/// * `mr_width` - Micro-panel row width (`12` or `16`).
/// * `isa` - Selected [`SimdIsaLevel`] for `FP8 -> BF16` vector table unpacking.
/// * `dst_slice` - Destination `bf16x2` (`u32`) slice of length `>= mc_len.div_ceil(mr_width) * kc_len.div_ceil(2) * mr_width`.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_lines)]
pub(super) fn pack_panel_a_bf16_pairs_mr_into_slice(
    elem_type: ElementType,
    raw: &[u8],
    base_elem: usize,
    row_stride: usize,
    col_stride: usize,
    mc_len: usize,
    kc_len: usize,
    mr_width: usize,
    isa: SimdIsaLevel,
    dst_slice: &mut [u32],
) {
    let m_panels = mc_len.div_ceil(mr_width);
    let kc_clamped = kc_len.min(GEMM_KC);
    let kc_pairs = kc_clamped.div_ceil(2);
    let panel_words = kc_pairs * mr_width;
    if panel_words == 0 {
        return;
    }
    let mut row_pairs = [0_u32; GEMM_KC / 2];
    let mut row_u16 = [0_u16; GEMM_KC];
    for (p, panel_dst) in dst_slice
        .chunks_exact_mut(panel_words)
        .take(m_panels)
        .enumerate()
    {
        let r_base = p * mr_width;
        let r_valid = (mc_len - r_base).min(mr_width);
        if r_valid < mr_width {
            panel_dst.fill(0_u32);
        }
        for r in 0..r_valid {
            let r_elem = base_elem + (r_base + r) * row_stride;
            if col_stride == 1 && elem_type == ElementType::Bf16 {
                let even_k = kc_clamped & !1_usize;
                let pair_cnt = even_k / 2;
                let b_off = r_elem * 2;
                if let (Some(src_b), Some(dst_p)) = (
                    raw.get(b_off..b_off + kc_clamped * 2),
                    row_pairs.get_mut(..pair_cnt),
                ) {
                    let even_b = src_b.get(..even_k * 2).unwrap_or(&[]);
                    bytemuck::cast_slice_mut::<u32, u8>(dst_p).copy_from_slice(even_b);
                    if (kc_clamped & 1) != 0 {
                        let &[lo_b, hi_b] = src_b
                            .get(even_k * 2..even_k * 2 + 2)
                            .and_then(|s| s.first_chunk::<2>())
                            .unwrap_or(&[0_u8; 2]);
                        let tail_val = u32::from(u16::from_le_bytes([lo_b, hi_b]));
                        row_pairs
                            .get_mut(pair_cnt)
                            .into_iter()
                            .for_each(|tail_p| *tail_p = tail_val);
                    }
                    for (dst_step, &packed_pair) in panel_dst
                        .chunks_exact_mut(mr_width)
                        .zip(row_pairs.iter().take(kc_pairs))
                    {
                        dst_step
                            .get_mut(r)
                            .into_iter()
                            .for_each(|slot32| *slot32 = packed_pair);
                    }
                    continue;
                }
            }
            row_u16
                .get_mut(..kc_pairs * 2)
                .into_iter()
                .for_each(|s| s.fill(0_u16));
            if col_stride == 1
                && matches!(elem_type, ElementType::F8E4M3Fn | ElementType::F8E5M2)
                && let (Some(src_b), Some(dst_sub)) = (
                    raw.get(r_elem..r_elem + kc_clamped),
                    row_u16.get_mut(..kc_clamped),
                )
            {
                unpack_fp8_to_bf16_u16_with_isa(
                    src_b,
                    elem_type == ElementType::F8E5M2,
                    dst_sub,
                    isa,
                );
            } else {
                for (ki, slot16) in row_u16.iter_mut().take(kc_clamped).enumerate() {
                    *slot16 =
                        decode_raw_elem_to_bf16_bits(elem_type, raw, r_elem + ki * col_stride);
                }
            }
            for (pair_chunk, dst_step) in row_u16
                .chunks_exact(2)
                .take(kc_pairs)
                .zip(panel_dst.chunks_exact_mut(mr_width))
            {
                let &[lo16, hi16] = pair_chunk.first_chunk::<2>().unwrap_or(&[0_u16; 2]);
                let packed_pair = u32::from(lo16) | (u32::from(hi16) << 16);
                dst_step
                    .get_mut(r)
                    .into_iter()
                    .for_each(|slot32| *slot32 = packed_pair);
            }
        }
    }
}
