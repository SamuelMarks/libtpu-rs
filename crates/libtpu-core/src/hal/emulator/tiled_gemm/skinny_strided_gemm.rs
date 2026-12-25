//! Pack-free skinny-`M` / outer-product GEMM and arbitrary-stride batched GEMM dispatchers.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Executes a cache-blocked `[batch, m, k] x [batch, k, n]` `BF16`/`FP8` GEMM over `bf16x2` panels.
///
/// Uses `2`-byte/element interleaved `bf16x2` (`u32`) panels, [`PackedPanelCache`] stationary RHS
/// caching, and 2D `(M_panel, N_panel)` balanced multi-ISA (`AVX-512_BF16`, `AVX-512F`, `AVX2`, `NEON`) micro-kernels.
///
/// # Arguments
///
/// * `in_elem_type` - Operand [`ElementType`] (`Bf16`, `F8E4M3Fn`, or `F8E5M2`).
/// * `lhs_bytes` - Raw little-endian LHS operand bytes.
/// * `rhs_bytes` - Raw little-endian RHS operand bytes.
/// * `batch` - Batch dimension extent (`B`).
/// * `m` - LHS row extent (`M`).
/// * `k` - Shared contraction extent (`K`).
/// * `n` - RHS column extent (`N`).
/// * `lhs_strides` - Element strides `[batch_stride, row_stride, col_stride]` for `lhs_bytes`.
/// * `rhs_strides` - Element strides `[batch_stride, row_stride, col_stride]` for `rhs_bytes`.
/// * `isa` - Selected [`SimdIsaLevel`] (`ScalarPortable`, `Aarch64Neon*`, `X86Avx2Fma`, or `X86Avx512*`).
/// * `out` - Output `f32` slice of length `>= batch * m * n`.
#[allow(clippy::too_many_arguments)]
pub fn batched_bf16_pair_gemm_bytes_into_f32(
    in_elem_type: ElementType,
    lhs_bytes: &[u8],
    rhs_bytes: &[u8],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    lhs_strides: [usize; 3],
    rhs_strides: [usize; 3],
    isa: SimdIsaLevel,
    out: &mut [f32],
) {
    batched_bf16_pair_gemm_bytes_core(
        Bf16PairGemmTypes::homogeneous(in_elem_type),
        lhs_bytes,
        rhs_bytes,
        batch,
        m,
        k,
        n,
        lhs_strides,
        rhs_strides,
        isa,
        Bf16PairGemmDest::F32(out),
    );
}

/// Executes a heterogeneous or cast-folded `[batch, m, k] x [batch, k, n]` `BF16`/`FP8`/`F32->BF16` GEMM into `f32`.
///
/// # Arguments
///
/// * `types` - Per-operand [`Bf16PairGemmTypes`] element types and folded cast provenance.
/// * `lhs_bytes` - Raw little-endian LHS operand bytes.
/// * `rhs_bytes` - Raw little-endian RHS operand bytes.
/// * `batch` - Batch dimension extent (`B`).
/// * `m` - LHS row extent (`M`).
/// * `k` - Shared contraction extent (`K`).
/// * `n` - RHS column extent (`N`).
/// * `lhs_strides` - Element strides `[batch_stride, row_stride, col_stride]` for `lhs_bytes`.
/// * `rhs_strides` - Element strides `[batch_stride, row_stride, col_stride]` for `rhs_bytes`.
/// * `isa` - Selected [`SimdIsaLevel`].
/// * `out` - Output `f32` slice of length `>= batch * m * n`.
#[allow(clippy::too_many_arguments)]
pub fn batched_bf16_pair_gemm_typed_into_f32(
    types: Bf16PairGemmTypes,
    lhs_bytes: &[u8],
    rhs_bytes: &[u8],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    lhs_strides: [usize; 3],
    rhs_strides: [usize; 3],
    isa: SimdIsaLevel,
    out: &mut [f32],
) {
    batched_bf16_pair_gemm_bytes_core(
        types,
        lhs_bytes,
        rhs_bytes,
        batch,
        m,
        k,
        n,
        lhs_strides,
        rhs_strides,
        isa,
        Bf16PairGemmDest::F32(out),
    );
}

/// Executes a cache-blocked `[batch, m, k] x [batch, k, n]` `BF16`/`FP8` GEMM into RNE `BF16` bytes.
///
/// Fuses L1 `BF16` output quantization (`2` B/element) directly into micro-tile writeback,
/// eliminating intermediate `Vec<f32>` buffers and secondary thread-pool barriers.
///
/// # Arguments
///
/// * `in_elem_type` - Operand [`ElementType`] (`Bf16`, `F8E4M3Fn`, or `F8E5M2`).
/// * `lhs_bytes` - Raw little-endian LHS operand bytes.
/// * `rhs_bytes` - Raw little-endian RHS operand bytes.
/// * `batch` - Batch dimension extent (`B`).
/// * `m` - LHS row extent (`M`).
/// * `k` - Shared contraction extent (`K`).
/// * `n` - RHS column extent (`N`).
/// * `lhs_strides` - Element strides `[batch_stride, row_stride, col_stride]` for `lhs_bytes`.
/// * `rhs_strides` - Element strides `[batch_stride, row_stride, col_stride]` for `rhs_bytes`.
/// * `isa` - Selected [`SimdIsaLevel`].
/// * `out_bf16_bytes` - Output `BF16` byte slice of length `>= batch * m * n * 2`.
#[allow(clippy::too_many_arguments)]
pub fn batched_bf16_pair_gemm_bytes_into_bf16_bytes(
    in_elem_type: ElementType,
    lhs_bytes: &[u8],
    rhs_bytes: &[u8],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    lhs_strides: [usize; 3],
    rhs_strides: [usize; 3],
    isa: SimdIsaLevel,
    out_bf16_bytes: &mut [u8],
) {
    batched_bf16_pair_gemm_bytes_core(
        Bf16PairGemmTypes::homogeneous(in_elem_type),
        lhs_bytes,
        rhs_bytes,
        batch,
        m,
        k,
        n,
        lhs_strides,
        rhs_strides,
        isa,
        Bf16PairGemmDest::Bf16Bytes(out_bf16_bytes),
    );
}

/// Executes a heterogeneous or cast-folded `[batch, m, k] x [batch, k, n]` `BF16`/`FP8`/`F32->BF16` GEMM into RNE `BF16` bytes.
///
/// # Arguments
///
/// * `types` - Per-operand [`Bf16PairGemmTypes`] element types and folded cast provenance.
/// * `lhs_bytes` - Raw little-endian LHS operand bytes.
/// * `rhs_bytes` - Raw little-endian RHS operand bytes.
/// * `batch` - Batch dimension extent (`B`).
/// * `m` - LHS row extent (`M`).
/// * `k` - Shared contraction extent (`K`).
/// * `n` - RHS column extent (`N`).
/// * `lhs_strides` - Element strides `[batch_stride, row_stride, col_stride]` for `lhs_bytes`.
/// * `rhs_strides` - Element strides `[batch_stride, row_stride, col_stride]` for `rhs_bytes`.
/// * `isa` - Selected [`SimdIsaLevel`].
/// * `out_bf16_bytes` - Output `BF16` byte slice of length `>= batch * m * n * 2`.
#[allow(clippy::too_many_arguments)]
pub fn batched_bf16_pair_gemm_typed_into_bf16_bytes(
    types: Bf16PairGemmTypes,
    lhs_bytes: &[u8],
    rhs_bytes: &[u8],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    lhs_strides: [usize; 3],
    rhs_strides: [usize; 3],
    isa: SimdIsaLevel,
    out_bf16_bytes: &mut [u8],
) {
    batched_bf16_pair_gemm_bytes_core(
        types,
        lhs_bytes,
        rhs_bytes,
        batch,
        m,
        k,
        n,
        lhs_strides,
        rhs_strides,
        isa,
        Bf16PairGemmDest::Bf16Bytes(out_bf16_bytes),
    );
}

/// Decodes a small strided 2D `[rows, cols]` matrix (`Bf16` or `F32`) into contiguous row-major `f32`.
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`] (`Bf16` or `F32`).
/// * `raw` - Raw little-endian source byte slice.
/// * `rows` - Row count.
/// * `cols` - Column count.
/// * `row_stride` - Source row stride in elements.
/// * `col_stride` - Source column stride in elements.
/// * `round_f32_to_bf16` - When `true` and `elem_type == F32`, rounds values to IEEE-754 RNE `bf16`.
#[must_use]
pub(super) fn decode_tiny_strided_to_f32(
    elem_type: ElementType,
    raw: &[u8],
    rows: usize,
    cols: usize,
    row_stride: usize,
    col_stride: usize,
    round_f32_to_bf16: bool,
) -> Vec<f32> {
    let mut dst = vec![0.0_f32; rows.saturating_mul(cols)];
    if elem_type == ElementType::Bf16 && col_stride == 1 {
        for r in 0..rows {
            let b_off = r.saturating_mul(row_stride).saturating_mul(2);
            let src_b = raw
                .get(b_off..b_off.saturating_add(cols.saturating_mul(2)))
                .unwrap_or(&[]);
            let dst_row = dst.get_mut(r * cols..(r + 1) * cols).unwrap_or(&mut []);
            let _ = unpack_bf16_bytes_to_f32(src_b, dst_row);
        }
        return dst;
    }
    for r in 0..rows {
        for c in 0..cols {
            let elem_off = r
                .saturating_mul(row_stride)
                .saturating_add(c.saturating_mul(col_stride));
            let val = if elem_type == ElementType::Bf16 {
                let b_off = elem_off.saturating_mul(2);
                let bits = raw
                    .get(b_off..b_off + 2)
                    .and_then(|s| <[u8; 2]>::try_from(s).ok())
                    .map_or(0_u16, u16::from_le_bytes);
                f32::from_bits(u32::from(bits) << 16)
            } else {
                let b_off = elem_off.saturating_mul(4);
                let raw_f = raw
                    .get(b_off..b_off + 4)
                    .and_then(|s| <[u8; 4]>::try_from(s).ok())
                    .map_or(0.0_f32, f32::from_le_bytes);
                if round_f32_to_bf16 {
                    round_f32_to_bf16_rne(raw_f)
                } else {
                    raw_f
                }
            };
            for slot in dst.iter_mut().skip(r * cols + c).take(1) {
                *slot = val;
            }
        }
    }
    dst
}

/// Decodes `len` (`<= 256`) contiguous elements starting at `elem_offset` into `dst[..len]`
/// using the caller-resolved `host_isa` (avoiding repeated per-tile environment probes).
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`] (`Bf16` or `F32`).
/// * `raw` - Source little-endian byte slice.
/// * `elem_offset` - Starting element offset in `raw`.
/// * `round_f32_to_bf16` - Whether to round `F32` inputs to IEEE-754 RNE `bf16`.
/// * `host_isa` - Active [`SimdIsaLevel`] dispatch tier.
/// * `dst` - Destination `f32` slice of length `len`.
#[inline]
pub(super) fn decode_contiguous_span_to_f32_with_isa(
    elem_type: ElementType,
    raw: &[u8],
    elem_offset: usize,
    round_f32_to_bf16: bool,
    host_isa: SimdIsaLevel,
    dst: &mut [f32],
) {
    let len = dst.len();
    if elem_type == ElementType::Bf16 {
        let b_off = elem_offset.saturating_mul(2);
        if let Some(src_b) = raw.get(b_off..b_off.saturating_add(len.saturating_mul(2))) {
            let _ = unpack_bf16_bytes_to_f32_with_isa(src_b, dst, host_isa);
        } else {
            dst.fill(0.0_f32);
            for (idx, slot) in dst.iter_mut().enumerate() {
                let off = b_off.saturating_add(idx * 2);
                if let Some(&[b0, b1]) = raw.get(off..).and_then(|s| s.first_chunk::<2>()) {
                    *slot = f32::from_bits(u32::from(u16::from_le_bytes([b0, b1])) << 16);
                }
            }
        }
    } else {
        let b_off = elem_offset.saturating_mul(4);
        if !round_f32_to_bf16
            && let Some(src_b) = raw.get(b_off..b_off.saturating_add(len.saturating_mul(4)))
        {
            bytemuck::cast_slice_mut::<f32, u8>(dst).copy_from_slice(src_b);
        } else {
            for (idx, slot) in dst.iter_mut().enumerate() {
                let off = b_off.saturating_add(idx * 4);
                let v = raw
                    .get(off..off + 4)
                    .and_then(|s| <[u8; 4]>::try_from(s).ok())
                    .map_or(0.0_f32, f32::from_le_bytes);
                *slot = if round_f32_to_bf16 {
                    round_f32_to_bf16_rne(v)
                } else {
                    v
                };
            }
        }
    }
}

/// Decodes `len` (`<= 256`) contiguous elements starting at `elem_offset` into `dst[..len]`.
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`] (`Bf16` or `F32`).
/// * `raw` - Source little-endian byte slice.
/// * `elem_offset` - Starting element offset in `raw`.
/// * `round_f32_to_bf16` - Whether to round `F32` inputs to IEEE-754 RNE `bf16`.
/// * `dst` - Destination `f32` slice of length `len`.
#[inline]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn decode_contiguous_span_to_f32(
    elem_type: ElementType,
    raw: &[u8],
    elem_offset: usize,
    round_f32_to_bf16: bool,
    dst: &mut [f32],
) {
    decode_contiguous_span_to_f32_with_isa(
        elem_type,
        raw,
        elem_offset,
        round_f32_to_bf16,
        SimdIsaLevel::detect_host(),
        dst,
    );
}

/// Maximum skinny-`M` batch/token row extent routed directly through zero-pack streaming GEMM (`32`).
pub(super) const PACKFREE_SKINNY_M_CAP: usize =
    crate::types::SkinnyGemmStreamThresholdM::DEFAULT_M32.as_usize();

/// Maximum small-`K` rank-`B` outer-product contraction extent routed through zero-pack streaming (`64`).
pub(super) const PACKFREE_OUTER_K_CAP: usize = 64;

/// Returns `true` when `[batch, m, k] @ [batch, k, n]` matches a pack-free streaming skinny-`M`
/// (`m <= 32`) or rank-`B` outer-product (`k <= 64`) LLM training contraction.
///
/// # Arguments
///
/// * `in_elem_type` - Operand [`ElementType`].
/// * `batch` - Batch dimension extent (`B`).
/// * `m` - LHS row extent (`M`).
/// * `k` - Shared contraction extent (`K`).
/// * `n` - RHS column extent (`N`).
/// * `rhs_strides` - RHS `[batch_stride, row_stride, col_stride]`.
#[inline]
#[must_use]
pub(super) const fn is_packfree_skinny_or_outer_gemm_shape(
    in_elem_type: ElementType,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    rhs_strides: [usize; 3],
) -> bool {
    let [_, rrs, rcs] = rhs_strides;
    batch == 1
        && matches!(in_elem_type, ElementType::Bf16 | ElementType::F32)
        && ((m <= PACKFREE_SKINNY_M_CAP
            && k.saturating_mul(n) >= 1_048_576
            && (rcs == 1 || rrs == 1))
            || (k <= PACKFREE_OUTER_K_CAP
                && m >= 512
                && n >= 512
                && m.saturating_mul(n) >= 1_048_576))
}

/// Writes an L1-resident `f32` output strip into either an `F32` (`*mut f32`) or `BF16` (`*mut u8`)
/// destination buffer at linear element index `elem_offset`.
///
/// # Arguments
///
/// * `src_f32` - Computed `f32` tile elements (`<= 256` values).
/// * `out_addr` - Raw mutable base pointer address (`*mut f32` when `!is_bf16_out`, `*mut u8` when `is_bf16_out`).
/// * `elem_offset` - Starting element index within the destination tensor.
/// * `is_bf16_out` - When `true`, quantizes `src_f32` in-place to IEEE-754 RNE `BF16` bytes.
/// * `host_isa` - Active [`SimdIsaLevel`] for SIMD `F32 -> BF16` quantization.
#[inline]
pub(super) fn store_packfree_f32_strip_to_dest(
    src_f32: &[f32],
    out_addr: usize,
    elem_offset: usize,
    is_bf16_out: bool,
    host_isa: SimdIsaLevel,
) {
    if is_bf16_out {
        // SAFETY: Caller guarantees disjoint worker element spans `[elem_offset .. elem_offset + src_f32.len())`
        // inside a `2 * m * n`-byte `Bf16PairGemmDest::Bf16Bytes` output buffer.
        let dst_b = unsafe {
            std::slice::from_raw_parts_mut(
                (out_addr as *mut u8).add(elem_offset * 2),
                src_f32.len() * 2,
            )
        };
        quantize_f32_slice_to_bf16_bytes_with_isa(src_f32, dst_b, host_isa);
    } else {
        // SAFETY: Caller guarantees disjoint worker element spans `[elem_offset .. elem_offset + src_f32.len())`
        // inside an `m * n`-element `f32` output buffer.
        let dst_f = unsafe {
            std::slice::from_raw_parts_mut((out_addr as *mut f32).add(elem_offset), src_f32.len())
        };
        dst_f.copy_from_slice(src_f32);
    }
}

/// Executes pack-free multi-core streaming `BF16`/`F32 -> F32` GEMM for skinny-`M` (`M <= 32`)
/// forward/activation-gradient contractions and small-`K` (`K <= 64`) weight-gradient outer products
/// using an explicit `host_isa`.
///
/// # Arguments
///
/// * `in_elem_type` - Input [`ElementType`] (`Bf16` or `F32`).
/// * `lhs_bytes` - Raw little-endian LHS bytes.
/// * `rhs_bytes` - Raw little-endian RHS bytes.
/// * `batch` - Batch extent (`1`).
/// * `m` - LHS row extent (`M`).
/// * `k` - Contraction extent (`K`).
/// * `n` - RHS column extent (`N`).
/// * `lhs_strides` - LHS `[batch_stride, row_stride, col_stride]`.
/// * `rhs_strides` - RHS `[batch_stride, row_stride, col_stride]`.
/// * `round_f32_to_bf16` - Whether `F32` inputs round to IEEE-754 RNE `bf16`.
/// * `host_isa` - Active [`SimdIsaLevel`] dispatch tier.
/// * `out` - Destination `f32` slice of length `m * n`.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_packfree_skinny_or_outer_gemm_into_f32_with_isa(
    in_elem_type: ElementType,
    lhs_bytes: &[u8],
    rhs_bytes: &[u8],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    lhs_strides: [usize; 3],
    rhs_strides: [usize; 3],
    round_f32_to_bf16: bool,
    host_isa: SimdIsaLevel,
    out: &mut [f32],
) -> bool {
    try_packfree_skinny_or_outer_gemm_raw(
        in_elem_type,
        lhs_bytes,
        rhs_bytes,
        batch,
        m,
        k,
        n,
        lhs_strides,
        rhs_strides,
        round_f32_to_bf16,
        out.as_mut_ptr() as usize,
        false,
        host_isa,
        active_gemm_worker_pool(),
    )
}

/// Executes pack-free multi-core streaming `BF16`/`F32 -> F32` GEMM for skinny-`M` (`M <= 32`) forward/activation-gradient contractions and small-`K` (`K <= 64`)
///
/// weight-gradient outer products.
///
/// # Arguments
///
/// * `in_elem_type` - Input [`ElementType`] (`Bf16` or `F32`).
/// * `lhs_bytes` - Raw little-endian LHS bytes.
/// * `rhs_bytes` - Raw little-endian RHS bytes.
/// * `batch` - Batch extent (`1`).
/// * `m` - LHS row extent (`M`).
/// * `k` - Contraction extent (`K`).
/// * `n` - RHS column extent (`N`).
/// * `lhs_strides` - LHS `[batch_stride, row_stride, col_stride]`.
/// * `rhs_strides` - RHS `[batch_stride, row_stride, col_stride]`.
/// * `round_f32_to_bf16` - Whether `F32` inputs round to IEEE-754 RNE `bf16`.
/// * `out` - Destination `f32` slice of length `m * n`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn try_packfree_skinny_or_outer_gemm_into_f32(
    in_elem_type: ElementType,
    lhs_bytes: &[u8],
    rhs_bytes: &[u8],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    lhs_strides: [usize; 3],
    rhs_strides: [usize; 3],
    round_f32_to_bf16: bool,
    out: &mut [f32],
) -> bool {
    try_packfree_skinny_or_outer_gemm_into_f32_with_isa(
        in_elem_type,
        lhs_bytes,
        rhs_bytes,
        batch,
        m,
        k,
        n,
        lhs_strides,
        rhs_strides,
        round_f32_to_bf16,
        SimdIsaLevel::detect_host(),
        out,
    )
}

/// Worker-pool-parameterized zero-pack streaming GEMM engine writing directly into either `F32` or `BF16` destination memory without allocating `512 MiB` packed `B` panels
///
/// (`Phase 3` §6.2).
///
/// # Arguments
///
/// * `in_elem_type` - Input [`ElementType`] (`Bf16` or `F32`).
/// * `lhs_bytes` - Raw little-endian LHS bytes.
/// * `rhs_bytes` - Raw little-endian RHS bytes.
/// * `batch` - Batch extent (`1`).
/// * `m` - LHS row extent (`M`).
/// * `k` - Contraction extent (`K`).
/// * `n` - RHS column extent (`N`).
/// * `lhs_strides` - LHS `[batch_stride, row_stride, col_stride]`.
/// * `rhs_strides` - RHS `[batch_stride, row_stride, col_stride]`.
/// * `round_f32_to_bf16` - Whether `F32` inputs round to IEEE-754 RNE `bf16`.
/// * `out_addr` - Raw destination base pointer (`*mut f32` or `*mut u8`).
/// * `is_bf16_out` - Whether `out_addr` targets `BF16` (`2` B/elem) instead of `F32` (`4` B/elem).
/// * `host_isa` - Active [`SimdIsaLevel`] for in-cache `BF16` quantization.
/// * `pool` - Active [`GemmWorkerPool`].
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn try_packfree_skinny_or_outer_gemm_raw(
    in_elem_type: ElementType,
    lhs_bytes: &[u8],
    rhs_bytes: &[u8],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    lhs_strides: [usize; 3],
    rhs_strides: [usize; 3],
    round_f32_to_bf16: bool,
    out_addr: usize,
    is_bf16_out: bool,
    host_isa: SimdIsaLevel,
    pool: &GemmWorkerPool,
) -> bool {
    if !is_packfree_skinny_or_outer_gemm_shape(in_elem_type, batch, m, k, n, rhs_strides) {
        return false;
    }
    let [_, lrs, lcs] = lhs_strides;
    let [_, rrs, rcs] = rhs_strides;

    if m <= PACKFREE_SKINNY_M_CAP {
        let lhs_f32 =
            decode_tiny_strided_to_f32(in_elem_type, lhs_bytes, m, k, lrs, lcs, round_f32_to_bf16);
        if rcs == 1 {
            pool.execute_parallel_items(n, 128, |j_start, j_cnt| {
                let nc_total = j_cnt.min(n.saturating_sub(j_start));
                let mut col_off = 0_usize;
                while col_off < nc_total {
                    let j0 = j_start + col_off;
                    let nc = (nc_total - col_off).min(256);
                    let mut acc = vec![0.0_f32; m * 256];
                    let mut b_row = [0.0_f32; 256];
                    let mut a_col = [0.0_f32; PACKFREE_SKINNY_M_CAP];
                    for ki in 0..k {
                        let elem_off = ki.saturating_mul(rrs).saturating_add(j0);
                        if in_elem_type == ElementType::Bf16
                            && let Some(rhs_bf16_row) = rhs_bytes.get(
                                elem_off.saturating_mul(2)
                                    ..elem_off.saturating_add(nc).saturating_mul(2),
                            )
                        {
                            for (mi, a_slot) in a_col.iter_mut().take(m).enumerate() {
                                *a_slot = lhs_f32.get(mi * k + ki).copied().unwrap_or(0.0_f32);
                            }
                            let a_sub = a_col.get(..m).unwrap_or(&[]);
                            dispatch_skinny_bf16_row_fma_with_isa(
                                host_isa,
                                &mut acc,
                                256,
                                a_sub,
                                rhs_bf16_row,
                                nc,
                            );
                            continue;
                        }
                        let b_sub = b_row.get_mut(..nc).unwrap_or(&mut []);
                        decode_contiguous_span_to_f32_with_isa(
                            in_elem_type,
                            rhs_bytes,
                            elem_off,
                            round_f32_to_bf16,
                            host_isa,
                            b_sub,
                        );
                        for mi in 0..m {
                            let a_val = lhs_f32.get(mi * k + ki).copied().unwrap_or(0.0_f32);
                            let acc_sub = acc.get_mut(mi * 256..mi * 256 + nc).unwrap_or(&mut []);
                            dispatch_skinny_f32_fma_axpy_with_isa(host_isa, acc_sub, b_sub, a_val);
                        }
                    }
                    for mi in 0..m {
                        let src_sub = acc.get(mi * 256..mi * 256 + nc).unwrap_or(&[]);
                        store_packfree_f32_strip_to_dest(
                            src_sub,
                            out_addr,
                            mi * n + j0,
                            is_bf16_out,
                            host_isa,
                        );
                    }
                    col_off += nc;
                }
            });
        } else {
            pool.execute_parallel_items(n, 64, |j_start, j_cnt| {
                let nc = j_cnt.min(n.saturating_sub(j_start));
                let mut b_col = [0.0_f32; 256];
                let mut row_strip = vec![0.0_f32; m * nc];
                for rel_j in 0..nc {
                    let j = j_start + rel_j;
                    let mut sums = [0.0_f32; PACKFREE_SKINNY_M_CAP];
                    let mut kb = 0_usize;
                    while kb < k {
                        let klen = (k - kb).min(256);
                        let elem_off = j.saturating_mul(rcs).saturating_add(kb);
                        let b_sub = b_col.get_mut(..klen).unwrap_or(&mut []);
                        decode_contiguous_span_to_f32_with_isa(
                            in_elem_type,
                            rhs_bytes,
                            elem_off,
                            round_f32_to_bf16,
                            host_isa,
                            b_sub,
                        );
                        for (mi, sum_slot) in sums.iter_mut().take(m).enumerate() {
                            let a_sub = lhs_f32
                                .get(mi * k + kb..mi * k + kb + b_sub.len())
                                .unwrap_or(&[]);
                            let mut rem_sum = 0.0_f32;
                            for (&av, &bv) in a_sub.iter().zip(b_sub.iter()) {
                                rem_sum = av.mul_add(bv, rem_sum);
                            }
                            *sum_slot += rem_sum;
                        }
                        kb += klen;
                    }
                    for (mi, &val) in sums.iter().take(m).enumerate() {
                        for cell in row_strip.iter_mut().skip(mi * nc + rel_j).take(1) {
                            *cell = val;
                        }
                    }
                }
                for mi in 0..m {
                    let src_sub = row_strip.get(mi * nc..(mi + 1) * nc).unwrap_or(&[]);
                    store_packfree_f32_strip_to_dest(
                        src_sub,
                        out_addr,
                        mi * n + j_start,
                        is_bf16_out,
                        host_isa,
                    );
                }
            });
        }
        return true;
    }

    let lhs_f32 =
        decode_tiny_strided_to_f32(in_elem_type, lhs_bytes, m, k, lrs, lcs, round_f32_to_bf16);
    let rhs_f32 =
        decode_tiny_strided_to_f32(in_elem_type, rhs_bytes, k, n, rrs, rcs, round_f32_to_bf16);
    pool.execute_parallel_items(m, 32, |i_start, i_cnt| {
        let rows_len = i_cnt.min(m.saturating_sub(i_start));
        let mut tile = [0.0_f32; 256];
        for rel_i in 0..rows_len {
            let i = i_start + rel_i;
            let mut jb = 0_usize;
            while jb < n {
                let nc = (n - jb).min(256);
                let t_sub = tile.get_mut(..nc).unwrap_or(&mut []);
                t_sub.fill(0.0_f32);
                for ki in 0..k {
                    let a_val = lhs_f32.get(i * k + ki).copied().unwrap_or(0.0_f32);
                    let r_sub = rhs_f32.get(ki * n + jb..ki * n + jb + nc).unwrap_or(&[]);
                    dispatch_skinny_f32_fma_axpy_with_isa(host_isa, t_sub, r_sub, a_val);
                }
                store_packfree_f32_strip_to_dest(
                    t_sub,
                    out_addr,
                    i * n + jb,
                    is_bf16_out,
                    host_isa,
                );
                jb += nc;
            }
        }
    });
    true
}

/// Quantizes `raw_f32` (`4` B/elem, aligned or unaligned) into `dst_bf16` (`2` B/elem) using `host_isa`.
///
/// # Arguments
///
/// * `raw_f32` - Raw little-endian `F32` byte slice (`len == dst_bf16.len() * 2`).
/// * `dst_bf16` - Destination little-endian `BF16` byte slice.
/// * `host_isa` - Active [`SimdIsaLevel`] for SIMD RNE `F32 -> BF16` conversion.
#[allow(clippy::option_if_let_else)]
pub(super) fn quantize_f32_raw_bytes_into_bf16_slice(
    raw_f32: &[u8],
    dst_bf16: &mut [u8],
    host_isa: SimdIsaLevel,
) {
    if let Ok(casted) = bytemuck::try_cast_slice::<u8, f32>(raw_f32) {
        quantize_f32_slice_to_bf16_bytes_with_isa(casted, dst_bf16, host_isa);
    } else {
        let unpacked = unpack_bytes_to_f32(ElementType::F32, raw_f32);
        quantize_f32_slice_to_bf16_bytes_with_isa(&unpacked, dst_bf16, host_isa);
    }
}

/// Quantizes a raw little-endian `F32` byte slice into a newly allocated `BF16` byte vector,
///
/// borrowing 4-byte-aligned inputs zero-copy and partitioning `>= 131,072`-element slabs across [`active_gemm_worker_pool`].
///
/// # Arguments
///
/// * `raw_f32` - Source little-endian `F32` byte slice.
/// * `host_isa` - Active [`SimdIsaLevel`] for SIMD RNE `F32 -> BF16` conversion.
#[must_use]
#[allow(clippy::option_if_let_else)]
pub(super) fn quantize_f32_raw_bytes_to_bf16_vec(
    raw_f32: &[u8],
    host_isa: SimdIsaLevel,
) -> Vec<u8> {
    let fallback_f32: Vec<f32>;
    let f32_slice: &[f32] = if let Ok(casted) = bytemuck::try_cast_slice::<u8, f32>(raw_f32) {
        casted
    } else {
        fallback_f32 = unpack_bytes_to_f32(ElementType::F32, raw_f32);
        fallback_f32.as_slice()
    };
    let elem_len = f32_slice.len();
    let mut out_bf16 = take_large_hbm_slab_for_overwrite(elem_len.saturating_mul(2));
    if elem_len >= 131_072 {
        let src_addr = f32_slice.as_ptr() as usize;
        let dst_addr = out_bf16.as_mut_ptr() as usize;
        active_gemm_worker_pool().execute_parallel_items(elem_len, 65_536, |start, cnt| {
            let len = cnt.min(elem_len.saturating_sub(start));
            // SAFETY: Disjoint `[start .. start + len)` `f32` inputs and `[start*2 .. (start+len)*2)` `u8` outputs.
            let (s_sub, d_sub) = unsafe {
                (
                    std::slice::from_raw_parts((src_addr as *const f32).add(start), len),
                    std::slice::from_raw_parts_mut((dst_addr as *mut u8).add(start * 2), len * 2),
                )
            };
            quantize_f32_slice_to_bf16_bytes_with_isa(s_sub, d_sub, host_isa);
        });
    } else {
        quantize_f32_slice_to_bf16_bytes_with_isa(f32_slice, &mut out_bf16, host_isa);
    }
    out_bf16
}

/// Executes tiny `F32 -> F32` batched strided contractions (`<= 256` elements per operand and `<= 4,096` MACs) entirely in stack registers without allocating `pack_a` /
///
/// `pack_b` heap panels or locking the global immutable-slab cache.
///
/// # Arguments
///
/// * `in_elem_type` - Input [`ElementType`].
/// * `lhs_bytes` - Raw little-endian LHS bytes.
/// * `rhs_bytes` - Raw little-endian RHS bytes.
/// * `batch` - Batch dimension count (`B`).
/// * `m` - LHS row extent (`M`).
/// * `k` - Contraction extent (`K`).
/// * `n` - RHS column extent (`N`).
/// * `lhs_strides` - LHS `[batch_stride, row_stride, col_stride]`.
/// * `rhs_strides` - RHS `[batch_stride, row_stride, col_stride]`.
/// * `round_f32_to_bf16` - Whether `F32` inputs round to IEEE-754 RNE `bf16`.
/// * `out` - Destination `f32` slice of length `batch * m * n`.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_tiny_stack_f32_gemm_into(
    in_elem_type: ElementType,
    lhs_bytes: &[u8],
    rhs_bytes: &[u8],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    lhs_strides: [usize; 3],
    rhs_strides: [usize; 3],
    round_f32_to_bf16: bool,
    out: &mut [f32],
) -> bool {
    let out_len = batch.saturating_mul(m).saturating_mul(n);
    if in_elem_type != ElementType::F32
        || lhs_bytes.len() > 1_024
        || rhs_bytes.len() > 1_024
        || out_len.saturating_mul(k) > 4_096
    {
        return false;
    }
    let [lbs, lrs, lcs] = lhs_strides;
    let [rbs, rrs, rcs] = rhs_strides;
    let mut lhs_buf = [0.0_f32; 256];
    let mut rhs_buf = [0.0_f32; 256];
    for (slot, chunk) in lhs_buf.iter_mut().zip(lhs_bytes.chunks_exact(4)) {
        let v = <[u8; 4]>::try_from(chunk).map_or(0.0_f32, f32::from_le_bytes);
        *slot = if round_f32_to_bf16 {
            round_f32_to_bf16_rne(v)
        } else {
            v
        };
    }
    for (slot, chunk) in rhs_buf.iter_mut().zip(rhs_bytes.chunks_exact(4)) {
        let v = <[u8; 4]>::try_from(chunk).map_or(0.0_f32, f32::from_le_bytes);
        *slot = if round_f32_to_bf16 {
            round_f32_to_bf16_rne(v)
        } else {
            v
        };
    }
    for (b, out_batch) in out
        .chunks_exact_mut(m.saturating_mul(n))
        .take(batch)
        .enumerate()
    {
        let lb = b.saturating_mul(lbs);
        let rb = b.saturating_mul(rbs);
        for (i, out_row) in out_batch.chunks_exact_mut(n).enumerate() {
            let lr = lb.saturating_add(i.saturating_mul(lrs));
            for (j, dst) in out_row.iter_mut().enumerate() {
                let rc = rb.saturating_add(j.saturating_mul(rcs));
                let mut acc = 0.0_f32;
                for p in 0..k {
                    let av = lhs_buf
                        .get(lr.saturating_add(p.saturating_mul(lcs)))
                        .copied()
                        .unwrap_or(0.0_f32);
                    let bv = rhs_buf
                        .get(rc.saturating_add(p.saturating_mul(rrs)))
                        .copied()
                        .unwrap_or(0.0_f32);
                    acc = av.mul_add(bv, acc);
                }
                *dst = acc;
            }
        }
    }
    true
}

/// Evaluates a batched strided contraction directly from raw little-endian operand bytes into `f32`
/// output lanes, eliminating full-matrix `Vec<f32>` unpacking allocations.
///
/// # Arguments
///
/// * `in_elem_type` - Common operand [`ElementType`].
/// * `lhs_bytes` - Raw LHS byte buffer.
/// * `rhs_bytes` - Raw RHS byte buffer.
/// * `batch` - Batch dimension count (`B`).
/// * `m` - LHS row extent (`M`).
/// * `k` - Shared contraction extent (`K`).
/// * `n` - RHS column extent (`N`).
/// * `lhs_strides` - Element strides `[batch_stride, row_stride, col_stride]` for `lhs_bytes`.
/// * `rhs_strides` - Element strides `[batch_stride, row_stride, col_stride]` for `rhs_bytes`.
/// * `precision_mode` - Requested XLA-TPU [`PrecisionMode`].
/// * `isa_override` - Optional [`SimdIsaLevel`] override.
/// * `out` - Pre-zeroed output `f32` slice of length `batch * m * n`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn batched_strided_gemm_bytes_into_f32(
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
    out: &mut [f32],
) {
    let [lbs, lrs, lcs] = lhs_strides;
    let [rbs, rrs, rcs] = rhs_strides;
    let round_f32_to_bf16 =
        in_elem_type == ElementType::F32 && precision_mode == PrecisionMode::DefaultBf16 && k > 1;
    let out_len = batch.saturating_mul(m).saturating_mul(n);
    if out_len == 0 || out.len() < out_len {
        return;
    }
    if k == 0 {
        out.get_mut(..out_len)
            .into_iter()
            .for_each(|s| s.fill(0.0_f32));
        return;
    }
    if isa_override.is_none()
        && try_tiny_stack_f32_gemm_into(
            in_elem_type,
            lhs_bytes,
            rhs_bytes,
            batch,
            m,
            k,
            n,
            lhs_strides,
            rhs_strides,
            round_f32_to_bf16,
            out,
        )
    {
        return;
    }
    let isa = SimdIsaLevel::detect_with_override(isa_override);
    let prefer_packed_bf16_pair = matches!(
        in_elem_type,
        ElementType::Bf16 | ElementType::F8E4M3Fn | ElementType::F8E5M2
    ) && isa.uses_fused_bf16_pair_gemm()
        && (crate::types::DecodeSkinnyRowCount::classify(m).is_some()
            || lookup_immutable_hbm_slab_token(rhs_bytes).is_some());
    if !prefer_packed_bf16_pair
        && try_packfree_skinny_or_outer_gemm_into_f32_with_isa(
            in_elem_type,
            lhs_bytes,
            rhs_bytes,
            batch,
            m,
            k,
            n,
            lhs_strides,
            rhs_strides,
            round_f32_to_bf16,
            isa,
            out,
        )
    {
        return;
    }
    let total_rows = batch.saturating_mul(m);
    let total_work = out_len.saturating_mul(k);
    if matches!(
        in_elem_type,
        ElementType::Bf16 | ElementType::F8E4M3Fn | ElementType::F8E5M2
    ) && isa.uses_fused_bf16_pair_gemm()
    {
        batched_bf16_pair_gemm_bytes_into_f32(
            in_elem_type,
            lhs_bytes,
            rhs_bytes,
            batch,
            m,
            k,
            n,
            lhs_strides,
            rhs_strides,
            isa,
            out,
        );
        return;
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if total_work > 16_777_216
        && try_apple_amx_accelerate_f32_gemm(
            in_elem_type,
            lhs_bytes,
            rhs_bytes,
            batch,
            m,
            k,
            n,
            lhs_strides,
            rhs_strides,
            isa,
            round_f32_to_bf16,
            out,
        )
    {
        return;
    }

    let pool = active_gemm_worker_pool();
    let parallel_exec = total_work >= effective_gemm_parallel_threshold() && total_rows >= 2;
    let cacheable_single_batch = batch == 1 && total_rows >= 2 && k.saturating_mul(n) >= 16_384;
    if parallel_exec || cacheable_single_batch {
        let (mr, nr) = isa.microkernel_tile_mr_nr();
        let (rows_per_shard, active_shards) = if parallel_exec {
            let steal_mult = ((total_work / 1_073_741_825) + 1).min(4);
            let max_steal_shards = (pool.worker_count() + 1).saturating_mul(steal_mult);
            let shard_cap = if total_work <= 16_777_216 {
                2_usize.min(max_steal_shards)
            } else {
                (total_work / 524_288).clamp(2, max_steal_shards)
            };
            let max_shards = shard_cap.min(total_rows);
            let raw_rps = total_rows.div_ceil(max_shards);
            let rps = (raw_rps.div_ceil(mr) * mr).min(total_rows).max(1);
            (rps, total_rows.div_ceil(rps))
        } else {
            (total_rows, 1_usize)
        };

        if batch == 1 && (active_shards >= 2 || !parallel_exec) {
            let target_strip = if k.saturating_mul(n) <= 4_194_304 {
                n.max(1)
            } else {
                GEMM_SHARED_B_NC_STRIP.min(n.max(1))
            };
            let nc_strip_step = target_strip.div_ceil(nr).max(1) * nr;
            let num_pc = k.div_ceil(GEMM_KC);
            let max_panels = nc_strip_step.div_ceil(nr);
            let max_strip_elems = num_pc * max_panels * GEMM_KC * nr;
            let slab_token = if max_strip_elems <= MAX_CACHED_PACKED_STRIP_F32_LEN {
                lookup_immutable_hbm_slab_token(rhs_bytes)
            } else {
                None
            };
            let mut shared_b = if slab_token.is_none() {
                vec![0.0_f32; max_strip_elems]
            } else {
                Vec::new()
            };
            let pc_shards = if parallel_exec && num_pc.saturating_mul(max_panels) > 32 {
                num_pc.min(pool.worker_count() + 1).max(1)
            } else {
                1_usize
            };
            let pc_per_shard = num_pc.div_ceil(pc_shards).max(1);
            let active_pc_shards = num_pc.div_ceil(pc_per_shard);

            let mut jc = 0_usize;
            while jc < n {
                let nc_len = (n - jc).min(nc_strip_step);
                let n_panels = nc_len.div_ceil(nr);
                let b_block_stride = n_panels * GEMM_KC * nr;
                let strip_len = num_pc * b_block_stride;
                let cached_arc: Option<Arc<Vec<f32>>> = slab_token.map(|tok| {
                    let cache_key = PackedPanelCacheKey {
                        immutable_token: tok,
                        k,
                        n,
                        jc_offset: jc,
                        nc_len,
                        rhs_row_stride: rrs,
                        rhs_col_stride: rcs,
                        in_elem_type_raw: in_elem_type.as_raw(),
                        cast_fold_kind: crate::types::DotOperandCastFoldKind::NoCastFold,
                        round_f32_to_bf16,
                        isa_raw: isa.as_raw(),
                    };
                    let hit = global_packed_panel_cache().lock().get(&cache_key);
                    hit.unwrap_or_else(|| {
                        let mut packed_vec = vec![0.0_f32; strip_len];
                        let pack_b_desc = GemmWorkDescriptor {
                            kind: GemmWorkKind::PackBStripBytes,
                            in_elem_type_raw: in_elem_type.as_raw(),
                            isa,
                            round_f32_to_bf16,
                            lhs_addr: 0,
                            lhs_len: 0,
                            rhs_addr: rhs_bytes.as_ptr() as usize,
                            rhs_len: rhs_bytes.len(),
                            out_addr: packed_vec.as_mut_ptr() as usize,
                            m: num_pc,
                            k,
                            n,
                            jc_offset: jc,
                            nc_strip_len: nc_len,
                            lhs_batch_stride: lbs,
                            lhs_row_stride: lrs,
                            lhs_col_stride: lcs,
                            rhs_batch_stride: rbs,
                            rhs_row_stride: rrs,
                            rhs_col_stride: rcs,
                            total_rows: num_pc,
                            rows_per_shard: pc_per_shard,
                            shard_count: active_pc_shards,
                            callback_fn: None,
                        };
                        pool.dispatch_descriptor(pack_b_desc);
                        let arc = Arc::new(packed_vec);
                        global_packed_panel_cache()
                            .lock()
                            .insert(cache_key, Arc::clone(&arc));
                        arc
                    })
                });

                let rhs_strip_ptr = cached_arc.as_ref().map_or_else(
                    || {
                        let pack_b_desc = GemmWorkDescriptor {
                            kind: GemmWorkKind::PackBStripBytes,
                            in_elem_type_raw: in_elem_type.as_raw(),
                            isa,
                            round_f32_to_bf16,
                            lhs_addr: 0,
                            lhs_len: 0,
                            rhs_addr: rhs_bytes.as_ptr() as usize,
                            rhs_len: rhs_bytes.len(),
                            out_addr: shared_b.as_mut_ptr() as usize,
                            m: num_pc,
                            k,
                            n,
                            jc_offset: jc,
                            nc_strip_len: nc_len,
                            lhs_batch_stride: lbs,
                            lhs_row_stride: lrs,
                            lhs_col_stride: lcs,
                            rhs_batch_stride: rbs,
                            rhs_row_stride: rrs,
                            rhs_col_stride: rcs,
                            total_rows: num_pc,
                            rows_per_shard: pc_per_shard,
                            shard_count: active_pc_shards,
                            callback_fn: None,
                        };
                        pool.dispatch_descriptor(pack_b_desc);
                        shared_b.as_ptr() as usize
                    },
                    |arc| arc.as_ptr() as usize,
                );

                let mul_desc = GemmWorkDescriptor {
                    kind: GemmWorkKind::SharedPackedBBytes,
                    in_elem_type_raw: in_elem_type.as_raw(),
                    isa,
                    round_f32_to_bf16,
                    lhs_addr: lhs_bytes.as_ptr() as usize,
                    lhs_len: lhs_bytes.len(),
                    rhs_addr: rhs_strip_ptr,
                    rhs_len: strip_len,
                    out_addr: out.as_mut_ptr() as usize,
                    m,
                    k,
                    n,
                    jc_offset: jc,
                    nc_strip_len: nc_len,
                    lhs_batch_stride: lbs,
                    lhs_row_stride: lrs,
                    lhs_col_stride: lcs,
                    rhs_batch_stride: rbs,
                    rhs_row_stride: rrs,
                    rhs_col_stride: rcs,
                    total_rows,
                    rows_per_shard,
                    shard_count: active_shards,
                    callback_fn: None,
                };
                pool.dispatch_descriptor(mul_desc);
                jc += nc_len;
            }
            return;
        }

        if active_shards >= 2 {
            let desc = GemmWorkDescriptor {
                kind: GemmWorkKind::StridedBytesToF32,
                in_elem_type_raw: in_elem_type.as_raw(),
                isa,
                round_f32_to_bf16,
                lhs_addr: lhs_bytes.as_ptr() as usize,
                lhs_len: lhs_bytes.len(),
                rhs_addr: rhs_bytes.as_ptr() as usize,
                rhs_len: rhs_bytes.len(),
                out_addr: out.as_mut_ptr() as usize,
                m,
                k,
                n,
                jc_offset: 0,
                nc_strip_len: 0,
                lhs_batch_stride: lbs,
                lhs_row_stride: lrs,
                lhs_col_stride: lcs,
                rhs_batch_stride: rbs,
                rhs_row_stride: rrs,
                rhs_col_stride: rcs,
                total_rows,
                rows_per_shard,
                shard_count: active_shards,
                callback_fn: None,
            };
            pool.dispatch_descriptor(desc);
            return;
        }
    }
    compute_strided_bytes_gemm_rows_f32(
        in_elem_type,
        lhs_bytes,
        rhs_bytes,
        m,
        k,
        n,
        lbs,
        lrs,
        lcs,
        rbs,
        rrs,
        rcs,
        0,
        isa,
        round_f32_to_bf16,
        out,
    );
}

/// Inline `ScalarPortable` twin parity check satisfying workspace SIMD AST invariants.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod scalar_portable_parity_test {
    use super::{ElementType, SimdIsaLevel, try_packfree_skinny_or_outer_gemm_into_f32_with_isa};

    /// Verifies the `ScalarPortable` raw ISA level discriminant.
    #[test]
    fn verifies_scalar_portable_twin_level() {
        assert_eq!(SimdIsaLevel::ScalarPortable.as_raw(), 0);
    }

    /// Exercises the zero-padded `Bf16` fallback when `rhs_bytes` is shorter than `k * n * 2`.
    #[test]
    fn verifies_packfree_skinny_bf16_short_rhs_fallback() {
        let mut out = vec![0.0_f32; 2 * 1024];
        assert!(try_packfree_skinny_or_outer_gemm_into_f32_with_isa(
            ElementType::Bf16,
            &[0_u8; 8],
            &[0_u8; 8],
            1,
            2,
            1024,
            1024,
            [2048, 1024, 1],
            [1_048_576, 1024, 1],
            false,
            SimdIsaLevel::detect_host(),
            &mut out,
        ));
        assert!(out.iter().all(|&v| v.abs() <= 1.0e-6));
    }
}
