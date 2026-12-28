//! Exact IEEE-754 `F64` double-precision tiled GEMM and systolic tree-order reductions.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Computes batched `f64` matrix multiplication `C[b, m, n] = sum_k A[b, m, k] * B[b, k, n]`.
///
/// Uses `64x64x64` cache blocking and partitions rows across the persistent [`GemmWorkerPool`]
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
            padded
                .get_mut(..lhs.len())
                .into_iter()
                .for_each(|sub| sub.copy_from_slice(lhs));
            Cow::Owned(padded)
        },
        Cow::Borrowed,
    );
    let req_rhs = batch.saturating_mul(k).saturating_mul(n);
    let rhs_buf: Cow<'_, [f64]> = rhs.get(..req_rhs).map_or_else(
        || {
            let mut padded = vec![0.0_f64; req_rhs];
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
        let max_shards = (total_work / 2_097_152)
            .clamp(2, pool.worker_count() + 1)
            .min(total_rows);
        let rows_per_shard = total_rows.div_ceil(max_shards);
        let active_shards = total_rows.div_ceil(rows_per_shard);
        let desc = GemmWorkDescriptor {
            kind: GemmWorkKind::TiledF64,
            in_elem_type_raw: ElementType::F64.as_raw(),
            isa: SimdIsaLevel::ScalarPortable,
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

    let mut coords = vec![0_usize; perm_dims.len()];
    let mut out = Vec::with_capacity(total);
    let mut src_idx = 0_usize;
    for _ in 0..total {
        out.push(src.get(src_idx).copied().unwrap_or_default());
        for ((coord, &dim_d), &stride_d) in coords
            .iter_mut()
            .rev()
            .zip(perm_dims.iter().rev())
            .zip(perm_strides.iter().rev())
        {
            *coord += 1;
            src_idx = src_idx.saturating_add(stride_d);
            if *coord < dim_d {
                break;
            }
            src_idx = src_idx.saturating_sub((*coord).saturating_mul(stride_d));
            *coord = 0;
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
    record_host_gemm_invocation();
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
    let eff_mode = if lhs_sh.element_type == ElementType::F32 {
        attrs.precision_mode
    } else {
        PrecisionMode::HighestF32
    };
    let c_vals =
        batched_tiled_gemm_f32_with_precision(&a_packed, &b_packed, batch, m, k, n, eff_mode, None);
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
    record_host_gemm_invocation();
    eval_dot_general_bytes_fast_with_isa(in_elem_type, out_elem_type, b0, b1, attrs, None)
}

/// Evaluates raw-byte `DotGeneralF32` directly in native `f32` or fused `BF16` with an optional [`SimdIsaLevel`] override for deterministic cross-architecture micro-kernel
///
/// verification.
///
/// # Arguments
///
/// * `in_elem_type` - Input operand [`ElementType`].
/// * `out_elem_type` - Output result [`ElementType`].
/// * `b0` - Raw little-endian LHS tensor bytes.
/// * `b1` - Raw little-endian RHS tensor bytes.
/// * `attrs` - [`InstructionAttrs`] specifying shapes and contracting/batching dimensions.
/// * `isa_override` - Optional explicit [`SimdIsaLevel`] override (`None` detects host CPU).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn eval_dot_general_bytes_fast_with_isa(
    in_elem_type: ElementType,
    out_elem_type: ElementType,
    b0: &[u8],
    b1: &[u8],
    attrs: &InstructionAttrs,
    isa_override: Option<SimdIsaLevel>,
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

    let is_valid_outer_product = |lhs_sh: &Shape, rhs_sh: &Shape| -> bool {
        let empty_cont_and_batch_eq = (
            attrs.dot_lhs_contracting_dims.is_empty(),
            attrs.dot_rhs_contracting_dims.is_empty(),
            attrs.dot_lhs_batch_dims.len(),
        ) == (true, true, attrs.dot_rhs_batch_dims.len());
        empty_cont_and_batch_eq
            && attrs.output_shape.as_ref().is_some_and(|out_sh| {
                out_sh.rank()
                    == lhs_sh
                        .rank()
                        .saturating_add(rhs_sh.rank())
                        .saturating_sub(attrs.dot_lhs_batch_dims.len())
            })
    };

    if let (Some(lhs_sh), Some(rhs_sh)) = (attrs.input_shapes.first(), attrs.input_shapes.get(1))
        && (!attrs.dot_lhs_contracting_dims.is_empty() || is_valid_outer_product(lhs_sh, rhs_sh))
    {
        let lhs_et = lhs_sh.element_type;
        let rhs_et = rhs_sh.element_type;
        if matches!(
            rhs_et,
            ElementType::F64 | ElementType::C64 | ElementType::C128
        ) {
            return None;
        }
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

        let host_isa = SimdIsaLevel::detect_with_override(isa_override);
        let pair_types = Bf16PairGemmTypes {
            lhs_elem_type: lhs_et,
            rhs_elem_type: rhs_et,
            lhs_cast_fold: attrs.lhs_cast_fold,
            rhs_cast_fold: attrs.rhs_cast_fold,
        };
        let can_fused_pair_gemm = k > 1
            && host_isa.uses_fused_bf16_pair_gemm()
            && pair_types.supports_fused_bf16_pair_gemm(attrs.precision_mode)
            && matches!(out_elem_type, ElementType::Bf16 | ElementType::F32);

        let mut quantized_f32_buf: Vec<u8> = Vec::new();
        let (eff_in_et, b0_eff, b1_eff, homogenous) = if lhs_et == rhs_et {
            (lhs_et, b0, b1, true)
        } else if can_fused_pair_gemm {
            (ElementType::Bf16, b0, b1, true)
        } else if lhs_et == ElementType::F32
            && rhs_et == ElementType::Bf16
            && ((attrs.precision_mode == PrecisionMode::DefaultBf16 && k > 1)
                || attrs.lhs_cast_fold
                    == crate::types::DotOperandCastFoldKind::F32MasterWeightToBf16Pair)
        {
            quantized_f32_buf = quantize_f32_raw_bytes_to_bf16_vec(b0, host_isa);
            (ElementType::Bf16, quantized_f32_buf.as_slice(), b1, true)
        } else if lhs_et == ElementType::Bf16
            && rhs_et == ElementType::F32
            && ((attrs.precision_mode == PrecisionMode::DefaultBf16 && k > 1)
                || attrs.rhs_cast_fold
                    == crate::types::DotOperandCastFoldKind::F32MasterWeightToBf16Pair)
        {
            quantized_f32_buf = quantize_f32_raw_bytes_to_bf16_vec(b1, host_isa);
            (ElementType::Bf16, b0, quantized_f32_buf.as_slice(), true)
        } else {
            (lhs_et, b0, b1, false)
        };

        let eff_mode = if eff_in_et == ElementType::F32 && k > 1 {
            attrs.precision_mode
        } else {
            PrecisionMode::HighestF32
        };
        let l_free_contiguous = l_free
            .windows(2)
            .all(|w| w.first().copied().unwrap_or(0) + 1 == w.get(1).copied().unwrap_or(0));
        let r_free_contiguous = r_free
            .windows(2)
            .all(|w| w.first().copied().unwrap_or(0) + 1 == w.get(1).copied().unwrap_or(0));
        let batch_dims_match = r_batch.len() == l_batch.len()
            && l_batch
                .iter()
                .enumerate()
                .all(|(i, &ax)| ax == i && r_batch.get(i) == Some(&i))
            && l_batch
                .iter()
                .all(|&ax| lhs_dims.get(ax) == rhs_dims.get(ax));
        let direct_byte_streamable = homogenous
            && matches!(
                eff_in_et,
                ElementType::F32
                    | ElementType::Bf16
                    | ElementType::F16
                    | ElementType::F8E4M3Fn
                    | ElementType::F8E5M2
                    | ElementType::S8
            )
            && matches!(
                eff_mode,
                PrecisionMode::DefaultBf16 | PrecisionMode::HighestF32
            )
            && batch_dims_match
            && l_free_contiguous
            && r_free_contiguous
            && l_cont.len() == 1
            && r_cont.len() == 1;
        if direct_byte_streamable {
            let lhs_st = compute_row_major_strides(&lhs_dims);
            let rhs_st = compute_row_major_strides(&rhs_dims);
            let lhs_batch_st = l_batch
                .last()
                .and_then(|&ax| lhs_st.get(ax).copied())
                .unwrap_or(0);
            let lhs_row_st = l_free
                .last()
                .and_then(|&ax| lhs_st.get(ax).copied())
                .unwrap_or(0);
            let lhs_col_st = l_cont
                .first()
                .and_then(|&ax| lhs_st.get(ax).copied())
                .unwrap_or(0);
            let rhs_batch_st = r_batch
                .last()
                .and_then(|&ax| rhs_st.get(ax).copied())
                .unwrap_or(0);
            let rhs_row_st = r_cont
                .first()
                .and_then(|&ax| rhs_st.get(ax).copied())
                .unwrap_or(0);
            let rhs_col_st = r_free
                .last()
                .and_then(|&ax| rhs_st.get(ax).copied())
                .unwrap_or(0);
            let out_len = batch.saturating_mul(m).saturating_mul(n);
            if can_fused_pair_gemm && out_elem_type == ElementType::Bf16 {
                let mut out_bytes = take_large_hbm_slab_for_overwrite(out_len.saturating_mul(2));
                batched_bf16_pair_gemm_typed_into_bf16_bytes(
                    pair_types,
                    b0,
                    b1,
                    batch,
                    m,
                    k,
                    n,
                    [lhs_batch_st, lhs_row_st, lhs_col_st],
                    [rhs_batch_st, rhs_row_st, rhs_col_st],
                    host_isa,
                    &mut out_bytes,
                );
                recycle_large_hbm_slab(quantized_f32_buf);
                return Some(out_bytes);
            }
            if can_fused_pair_gemm {
                let mut out_bytes = take_large_hbm_slab_for_overwrite(out_len.saturating_mul(4));
                if let Ok(out_f32) = bytemuck::try_cast_slice_mut::<u8, f32>(&mut out_bytes) {
                    batched_bf16_pair_gemm_typed_into_f32(
                        pair_types,
                        b0,
                        b1,
                        batch,
                        m,
                        k,
                        n,
                        [lhs_batch_st, lhs_row_st, lhs_col_st],
                        [rhs_batch_st, rhs_row_st, rhs_col_st],
                        host_isa,
                        out_f32,
                    );
                    recycle_large_hbm_slab(quantized_f32_buf);
                    return Some(out_bytes);
                }
            }
            if out_elem_type == ElementType::Bf16 {
                let mut tmp_f32 = vec![0.0_f32; out_len];
                let mut out_bytes = take_large_hbm_slab_for_overwrite(out_len.saturating_mul(2));
                batched_strided_gemm_bytes_into_f32(
                    eff_in_et,
                    b0_eff,
                    b1_eff,
                    batch,
                    m,
                    k,
                    n,
                    [lhs_batch_st, lhs_row_st, lhs_col_st],
                    [rhs_batch_st, rhs_row_st, rhs_col_st],
                    eff_mode,
                    Some(host_isa),
                    &mut tmp_f32,
                );
                if out_len >= 131_072 {
                    let src_addr = tmp_f32.as_ptr() as usize;
                    let dst_addr = out_bytes.as_mut_ptr() as usize;
                    active_gemm_worker_pool().execute_parallel_items(
                        out_len,
                        65_536,
                        |start, cnt| {
                            // SAFETY: Each `[start .. start + cnt)` range maps to disjoint `f32` inputs
                            // and disjoint `[start * 2 .. (start + cnt) * 2)` output `BF16` bytes.
                            let (src_sub, dst_sub) = unsafe {
                                (
                                    std::slice::from_raw_parts(
                                        (src_addr as *const f32).add(start),
                                        cnt,
                                    ),
                                    std::slice::from_raw_parts_mut(
                                        (dst_addr as *mut u8).add(start * 2),
                                        cnt * 2,
                                    ),
                                )
                            };
                            quantize_f32_slice_to_bf16_bytes_with_isa(src_sub, dst_sub, host_isa);
                        },
                    );
                } else {
                    quantize_f32_slice_to_bf16_bytes_with_isa(&tmp_f32, &mut out_bytes, host_isa);
                }
                recycle_large_hbm_slab(quantized_f32_buf);
                return Some(out_bytes);
            }
            if out_elem_type == ElementType::F32 {
                let mut out_bytes = take_large_hbm_slab_for_overwrite(out_len.saturating_mul(4));
                if let Ok(out_f32) = bytemuck::try_cast_slice_mut::<u8, f32>(&mut out_bytes) {
                    batched_strided_gemm_bytes_into_f32(
                        eff_in_et,
                        b0_eff,
                        b1_eff,
                        batch,
                        m,
                        k,
                        n,
                        [lhs_batch_st, lhs_row_st, lhs_col_st],
                        [rhs_batch_st, rhs_row_st, rhs_col_st],
                        eff_mode,
                        Some(host_isa),
                        out_f32,
                    );
                    recycle_large_hbm_slab(quantized_f32_buf);
                    return Some(out_bytes);
                }
            }
            let c_vals = batched_strided_gemm_bytes_with_precision(
                eff_in_et,
                b0_eff,
                b1_eff,
                batch,
                m,
                k,
                n,
                [lhs_batch_st, lhs_row_st, lhs_col_st],
                [rhs_batch_st, rhs_row_st, rhs_col_st],
                eff_mode,
                None,
            );
            return Some(pack_f32_to_bytes(out_elem_type, &c_vals));
        }

        let v0 = unpack_bytes_to_f32(lhs_et, b0);
        let v1 = unpack_bytes_to_f32(rhs_et, b1);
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
        let c_vals = batched_tiled_gemm_f32_with_precision(
            &a_packed, &b_packed, batch, m, k, n, eff_mode, None,
        );
        return Some(pack_f32_to_bytes(out_elem_type, &c_vals));
    }

    None
}

/// Branch coverage tests for mixed-dtype `k == 1` outer products and non-leading batch axes in `dot_general`.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod dot_general_branch_tests {
    use super::{
        ElementType, InstructionAttrs, PrecisionMode, Shape, SimdIsaLevel,
        eval_dot_general_bytes_fast_with_isa, pack_f32_to_bytes,
    };
    use crate::types::MemoryLayout;

    /// Exercises mixed `F32`/`Bf16` outer-product (`k == 1`) fallback and mismatched batch-axis ordering.
    #[test]
    fn verifies_mixed_k1_and_permuted_batch_axis_branches() {
        let f32_2x1 = Shape {
            element_type: ElementType::F32,
            dims: vec![2, 1],
            dynamic_dims: vec![false; 2],
            layout: MemoryLayout::default_tpu_tiled(2),
        };
        let bf16_1x2 = Shape {
            element_type: ElementType::Bf16,
            dims: vec![1, 2],
            dynamic_dims: vec![false; 2],
            layout: MemoryLayout::default_tpu_tiled(2),
        };
        let bf16_2x1 = Shape {
            element_type: ElementType::Bf16,
            dims: vec![2, 1],
            dynamic_dims: vec![false; 2],
            layout: MemoryLayout::default_tpu_tiled(2),
        };
        let f32_1x2 = Shape {
            element_type: ElementType::F32,
            dims: vec![1, 2],
            dynamic_dims: vec![false; 2],
            layout: MemoryLayout::default_tpu_tiled(2),
        };
        let b_f32 = pack_f32_to_bytes(ElementType::F32, &[1.5_f32, -2.0_f32]);
        let b_bf16 = pack_f32_to_bytes(ElementType::Bf16, &[0.5_f32, 3.0_f32]);

        let attrs_f32_bf16 = InstructionAttrs {
            input_shapes: vec![f32_2x1, bf16_1x2],
            dot_lhs_contracting_dims: vec![1],
            dot_rhs_contracting_dims: vec![0],
            precision_mode: PrecisionMode::DefaultBf16,
            ..InstructionAttrs::default()
        };
        let out_a = eval_dot_general_bytes_fast_with_isa(
            ElementType::F32,
            ElementType::F32,
            &b_f32,
            &b_bf16,
            &attrs_f32_bf16,
            Some(SimdIsaLevel::ScalarPortable),
        );
        assert_eq!(out_a.as_ref().map(Vec::len), Some(16));

        let attrs_bf16_f32 = InstructionAttrs {
            input_shapes: vec![bf16_2x1, f32_1x2],
            dot_lhs_contracting_dims: vec![1],
            dot_rhs_contracting_dims: vec![0],
            precision_mode: PrecisionMode::DefaultBf16,
            ..InstructionAttrs::default()
        };
        let out_b = eval_dot_general_bytes_fast_with_isa(
            ElementType::Bf16,
            ElementType::F32,
            &b_bf16,
            &b_f32,
            &attrs_bf16_f32,
            Some(SimdIsaLevel::ScalarPortable),
        );
        assert_eq!(out_b.as_ref().map(Vec::len), Some(16));

        // Permuted RHS batch axis (`l_batch = [0]`, `r_batch = [1]` -> `ax == 0` true, `r_batch.get(0) == Some(&0)` false).
        let lhs_3d = Shape {
            element_type: ElementType::F32,
            dims: vec![2, 3, 4],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let rhs_3d = Shape {
            element_type: ElementType::F32,
            dims: vec![4, 2, 3],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let raw_24 = pack_f32_to_bytes(ElementType::F32, &[0.5_f32; 24]);
        let attrs_perm_rhs = InstructionAttrs {
            input_shapes: vec![lhs_3d, rhs_3d],
            dot_lhs_batch_dims: vec![0],
            dot_rhs_batch_dims: vec![1],
            dot_lhs_contracting_dims: vec![2],
            dot_rhs_contracting_dims: vec![0],
            ..InstructionAttrs::default()
        };
        let out_c = eval_dot_general_bytes_fast_with_isa(
            ElementType::F32,
            ElementType::F32,
            &raw_24,
            &raw_24,
            &attrs_perm_rhs,
            Some(SimdIsaLevel::ScalarPortable),
        );
        assert_eq!(out_c.as_ref().map(Vec::len), Some(2 * 3 * 3 * 4));

        // Non-leading batch axis (`l_batch = [1]`, `r_batch = [1]` -> `ax == 0` false at `i == 0`).
        let lhs_mid_batch = Shape {
            element_type: ElementType::F32,
            dims: vec![3, 2, 4],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let rhs_mid_batch = Shape {
            element_type: ElementType::F32,
            dims: vec![4, 2, 3],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let attrs_non_leading_batch = InstructionAttrs {
            input_shapes: vec![lhs_mid_batch, rhs_mid_batch],
            dot_lhs_batch_dims: vec![1],
            dot_rhs_batch_dims: vec![1],
            dot_lhs_contracting_dims: vec![2],
            dot_rhs_contracting_dims: vec![0],
            ..InstructionAttrs::default()
        };
        let out_d = eval_dot_general_bytes_fast_with_isa(
            ElementType::F32,
            ElementType::F32,
            &raw_24,
            &raw_24,
            &attrs_non_leading_batch,
            Some(SimdIsaLevel::ScalarPortable),
        );
        assert_eq!(out_d.as_ref().map(Vec::len), Some(2 * 3 * 3 * 4));
    }

    /// Exercises 0-contracting-axis outer products and rejected outer-product shapes.
    #[test]
    fn verifies_outer_product_fast_path_and_rejection_branches() {
        let vec2 = Shape {
            element_type: ElementType::F32,
            dims: vec![2],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let vec3 = Shape {
            element_type: ElementType::F32,
            dims: vec![3],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let mat2x3 = Shape {
            element_type: ElementType::F32,
            dims: vec![2, 3],
            dynamic_dims: vec![false, false],
            layout: MemoryLayout::default_tpu_tiled(2),
        };
        let attrs_outer_ok = InstructionAttrs {
            input_shapes: vec![vec2.clone(), vec3.clone()],
            output_shape: Some(mat2x3),
            ..InstructionAttrs::default()
        };
        let out_outer = eval_dot_general_bytes_fast_with_isa(
            ElementType::F32,
            ElementType::F32,
            &[0_u8; 8],
            &[0_u8; 12],
            &attrs_outer_ok,
            Some(SimdIsaLevel::ScalarPortable),
        );
        assert_eq!(out_outer.as_ref().map(Vec::len), Some(2 * 3 * 4));

        let attrs_outer_bad_rank = InstructionAttrs {
            input_shapes: vec![vec2.clone(), vec3.clone()],
            output_shape: Some(vec3.clone()),
            ..InstructionAttrs::default()
        };
        assert!(
            eval_dot_general_bytes_fast_with_isa(
                ElementType::F32,
                ElementType::F32,
                &[0_u8; 8],
                &[0_u8; 12],
                &attrs_outer_bad_rank,
                Some(SimdIsaLevel::ScalarPortable),
            )
            .is_none()
        );

        let attrs_outer_bad_rhs_cont = InstructionAttrs {
            input_shapes: vec![vec2, vec3],
            dot_rhs_contracting_dims: vec![0],
            ..InstructionAttrs::default()
        };
        assert!(
            eval_dot_general_bytes_fast_with_isa(
                ElementType::F32,
                ElementType::F32,
                &[0_u8; 8],
                &[0_u8; 12],
                &attrs_outer_bad_rhs_cont,
                Some(SimdIsaLevel::ScalarPortable),
            )
            .is_none()
        );
    }
}
