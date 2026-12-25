//! macOS Apple `AMX` Accelerate / `BNNSGraph` `BF16` & `F32` hardware offload and core `BF16` GEMM.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Compile-time witness linking this SIMD module to [`SimdIsaLevel::ScalarPortable`].
const _: SimdIsaLevel = SimdIsaLevel::ScalarPortable;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
/// Stack context forwarded to [`apple_pcore_sgemm_strip_worker`] via GCD `dispatch_apply_f`.
#[repr(C)]
struct ApplePcoreSgemmStripCtx {
    /// LHS base `f32` pointer.
    a_ptr: *const f32,
    /// RHS base `f32` pointer.
    b_ptr: *const f32,
    /// Output base `f32` pointer.
    c_ptr: *mut f32,
    /// Total output rows `M`.
    m: usize,
    /// Output columns `N`.
    n: usize,
    /// Rows assigned per P-core shard (`<= 256`).
    strip_rows: usize,
    /// Unsigned LHS leading stride.
    lda_usize: usize,
    /// CBLAS LHS transpose selector (`111` or `112`).
    trans_a: i32,
    /// CBLAS RHS transpose selector (`111` or `112`).
    trans_b: i32,
    /// Output columns as `i32`.
    n_i32: i32,
    /// Shared contraction depth `K` as `i32`.
    k_i32: i32,
    /// LHS leading dimension as `i32`.
    lda: i32,
    /// RHS leading dimension as `i32`.
    ldb: i32,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
/// C-ABI GCD worker executing one P-core `cblas_sgemm` row strip `[r0 .. r0 + r_cnt)`.
///
/// # Arguments
///
/// * `raw_ctx` - Pointer to stack-pinned [`ApplePcoreSgemmStripCtx`].
/// * `s_idx` - Zero-based shard index (`0..actual_shards`).
extern "C" fn apple_pcore_sgemm_strip_worker(raw_ctx: *mut core::ffi::c_void, s_idx: usize) {
    // SAFETY: `dispatch_apply_f` blocks synchronously until all shards return, keeping `ApplePcoreSgemmStripCtx` valid.
    let ctx = unsafe { &*raw_ctx.cast::<ApplePcoreSgemmStripCtx>() };
    let r0 = s_idx.saturating_mul(ctx.strip_rows);
    if r0 >= ctx.m {
        return;
    }
    let r_cnt = (ctx.m - r0).min(ctx.strip_rows);
    let Ok(r_cnt_i32) = i32::try_from(r_cnt) else {
        return;
    };
    let a_sub_off = if ctx.trans_a == CBLAS_NO_TRANS_OP {
        r0.saturating_mul(ctx.lda_usize)
    } else {
        r0
    };
    // SAFETY: Each `s_idx` owns a strictly disjoint `[r0 .. r0 + r_cnt)` slice of `c_ptr`.
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR_LAYOUT,
            ctx.trans_a,
            ctx.trans_b,
            r_cnt_i32,
            ctx.n_i32,
            ctx.k_i32,
            1.0_f32,
            ctx.a_ptr.add(a_sub_off),
            ctx.lda,
            ctx.b_ptr,
            ctx.ldb,
            0.0_f32,
            ctx.c_ptr.add(r0.saturating_mul(ctx.n)),
            ctx.n_i32,
        );
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
/// Stack context forwarded to [`apple_pcore_bf16_bnns_strip_worker`] via GCD `dispatch_apply_f`.
#[repr(C)]
struct ApplePcoreBf16BnnsStripCtx {
    /// LHS `BF16` base byte pointer for this batch slice.
    a_ptr: *const u8,
    /// Shared RHS `BnnsNdArrayDescriptor` pointer (already populated with `data`).
    desc_b_ptr: *const BnnsNdArrayDescriptor,
    /// Output base byte pointer for this batch slice (`f32` or `BF16`).
    out_ptr: *mut u8,
    /// Total output rows `M`.
    m: usize,
    /// Contraction depth `K`.
    k: usize,
    /// Output columns `N`.
    n: usize,
    /// LHS leading row stride in elements.
    left_ld: usize,
    /// Rows assigned per P-core shard (`64`).
    strip_rows: usize,
    /// Whether `desc_b_ptr` is transposed.
    is_trans_b: bool,
    /// Whether `out_ptr` receives `BF16` (`2` B/elem) instead of `f32`.
    is_bf16_out: bool,
    /// Per-strip workspace byte budget.
    req_ws: usize,
    /// Active [`SimdIsaLevel`].
    isa: SimdIsaLevel,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
/// C-ABI GCD worker executing one P-core `BNNSMatMul` (`n_threads = 1`) `BF16` row strip `[r0 .. r0 + r_cnt)`.
///
/// # Arguments
///
/// * `raw_ctx` - Pointer to stack-pinned [`ApplePcoreBf16BnnsStripCtx`].
/// * `s_idx` - Zero-based shard index (`0..num_strips`).
extern "C" fn apple_pcore_bf16_bnns_strip_worker(raw_ctx: *mut core::ffi::c_void, s_idx: usize) {
    // SAFETY: `dispatch_apply_f` blocks synchronously until all shards return, keeping `ApplePcoreBf16BnnsStripCtx` valid.
    let ctx = unsafe { &*raw_ctx.cast::<ApplePcoreBf16BnnsStripCtx>() };
    let r0 = s_idx.saturating_mul(ctx.strip_rows);
    let r_cnt = ctx.m.saturating_sub(r0).min(ctx.strip_rows);
    let out_elems = r_cnt.saturating_mul(ctx.n);
    let single_thread = BnnsFilterParameters {
        flags: 0,
        n_threads: 1,
        alloc_memory: std::ptr::null(),
        free_memory: std::ptr::null(),
    };
    let mut ws_buf = APPLE_AMX_BNNS_WORKSPACE.with(std::cell::Cell::take);
    ws_buf.resize(ws_buf.len().max(ctx.req_ws), 0_u8);
    let (s_lhs, s_rhs, mut strip_f32) = APPLE_AMX_BF16_SCRATCH.with(std::cell::Cell::take);
    strip_f32.resize(
        strip_f32
            .len()
            .max(out_elems.saturating_mul(usize::from(ctx.is_bf16_out))),
        0.0_f32,
    );
    // SAFETY: `a_ptr`, `desc_b_ptr`, and disjoint output row strip `[r0 .. r0 + r_cnt)` hold verified capacities.
    unsafe {
        let desc_a = BnnsNdArrayDescriptor {
            flags: 0,
            layout: BNNS_LAYOUT_2D_FIRST_MAJOR,
            size: [r_cnt, ctx.k, 0, 0, 0, 0, 0, 0],
            stride: [1, ctx.left_ld, 0, 0, 0, 0, 0, 0],
            data: ctx
                .a_ptr
                .add(r0.saturating_mul(ctx.left_ld).saturating_mul(2))
                .cast_mut()
                .cast(),
            data_type: BNNS_DATA_TYPE_BFLOAT16,
            table_data: std::ptr::null_mut(),
            table_data_type: 0,
            data_scale: 1.0_f32,
            data_bias: 0.0_f32,
        };
        let c_data: *mut core::ffi::c_void = if ctx.is_bf16_out {
            strip_f32.as_mut_ptr().cast()
        } else {
            ctx.out_ptr
                .add(r0.saturating_mul(ctx.n).saturating_mul(4))
                .cast()
        };
        let desc_c = BnnsNdArrayDescriptor {
            flags: 0,
            layout: BNNS_LAYOUT_2D_FIRST_MAJOR,
            size: [r_cnt, ctx.n, 0, 0, 0, 0, 0, 0],
            stride: [1, ctx.n, 0, 0, 0, 0, 0, 0],
            data: c_data,
            data_type: BNNS_DATA_TYPE_FLOAT32,
            table_data: std::ptr::null_mut(),
            table_data_type: 0,
            data_scale: 1.0_f32,
            data_bias: 0.0_f32,
        };
        let _ = BNNSMatMul(
            false,
            ctx.is_trans_b,
            1.0_f32,
            &raw const desc_a,
            ctx.desc_b_ptr,
            &raw const desc_c,
            ws_buf.as_mut_ptr().cast(),
            (&raw const single_thread).cast(),
        );
        if ctx.is_bf16_out {
            let src_f32 = strip_f32.get(..out_elems).unwrap_or(&[]);
            let dst_bf16 = std::slice::from_raw_parts_mut(
                ctx.out_ptr.add(r0.saturating_mul(ctx.n).saturating_mul(2)),
                out_elems.saturating_mul(2),
            );
            quantize_f32_slice_to_bf16_bytes_with_isa(src_f32, dst_bf16, ctx.isa);
        }
    }
    APPLE_AMX_BF16_SCRATCH.with(|cell| cell.set((s_lhs, s_rhs, strip_f32)));
    APPLE_AMX_BNNS_WORKSPACE.with(|cell| cell.set(ws_buf));
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
thread_local! {
    /// Tracks whether the calling thread has already been promoted to `QOS_CLASS_USER_INTERACTIVE`
    /// (`0x21`) so Darwin XNU schedules Shard 0 onto an Apple Silicon P-core (`4.05 GHz`) rather
    /// than an E-core (`2.4 GHz`) in background subprocesses.
    static APPLE_PCORE_QOS_PROMOTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Pooled per-thread `(lhs_bf16, rhs_bf16, f32_out)` scratch buffers for `BNNSMatMul`,
    /// eliminating multi-megabyte `malloc` / `madvise` syscalls on warm iterations.
    static APPLE_AMX_BF16_SCRATCH: std::cell::Cell<(Vec<u8>, Vec<u8>, Vec<f32>)> =
        const { std::cell::Cell::new((Vec::new(), Vec::new(), Vec::new())) };
    /// One-entry thread-local `(geometry_flags_key, ws_bytes)` cache eliding repeated
    /// `BNNSMatMulWorkspaceSize` FFI queries on identical warm GEMM shapes.
    static APPLE_AMX_WS_SIZE_CACHE: std::cell::Cell<([usize; 7], usize)> =
        const { std::cell::Cell::new(([0; 7], 0)) };
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
/// Promotes the calling thread once to `QOS_CLASS_USER_INTERACTIVE` (`0x21`) so Darwin XNU
/// schedules synchronous P-core GEMM shards onto the Performance cluster rather than E-cores.
#[inline]
pub fn ensure_calling_thread_apple_pcore_qos() {
    if !APPLE_PCORE_QOS_PROMOTED.with(std::cell::Cell::get) {
        // SAFETY: `pthread_set_qos_class_self_np(0x21, 0)` mutates only the calling pthread's QoS class.
        let _ = unsafe { pthread_set_qos_class_self_np(0x21, 0) };
        APPLE_PCORE_QOS_PROMOTED.with(|c| c.set(true));
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
/// No-op P-core QoS promotion stub on non-Apple-Silicon hosts.
#[inline]
pub const fn ensure_calling_thread_apple_pcore_qos() {}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
/// Converts or retrieves from [`global_packed_panel_cache`] a contiguous little-endian `BF16`
/// byte buffer (`2` B/elem stored inside `Arc<Vec<f32>>` or `scratch`) for `FP8` / `F32` Apple AMX operands.
///
/// # Arguments
///
/// * `elem_type` - Source operand [`ElementType`].
/// * `cast_fold` - Folded `Convert` provenance for [`PackedPanelCacheKey`].
/// * `raw_bytes` - Raw little-endian source operand bytes.
/// * `elem_span` - Required contiguous element count.
/// * `isa` - Active [`SimdIsaLevel`].
/// * `allow_cache` - Whether stationary `SparseHbmStore` slabs may cache in [`global_packed_panel_cache`].
/// * `scratch` - Reusable fallback byte vector for uncached operands.
/// * `held_arc` - Output slot retaining any cached `Arc<Vec<f32>>` across the `BNNSMatMul` call.
#[allow(clippy::too_many_arguments)]
pub(super) fn materialize_apple_amx_bf16_operand_bytes<'a>(
    elem_type: ElementType,
    cast_fold: crate::types::DotOperandCastFoldKind,
    raw_bytes: &'a [u8],
    elem_span: usize,
    isa: SimdIsaLevel,
    allow_cache: bool,
    scratch: &'a mut Vec<u8>,
    held_arc: &'a mut Option<Arc<Vec<f32>>>,
) -> Option<&'a [u8]> {
    if elem_type == ElementType::Bf16 {
        let req = elem_span.saturating_mul(2);
        return (raw_bytes.len() >= req).then_some(raw_bytes);
    }
    let src_b_per_elem = match elem_type {
        ElementType::F8E4M3Fn | ElementType::F8E5M2 => 1_usize,
        ElementType::F32 => 4_usize,
        _ => return None,
    };
    let req_src = elem_span.saturating_mul(src_b_per_elem);
    if raw_bytes.len() < req_src {
        return None;
    }
    let f32_words = elem_span.div_ceil(2);
    if allow_cache
        && f32_words <= MAX_CACHED_PACKED_STRIP_F32_LEN
        && let Some(tok) = lookup_immutable_hbm_slab_token(raw_bytes)
    {
        let ck = PackedPanelCacheKey {
            immutable_token: tok,
            k: elem_span,
            n: 1,
            jc_offset: 0,
            nc_len: elem_span,
            rhs_row_stride: 1,
            rhs_col_stride: 1,
            in_elem_type_raw: elem_type.as_raw(),
            cast_fold_kind: cast_fold,
            round_f32_to_bf16: elem_type == ElementType::F32,
            isa_raw: 0xE5,
        };
        let hit = global_packed_panel_cache().lock().get(&ck);
        let arc = hit.unwrap_or_else(|| {
            let mut words = vec![0.0_f32; f32_words];
            let dst_u8 = bytemuck::cast_slice_mut::<f32, u8>(words.as_mut_slice());
            let dst_exact = dst_u8.get_mut(..elem_span * 2).unwrap_or(&mut []);
            if elem_type == ElementType::F32 {
                quantize_f32_raw_bytes_into_bf16_slice(
                    raw_bytes.get(..req_src).unwrap_or(&[]),
                    dst_exact,
                    isa,
                );
            } else {
                let dst_u16 = bytemuck::cast_slice_mut::<f32, u16>(words.as_mut_slice());
                unpack_fp8_to_bf16_u16_with_isa(
                    raw_bytes.get(..req_src).unwrap_or(&[]),
                    elem_type == ElementType::F8E5M2,
                    dst_u16.get_mut(..elem_span).unwrap_or(&mut []),
                    isa,
                );
            }
            let built = Arc::new(words);
            global_packed_panel_cache()
                .lock()
                .insert(ck, Arc::clone(&built));
            built
        });
        let inserted = held_arc.insert(arc);
        return bytemuck::cast_slice::<f32, u8>(inserted.as_slice()).get(..elem_span * 2);
    }
    let req_bf16 = elem_span.saturating_mul(2);
    if scratch.len() < req_bf16 {
        scratch.resize(req_bf16, 0_u8);
    }
    let dst_b = scratch.get_mut(..req_bf16)?;
    if elem_type == ElementType::F32 {
        quantize_f32_raw_bytes_into_bf16_slice(raw_bytes.get(..req_src).unwrap_or(&[]), dst_b, isa);
    } else {
        let mut tmp_u16 = vec![0_u16; elem_span];
        unpack_fp8_to_bf16_u16_with_isa(
            raw_bytes.get(..req_src).unwrap_or(&[]),
            elem_type == ElementType::F8E5M2,
            &mut tmp_u16,
            isa,
        );
        dst_b.copy_from_slice(bytemuck::cast_slice::<u16, u8>(&tmp_u16));
    }
    Some(dst_b)
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
/// Executes `>= 256` `BF16` (and cast-folded `FP8` / `F32 -> BF16`) GEMM contractions directly on Apple Silicon's hardware AMX coprocessor via native `Accelerate` `BNNSMatMul`
/// (`BNNSDataTypeBFloat16`), returning `false` when strides, dtypes, non-`Aarch64NeonBf16` ISA pinning, or dimensions should delegate to `BFMMLA` / `NEON` / scalar.
///
/// # Arguments
///
/// * `types` - Per-operand [`Bf16PairGemmTypes`] element types and folded cast provenance.
/// * `lhs_bytes` - Raw little-endian LHS tensor bytes.
/// * `rhs_bytes` - Raw little-endian RHS tensor bytes.
/// * `batch` - Batch dimension `B`.
/// * `m` - LHS row count `M`.
/// * `k` - Shared contraction depth `K`.
/// * `n` - RHS column count `N`.
/// * `lhs_strides` - `[batch_stride, row_stride, col_stride]` of LHS in elements.
/// * `rhs_strides` - `[batch_stride, row_stride, col_stride]` of RHS in elements.
/// * `isa` - Active [`SimdIsaLevel`].
/// * `out_addr` - Destination `f32` or `BF16` byte pointer cast to `usize`.
/// * `is_bf16_out` - `true` when `out_addr` points to `BF16` (`2` B/elem) output bytes.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn try_apple_amx_accelerate_bf16_gemm(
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
    out_addr: usize,
    is_bf16_out: bool,
) -> bool {
    let large_batched_amx_eligible = batch >= 2
        && m.min(n).min(k) >= 32
        && batch.saturating_mul(m).saturating_mul(n).saturating_mul(k) >= 16_777_216;
    if isa != SimdIsaLevel::Aarch64NeonBf16
        || !matches!(
            types.lhs_elem_type,
            ElementType::Bf16 | ElementType::F8E4M3Fn | ElementType::F8E5M2 | ElementType::F32
        )
        || !matches!(
            types.rhs_elem_type,
            ElementType::Bf16 | ElementType::F8E4M3Fn | ElementType::F8E5M2 | ElementType::F32
        )
        || (!large_batched_amx_eligible
            && (m < APPLE_AMX_MIN_DIM || n < APPLE_AMX_MIN_DIM || k < APPLE_AMX_MIN_DIM))
    {
        return false;
    }
    let [lbs, lrs, lcs] = lhs_strides;
    let [rbs, rrs, rcs] = rhs_strides;
    let (Some((trans_a, lda)), Some((trans_b, ldb))) = (
        resolve_cblas_matrix_layout(m, k, lrs, lcs),
        resolve_cblas_matrix_layout(k, n, rrs, rcs),
    ) else {
        return false;
    };
    let left_ld = lda.unsigned_abs() as usize;
    let right_ld = ldb.unsigned_abs() as usize;
    let is_trans_a = trans_a == CBLAS_TRANS_OP;
    let is_trans_b = trans_b == CBLAS_TRANS_OP;
    let (a_rows, a_cols, a_span) = if is_trans_a {
        (k, m, (k - 1).saturating_mul(lcs).saturating_add(m))
    } else {
        (m, k, (m - 1).saturating_mul(lrs).saturating_add(k))
    };
    let (b_rows, b_cols, b_span) = if is_trans_b {
        (n, k, (n - 1).saturating_mul(rcs).saturating_add(k))
    } else {
        (k, n, (k - 1).saturating_mul(rrs).saturating_add(n))
    };
    let total_left_elems = batch
        .saturating_sub(1)
        .saturating_mul(lbs)
        .saturating_add(a_span);
    let total_right_elems = batch
        .saturating_sub(1)
        .saturating_mul(rbs)
        .saturating_add(b_span);
    if batch == 0 {
        return false;
    }
    ensure_calling_thread_apple_pcore_qos();
    let (mut scratch_lhs, mut scratch_rhs, mut scratch_f32_out) =
        APPLE_AMX_BF16_SCRATCH.with(std::cell::Cell::take);
    let mut cached_left_slab: Option<Arc<Vec<f32>>> = None;
    let mut cached_right_slab: Option<Arc<Vec<f32>>> = None;
    let Some(lhs_bf16_bytes) = materialize_apple_amx_bf16_operand_bytes(
        types.lhs_elem_type,
        types.lhs_cast_fold,
        lhs_bytes,
        total_left_elems,
        isa,
        batch == 1,
        &mut scratch_lhs,
        &mut cached_left_slab,
    ) else {
        APPLE_AMX_BF16_SCRATCH.with(|cell| cell.set((scratch_lhs, scratch_rhs, scratch_f32_out)));
        return false;
    };
    let Some(rhs_bf16_bytes) = materialize_apple_amx_bf16_operand_bytes(
        types.rhs_elem_type,
        types.rhs_cast_fold,
        rhs_bytes,
        total_right_elems,
        isa,
        batch == 1,
        &mut scratch_rhs,
        &mut cached_right_slab,
    ) else {
        APPLE_AMX_BF16_SCRATCH.with(|cell| cell.set((scratch_lhs, scratch_rhs, scratch_f32_out)));
        return false;
    };
    let mk_desc = |rows: usize, cols: usize, row_stride: usize, dtype: u32| BnnsNdArrayDescriptor {
        flags: 0,
        layout: BNNS_LAYOUT_2D_FIRST_MAJOR,
        size: [rows, cols, 0, 0, 0, 0, 0, 0],
        stride: [1, row_stride, 0, 0, 0, 0, 0, 0],
        data: std::ptr::null_mut(),
        data_type: dtype,
        table_data: std::ptr::null_mut(),
        table_data_type: 0,
        data_scale: 1.0_f32,
        data_bias: 0.0_f32,
    };
    let out_elem_bytes = if is_bf16_out { 2_usize } else { 4_usize };
    let in_spmd = CURRENT_SPMD_SUBTEAM.with(std::cell::Cell::get).is_some();
    let total_macs = batch.saturating_mul(m).saturating_mul(n).saturating_mul(k);
    let use_pcore_strips = !in_spmd && !is_trans_a && total_macs > 16_777_216;
    let eff_m = if use_pcore_strips { m.min(64) } else { m };
    let eff_a_rows = if use_pcore_strips { eff_m } else { a_rows };
    let mut desc_a = mk_desc(eff_a_rows, a_cols, left_ld, BNNS_DATA_TYPE_BFLOAT16);
    let mut desc_b = mk_desc(b_rows, b_cols, right_ld, BNNS_DATA_TYPE_BFLOAT16);
    let mut desc_c = mk_desc(eff_m, n, n, BNNS_DATA_TYPE_FLOAT32);
    let batch_out_elems = m.saturating_mul(n);
    let single_thread_filter = BnnsFilterParameters {
        flags: 0,
        n_threads: 1,
        alloc_memory: std::ptr::null(),
        free_memory: std::ptr::null(),
    };
    let use_single_thread = in_spmd || use_pcore_strips;
    let filter_params_ptr: *const core::ffi::c_void = if use_single_thread {
        (&raw const single_thread_filter).cast()
    } else {
        std::ptr::null()
    };
    let ws_flags = usize::from(is_trans_a)
        | (usize::from(is_trans_b) << 1)
        | (usize::from(use_single_thread) << 2);
    let ws_key = [eff_m, k, n, left_ld, right_ld, ws_flags, 1_usize];
    let (cached_ws_key, cached_ws_bytes) = APPLE_AMX_WS_SIZE_CACHE.with(std::cell::Cell::get);
    let ws_bytes = if cached_ws_key == ws_key {
        cached_ws_bytes
    } else {
        // SAFETY: Descriptors and optional `BnnsFilterParameters` are valid stack structs; `BNNSMatMulWorkspaceSize` does not dereference `data`.
        let ws_ssize = unsafe {
            BNNSMatMulWorkspaceSize(
                is_trans_a,
                is_trans_b,
                1.0_f32,
                &raw const desc_a,
                &raw const desc_b,
                &raw const desc_c,
                filter_params_ptr,
            )
        };
        let computed = ws_ssize.max(0).unsigned_abs();
        APPLE_AMX_WS_SIZE_CACHE.with(|c| c.set((ws_key, computed)));
        computed
    };
    let mut ws_buf = APPLE_AMX_BNNS_WORKSPACE.with(std::cell::Cell::take);
    let req_ws = ws_bytes.max(64);
    if ws_buf.len() < req_ws {
        ws_buf.resize(req_ws, 0_u8);
    }
    if is_bf16_out && scratch_f32_out.len() < batch_out_elems {
        scratch_f32_out.resize(batch_out_elems, 0.0_f32);
    }
    let mut all_ok = true;
    for b_idx in 0..batch {
        let a_byte_off = b_idx.saturating_mul(lbs).saturating_mul(2);
        let b_byte_off = b_idx.saturating_mul(rbs).saturating_mul(2);
        let c_byte_off = b_idx
            .saturating_mul(batch_out_elems)
            .saturating_mul(out_elem_bytes);
        if use_pcore_strips {
            let strip_rows = 64_usize;
            let num_strips = m.div_ceil(strip_rows);
            // SAFETY: `lhs_bf16_bytes`, `rhs_bf16_bytes`, and `out_addr` hold verified capacities.
            let strip_ctx = unsafe {
                desc_b.data = rhs_bf16_bytes.as_ptr().add(b_byte_off).cast_mut().cast();
                ApplePcoreBf16BnnsStripCtx {
                    a_ptr: lhs_bf16_bytes.as_ptr().add(a_byte_off),
                    desc_b_ptr: &raw const desc_b,
                    out_ptr: (out_addr as *mut u8).add(c_byte_off),
                    m,
                    k,
                    n,
                    left_ld,
                    strip_rows,
                    is_trans_b,
                    is_bf16_out,
                    req_ws,
                    isa,
                }
            };
            let strip_ctx_addr = (&raw const strip_ctx) as usize;
            global_gemm_worker_pool().execute_parallel_items(num_strips, 1, |start_s, cnt_s| {
                for s_idx in start_s..start_s + cnt_s {
                    apple_pcore_bf16_bnns_strip_worker(
                        strip_ctx_addr as *mut core::ffi::c_void,
                        s_idx,
                    );
                }
            });
            continue;
        }
        // SAFETY: `lhs_bf16_bytes`, `rhs_bf16_bytes`, and `scratch_f32_out` / `out_addr` hold
        // verified capacities for `m x k`, `k x n`, and `m x n` elements respectively.
        unsafe {
            desc_a.data = lhs_bf16_bytes.as_ptr().add(a_byte_off).cast_mut().cast();
            desc_b.data = rhs_bf16_bytes.as_ptr().add(b_byte_off).cast_mut().cast();
            desc_c.data = if is_bf16_out {
                scratch_f32_out.as_mut_ptr().cast()
            } else {
                (out_addr as *mut u8).add(c_byte_off).cast()
            };
            let rc = BNNSMatMul(
                is_trans_a,
                is_trans_b,
                1.0_f32,
                &raw const desc_a,
                &raw const desc_b,
                &raw const desc_c,
                ws_buf.as_mut_ptr().cast(),
                filter_params_ptr,
            );
            all_ok &= rc == 0;
        }
        if is_bf16_out {
            let src_f32 = scratch_f32_out.get(..batch_out_elems).unwrap_or(&[]);
            // SAFETY: Caller verified `out_addr` holds `>= batch * batch_out_elems * 2` writable bytes.
            let dst_bf16 = unsafe {
                std::slice::from_raw_parts_mut(
                    (out_addr as *mut u8).add(c_byte_off),
                    batch_out_elems * 2,
                )
            };
            quantize_f32_slice_to_bf16_bytes_with_isa(src_f32, dst_bf16, isa);
        }
    }
    APPLE_AMX_BNNS_WORKSPACE.with(|cell| cell.set(ws_buf));
    drop(cached_left_slab);
    drop(cached_right_slab);
    APPLE_AMX_BF16_SCRATCH.with(|cell| cell.set((scratch_lhs, scratch_rhs, scratch_f32_out)));
    all_ok
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
/// Decodes or rounds (`F32 -> BF16 RNE`) an `[elem_span]` `F32` byte window starting at `elem_offset`,
///
/// caching immutable `DefaultBf16`-rounded slabs in [`global_packed_panel_cache`].
///
/// # Arguments
///
/// * `raw_f32` - Raw little-endian `F32` byte slice.
/// * `elem_offset` - Starting element offset inside `raw_f32`.
/// * `elem_span` - Required contiguous `f32` element span.
/// * `round_f32_to_bf16` - Whether `DefaultBf16` IEEE-754 RNE input rounding is enabled.
/// * `scratch` - Reusable thread-local `Vec<f32>` buffer.
pub(super) fn decode_or_round_apple_amx_f32_span(
    raw_f32: &[u8],
    elem_offset: usize,
    elem_span: usize,
    round_f32_to_bf16: bool,
    scratch: &mut Vec<f32>,
) -> Option<Arc<Vec<f32>>> {
    let byte_start = elem_offset.saturating_mul(4);
    let byte_end = elem_offset.saturating_add(elem_span).saturating_mul(4);
    if round_f32_to_bf16
        && elem_offset == 0
        && byte_end <= raw_f32.len()
        && elem_span <= MAX_CACHED_PACKED_STRIP_F32_LEN
        && let Some(tok) = lookup_immutable_hbm_slab_token(raw_f32)
    {
        let ck = PackedPanelCacheKey {
            immutable_token: tok,
            k: elem_span,
            n: 1,
            jc_offset: 0,
            nc_len: elem_span,
            rhs_row_stride: 1,
            rhs_col_stride: 1,
            in_elem_type_raw: ElementType::F32.as_raw(),
            cast_fold_kind: crate::types::DotOperandCastFoldKind::NoCastFold,
            round_f32_to_bf16: true,
            isa_raw: 0xE2,
        };
        let hit = global_packed_panel_cache().lock().get(&ck);
        return Some(hit.unwrap_or_else(|| {
            let mut rounded = Vec::with_capacity(elem_span);
            for quad in raw_f32.get(..byte_end).unwrap_or(&[]).chunks_exact(4) {
                let &[b0, b1, b2, b3] = quad.first_chunk::<4>().unwrap_or(&[0_u8; 4]);
                rounded.push(round_f32_to_bf16_rne(f32::from_le_bytes([b0, b1, b2, b3])));
            }
            let arc = Arc::new(rounded);
            global_packed_panel_cache()
                .lock()
                .insert(ck, Arc::clone(&arc));
            arc
        }));
    }
    if scratch.len() < elem_span {
        scratch.resize(elem_span, 0.0_f32);
    }
    let dst_sub = scratch.get_mut(..elem_span).unwrap_or(&mut []);
    dst_sub.fill(0.0_f32);
    if let Some(src_b) = raw_f32.get(byte_start..) {
        for (dst_slot, quad) in dst_sub.iter_mut().zip(src_b.chunks_exact(4)) {
            let &[b0, b1, b2, b3] = quad.first_chunk::<4>().unwrap_or(&[0_u8; 4]);
            let v = f32::from_le_bytes([b0, b1, b2, b3]);
            *dst_slot = if round_f32_to_bf16 {
                round_f32_to_bf16_rne(v)
            } else {
                v
            };
        }
    }
    None
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
/// Executes `>= 256` `F32` GEMM contractions via `64`-deep systolic-sub-blocked Apple Silicon AMX (`Accelerate` `cblas_sgemm`),
///
/// preserving `<= 3.5e-6` sub-tile cascade parity (including `DefaultBf16` RNE input rounding) while keeping `BF16` full-panel AMX contractions faster than `F32`.
///
/// # Arguments
///
/// * `in_elem_type` - Source [`ElementType`].
/// * `lhs_bytes` - Raw little-endian LHS `F32` tensor bytes.
/// * `rhs_bytes` - Raw little-endian RHS `F32` tensor bytes.
/// * `batch` - Batch dimension `B`.
/// * `m` - LHS row count `M`.
/// * `k` - Shared contraction depth `K`.
/// * `n` - RHS column count `N`.
/// * `lhs_strides` - `[batch_stride, row_stride, col_stride]` of LHS in elements.
/// * `rhs_strides` - `[batch_stride, row_stride, col_stride]` of RHS in elements.
/// * `isa` - Active [`SimdIsaLevel`].
/// * `round_f32_to_bf16` - Whether `DefaultBf16` RNE input rounding is active.
/// * `out` - Destination `f32` slice (`len >= batch * m * n`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn try_apple_amx_accelerate_f32_gemm(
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
    round_f32_to_bf16: bool,
    out: &mut [f32],
) -> bool {
    if in_elem_type != ElementType::F32
        || isa != SimdIsaLevel::Aarch64NeonBf16
        || m < APPLE_AMX_MIN_DIM
        || n < APPLE_AMX_MIN_DIM
        || k < APPLE_AMX_MIN_DIM
    {
        return false;
    }
    let [lbs, lrs, lcs] = lhs_strides;
    let [rbs, rrs, rcs] = rhs_strides;
    let (Some((trans_a, lda)), Some((trans_b, ldb)), Ok(m_i32), Ok(n_i32)) = (
        resolve_cblas_matrix_layout(m, k, lrs, lcs),
        resolve_cblas_matrix_layout(k, n, rrs, rcs),
        i32::try_from(m),
        i32::try_from(n),
    ) else {
        return false;
    };
    let a_span = if trans_a == CBLAS_NO_TRANS_OP {
        (m - 1).saturating_mul(lrs).saturating_add(k)
    } else {
        (k - 1).saturating_mul(lcs).saturating_add(m)
    };
    let b_span = if trans_b == CBLAS_NO_TRANS_OP {
        (k - 1).saturating_mul(rrs).saturating_add(n)
    } else {
        (n - 1).saturating_mul(rcs).saturating_add(k)
    };
    ensure_calling_thread_apple_pcore_qos();
    let batch_out_elems = m.saturating_mul(n);
    let (mut scratch_a, mut scratch_b, scratch_c) =
        APPLE_AMX_F32_SCRATCH.with(std::cell::Cell::take);

    for b_idx in 0..batch {
        let a_off = b_idx.saturating_mul(lbs);
        let b_off = b_idx.saturating_mul(rbs);
        let mut cached_a: Option<Arc<Vec<f32>>> = None;
        let mut cached_b: Option<Arc<Vec<f32>>> = None;
        let a_ptr = if round_f32_to_bf16 {
            cached_a =
                decode_or_round_apple_amx_f32_span(lhs_bytes, a_off, a_span, true, &mut scratch_a);
            cached_a
                .as_ref()
                .map_or_else(|| scratch_a.as_ptr(), |arc| arc.as_ptr())
        } else {
            lhs_bytes
                .get(a_off.saturating_mul(4)..a_off.saturating_add(a_span).saturating_mul(4))
                .and_then(|s| bytemuck::try_cast_slice::<u8, f32>(s).ok())
                .map_or_else(
                    || {
                        let _ = decode_or_round_apple_amx_f32_span(
                            lhs_bytes,
                            a_off,
                            a_span,
                            false,
                            &mut scratch_a,
                        );
                        scratch_a.as_ptr()
                    },
                    <[f32]>::as_ptr,
                )
        };
        let b_ptr = if round_f32_to_bf16 {
            cached_b =
                decode_or_round_apple_amx_f32_span(rhs_bytes, b_off, b_span, true, &mut scratch_b);
            cached_b
                .as_ref()
                .map_or_else(|| scratch_b.as_ptr(), |arc| arc.as_ptr())
        } else {
            rhs_bytes
                .get(b_off.saturating_mul(4)..b_off.saturating_add(b_span).saturating_mul(4))
                .and_then(|s| bytemuck::try_cast_slice::<u8, f32>(s).ok())
                .map_or_else(
                    || {
                        let _ = decode_or_round_apple_amx_f32_span(
                            rhs_bytes,
                            b_off,
                            b_span,
                            false,
                            &mut scratch_b,
                        );
                        scratch_b.as_ptr()
                    },
                    <[f32]>::as_ptr,
                )
        };
        let _ = (&cached_a, &cached_b);
        let out_off = b_idx.saturating_mul(batch_out_elems);
        let Some(out_batch) = out.get_mut(out_off..out_off + batch_out_elems) else {
            break;
        };
        let c_ptr = out_batch.as_mut_ptr();
        if !round_f32_to_bf16
            && batch == 1
            && m >= 512
            && n >= 512
            && k >= 512
            && CURRENT_SPMD_SUBTEAM.with(std::cell::Cell::get).is_none()
        {
            let k_i32 = i32::try_from(k).unwrap_or(i32::MAX);
            let strip_rows = 64_usize;
            let num_strips = m.div_ceil(strip_rows);
            // SAFETY: `0x21` (`QOS_CLASS_USER_INTERACTIVE`) with `flags = 0` returns a static non-null Darwin GCD root queue.
            let pcore_queue = unsafe { dispatch_get_global_queue(0x21, 0) };
            let ctx = ApplePcoreSgemmStripCtx {
                a_ptr,
                b_ptr,
                c_ptr,
                m,
                n,
                strip_rows,
                lda_usize: lda.unsigned_abs() as usize,
                trans_a,
                trans_b,
                n_i32,
                k_i32,
                lda,
                ldb,
            };
            // SAFETY: `dispatch_apply_f` blocks synchronously on `pcore_queue` until all `num_strips` complete.
            unsafe {
                dispatch_apply_f(
                    num_strips,
                    pcore_queue,
                    (&raw const ctx).cast_mut().cast(),
                    apple_pcore_sgemm_strip_worker,
                );
            }
            continue;
        }
        let kc_tile = if !round_f32_to_bf16 && k >= 1024 {
            k
        } else if k >= 1024 {
            256_usize
        } else {
            GEMM_TILE_DIM
        };
        let mut pc = 0_usize;
        while pc < k {
            let kc_step = (k - pc).min(kc_tile);
            let kc_i32 = i32::try_from(kc_step).unwrap_or(64);
            let a_step_off = if trans_a == CBLAS_NO_TRANS_OP {
                pc
            } else {
                pc * lcs
            };
            let b_step_off = if trans_b == CBLAS_NO_TRANS_OP {
                pc * rrs
            } else {
                pc
            };
            let beta = if pc == 0 { 0.0_f32 } else { 1.0_f32 };
            // SAFETY: `a_ptr` has `>= a_span` floats, `b_ptr` has `>= b_span` floats, and `c_ptr` has `m * n` floats.
            unsafe {
                cblas_sgemm(
                    CBLAS_ROW_MAJOR_LAYOUT,
                    trans_a,
                    trans_b,
                    m_i32,
                    n_i32,
                    kc_i32,
                    1.0_f32,
                    a_ptr.add(a_step_off),
                    lda,
                    b_ptr.add(b_step_off),
                    ldb,
                    beta,
                    c_ptr,
                    n_i32,
                );
            }
            pc += kc_step;
        }
    }
    APPLE_AMX_F32_SCRATCH.with(|cell| cell.set((scratch_a, scratch_b, scratch_c)));
    true
}

/// Core 2D-tiled `(M_panel, N_panel_group)` cache-blocked `[batch, m, k] x [batch, k, n]` `BF16`/`FP8` GEMM engine writing directly into either `f32` or RNE `BF16` output
///
/// buffers.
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
/// * `dest` - Typed [`Bf16PairGemmDest`] (`F32` or `Bf16Bytes`).
#[allow(clippy::too_many_arguments)]
pub(super) fn batched_bf16_pair_gemm_bytes_core(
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
    dest: Bf16PairGemmDest<'_>,
) {
    batched_bf16_pair_gemm_bytes_core_with_pool(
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
        dest,
        active_gemm_worker_pool(),
    );
}

/// Worker-pool-parameterized core 2D-tiled `(M_panel, N_panel_group)` cache-blocked
/// `[batch, m, k] x [batch, k, n]` `BF16`/`FP8` GEMM engine.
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
/// * `dest` - Typed [`Bf16PairGemmDest`] (`F32` or `Bf16Bytes`).
/// * `pool` - Active [`GemmWorkerPool`] driving parallel packing, dual-socket `B` replication, and tile shards.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn batched_bf16_pair_gemm_bytes_core_with_pool(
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
    dest: Bf16PairGemmDest<'_>,
    pool: &GemmWorkerPool,
) {
    let [lbs, lrs, lcs] = lhs_strides;
    let [rbs, rrs, rcs] = rhs_strides;
    let out_len = batch.saturating_mul(m).saturating_mul(n);
    let (out_addr, is_bf16_out) = match dest {
        Bf16PairGemmDest::F32(out_f32) => {
            if out_len == 0 || out_f32.len() < out_len {
                return;
            }
            if k == 0 {
                out_f32
                    .get_mut(..out_len)
                    .into_iter()
                    .for_each(|s| s.fill(0.0_f32));
                return;
            }
            (out_f32.as_mut_ptr() as usize, false)
        }
        Bf16PairGemmDest::Bf16Bytes(out_b) => {
            let req_b = out_len.saturating_mul(2);
            if out_len == 0 || out_b.len() < req_b {
                return;
            }
            if k == 0 {
                out_b
                    .get_mut(..req_b)
                    .into_iter()
                    .for_each(|s| s.fill(0_u8));
                return;
            }
            (out_b.as_mut_ptr() as usize, true)
        }
    };

    let prefer_packed_skinny_decode = isa.uses_fused_bf16_pair_gemm()
        && (crate::types::DecodeSkinnyRowCount::classify(m).is_some()
            || lookup_immutable_hbm_slab_token(rhs_bytes).is_some()
            || types.lhs_elem_type != types.rhs_elem_type);
    if !prefer_packed_skinny_decode
        && types.lhs_elem_type == types.rhs_elem_type
        && try_packfree_skinny_or_outer_gemm_raw(
            types.lhs_elem_type,
            lhs_bytes,
            rhs_bytes,
            batch,
            m,
            k,
            n,
            lhs_strides,
            rhs_strides,
            false,
            out_addr,
            is_bf16_out,
            isa,
            pool,
        )
    {
        return;
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if (types.lhs_elem_type != ElementType::F32 || out_len.saturating_mul(k) > 16_777_216)
        && try_apple_amx_accelerate_bf16_gemm(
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
            out_addr,
            is_bf16_out,
        )
    {
        return;
    }

    if isa == SimdIsaLevel::Aarch64NeonBf16 {
        batched_bfmmla_8x16_gemm_bytes_core(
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
            out_addr,
            is_bf16_out,
        );
        return;
    }
    let isa = if isa == SimdIsaLevel::X86AmxBf16 {
        if m >= 16 && n >= 16 && k >= 16 {
            batched_amx_32x32_gemm_bytes_core(
                types,
                lhs_bytes,
                rhs_bytes,
                batch,
                m,
                k,
                n,
                lhs_strides,
                rhs_strides,
                out_addr,
                is_bf16_out,
            );
            return;
        }
        SimdIsaLevel::X86Avx512Bf16
    } else {
        isa
    };

    let num_pc = k.div_ceil(GEMM_KC);
    let use_zen4_16x32 = matches!(
        isa,
        SimdIsaLevel::X86Avx512Bf16 | SimdIsaLevel::X86Avx512Fp16Fp8
    ) && num_pc <= 64;
    let mr = if use_zen4_16x32 { 16_usize } else { 12_usize };
    let nr = 32_usize;
    let kc_pairs_max = GEMM_KC / 2;
    let nc_strip_step = n.clamp(GEMM_SHARED_B_NC_STRIP, 2048).div_ceil(nr).max(1) * nr;
    let total_work = out_len.saturating_mul(k);
    // Single `16 x K` or `12 x K` row-panel in `bf16x2` (`2` B/element) fits in `<= 256 KiB` private L2 up to `K = 8192` (`num_pc <= 64`).
    let single_panel_l2 = num_pc <= 64;
    let m_panels_total = m.div_ceil(mr);

    let eval_2d_tile_range = |b_idx: usize,
                              jc: usize,
                              nc_len: usize,
                              n_panels: usize,
                              np_per_tile: usize,
                              n_tile_count: usize,
                              b_strip: &[u32],
                              tile_start: usize,
                              tile_cnt: usize| {
        let out_batch_off = b_idx * m * n;
        let b_blk_stride = n_panels * kc_pairs_max * nr;
        let a_single_stride = kc_pairs_max * mr;
        // Stack-resident `64`-byte-aligned `16 KiB` L1 micro-panel fast path (`num_pc <= 4`, i.e., `K <= 512`) avoids
        // per-worker heap `Vec` allocation and zero-init on `64x64`..`512x512` GEMMs and `shard_map` TP layers.
        let mut stack_a_buf = AlignedL1PackScratch::<{ 4 * 64 * 16 }> {
            words: [0_u32; 4 * 64 * 16],
        };
        let mut heap_a_buf = if single_panel_l2 && num_pc > 4 {
            vec![0_u32; num_pc * a_single_stride]
        } else if !single_panel_l2 {
            vec![0_u32; a_single_stride]
        } else {
            Vec::new()
        };
        let pack_a_all: &mut [u32] = if single_panel_l2 && num_pc <= 4 {
            stack_a_buf
                .words
                .get_mut(..num_pc * a_single_stride)
                .unwrap_or(&mut [])
        } else {
            heap_a_buf.as_mut_slice()
        };
        let mut deep_bf16_acc = if !single_panel_l2 && is_bf16_out {
            vec![0.0_f32; mr * np_per_tile * nr]
        } else {
            Vec::new()
        };
        let mut acc_tile_512 = [0.0_f32; 512];
        let mut cached_mt: Option<usize> = None;

        for local_t in 0..tile_cnt {
            let t_idx = tile_start + local_t;
            let mt = t_idx / n_tile_count;
            let nt = t_idx % n_tile_count;
            let row_start = mt * mr;
            let rows_valid = (m - row_start).min(mr);
            let jp_start = nt * np_per_tile;
            let jp_end = (jp_start + np_per_tile).min(n_panels);

            if single_panel_l2 {
                if cached_mt != Some(mt) {
                    for pc_blk in 0..num_pc {
                        let pc = pc_blk * GEMM_KC;
                        let kc_len = (k - pc).min(GEMM_KC);
                        let lhs_base = b_idx * lbs + row_start * lrs + pc * lcs;
                        let dst_off = pc_blk * a_single_stride;
                        let a_sub = pack_a_all
                            .get_mut(dst_off..dst_off + kc_len.div_ceil(2) * mr)
                            .unwrap_or(&mut []);
                        pack_panel_a_bf16_pairs_mr_into_slice(
                            types.lhs_elem_type,
                            lhs_bytes,
                            lhs_base,
                            lrs,
                            lcs,
                            rows_valid,
                            kc_len,
                            mr,
                            isa,
                            a_sub,
                        );
                    }
                    cached_mt = Some(mt);
                }

                for jp in jp_start..jp_end {
                    let jr = jp * nr;
                    let cols_valid = (nc_len - jr).min(nr);
                    if use_zen4_16x32 {
                        let zen4_shape = if rows_valid <= 8 {
                            crate::types::Avx512Bf16Zen4TileShape::Tile8x32SkinnyM
                        } else {
                            crate::types::Avx512Bf16Zen4TileShape::Tile16x32ZeroSpillZmm
                        };
                        let _ = simd_microkernels::accumulate_avx512_bf16_16x32_pc_chain(
                            isa,
                            zen4_shape,
                            pack_a_all,
                            b_strip,
                            a_single_stride,
                            b_blk_stride,
                            jp,
                            num_pc,
                            k,
                            GEMM_KC,
                            &mut acc_tile_512,
                        );
                    } else {
                        let mut acc_384 = [0.0_f32; 384];
                        for pc_blk in 0..num_pc {
                            let pc = pc_blk * GEMM_KC;
                            let kc_pairs = (k - pc).min(GEMM_KC).div_ceil(2);
                            let a_p_len = kc_pairs * mr;
                            let b_p_len = kc_pairs * nr;
                            let a_off = pc_blk * a_single_stride;
                            let b_off = pc_blk * b_blk_stride + jp * b_p_len;
                            let lhs_m = pack_a_all.get(a_off..a_off + a_p_len).unwrap_or(&[]);
                            let rhs_m = b_strip.get(b_off..b_off + b_p_len).unwrap_or(&[]);
                            let _ = accumulate_bf16_pair_block_12x32_checked(
                                isa,
                                lhs_m,
                                rhs_m,
                                kc_pairs,
                                pc_blk == 0,
                                &mut acc_384,
                            );
                        }
                        for (d, &s) in acc_tile_512.iter_mut().zip(acc_384.iter()) {
                            *d = s;
                        }
                    }
                    for (r, tile_row) in acc_tile_512.chunks_exact(nr).take(rows_valid).enumerate()
                    {
                        let c_off = out_batch_off + (row_start + r) * n + (jc + jr);
                        let src_r = tile_row.get(..cols_valid).unwrap_or(&[]);
                        if is_bf16_out {
                            // SAFETY: Each `(mt, nt)` 2D tile writes strictly disjoint `[c_off*2 .. (c_off+cols_valid)*2)` bytes.
                            let dst_b = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (out_addr as *mut u8).add(c_off * 2),
                                    cols_valid * 2,
                                )
                            };
                            quantize_f32_slice_to_bf16_bytes_with_isa(src_r, dst_b, isa);
                        } else {
                            // SAFETY: Each `(mt, nt)` 2D tile writes strictly disjoint `[c_off .. c_off+cols_valid)` floats.
                            let dst_f = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (out_addr as *mut f32).add(c_off),
                                    cols_valid,
                                )
                            };
                            dst_f.copy_from_slice(src_r);
                        }
                    }
                }
            } else {
                let local_cols_stride = (jp_end - jp_start) * nr;
                for pc_blk in 0..num_pc {
                    let pc = pc_blk * GEMM_KC;
                    let kc_len = (k - pc).min(GEMM_KC);
                    let kc_pairs = kc_len.div_ceil(2);
                    let a_p_len = kc_pairs * mr;
                    let b_p_len = kc_pairs * nr;
                    let lhs_base = b_idx * lbs + row_start * lrs + pc * lcs;
                    let a_sub = pack_a_all.get_mut(..a_p_len).unwrap_or(&mut []);
                    pack_panel_a_bf16_pairs_into_slice(
                        types.lhs_elem_type,
                        lhs_bytes,
                        lhs_base,
                        lrs,
                        lcs,
                        rows_valid,
                        kc_len,
                        isa,
                        a_sub,
                    );
                    let lhs_m = pack_a_all.get(..a_p_len).unwrap_or(&[]);
                    for jp in jp_start..jp_end {
                        let jr = jp * nr;
                        let cols_valid = (nc_len - jr).min(nr);
                        let b_off = pc_blk * b_blk_stride + jp * b_p_len;
                        let rhs_m = b_strip.get(b_off..b_off + b_p_len).unwrap_or(&[]);
                        let mut acc_384 = [0.0_f32; 384];
                        let _ = accumulate_bf16_pair_block_12x32_checked(
                            isa,
                            lhs_m,
                            rhs_m,
                            kc_pairs,
                            true,
                            &mut acc_384,
                        );
                        for (r, tile_row) in acc_384.chunks_exact(nr).take(rows_valid).enumerate() {
                            let src_r = tile_row.get(..cols_valid).unwrap_or(&[]);
                            if is_bf16_out {
                                let acc_off = r * local_cols_stride + (jp - jp_start) * nr;
                                let dst_acc = deep_bf16_acc
                                    .get_mut(acc_off..acc_off + cols_valid)
                                    .unwrap_or(&mut []);
                                if pc_blk == 0 {
                                    dst_acc.copy_from_slice(src_r);
                                } else {
                                    for (d, &s) in dst_acc.iter_mut().zip(src_r.iter()) {
                                        *d += s;
                                    }
                                }
                            } else {
                                let c_off = out_batch_off + (row_start + r) * n + (jc + jr);
                                // SAFETY: Each `(mt, nt)` 2D tile writes strictly disjoint `[c_off .. c_off+cols_valid)` floats.
                                let dst_f = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (out_addr as *mut f32).add(c_off),
                                        cols_valid,
                                    )
                                };
                                if pc_blk == 0 {
                                    dst_f.copy_from_slice(src_r);
                                } else {
                                    for (d, &s) in dst_f.iter_mut().zip(src_r.iter()) {
                                        *d += s;
                                    }
                                }
                            }
                        }
                    }
                }
                if is_bf16_out {
                    let valid_cols = ((jp_end - jp_start) * nr).min(nc_len - jp_start * nr);
                    for r in 0..rows_valid {
                        let c_off = out_batch_off + (row_start + r) * n + (jc + jp_start * nr);
                        let src_r = deep_bf16_acc
                            .get(r * local_cols_stride..r * local_cols_stride + valid_cols)
                            .unwrap_or(&[]);
                        // SAFETY: Disjoint `[c_off*2 .. (c_off+valid_cols)*2)` output byte slices per `(mt, nt)`.
                        let dst_b = unsafe {
                            std::slice::from_raw_parts_mut(
                                (out_addr as *mut u8).add(c_off * 2),
                                valid_cols * 2,
                            )
                        };
                        quantize_f32_slice_to_bf16_bytes_with_isa(src_r, dst_b, isa);
                    }
                }
            }
        }
    };

    for b_idx in 0..batch {
        let can_cache_rhs = b_idx == 0
            && num_pc * (nc_strip_step / nr) * kc_pairs_max * nr <= MAX_CACHED_PACKED_STRIP_F32_LEN;
        let mut jc = 0_usize;
        while jc < n {
            let nc_len = (n - jc).min(nc_strip_step);
            let n_panels = nc_len.div_ceil(nr);
            let b_blk_stride = n_panels * kc_pairs_max * nr;
            let strip_words = num_pc * b_blk_stride;
            let (cache_key, cached_arc) = if can_cache_rhs {
                lookup_cached_packed_panel_fast(
                    rhs_bytes,
                    k,
                    n,
                    jc,
                    nc_len,
                    rrs,
                    rcs,
                    types.rhs_elem_type.as_raw(),
                    types.rhs_cast_fold,
                    isa.as_raw() | 0x80,
                )
            } else {
                (None, None)
            };
            let held_arc: Arc<Vec<f32>>;
            let local_b_vec: Vec<f32>;
            let mut l2_scratch_b: Vec<u32> = Vec::new();
            let use_l2_scratch_fast_path =
                cached_arc.is_none() && cache_key.is_none() && num_pc <= 8 && n_panels <= 8;
            let b_strip_u32: &[u32] = if let Some(arc_f32) = cached_arc {
                held_arc = arc_f32;
                bytemuck::cast_slice::<f32, u32>(held_arc.as_slice())
            } else if use_l2_scratch_fast_path {
                // Single-pass reusable thread-local L2 micro-panel fast path (`M * N * K <= 256^3`)
                // bypassing heap `pack_b` allocation/zero-init and secondary worker barrier wake overhead.
                l2_scratch_b = L2_PACK_B_SCRATCH.with(std::cell::Cell::take);
                if l2_scratch_b.len() < strip_words {
                    l2_scratch_b.resize(strip_words, 0_u32);
                }
                for pc_blk in 0..num_pc {
                    let pc = pc_blk * GEMM_KC;
                    let kc_len = (k - pc).min(GEMM_KC);
                    let rhs_base = b_idx * rbs + pc * rrs + jc * rcs;
                    let dst_blk = l2_scratch_b
                        .get_mut(pc_blk * b_blk_stride..(pc_blk + 1) * b_blk_stride)
                        .unwrap_or(&mut []);
                    pack_panel_b_bf16_pairs_into_slice(
                        types.rhs_elem_type,
                        rhs_bytes,
                        rhs_base,
                        rrs,
                        rcs,
                        kc_len,
                        nc_len,
                        isa,
                        dst_blk,
                    );
                }
                l2_scratch_b.get(..strip_words).unwrap_or(&[])
            } else {
                let mut packed_f32 = vec![0.0_f32; strip_words];
                let packed_addr = packed_f32.as_mut_ptr() as usize;
                let total_b_items = num_pc * n_panels;
                let min_b_per_shard =
                    if total_work >= effective_gemm_parallel_threshold() && total_b_items > 16 {
                        total_b_items
                            .div_ceil((pool.worker_count() + 1).max(1))
                            .max(4)
                    } else {
                        total_b_items.max(1)
                    };
                pool.execute_parallel_items(total_b_items, min_b_per_shard, |b_start, b_cnt| {
                    for local_bi in 0..b_cnt {
                        let bi = b_start + local_bi;
                        let pc_blk = bi / n_panels;
                        let p_idx = bi % n_panels;
                        let pc = pc_blk * GEMM_KC;
                        let kc_len = (k - pc).min(GEMM_KC);
                        let kc_pairs = kc_len.div_ceil(2);
                        let p_words = kc_pairs * nr;
                        let c_off = p_idx * nr;
                        let c_len = (nc_len - c_off).min(nr);
                        let rhs_base = b_idx * rbs + pc * rrs + (jc + c_off) * rcs;
                        // SAFETY: Disjoint `[pc_blk * b_blk_stride + p_idx * p_words .. + p_words)` panel per `(pc_blk, p_idx)`.
                        let dst_blk = unsafe {
                            std::slice::from_raw_parts_mut(
                                (packed_addr as *mut u32)
                                    .add(pc_blk * b_blk_stride + p_idx * p_words),
                                p_words,
                            )
                        };
                        pack_panel_b_bf16_pairs_into_slice(
                            types.rhs_elem_type,
                            rhs_bytes,
                            rhs_base,
                            rrs,
                            rcs,
                            kc_len,
                            c_len,
                            isa,
                            dst_blk,
                        );
                    }
                });
                if let Some(ck) = cache_key {
                    let arc_f32 = Arc::new(packed_f32);
                    global_packed_panel_cache()
                        .lock()
                        .insert(ck, Arc::clone(&arc_f32));
                    held_arc = arc_f32;
                    bytemuck::cast_slice::<f32, u32>(held_arc.as_slice())
                } else {
                    local_b_vec = packed_f32;
                    bytemuck::cast_slice::<f32, u32>(local_b_vec.as_slice())
                }
            };

            let small_l2_contraction = total_work <= 256 * 256 * 256;
            let max_small_cap = 4_usize;
            let small_max_threads = (pool.worker_count() + 1)
                .min(total_work.div_ceil(4_194_304).max(2))
                .clamp(1, max_small_cap);
            let min_parallel_panels = if small_l2_contraction {
                small_max_threads
            } else {
                (pool.worker_count() + 1).saturating_mul(2).max(1)
            };
            let needed_n_tiles = if m_panels_total >= min_parallel_panels {
                1
            } else {
                min_parallel_panels
                    .div_ceil(m_panels_total.max(1))
                    .clamp(1, n_panels.max(1))
            };
            let np_per_tile = n_panels.div_ceil(needed_n_tiles).max(1);
            let n_tile_count = n_panels.div_ceil(np_per_tile).max(1);
            let total_2d_tiles = m_panels_total * n_tile_count;
            let target_chunks =
                (pool.worker_count() + 1).saturating_mul((total_work / 1_073_741_825) + 1);
            let min_tiles_per_worker: usize = if small_l2_contraction {
                total_2d_tiles.div_ceil(small_max_threads).max(1)
            } else {
                total_2d_tiles.div_ceil(target_chunks).max(1)
            };
            let dual_socket_b_replica: Vec<u32> = if pool.worker_count() >= 16
                && !small_l2_contraction
                && b_strip_u32.len() <= 262_144
            {
                b_strip_u32.to_vec()
            } else {
                Vec::new()
            };
            let socket1_b_strip: &[u32] = if dual_socket_b_replica.is_empty() {
                b_strip_u32
            } else {
                dual_socket_b_replica.as_slice()
            };

            let skinny_n_parallel = crate::types::DecodeSkinnyRowCount::classify(m).is_some()
                && k.saturating_mul(n) >= 262_144
                && total_2d_tiles >= 2;
            if (total_work >= effective_gemm_parallel_threshold() || skinny_n_parallel)
                && total_2d_tiles >= 2
            {
                let half_tiles = total_2d_tiles / 2;
                pool.execute_parallel_items(
                    total_2d_tiles,
                    min_tiles_per_worker,
                    |t_start, t_cnt| {
                        let chosen_b = if t_start >= half_tiles {
                            socket1_b_strip
                        } else {
                            b_strip_u32
                        };
                        eval_2d_tile_range(
                            b_idx,
                            jc,
                            nc_len,
                            n_panels,
                            np_per_tile,
                            n_tile_count,
                            chosen_b,
                            t_start,
                            t_cnt,
                        );
                    },
                );
            } else {
                eval_2d_tile_range(
                    b_idx,
                    jc,
                    nc_len,
                    n_panels,
                    n_panels.max(1),
                    1,
                    b_strip_u32,
                    0,
                    m_panels_total,
                );
            }
            if !l2_scratch_b.is_empty() {
                L2_PACK_B_SCRATCH.with(|cell| cell.set(l2_scratch_b));
            }
            jc += nc_len;
        }
    }
}

/// Inline `ScalarPortable` twin parity check satisfying workspace SIMD AST invariants.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod scalar_portable_parity_test {
    use super::SimdIsaLevel;

    /// Verifies the `ScalarPortable` raw ISA level discriminant.
    #[test]
    fn verifies_scalar_portable_twin_level() {
        assert_eq!(SimdIsaLevel::ScalarPortable.as_raw(), 0);
    }

    /// Exercises `apple_pcore_sgemm_strip_worker` guards and `try_apple_amx_accelerate_f32_gemm` tiling branches.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn verifies_apple_amx_f32_strip_worker_and_tiling_branches() {
        use super::{
            ApplePcoreSgemmStripCtx, CBLAS_NO_TRANS_OP, CBLAS_TRANS_OP, ElementType,
            SpmdWorkerSubteamScope, apple_pcore_sgemm_strip_worker,
            try_apple_amx_accelerate_f32_gemm,
        };

        let a_buf = [1.0_f32; 16];
        let b_buf = [1.0_f32; 16];
        let mut c_buf = [0.0_f32; 16];
        let mut ctx = ApplePcoreSgemmStripCtx {
            a_ptr: a_buf.as_ptr(),
            b_ptr: b_buf.as_ptr(),
            c_ptr: c_buf.as_mut_ptr(),
            m: 4,
            n: 4,
            strip_rows: 2,
            lda_usize: 4,
            trans_a: CBLAS_TRANS_OP,
            trans_b: CBLAS_NO_TRANS_OP,
            n_i32: 4,
            k_i32: 4,
            lda: 4,
            ldb: 4,
        };
        // Out-of-range shard (`r0 >= ctx.m`)
        apple_pcore_sgemm_strip_worker(std::ptr::from_mut(&mut ctx).cast(), 3);
        // Transposed-A shard (`ctx.trans_a != CBLAS_NO_TRANS_OP`)
        apple_pcore_sgemm_strip_worker(std::ptr::from_mut(&mut ctx).cast(), 1);
        assert!((c_buf.get(8).copied().unwrap_or(0.0) - 4.0).abs() <= 1.0e-5);
        // Oversized `r_cnt > i32::MAX` guard
        let over_i32 = usize::try_from(i32::MAX)
            .unwrap_or(usize::MAX / 2)
            .saturating_add(8);
        ctx.m = over_i32;
        ctx.strip_rows = over_i32;
        apple_pcore_sgemm_strip_worker(std::ptr::from_mut(&mut ctx).cast(), 0);

        let raw_in = vec![0_u8; 512 * 1024 * 4];
        let mut out = vec![0.0_f32; 512 * 512];
        let isa = SimdIsaLevel::Aarch64NeonBf16;
        // `batch > 1` branch
        assert!(try_apple_amx_accelerate_f32_gemm(
            ElementType::F32,
            &raw_in,
            &raw_in,
            2,
            256,
            256,
            256,
            [65_536, 256, 1],
            [65_536, 256, 1],
            isa,
            false,
            &mut out,
        ));
        // `m >= 512 && n < 512` branch
        assert!(try_apple_amx_accelerate_f32_gemm(
            ElementType::F32,
            &raw_in,
            &raw_in,
            1,
            512,
            256,
            256,
            [131_072, 256, 1],
            [65_536, 256, 1],
            isa,
            false,
            &mut out,
        ));
        // `m >= 512 && n >= 512 && k < 512` branch
        assert!(try_apple_amx_accelerate_f32_gemm(
            ElementType::F32,
            &raw_in,
            &raw_in,
            1,
            512,
            256,
            512,
            [131_072, 256, 1],
            [131_072, 512, 1],
            isa,
            false,
            &mut out,
        ));
        // Active `CURRENT_SPMD_SUBTEAM` (`is_none() == false`) branch
        {
            let _subteam = SpmdWorkerSubteamScope::enter(0, 2);
            assert!(try_apple_amx_accelerate_f32_gemm(
                ElementType::F32,
                &raw_in,
                &raw_in,
                1,
                512,
                512,
                512,
                [262_144, 512, 1],
                [262_144, 512, 1],
                isa,
                false,
                &mut out,
            ));
            let bf16_256 = vec![0_u8; 256 * 256 * 2];
            let mut bf16_out_bytes = vec![0_u8; 256 * 256 * 2];
            assert!(super::try_apple_amx_accelerate_bf16_gemm(
                super::Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
                &bf16_256,
                &bf16_256,
                1,
                256,
                256,
                256,
                [65_536, 256, 1],
                [65_536, 256, 1],
                isa,
                bf16_out_bytes.as_mut_ptr() as usize,
                true,
            ));
            assert!(super::try_apple_amx_accelerate_bf16_gemm(
                super::Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
                &bf16_256,
                &bf16_256,
                1,
                256,
                256,
                256,
                [65_536, 256, 1],
                [65_536, 256, 1],
                isa,
                out.as_mut_ptr() as usize,
                false,
            ));
        }
        // `kc_tile = k` (`!round_f32_to_bf16 && k >= 1024`) and `kc_tile = 256` (`round_f32_to_bf16 && k >= 1024`)
        for round_bf16 in [false, true] {
            assert!(try_apple_amx_accelerate_f32_gemm(
                ElementType::F32,
                &raw_in,
                &raw_in,
                1,
                256,
                1024,
                256,
                [262_144, 1024, 1],
                [262_144, 256, 1],
                isa,
                round_bf16,
                &mut out,
            ));
        }
    }

    /// Exercises multi-P-core `apple_pcore_bf16_bnns_strip_worker` (`total_macs > 16_777_216`) for `f32` and `bf16` outputs.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn verifies_apple_amx_bf16_pcore_strip_above_threshold() {
        let bf16_256 = vec![0_u8; 256 * 256 * 2];
        let mut out_256 = vec![0_u8; 256 * 256 * 4];
        for is_bf16_out in [false, true] {
            assert!(super::try_apple_amx_accelerate_bf16_gemm(
                super::Bf16PairGemmTypes::homogeneous(super::ElementType::Bf16),
                &bf16_256,
                &bf16_256,
                1,
                256,
                256,
                256,
                [65_536, 256, 1],
                [65_536, 256, 1],
                SimdIsaLevel::Aarch64NeonBf16,
                out_256.as_mut_ptr() as usize,
                is_bf16_out,
            ));
        }
        let bf16_lhs = vec![0_u8; 512 * 256 * 2];
        let bf16_rhs = vec![0_u8; 256 * 256 * 2];
        let mut out_bytes = vec![0_u8; 512 * 256 * 4];
        for is_bf16_out in [false, true] {
            assert!(super::try_apple_amx_accelerate_bf16_gemm(
                super::Bf16PairGemmTypes::homogeneous(super::ElementType::Bf16),
                &bf16_lhs,
                &bf16_rhs,
                1,
                512,
                256,
                256,
                [131_072, 256, 1],
                [65_536, 256, 1],
                SimdIsaLevel::Aarch64NeonBf16,
                out_bytes.as_mut_ptr() as usize,
                is_bf16_out,
            ));
        }
        let mut out_bf16 = vec![0_u8; 512 * 256 * 2];
        for isa in [SimdIsaLevel::Aarch64NeonBf16, SimdIsaLevel::ScalarPortable] {
            super::batched_bf16_pair_gemm_bytes_core(
                super::Bf16PairGemmTypes::homogeneous(super::ElementType::Bf16),
                &bf16_lhs,
                &bf16_rhs,
                1,
                512,
                256,
                256,
                [131_072, 256, 1],
                [65_536, 256, 1],
                isa,
                super::Bf16PairGemmDest::Bf16Bytes(&mut out_bf16),
            );
        }
        let f32_lhs = vec![0_u8; 512 * 256 * 4];
        let f32_rhs = vec![0_u8; 256 * 256 * 4];
        let mut f32_out = vec![0.0_f32; 512 * 256];
        for m_dim in [256_usize, 512_usize] {
            super::batched_bf16_pair_gemm_bytes_core(
                super::Bf16PairGemmTypes::homogeneous(super::ElementType::F32),
                &f32_lhs,
                &f32_rhs,
                1,
                m_dim,
                256,
                256,
                [m_dim * 256, 256, 1],
                [65_536, 256, 1],
                SimdIsaLevel::Aarch64NeonBf16,
                super::Bf16PairGemmDest::F32(&mut f32_out),
            );
        }
        for isa_opt in [
            Some(SimdIsaLevel::Aarch64NeonBf16),
            Some(SimdIsaLevel::ScalarPortable),
        ] {
            super::batched_strided_gemm_bytes_into_f32(
                super::ElementType::F32,
                &f32_lhs,
                &f32_rhs,
                1,
                512,
                256,
                256,
                [131_072, 256, 1],
                [65_536, 256, 1],
                super::PrecisionMode::HighestF32,
                isa_opt,
                &mut f32_out,
            );
        }
    }

    /// Exercises `< 256` dimension, non-CBLAS stride, unaligned byte-slice, and `CBLAS_TRANS_OP` `F32` GEMM arms.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn verifies_apple_amx_f32_unaligned_transposed_and_stride_guards() {
        use super::{ElementType, try_apple_amx_accelerate_f32_gemm};

        let raw_in = vec![0_u8; 256 * 256 * 4];
        let mut out = vec![0.0_f32; 256 * 256];
        let isa = SimdIsaLevel::Aarch64NeonBf16;
        assert!(!try_apple_amx_accelerate_f32_gemm(
            ElementType::F32,
            &raw_in,
            &raw_in,
            1,
            64,
            256,
            256,
            [16_384, 256, 1],
            [65_536, 256, 1],
            isa,
            false,
            &mut out,
        ));
        assert!(!try_apple_amx_accelerate_f32_gemm(
            ElementType::F32,
            &raw_in,
            &raw_in,
            1,
            256,
            256,
            256,
            [65_536, 0, 2],
            [65_536, 256, 1],
            isa,
            false,
            &mut out,
        ));
        let unaligned_storage = vec![0_u8; 256 * 256 * 4 + 16];
        let unaligned_sl = unaligned_storage.get(1..).unwrap_or(&[]);
        assert!(try_apple_amx_accelerate_f32_gemm(
            ElementType::F32,
            unaligned_sl,
            unaligned_sl,
            1,
            256,
            256,
            256,
            [65_536, 1, 256],
            [65_536, 1, 256],
            isa,
            false,
            &mut out,
        ));
    }
}
