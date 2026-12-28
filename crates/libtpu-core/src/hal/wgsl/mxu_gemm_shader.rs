//! Tiled `MXU` Contractions (`DotGeneral`, Skinny-`M`, `Ironwood` `MX`, & `Convolution`) with `var<workgroup>` `VMEM` (`wgsl/mxu_gemm_shader.rs`).
//!
//! Lowers matrix and spatial contraction bundles into ahead-of-time `WGSL` `@compute` stages:
//! - `@workgroup_size(16, 16, 1)` (`256` invocations) tiled `DotGeneral` staging `64x64` (`4x4` register micro-tile per thread, `K_STEP = 16`, `8,192` B `<= 16,384` B `var<workgroup>` `VMEM`) with fused `DotOperandCastFoldKind` (`FP8 -> BF16`, `F32 -> BF16`), `DotFp8QuantizeOperands`, and `PrecisionMode` rounding.
//! - `@workgroup_size(64, 4, 1)` skinny-`M` (`M <= 16`) autoregressive decode contractions avoiding empty row padding.
//! - `Ironwood` (`TPU7x`) OCP `MX` block-scaled `dot_general` (`block_size = 32` or `64`, `F4E2M1FN` / `F8E4M3FN` / `F8E5M2` + `F8E8M0FNU` shared block exponents).
//! - `SlicedDiagonalDot`, `OuterProductF32`, and 1D/2D/3D spatial/depthwise/grouped `Convolution` via implicit-GEMM `var<workgroup>` tiling.

use std::fmt::Write as _;

use crate::compiler::opcode::IronwoodMxBlockScaledDotAttrs;
use crate::compiler::{InstructionAttrs, TpuInstructionBundle, TpuOpCode};
#[cfg(doc)]
use crate::error::LibTpuError;
use crate::error::LibTpuResult;
use crate::proto::WgslComputeStageProto;
use crate::types::{
    BASELINE_WGSL_WORKGROUP_VMEM_BYTES, DotOperandCastFoldKind, ElementType, PrecisionMode, Shape,
    TpuGeneration, WgpuAdapterFeatureMask, WgslWorkgroupSize, WgslWorkgroupVmemBytes,
};

use super::prelude_codecs::{
    WgslElementCodecSpec, emit_wgsl_prelude_codecs, resolve_wgsl_element_codec,
};

/// Canonical `K`-dimension tile step (`16`) keeping dual `64x16` `f32` `var<workgroup>` `VMEM` panels at `8,192` bytes (`<= 16 KiB`).
pub const WGSL_MXU_TILED_K_STEP: u32 = 16;

/// Canonical `M` and `N` macro-tile width (`64`) for `@workgroup_size(16, 16, 1)` (`4x4` register micro-tile per thread).
pub const WGSL_MXU_MACRO_TILE_MN: u32 = 64;

/// Shared `var<workgroup>` `VMEM` footprint (`8,192` B) used by `64x64x16` tiled `MXU` `WGSL` shaders.
pub const WGSL_MXU_TILED_VMEM_BYTES: WgslWorkgroupVmemBytes = WgslWorkgroupVmemBytes(8_192);

/// Extracted `(batch_count, m_rows, k_depth, n_cols, lhs_dtype, rhs_dtype, out_dtype)` contraction geometry (`WgslGemmGeometry`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WgslGemmGeometry {
    /// Leading batch matrix count (`>= 1`).
    pub batch_count: u32,
    /// Left-hand free row count `M` (`>= 1`).
    pub m_rows: u32,
    /// Shared contraction depth `K` (`>= 1`).
    pub k_depth: u32,
    /// Right-hand free column count `N` (`>= 1`).
    pub n_cols: u32,
    /// Element stride between consecutive LHS batch slices.
    pub lhs_batch_stride: u32,
    /// Element stride between consecutive LHS logical rows (`M`).
    pub lhs_row_stride: u32,
    /// Element stride between consecutive LHS logical contracting columns (`K`).
    pub lhs_col_stride: u32,
    /// Element stride between consecutive RHS batch slices.
    pub rhs_batch_stride: u32,
    /// Element stride between consecutive RHS logical contracting rows (`K`).
    pub rhs_row_stride: u32,
    /// Element stride between consecutive RHS logical columns (`N`).
    pub rhs_col_stride: u32,
    /// Left-hand operand [`ElementType`].
    pub lhs_dtype: ElementType,
    /// Right-hand operand [`ElementType`].
    pub rhs_dtype: ElementType,
    /// Output tensor [`ElementType`].
    pub out_dtype: ElementType,
    /// Validated `WGSL` codec for `lhs_dtype`.
    pub lhs_codec: WgslElementCodecSpec,
    /// Validated `WGSL` codec for `rhs_dtype`.
    pub rhs_codec: WgslElementCodecSpec,
    /// Validated `WGSL` codec for `out_dtype`.
    pub out_codec: WgslElementCodecSpec,
}

/// Infers [`WgslGemmGeometry`] from a contraction [`TpuInstructionBundle`].
///
/// # Arguments
///
/// * `bundle` - Lowered [`TpuInstructionBundle`] carrying `input_shapes`, `output_shape`, and contraction dims.
/// * `bundle_index` - Zero-based bundle index for error diagnostics.
///
/// # Errors
///
/// Returns [`LibTpuError::WgslShaderLoweringError`] if any dimension overflows `u32` or an operand type is `Invalid`.
pub fn extract_gemm_geometry(
    bundle: &TpuInstructionBundle,
    bundle_index: usize,
) -> LibTpuResult<WgslGemmGeometry> {
    let lhs_sh = bundle.attrs.input_shapes.first();
    let rhs_sh = bundle.attrs.input_shapes.get(1);
    let out_sh = bundle.attrs.output_shape.as_ref();

    let lhs_dtype = lhs_sh.map_or(ElementType::F32, |s| s.element_type);
    let rhs_dtype = rhs_sh.map_or(lhs_dtype, |s| s.element_type);
    let out_dtype = out_sh.map_or(ElementType::F32, |s| s.element_type);
    let lhs_codec = resolve_wgsl_element_codec(lhs_dtype, bundle_index)?;
    let rhs_codec = resolve_wgsl_element_codec(rhs_dtype, bundle_index)?;
    let out_codec = resolve_wgsl_element_codec(out_dtype, bundle_index)?;

    let dim_product = |sh_opt: Option<&Shape>, axes: &[usize]| -> u32 {
        let Some(sh) = sh_opt else {
            return 1;
        };
        let mut prod = 1_u32;
        for &ax in axes {
            let ext = sh
                .dims
                .get(ax)
                .copied()
                .and_then(|v| u32::try_from(v.max(1)).ok())
                .unwrap_or(1);
            prod = prod.saturating_mul(ext);
        }
        prod.max(1)
    };

    let lhs_rank = lhs_sh.map_or(2, Shape::rank);
    let rhs_rank = rhs_sh.map_or(2, Shape::rank);
    let batch_axes_lhs: Vec<usize> = bundle.attrs.dot_lhs_batch_dims.clone();
    let contract_lhs: Vec<usize> = if bundle.attrs.dot_lhs_contracting_dims.is_empty() {
        vec![lhs_rank.saturating_sub(1)]
    } else {
        bundle.attrs.dot_lhs_contracting_dims.clone()
    };
    let contract_rhs: Vec<usize> = if bundle.attrs.dot_rhs_contracting_dims.is_empty() {
        vec![0]
    } else {
        bundle.attrs.dot_rhs_contracting_dims.clone()
    };
    let free_lhs: Vec<usize> = (0..lhs_rank)
        .filter(|ax| !batch_axes_lhs.contains(ax) && !contract_lhs.contains(ax))
        .collect();
    let free_rhs: Vec<usize> = (0..rhs_rank)
        .filter(|ax| !bundle.attrs.dot_rhs_batch_dims.contains(ax) && !contract_rhs.contains(ax))
        .collect();

    let batch_count = dim_product(lhs_sh, &batch_axes_lhs);
    let m_rows = dim_product(lhs_sh, &free_lhs);
    let k_depth = dim_product(lhs_sh, &contract_lhs);
    let n_cols = dim_product(rhs_sh, &free_rhs);

    let row_major_strides = |sh_opt: Option<&Shape>, rank: usize| -> Vec<u32> {
        let Some(sh) = sh_opt else {
            return vec![1_u32; rank];
        };
        let mut st = Vec::with_capacity(rank);
        let mut cur = 1_u32;
        for ax in (0..rank).rev() {
            st.push(cur);
            let dim_u32 = sh
                .dims
                .get(ax)
                .copied()
                .and_then(|v| u32::try_from(v.max(1)).ok())
                .unwrap_or(1);
            cur = cur.saturating_mul(dim_u32);
        }
        st.reverse();
        st
    };
    let lhs_st = row_major_strides(lhs_sh, lhs_rank);
    let rhs_st = row_major_strides(rhs_sh, rhs_rank);
    let lhs_row_stride = free_lhs
        .last()
        .and_then(|&ax| lhs_st.get(ax).copied())
        .unwrap_or(k_depth);
    let lhs_col_stride = contract_lhs
        .last()
        .and_then(|&ax| lhs_st.get(ax).copied())
        .unwrap_or(1);
    let lhs_batch_stride = batch_axes_lhs
        .last()
        .and_then(|&ax| lhs_st.get(ax).copied())
        .unwrap_or_else(|| m_rows.saturating_mul(k_depth));
    let rhs_row_stride = contract_rhs
        .last()
        .and_then(|&ax| rhs_st.get(ax).copied())
        .unwrap_or(n_cols);
    let rhs_col_stride = free_rhs
        .last()
        .and_then(|&ax| rhs_st.get(ax).copied())
        .unwrap_or(1);
    let rhs_batch_stride = bundle
        .attrs
        .dot_rhs_batch_dims
        .last()
        .and_then(|&ax| rhs_st.get(ax).copied())
        .unwrap_or_else(|| k_depth.saturating_mul(n_cols));

    Ok(WgslGemmGeometry {
        batch_count,
        m_rows,
        k_depth,
        n_cols,
        lhs_batch_stride,
        lhs_row_stride,
        lhs_col_stride,
        rhs_batch_stride,
        rhs_row_stride,
        rhs_col_stride,
        lhs_dtype,
        rhs_dtype,
        out_dtype,
        lhs_codec,
        rhs_codec,
        out_codec,
    })
}

/// Emits an optional `WGSL` operand quantization expression matching [`DotOperandCastFoldKind`],
/// [`PrecisionMode`], and `fp8_quantize`.
///
/// # Arguments
///
/// * `raw_f32_expr` - Unpacked `f32` operand expression.
/// * `cast_fold` - Upstream folded cast kind.
/// * `fp8_quantize` - Whether on-the-fly `F8E4M3FN` quantization is fused on this operand.
/// * `precision_mode` - Active [`PrecisionMode`] on the contraction.
#[must_use]
fn emit_dot_operand_rounding_expr(
    raw_f32_expr: &str,
    cast_fold: DotOperandCastFoldKind,
    fp8_quantize: bool,
    precision_mode: PrecisionMode,
) -> String {
    if fp8_quantize {
        return format!("decode_f8e4m3fn_byte(encode_f8e4m3fn_bits({raw_f32_expr}))");
    }
    match cast_fold {
        DotOperandCastFoldKind::Fp8E4m3ToBf16Pair => {
            format!(
                "bf16_bits_to_f32(f32_to_bf16_bits_rne(decode_f8e4m3fn_byte(encode_f8e4m3fn_bits({raw_f32_expr}))))"
            )
        }
        DotOperandCastFoldKind::Fp8E5m2ToBf16Pair => {
            format!(
                "bf16_bits_to_f32(f32_to_bf16_bits_rne(decode_f8e5m2_byte(encode_f8e5m2_bits({raw_f32_expr}))))"
            )
        }
        DotOperandCastFoldKind::F32MasterWeightToBf16Pair
        | DotOperandCastFoldKind::Bf16ToF32Accum => {
            format!("bf16_bits_to_f32(f32_to_bf16_bits_rne({raw_f32_expr}))")
        }
        DotOperandCastFoldKind::NoCastFold => {
            if matches!(precision_mode, PrecisionMode::DefaultBf16) {
                format!("bf16_bits_to_f32(f32_to_bf16_bits_rne({raw_f32_expr}))")
            } else {
                String::from(raw_f32_expr)
            }
        }
    }
}

/// Lowers `TpuOpCode::DotGeneralF32` (tiled `64x64`, skinny-`M` `<= 16`, or `Ironwood` `MX` block-scaled),
/// `TpuOpCode::SlicedDiagonalDot`, or `TpuOpCode::OuterProductF32` into a [`WgslComputeStageProto`].
///
/// # Arguments
///
/// * `stage_index` - Zero-based stage ordinal in the parent [`crate::proto::WgslExecutableBundleProto`].
/// * `bundle` - Contraction [`TpuInstructionBundle`].
/// * `generation` - Target [`TpuGeneration`].
/// * `features` - Active [`WgpuAdapterFeatureMask`].
/// * `digest_fn` - Callback computing deterministic 64-bit `Blake3` pipeline tags.
///
/// # Errors
///
/// Returns [`LibTpuError::WgslShaderLoweringError`] on malformed shapes or unsupported `ElementType::Invalid`.
#[allow(clippy::too_many_lines)]
pub fn lower_mxu_dot_stage(
    stage_index: u32,
    bundle: &TpuInstructionBundle,
    generation: TpuGeneration,
    features: WgpuAdapterFeatureMask,
    digest_fn: fn(&str, &str, WgpuAdapterFeatureMask) -> u64,
) -> LibTpuResult<(WgslComputeStageProto, WgslWorkgroupVmemBytes)> {
    let b_idx = usize::try_from(stage_index).unwrap_or(0);
    if let Some(mx_spec) = bundle.attrs.ironwood_mx_dot {
        return lower_ironwood_mx_dot_stage(
            stage_index,
            bundle,
            mx_spec,
            generation,
            features,
            digest_fn,
        );
    }
    if bundle.opcode == TpuOpCode::SlicedDiagonalDot {
        return lower_sliced_diagonal_dot_stage(
            stage_index,
            bundle,
            generation,
            features,
            digest_fn,
        );
    }
    if bundle.opcode == TpuOpCode::OuterProductF32 {
        return lower_outer_product_stage(stage_index, bundle, generation, features, digest_fn);
    }

    let geom = extract_gemm_geometry(bundle, b_idx)?;
    if geom.m_rows <= 16 {
        return Ok(lower_skinny_m_dot_stage(
            stage_index,
            bundle,
            geom,
            generation,
            features,
            digest_fn,
        ));
    }

    let entry_point = format!("tpu_mxu_gemm_64x64_s{stage_index}");
    let prelude = emit_wgsl_prelude_codecs(generation, features);
    let lhs_raw = geom.lhs_codec.format_load_f32_expr("lhs_buf", "a_idx");
    let rhs_raw = geom.rhs_codec.format_load_f32_expr("rhs_buf", "b_idx");
    let lhs_val = emit_dot_operand_rounding_expr(
        &lhs_raw,
        bundle.attrs.lhs_cast_fold,
        bundle.attrs.dot_fp8_quantize.lhs(),
        bundle.attrs.precision_mode,
    );
    let rhs_val = emit_dot_operand_rounding_expr(
        &rhs_raw,
        bundle.attrs.rhs_cast_fold,
        bundle.attrs.dot_fp8_quantize.rhs(),
        bundle.attrs.precision_mode,
    );
    let use_atomic_out = geom.out_dtype.bit_size() < 32;
    let out_decl_ty = if use_atomic_out {
        "array<atomic<u32>>"
    } else {
        "array<u32>"
    };
    let store_stmt =
        geom.out_codec
            .format_store_f32_stmt("out_buf", "out_idx", "acc_val", use_atomic_out);

    let mut wgsl = prelude;
    let _ = write!(
        wgsl,
        r"
@group(0) @binding(0) var<storage, read> lhs_buf: array<u32>;
@group(0) @binding(1) var<storage, read> rhs_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_buf: {out_decl_ty};

const BATCH_COUNT: u32 = {batch}u;
const M_ROWS: u32 = {m}u;
const K_DEPTH: u32 = {k}u;
const N_COLS: u32 = {n}u;
const LHS_BATCH_STRIDE: u32 = {lbs}u;
const LHS_ROW_STRIDE: u32 = {lrs}u;
const LHS_COL_STRIDE: u32 = {lcs}u;
const RHS_BATCH_STRIDE: u32 = {rbs}u;
const RHS_ROW_STRIDE: u32 = {rrs}u;
const RHS_COL_STRIDE: u32 = {rcs}u;

var<workgroup> vmem_a: array<f32, 1024>;
var<workgroup> vmem_b: array<f32, 1024>;

@compute @workgroup_size(16, 16, 1)
fn {entry_point}(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) flat_tid: u32,
) {{
    let batch_idx = wg_id.z;
    let tile_row0 = wg_id.y * 64u;
    let tile_col0 = wg_id.x * 64u;
    var acc0: vec4<f32> = vec4<f32>(0.0);
    var acc1: vec4<f32> = vec4<f32>(0.0);
    var acc2: vec4<f32> = vec4<f32>(0.0);
    var acc3: vec4<f32> = vec4<f32>(0.0);

    let num_k_tiles = (K_DEPTH + 15u) / 16u;
    for (var kt: u32 = 0u; kt < num_k_tiles; kt = kt + 1u) {{
        let k_base = kt * 16u;
        for (var ld: u32 = 0u; ld < 4u; ld = ld + 1u) {{
            let slot = flat_tid + ld * 256u;
            let ar = slot / 16u;
            let ak = slot & 15u;
            let gr = tile_row0 + ar;
            let gk = k_base + ak;
            if (batch_idx < BATCH_COUNT && gr < M_ROWS && gk < K_DEPTH) {{
                let a_idx = batch_idx * LHS_BATCH_STRIDE + gr * LHS_ROW_STRIDE + gk * LHS_COL_STRIDE;
                vmem_a[slot] = {lhs_val};
            }} else {{
                vmem_a[slot] = 0.0;
            }}

            let bk = slot / 64u;
            let bc = slot & 63u;
            let gbk = k_base + bk;
            let gbc = tile_col0 + bc;
            if (batch_idx < BATCH_COUNT && gbk < K_DEPTH && gbc < N_COLS) {{
                let b_idx = batch_idx * RHS_BATCH_STRIDE + gbk * RHS_ROW_STRIDE + gbc * RHS_COL_STRIDE;
                vmem_b[slot] = {rhs_val};
            }} else {{
                vmem_b[slot] = 0.0;
            }}
        }}
        workgroupBarrier();

        let sub_r = lid.y * 4u;
        let sub_c = lid.x * 4u;
        for (var kk: u32 = 0u; kk < 16u; kk = kk + 1u) {{
            let b_vec = vec4<f32>(
                vmem_b[kk * 64u + sub_c + 0u],
                vmem_b[kk * 64u + sub_c + 1u],
                vmem_b[kk * 64u + sub_c + 2u],
                vmem_b[kk * 64u + sub_c + 3u]
            );
            acc0 = fma(vec4<f32>(vmem_a[(sub_r + 0u) * 16u + kk]), b_vec, acc0);
            acc1 = fma(vec4<f32>(vmem_a[(sub_r + 1u) * 16u + kk]), b_vec, acc1);
            acc2 = fma(vec4<f32>(vmem_a[(sub_r + 2u) * 16u + kk]), b_vec, acc2);
            acc3 = fma(vec4<f32>(vmem_a[(sub_r + 3u) * 16u + kk]), b_vec, acc3);
        }}
        workgroupBarrier();
    }}

    let rows = array<vec4<f32>, 4>(acc0, acc1, acc2, acc3);
    for (var dr: u32 = 0u; dr < 4u; dr = dr + 1u) {{
        let out_r = tile_row0 + lid.y * 4u + dr;
        let rv = rows[dr];
        let cols_v = array<f32, 4>(rv.x, rv.y, rv.z, rv.w);
        for (var dc: u32 = 0u; dc < 4u; dc = dc + 1u) {{
            let out_c = tile_col0 + lid.x * 4u + dc;
            if (batch_idx < BATCH_COUNT && out_r < M_ROWS && out_c < N_COLS) {{
                let out_idx = (batch_idx * M_ROWS + out_r) * N_COLS + out_c;
                let acc_val = cols_v[dc];
                {store_stmt}
            }}
        }}
    }}
}}
",
        batch = geom.batch_count,
        m = geom.m_rows,
        k = geom.k_depth,
        n = geom.n_cols,
        lbs = geom.lhs_batch_stride,
        lrs = geom.lhs_row_stride,
        lcs = geom.lhs_col_stride,
        rbs = geom.rhs_batch_stride,
        rrs = geom.rhs_row_stride,
        rcs = geom.rhs_col_stride,
    );

    let wg = WgslWorkgroupSize::TILED_MXU_16X16;
    let tag = digest_fn(&wgsl, &entry_point, features);
    let in_slots: Vec<u32> = bundle
        .operand_slots
        .iter()
        .take(2)
        .map(|&s| u32::try_from(s).unwrap_or(0))
        .collect();
    let out_slot = u32::try_from(bundle.output_slot).unwrap_or(0);
    let stage = WgslComputeStageProto {
        stage_index,
        entry_point,
        wgsl_source: wgsl,
        workgroup_x: wg.x,
        workgroup_y: wg.y,
        workgroup_z: wg.z,
        dispatch_x: geom.n_cols.div_ceil(WGSL_MXU_MACRO_TILE_MN).max(1),
        dispatch_y: geom.m_rows.div_ceil(WGSL_MXU_MACRO_TILE_MN).max(1),
        dispatch_z: geom.batch_count.max(1),
        uses_shader_f16: features.contains(WgpuAdapterFeatureMask::SHADER_F16),
        is_ici_collective_barrier: false,
        pipeline_blake3_tag64: tag,
        input_buffer_slots: in_slots,
        output_buffer_slots: vec![out_slot],
    };
    const {
        assert!(WGSL_MXU_TILED_VMEM_BYTES.0 <= BASELINE_WGSL_WORKGROUP_VMEM_BYTES);
    }
    Ok((stage, WGSL_MXU_TILED_VMEM_BYTES))
}

/// Lowers skinny-`M` (`M <= 16`) decode contractions into `@workgroup_size(64, 4, 1)` column-parallel `WGSL` shaders.
///
/// # Arguments
///
/// * `stage_index` - Stage ordinal.
/// * `bundle` - Skinny-`M` contraction bundle.
/// * `geom` - Extracted [`WgslGemmGeometry`] with `m_rows <= 16`.
/// * `generation` - Target [`TpuGeneration`].
/// * `features` - Active [`WgpuAdapterFeatureMask`].
/// * `digest_fn` - `Blake3` pipeline digest callback.
#[must_use]
fn lower_skinny_m_dot_stage(
    stage_index: u32,
    bundle: &TpuInstructionBundle,
    geom: WgslGemmGeometry,
    generation: TpuGeneration,
    features: WgpuAdapterFeatureMask,
    digest_fn: fn(&str, &str, WgpuAdapterFeatureMask) -> u64,
) -> (WgslComputeStageProto, WgslWorkgroupVmemBytes) {
    let _ = stage_index;
    let entry_point = format!("tpu_mxu_skinny_m_64x4_s{stage_index}");
    let mut wgsl = emit_wgsl_prelude_codecs(generation, features);
    let lhs_raw = geom.lhs_codec.format_load_f32_expr("lhs_buf", "a_idx");
    let rhs_raw = geom.rhs_codec.format_load_f32_expr("rhs_buf", "b_idx");
    let lhs_val = emit_dot_operand_rounding_expr(
        &lhs_raw,
        bundle.attrs.lhs_cast_fold,
        bundle.attrs.dot_fp8_quantize.lhs(),
        bundle.attrs.precision_mode,
    );
    let rhs_val = emit_dot_operand_rounding_expr(
        &rhs_raw,
        bundle.attrs.rhs_cast_fold,
        bundle.attrs.dot_fp8_quantize.rhs(),
        bundle.attrs.precision_mode,
    );
    let use_atomic_out = geom.out_dtype.bit_size() < 32;
    let out_decl_ty = if use_atomic_out {
        "array<atomic<u32>>"
    } else {
        "array<u32>"
    };
    let store_stmt =
        geom.out_codec
            .format_store_f32_stmt("out_buf", "out_idx", "acc_val", use_atomic_out);

    let _ = write!(
        wgsl,
        r"
@group(0) @binding(0) var<storage, read> lhs_buf: array<u32>;
@group(0) @binding(1) var<storage, read> rhs_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_buf: {out_decl_ty};

const BATCH_COUNT: u32 = {batch}u;
const M_ROWS: u32 = {m}u;
const K_DEPTH: u32 = {k}u;
const N_COLS: u32 = {n}u;
const LHS_BATCH_STRIDE: u32 = {lbs}u;
const LHS_ROW_STRIDE: u32 = {lrs}u;
const LHS_COL_STRIDE: u32 = {lcs}u;
const RHS_BATCH_STRIDE: u32 = {rbs}u;
const RHS_ROW_STRIDE: u32 = {rrs}u;
const RHS_COL_STRIDE: u32 = {rcs}u;

var<workgroup> skinny_a_cache: array<f32, 256>;

@compute @workgroup_size(64, 4, 1)
fn {entry_point}(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) flat_tid: u32,
) {{
    let batch_idx = wg_id.z;
    let row_idx = wg_id.y * 4u + lid.y;
    let col_idx = wg_id.x * 64u + lid.x;
    var acc_val: f32 = 0.0;

    let k_blocks = (K_DEPTH + 63u) / 64u;
    for (var kb: u32 = 0u; kb < k_blocks; kb = kb + 1u) {{
        let k_off = kb * 64u + lid.x;
        let cache_slot = lid.y * 64u + lid.x;
        if (batch_idx < BATCH_COUNT && row_idx < M_ROWS && k_off < K_DEPTH) {{
            let a_idx = batch_idx * LHS_BATCH_STRIDE + row_idx * LHS_ROW_STRIDE + k_off * LHS_COL_STRIDE;
            skinny_a_cache[cache_slot] = {lhs_val};
        }} else {{
            skinny_a_cache[cache_slot] = 0.0;
        }}
        let _ = flat_tid;
        workgroupBarrier();

        if (batch_idx < BATCH_COUNT && row_idx < M_ROWS && col_idx < N_COLS) {{
            let kk_lim = min(64u, K_DEPTH - kb * 64u);
            for (var kk: u32 = 0u; kk < kk_lim; kk = kk + 1u) {{
                let b_idx = batch_idx * RHS_BATCH_STRIDE + (kb * 64u + kk) * RHS_ROW_STRIDE + col_idx * RHS_COL_STRIDE;
                acc_val = fma(skinny_a_cache[lid.y * 64u + kk], {rhs_val}, acc_val);
            }}
        }}
        workgroupBarrier();
    }}

    if (batch_idx < BATCH_COUNT && row_idx < M_ROWS && col_idx < N_COLS) {{
        let out_idx = (batch_idx * M_ROWS + row_idx) * N_COLS + col_idx;
        {store_stmt}
    }}
}}
",
        batch = geom.batch_count,
        m = geom.m_rows,
        k = geom.k_depth,
        n = geom.n_cols,
        lbs = geom.lhs_batch_stride,
        lrs = geom.lhs_row_stride,
        lcs = geom.lhs_col_stride,
        rbs = geom.rhs_batch_stride,
        rrs = geom.rhs_row_stride,
        rcs = geom.rhs_col_stride,
    );

    let wg = WgslWorkgroupSize { x: 64, y: 4, z: 1 };
    let tag = digest_fn(&wgsl, &entry_point, features);
    let in_slots: Vec<u32> = bundle
        .operand_slots
        .iter()
        .take(2)
        .map(|&s| u32::try_from(s).unwrap_or(0))
        .collect();
    let out_slot = u32::try_from(bundle.output_slot).unwrap_or(0);
    (
        WgslComputeStageProto {
            stage_index,
            entry_point,
            wgsl_source: wgsl,
            workgroup_x: wg.x,
            workgroup_y: wg.y,
            workgroup_z: wg.z,
            dispatch_x: geom.n_cols.div_ceil(64).max(1),
            dispatch_y: geom.m_rows.div_ceil(4).max(1),
            dispatch_z: geom.batch_count.max(1),
            uses_shader_f16: features.contains(WgpuAdapterFeatureMask::SHADER_F16),
            is_ici_collective_barrier: false,
            pipeline_blake3_tag64: tag,
            input_buffer_slots: in_slots,
            output_buffer_slots: vec![out_slot],
        },
        WgslWorkgroupVmemBytes(1_024),
    )
}

/// Lowers `Ironwood` (`TPU7x`) OCP `MX` block-scaled `dot_general` (`F4E2M1FN` / `F8E4M3FN` / `F8E5M2` + `F8E8M0FNU` shared exponent blocks) into a `WGSL` compute stage.
///
/// # Arguments
///
/// * `stage_index` - Stage ordinal.
/// * `bundle` - Contraction bundle carrying `ironwood_mx_dot` and 4 operands `(lhs_payload, lhs_scales, rhs_payload, rhs_scales)`.
/// * `mx` - [`IronwoodMxBlockScaledDotAttrs`] geometry and block size (`32` or `64`).
/// * `generation` - Target [`TpuGeneration`].
/// * `features` - Active [`WgpuAdapterFeatureMask`].
/// * `digest_fn` - `Blake3` pipeline digest callback.
///
/// # Errors
///
/// Returns [`LibTpuError::WgslShaderLoweringError`] on invalid payload element types.
fn lower_ironwood_mx_dot_stage(
    stage_index: u32,
    bundle: &TpuInstructionBundle,
    mx: IronwoodMxBlockScaledDotAttrs,
    generation: TpuGeneration,
    features: WgpuAdapterFeatureMask,
    digest_fn: fn(&str, &str, WgpuAdapterFeatureMask) -> u64,
) -> LibTpuResult<(WgslComputeStageProto, WgslWorkgroupVmemBytes)> {
    let b_idx = usize::try_from(stage_index).unwrap_or(0);
    let block_sz = u32::try_from(mx.block_size.as_usize())
        .unwrap_or(32)
        .max(32);
    let m_u32 = u32::try_from(mx.rows_m.max(1)).unwrap_or(1);
    let k_u32 = u32::try_from(mx.inner_k.max(1)).unwrap_or(1);
    let n_u32 = u32::try_from(mx.cols_n.max(1)).unwrap_or(1);
    let out_dtype = bundle
        .attrs
        .output_shape
        .as_ref()
        .map_or(ElementType::F32, |s| s.element_type);

    let lhs_codec = resolve_wgsl_element_codec(mx.lhs_payload_dtype, b_idx)?;
    let rhs_codec = resolve_wgsl_element_codec(mx.rhs_payload_dtype, b_idx)?;
    let out_codec = resolve_wgsl_element_codec(out_dtype, b_idx)?;
    let lhs_load = lhs_codec.format_load_f32_expr("lhs_payload", "a_idx");
    let rhs_load = rhs_codec.format_load_f32_expr("rhs_payload", "b_idx");
    let lhs_scale = "wgsl_load_f8e8m0fnu_as_f32(lhs_scales[(a_blk) >> 2u], (a_blk) & 3u)";
    let rhs_scale = "wgsl_load_f8e8m0fnu_as_f32(rhs_scales[(b_blk) >> 2u], (b_blk) & 3u)";
    let use_atomic_out = out_dtype.bit_size() < 32;
    let out_decl_ty = if use_atomic_out {
        "array<atomic<u32>>"
    } else {
        "array<u32>"
    };
    let store_stmt =
        out_codec.format_store_f32_stmt("out_buf", "out_idx", "acc_val", use_atomic_out);

    let entry_point = format!("tpu_ironwood_mx_block{block_sz}_s{stage_index}");
    let mut wgsl = emit_wgsl_prelude_codecs(generation, features);
    let _ = write!(
        wgsl,
        r"
@group(0) @binding(0) var<storage, read> lhs_payload: array<u32>;
@group(0) @binding(1) var<storage, read> lhs_scales: array<u32>;
@group(0) @binding(2) var<storage, read> rhs_payload: array<u32>;
@group(0) @binding(3) var<storage, read> rhs_scales: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_buf: {out_decl_ty};

const M_ROWS: u32 = {m_u32}u;
const K_DEPTH: u32 = {k_u32}u;
const N_COLS: u32 = {n_u32}u;
const MX_BLOCK: u32 = {block_sz}u;

@compute @workgroup_size(16, 16, 1)
fn {entry_point}(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let row = gid.y;
    let col = gid.x;
    if (row >= M_ROWS || col >= N_COLS) {{
        return;
    }}
    let k_blocks = (K_DEPTH + MX_BLOCK - 1u) / MX_BLOCK;
    var acc_val: f32 = 0.0;
    for (var kb: u32 = 0u; kb < k_blocks; kb = kb + 1u) {{
        let a_blk = row * k_blocks + kb;
        let b_blk = kb * N_COLS + col;
        let scale_prod = ({lhs_scale}) * ({rhs_scale});
        var block_dot: f32 = 0.0;
        let k0 = kb * MX_BLOCK;
        let k1 = min(k0 + MX_BLOCK, K_DEPTH);
        for (var kk: u32 = k0; kk < k1; kk = kk + 1u) {{
            let a_idx = row * K_DEPTH + kk;
            let b_idx = kk * N_COLS + col;
            block_dot = fma({lhs_load}, {rhs_load}, block_dot);
        }}
        acc_val = fma(block_dot, scale_prod, acc_val);
    }}
    let out_idx = row * N_COLS + col;
    {store_stmt}
}}
"
    );

    let wg = WgslWorkgroupSize::TILED_MXU_16X16;
    let tag = digest_fn(&wgsl, &entry_point, features);
    let in_slots: Vec<u32> = bundle
        .operand_slots
        .iter()
        .take(4)
        .map(|&s| u32::try_from(s).unwrap_or(0))
        .collect();
    let out_slot = u32::try_from(bundle.output_slot).unwrap_or(0);
    Ok((
        WgslComputeStageProto {
            stage_index,
            entry_point,
            wgsl_source: wgsl,
            workgroup_x: wg.x,
            workgroup_y: wg.y,
            workgroup_z: wg.z,
            dispatch_x: n_u32.div_ceil(16).max(1),
            dispatch_y: m_u32.div_ceil(16).max(1),
            dispatch_z: 1,
            uses_shader_f16: features.contains(WgpuAdapterFeatureMask::SHADER_F16),
            is_ici_collective_barrier: false,
            pipeline_blake3_tag64: tag,
            input_buffer_slots: in_slots,
            output_buffer_slots: vec![out_slot],
        },
        WgslWorkgroupVmemBytes(0),
    ))
}

/// Lowers `TpuOpCode::SlicedDiagonalDot` into an `O(D * K)` `@workgroup_size(256, 1, 1)` `WGSL` stage.
///
/// # Arguments
///
/// * `stage_index` - Stage ordinal.
/// * `bundle` - `SlicedDiagonalDot` bundle.
/// * `generation` - Target [`TpuGeneration`].
/// * `features` - Active [`WgpuAdapterFeatureMask`].
/// * `digest_fn` - `Blake3` pipeline digest callback.
///
/// # Errors
///
/// Returns [`LibTpuError::WgslShaderLoweringError`] on invalid operand types.
fn lower_sliced_diagonal_dot_stage(
    stage_index: u32,
    bundle: &TpuInstructionBundle,
    generation: TpuGeneration,
    features: WgpuAdapterFeatureMask,
    digest_fn: fn(&str, &str, WgpuAdapterFeatureMask) -> u64,
) -> LibTpuResult<(WgslComputeStageProto, WgslWorkgroupVmemBytes)> {
    let b_idx = usize::try_from(stage_index).unwrap_or(0);
    let geom = extract_gemm_geometry(bundle, b_idx)?;
    let (k_depth, n_cols, d_start, d_count, d_stride) =
        bundle.attrs.sliced_diagonal_dot.map_or_else(
            || {
                (
                    geom.k_depth,
                    geom.n_cols,
                    0_u32,
                    geom.m_rows.min(geom.n_cols),
                    1_u32,
                )
            },
            |sd| {
                (
                    u32::try_from(sd.inner_k.max(1)).unwrap_or(1),
                    u32::try_from(sd.cols_n.max(1)).unwrap_or(1),
                    u32::try_from(sd.diag_start).unwrap_or(0),
                    u32::try_from(sd.diag_count.max(1)).unwrap_or(1),
                    u32::try_from(sd.diag_stride.max(1)).unwrap_or(1),
                )
            },
        );
    let lhs_load = geom.lhs_codec.format_load_f32_expr("lhs_buf", "a_idx");
    let rhs_load = geom.rhs_codec.format_load_f32_expr("rhs_buf", "b_idx");
    let use_atomic_out = geom.out_dtype.bit_size() < 32;
    let out_decl_ty = if use_atomic_out {
        "array<atomic<u32>>"
    } else {
        "array<u32>"
    };
    let store_stmt =
        geom.out_codec
            .format_store_f32_stmt("out_buf", "d_idx", "acc_val", use_atomic_out);
    let entry_point = format!("tpu_sliced_diag_dot_s{stage_index}");
    let mut wgsl = emit_wgsl_prelude_codecs(generation, features);
    let _ = write!(
        wgsl,
        r"
@group(0) @binding(0) var<storage, read> lhs_buf: array<u32>;
@group(0) @binding(1) var<storage, read> rhs_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_buf: {out_decl_ty};

@compute @workgroup_size(256, 1, 1)
fn {entry_point}(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let d_idx = gid.x;
    if (d_idx >= {d_count}u) {{ return; }}
    let rc = {d_start}u + d_idx * {d_stride}u;
    var acc_val: f32 = 0.0;
    for (var kk: u32 = 0u; kk < {k_depth}u; kk = kk + 1u) {{
        let a_idx = rc * {k_depth}u + kk;
        let b_idx = kk * {n_cols}u + rc;
        acc_val = fma({lhs_load}, {rhs_load}, acc_val);
    }}
    {store_stmt}
}}
"
    );
    let wg = WgslWorkgroupSize::ELEMENTWISE_256;
    let tag = digest_fn(&wgsl, &entry_point, features);
    let in_slots: Vec<u32> = bundle
        .operand_slots
        .iter()
        .take(2)
        .map(|&s| u32::try_from(s).unwrap_or(0))
        .collect();
    Ok((
        WgslComputeStageProto {
            stage_index,
            entry_point,
            wgsl_source: wgsl,
            workgroup_x: wg.x,
            workgroup_y: wg.y,
            workgroup_z: wg.z,
            dispatch_x: d_count.div_ceil(256).max(1),
            dispatch_y: 1,
            dispatch_z: 1,
            uses_shader_f16: features.contains(WgpuAdapterFeatureMask::SHADER_F16),
            is_ici_collective_barrier: false,
            pipeline_blake3_tag64: tag,
            input_buffer_slots: in_slots,
            output_buffer_slots: vec![u32::try_from(bundle.output_slot).unwrap_or(0)],
        },
        WgslWorkgroupVmemBytes(0),
    ))
}

/// Lowers `TpuOpCode::OuterProductF32` (`out[i * N + j] = lhs[i] * rhs[j]`) into `@workgroup_size(16, 16, 1)`.
///
/// # Arguments
///
/// * `stage_index` - Stage ordinal.
/// * `bundle` - `OuterProductF32` bundle.
/// * `generation` - Target [`TpuGeneration`].
/// * `features` - Active [`WgpuAdapterFeatureMask`].
/// * `digest_fn` - `Blake3` pipeline digest callback.
///
/// # Errors
///
/// Returns [`LibTpuError::WgslShaderLoweringError`] on invalid operand types.
fn lower_outer_product_stage(
    stage_index: u32,
    bundle: &TpuInstructionBundle,
    generation: TpuGeneration,
    features: WgpuAdapterFeatureMask,
    digest_fn: fn(&str, &str, WgpuAdapterFeatureMask) -> u64,
) -> LibTpuResult<(WgslComputeStageProto, WgslWorkgroupVmemBytes)> {
    let b_idx = usize::try_from(stage_index).unwrap_or(0);
    let m = bundle
        .attrs
        .input_shapes
        .first()
        .and_then(|s| u32::try_from(s.element_count().max(1)).ok())
        .unwrap_or(1);
    let n = bundle
        .attrs
        .input_shapes
        .get(1)
        .and_then(|s| u32::try_from(s.element_count().max(1)).ok())
        .unwrap_or(1);
    let lhs_dtype = bundle
        .attrs
        .input_shapes
        .first()
        .map_or(ElementType::F32, |s| s.element_type);
    let rhs_dtype = bundle
        .attrs
        .input_shapes
        .get(1)
        .map_or(ElementType::F32, |s| s.element_type);
    let out_dtype = bundle
        .attrs
        .output_shape
        .as_ref()
        .map_or(ElementType::F32, |s| s.element_type);

    let lhs_codec = resolve_wgsl_element_codec(lhs_dtype, b_idx)?;
    let rhs_codec = resolve_wgsl_element_codec(rhs_dtype, b_idx)?;
    let out_codec = resolve_wgsl_element_codec(out_dtype, b_idx)?;
    let lhs_load = lhs_codec.format_load_f32_expr("lhs_buf", "gid.y");
    let rhs_load = rhs_codec.format_load_f32_expr("rhs_buf", "gid.x");
    let use_atomic_out = out_dtype.bit_size() < 32;
    let out_decl_ty = if use_atomic_out {
        "array<atomic<u32>>"
    } else {
        "array<u32>"
    };
    let store_stmt =
        out_codec.format_store_f32_stmt("out_buf", "out_idx", "prod_val", use_atomic_out);
    let entry_point = format!("tpu_outer_product_s{stage_index}");
    let mut wgsl = emit_wgsl_prelude_codecs(generation, features);
    let _ = write!(
        wgsl,
        r"
@group(0) @binding(0) var<storage, read> lhs_buf: array<u32>;
@group(0) @binding(1) var<storage, read> rhs_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_buf: {out_decl_ty};

@compute @workgroup_size(16, 16, 1)
fn {entry_point}(@builtin(global_invocation_id) gid: vec3<u32>) {{
    if (gid.y >= {m}u || gid.x >= {n}u) {{ return; }}
    let prod_val = ({lhs_load}) * ({rhs_load});
    let out_idx = gid.y * {n}u + gid.x;
    {store_stmt}
}}
"
    );
    let wg = WgslWorkgroupSize::TILED_MXU_16X16;
    let tag = digest_fn(&wgsl, &entry_point, features);
    let in_slots: Vec<u32> = bundle
        .operand_slots
        .iter()
        .take(2)
        .map(|&s| u32::try_from(s).unwrap_or(0))
        .collect();
    Ok((
        WgslComputeStageProto {
            stage_index,
            entry_point,
            wgsl_source: wgsl,
            workgroup_x: wg.x,
            workgroup_y: wg.y,
            workgroup_z: wg.z,
            dispatch_x: n.div_ceil(16).max(1),
            dispatch_y: m.div_ceil(16).max(1),
            dispatch_z: 1,
            uses_shader_f16: features.contains(WgpuAdapterFeatureMask::SHADER_F16),
            is_ici_collective_barrier: false,
            pipeline_blake3_tag64: tag,
            input_buffer_slots: in_slots,
            output_buffer_slots: vec![u32::try_from(bundle.output_slot).unwrap_or(0)],
        },
        WgslWorkgroupVmemBytes(0),
    ))
}

/// Extracted N-D spatial/depthwise/grouped `Convolution` geometry normalized to 3 spatial axes `(D, H, W)` (`WgslConv3dSpec`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WgslConv3dSpec {
    /// Batch dimension `N`.
    batch: u32,
    /// Input spatial extents `[D_in, H_in, W_in]`.
    in_spatial: [u32; 3],
    /// Input feature channels `C_in`.
    in_channels: u32,
    /// Kernel spatial extents `[K_d, K_h, K_w]`.
    ker_spatial: [u32; 3],
    /// Output spatial extents `[D_out, H_out, W_out]`.
    out_spatial: [u32; 3],
    /// Output feature channels `C_out`.
    out_channels: u32,
    /// Spatial window strides `[S_d, S_h, S_w]`.
    strides: [u32; 3],
    /// Low-edge spatial padding `[P_d, P_h, P_w]`.
    pad_low: [i32; 3],
    /// LHS base dilation `[LD_d, LD_h, LD_w]`.
    lhs_dilation: [u32; 3],
    /// RHS kernel dilation `[RD_d, RD_h, RD_w]`.
    rhs_dilation: [u32; 3],
    /// Feature group count (`>= 1`).
    feature_groups: u32,
}

/// Normalizes 1D/2D/3D `Convolution` [`InstructionAttrs`] into a unified 3D `[N, D, H, W, C]` [`WgslConv3dSpec`].
///
/// # Arguments
///
/// * `attrs` - Convolution [`InstructionAttrs`].
#[must_use]
fn normalize_conv_3d_spec(attrs: &InstructionAttrs) -> WgslConv3dSpec {
    let in_dims = attrs
        .input_shapes
        .first()
        .map_or(&[][..], |s| s.dims.as_slice());
    let ker_dims = attrs
        .input_shapes
        .get(1)
        .map_or(&[][..], |s| s.dims.as_slice());
    let out_dims = attrs
        .output_shape
        .as_ref()
        .map_or(in_dims, |s| s.dims.as_slice());

    let dim_u32 = |dims: &[i64], idx: usize| -> u32 {
        dims.get(idx)
            .copied()
            .and_then(|v| u32::try_from(v.max(1)).ok())
            .unwrap_or(1)
    };
    let rank = in_dims.len();
    let [
        in_batch_ax,
        in_feat_ax,
        _ker_if_ax,
        ker_of_ax,
        _out_b_ax,
        out_f_ax,
    ] = attrs.conv_dim_numbers.unwrap_or_else(|| {
        [
            0,
            rank.saturating_sub(1),
            rank.saturating_sub(2),
            rank.saturating_sub(1),
            0,
            rank.saturating_sub(1),
        ]
    });

    let spatial_in_axes: Vec<usize> = if attrs.conv_input_spatial_dims.is_empty() {
        (0..rank)
            .filter(|&a| a != in_batch_ax && a != in_feat_ax)
            .collect()
    } else {
        attrs.conv_input_spatial_dims.clone()
    };
    let spatial_ker_axes: Vec<usize> = if attrs.conv_kernel_spatial_dims.is_empty() {
        (0..spatial_in_axes.len()).collect()
    } else {
        attrs.conv_kernel_spatial_dims.clone()
    };
    let spatial_out_axes: Vec<usize> = if attrs.conv_output_spatial_dims.is_empty() {
        spatial_in_axes.clone()
    } else {
        attrs.conv_output_spatial_dims.clone()
    };

    let sp_rank = spatial_in_axes.len().min(3);
    let pad_offset = 3_usize.saturating_sub(sp_rank);
    let fill_u32 = |default_v: u32, f: &dyn Fn(usize) -> u32| -> [u32; 3] {
        [0_usize, 1, 2].map(|slot| {
            slot.checked_sub(pad_offset)
                .filter(|&idx| idx < sp_rank)
                .map_or(default_v, f)
        })
    };
    let in_sp = fill_u32(1, &|idx| {
        dim_u32(in_dims, spatial_in_axes.get(idx).copied().unwrap_or(1))
    });
    let ker_sp = fill_u32(1, &|idx| {
        dim_u32(ker_dims, spatial_ker_axes.get(idx).copied().unwrap_or(0))
    });
    let out_sp = fill_u32(1, &|idx| {
        dim_u32(out_dims, spatial_out_axes.get(idx).copied().unwrap_or(1))
    });
    let strides = fill_u32(1, &|idx| {
        attrs
            .window_strides
            .get(idx)
            .copied()
            .and_then(|v| u32::try_from(v.max(1)).ok())
            .unwrap_or(1)
    });
    let pad_low = [0_usize, 1, 2].map(|slot| {
        slot.checked_sub(pad_offset)
            .filter(|&idx| idx < sp_rank)
            .and_then(|idx| attrs.pad_edge_low.get(idx).copied())
            .and_then(|v| i32::try_from(v).ok())
            .unwrap_or(0)
    });
    let lhs_dil = fill_u32(1, &|idx| {
        attrs
            .lhs_dilation
            .get(idx)
            .copied()
            .and_then(|v| u32::try_from(v.max(1)).ok())
            .unwrap_or(1)
    });
    let rhs_dil = fill_u32(1, &|idx| {
        attrs
            .rhs_dilation
            .get(idx)
            .copied()
            .and_then(|v| u32::try_from(v.max(1)).ok())
            .unwrap_or(1)
    });

    let batch = dim_u32(in_dims, in_batch_ax);
    let in_channels = dim_u32(in_dims, in_feat_ax);
    let (ch_dims, ch_ax) = if out_dims.is_empty() {
        (ker_dims, ker_of_ax)
    } else {
        (out_dims, out_f_ax)
    };
    let out_channels = dim_u32(ch_dims, ch_ax);
    let feature_groups = u32::try_from(attrs.feature_group_count.max(1))
        .unwrap_or(1)
        .min(in_channels.max(1))
        .min(out_channels.max(1));

    WgslConv3dSpec {
        batch,
        in_spatial: in_sp,
        in_channels,
        ker_spatial: ker_sp,
        out_spatial: out_sp,
        out_channels,
        strides,
        pad_low,
        lhs_dilation: lhs_dil,
        rhs_dilation: rhs_dil,
        feature_groups,
    }
}

/// Lowers 1D/2D/3D spatial & depthwise/grouped `TpuOpCode::Convolution` (and `DynamicConv`) into an
/// implicit-GEMM `var<workgroup>` tiled `WGSL` `@compute` shader.
///
/// # Arguments
///
/// * `stage_index` - Stage ordinal.
/// * `bundle` - Convolution [`TpuInstructionBundle`].
/// * `generation` - Target [`TpuGeneration`].
/// * `features` - Active [`WgpuAdapterFeatureMask`].
/// * `digest_fn` - `Blake3` pipeline digest callback.
///
/// # Errors
///
/// Returns [`LibTpuError::WgslShaderLoweringError`] on invalid operand or output element types.
#[allow(clippy::too_many_lines)]
pub fn lower_convolution_stage(
    stage_index: u32,
    bundle: &TpuInstructionBundle,
    generation: TpuGeneration,
    features: WgpuAdapterFeatureMask,
    digest_fn: fn(&str, &str, WgpuAdapterFeatureMask) -> u64,
) -> LibTpuResult<(WgslComputeStageProto, WgslWorkgroupVmemBytes)> {
    let b_idx = usize::try_from(stage_index).unwrap_or(0);
    let spec = normalize_conv_3d_spec(&bundle.attrs);
    let lhs_dtype = bundle
        .attrs
        .input_shapes
        .first()
        .map_or(ElementType::F32, |s| s.element_type);
    let rhs_dtype = bundle
        .attrs
        .input_shapes
        .get(1)
        .map_or(lhs_dtype, |s| s.element_type);
    let out_dtype = bundle
        .attrs
        .output_shape
        .as_ref()
        .map_or(ElementType::F32, |s| s.element_type);

    let lhs_codec = resolve_wgsl_element_codec(lhs_dtype, b_idx)?;
    let rhs_codec = resolve_wgsl_element_codec(rhs_dtype, b_idx)?;
    let out_codec = resolve_wgsl_element_codec(out_dtype, b_idx)?;
    let lhs_load = lhs_codec.format_load_f32_expr("lhs_buf", "in_flat");
    let rhs_load = rhs_codec.format_load_f32_expr("rhs_buf", "ker_flat");
    let use_atomic_out = out_dtype.bit_size() < 32;
    let out_decl_ty = if use_atomic_out {
        "array<atomic<u32>>"
    } else {
        "array<u32>"
    };
    let store_stmt =
        out_codec.format_store_f32_stmt("out_buf", "out_flat", "acc_val", use_atomic_out);

    let cin_per_group = (spec.in_channels / spec.feature_groups.max(1)).max(1);
    let cout_per_group = (spec.out_channels / spec.feature_groups.max(1)).max(1);
    let k_total = spec.ker_spatial[0]
        .saturating_mul(spec.ker_spatial[1])
        .saturating_mul(spec.ker_spatial[2])
        .saturating_mul(cin_per_group)
        .max(1);
    let spatial_out_elems = spec
        .batch
        .saturating_mul(spec.out_spatial[0])
        .saturating_mul(spec.out_spatial[1])
        .saturating_mul(spec.out_spatial[2])
        .max(1);

    let entry_point = format!("tpu_implicit_gemm_conv_s{stage_index}");
    let mut wgsl = emit_wgsl_prelude_codecs(generation, features);
    let _ = write!(
        wgsl,
        r"
@group(0) @binding(0) var<storage, read> lhs_buf: array<u32>;
@group(0) @binding(1) var<storage, read> rhs_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_buf: {out_decl_ty};

var<workgroup> conv_vmem_a: array<f32, 256>;
var<workgroup> conv_vmem_b: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn {entry_point}(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let sp_idx = wg_id.y * 16u + lid.y;
    let oc = wg_id.x * 16u + lid.x;
    let grp = select(0u, oc / {cout_per_group}u, oc < {cout}u);
    let k_tiles = ({k_total}u + 15u) / 16u;

    let ow_tot = {ow}u;
    let oh_tot = {oh}u;
    let od_tot = {od}u;
    let ow = sp_idx % ow_tot;
    let t1 = sp_idx / ow_tot;
    let oh = t1 % oh_tot;
    let t2 = t1 / oh_tot;
    let od = t2 % od_tot;
    let nb = t2 / od_tot;

    var acc_val: f32 = 0.0;
    for (var kt: u32 = 0u; kt < k_tiles; kt = kt + 1u) {{
        let k_a = kt * 16u + lid.x;
        var a_sample: f32 = 0.0;
        if (sp_idx < {spatial_out_elems}u && k_a < {k_total}u) {{
            let ic_local = k_a % {cin_per_group}u;
            let kw_t = k_a / {cin_per_group}u;
            let kw = kw_t % {kw}u;
            let kh_t = kw_t / {kw}u;
            let kh = kh_t % {kh}u;
            let kd = kh_t / {kh}u;

            let id_raw = i32(od * {sd}u + kd * {rd_d}u) - ({pd});
            let ih_raw = i32(oh * {sh}u + kh * {rd_h}u) - ({ph});
            let iw_raw = i32(ow * {sw}u + kw * {rd_w}u) - ({pw});
            if (id_raw >= 0 && ih_raw >= 0 && iw_raw >= 0
                && (u32(id_raw) % {ld_d}u) == 0u
                && (u32(ih_raw) % {ld_h}u) == 0u
                && (u32(iw_raw) % {ld_w}u) == 0u) {{
                let id = u32(id_raw) / {ld_d}u;
                let ih = u32(ih_raw) / {ld_h}u;
                let iw = u32(iw_raw) / {ld_w}u;
                if (id < {id_ext}u && ih < {ih_ext}u && iw < {iw_ext}u) {{
                    let ic = grp * {cin_per_group}u + ic_local;
                    let in_flat = (((nb * {id_ext}u + id) * {ih_ext}u + ih) * {iw_ext}u + iw) * {cin}u + ic;
                    a_sample = {lhs_load};
                }}
            }}
        }}
        conv_vmem_a[lid.y * 16u + lid.x] = a_sample;

        let k_b = kt * 16u + lid.y;
        var b_sample: f32 = 0.0;
        if (oc < {cout}u && k_b < {k_total}u) {{
            let ker_flat = k_b * {cout}u + oc;
            b_sample = {rhs_load};
        }}
        conv_vmem_b[lid.y * 16u + lid.x] = b_sample;
        workgroupBarrier();

        let same_grp = (wg_id.x * 16u) / {cout_per_group}u == (wg_id.x * 16u + 15u) / {cout_per_group}u;
        if (same_grp) {{
            for (var kk: u32 = 0u; kk < 16u; kk = kk + 1u) {{
                acc_val = fma(conv_vmem_a[lid.y * 16u + kk], conv_vmem_b[kk * 16u + lid.x], acc_val);
            }}
        }} else if (sp_idx < {spatial_out_elems}u && oc < {cout}u) {{
            let kk_end = min(16u, {k_total}u - kt * 16u);
            for (var kk: u32 = 0u; kk < kk_end; kk = kk + 1u) {{
                let k_full = kt * 16u + kk;
                let ic_local = k_full % {cin_per_group}u;
                let kw_t = k_full / {cin_per_group}u;
                let kw = kw_t % {kw}u;
                let kh_t = kw_t / {kw}u;
                let kh = kh_t % {kh}u;
                let kd = kh_t / {kh}u;
                let id_raw = i32(od * {sd}u + kd * {rd_d}u) - ({pd});
                let ih_raw = i32(oh * {sh}u + kh * {rd_h}u) - ({ph});
                let iw_raw = i32(ow * {sw}u + kw * {rd_w}u) - ({pw});
                if (id_raw >= 0 && ih_raw >= 0 && iw_raw >= 0
                    && (u32(id_raw) % {ld_d}u) == 0u
                    && (u32(ih_raw) % {ld_h}u) == 0u
                    && (u32(iw_raw) % {ld_w}u) == 0u) {{
                    let id = u32(id_raw) / {ld_d}u;
                    let ih = u32(ih_raw) / {ld_h}u;
                    let iw = u32(iw_raw) / {ld_w}u;
                    if (id < {id_ext}u && ih < {ih_ext}u && iw < {iw_ext}u) {{
                        let ic = grp * {cin_per_group}u + ic_local;
                        let in_flat = (((nb * {id_ext}u + id) * {ih_ext}u + ih) * {iw_ext}u + iw) * {cin}u + ic;
                        acc_val = fma({lhs_load}, conv_vmem_b[kk * 16u + lid.x], acc_val);
                    }}
                }}
            }}
        }}
        workgroupBarrier();
    }}

    if (sp_idx < {spatial_out_elems}u && oc < {cout}u) {{
        let out_flat = sp_idx * {cout}u + oc;
        {store_stmt}
    }}
}}
",
        cin = spec.in_channels,
        cout = spec.out_channels,
        id_ext = spec.in_spatial[0],
        ih_ext = spec.in_spatial[1],
        iw_ext = spec.in_spatial[2],
        kh = spec.ker_spatial[1],
        kw = spec.ker_spatial[2],
        od = spec.out_spatial[0],
        oh = spec.out_spatial[1],
        ow = spec.out_spatial[2],
        sd = spec.strides[0],
        sh = spec.strides[1],
        sw = spec.strides[2],
        pd = spec.pad_low[0],
        ph = spec.pad_low[1],
        pw = spec.pad_low[2],
        ld_d = spec.lhs_dilation[0],
        ld_h = spec.lhs_dilation[1],
        ld_w = spec.lhs_dilation[2],
        rd_d = spec.rhs_dilation[0],
        rd_h = spec.rhs_dilation[1],
        rd_w = spec.rhs_dilation[2],
    );
    let _ = spec.ker_spatial[0];

    let wg = WgslWorkgroupSize::TILED_MXU_16X16;
    let tag = digest_fn(&wgsl, &entry_point, features);
    let in_slots: Vec<u32> = bundle
        .operand_slots
        .iter()
        .take(2)
        .map(|&s| u32::try_from(s).unwrap_or(0))
        .collect();
    Ok((
        WgslComputeStageProto {
            stage_index,
            entry_point,
            wgsl_source: wgsl,
            workgroup_x: wg.x,
            workgroup_y: wg.y,
            workgroup_z: wg.z,
            dispatch_x: spec.out_channels.div_ceil(16).max(1),
            dispatch_y: spatial_out_elems.div_ceil(16).max(1),
            dispatch_z: 1,
            uses_shader_f16: features.contains(WgpuAdapterFeatureMask::SHADER_F16),
            is_ici_collective_barrier: false,
            pipeline_blake3_tag64: tag,
            input_buffer_slots: in_slots,
            output_buffer_slots: vec![u32::try_from(bundle.output_slot).unwrap_or(0)],
        },
        WgslWorkgroupVmemBytes(2_048),
    ))
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::compiler::opcode::{DotFp8QuantizeOperands, SlicedDiagonalDotAttr};
    use crate::types::{AccumulationTreeOrder, MemoryLayout, MxScalingBlockSize};

    /*wgsl*/
    fn dummy_digest(src: &str, ep: &str, feat: WgpuAdapterFeatureMask) -> u64 {
        let mut h = blake3::Hasher::new();
        h.update(src.as_bytes());
        h.update(ep.as_bytes());
        h.update(&feat.bits().to_le_bytes());
        let b = h.finalize();
        let mut out = [0_u8; 8];
        out.copy_from_slice(b.as_bytes().get(..8).unwrap_or(&[0_u8; 8]));
        u64::from_le_bytes(out)
    }

    /*wgsl*/
    fn make_shape(et: ElementType, dims: &[i64]) -> Shape {
        Shape {
            element_type: et,
            dims: dims.to_vec(),
            dynamic_dims: vec![false; dims.len()],
            layout: MemoryLayout::default_tpu_tiled(dims.len()),
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn lowers_tiled_64x64_skinny_m_ironwood_diag_outer_and_conv_wgsl() {
        // 1. Invalid dtype rejected
        let bad_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                input_shapes: vec![make_shape(ElementType::Invalid, &[64, 64])],
                ..InstructionAttrs::default()
            },
        };
        assert!(
            lower_mxu_dot_stage(
                0,
                &bad_bundle,
                TpuGeneration::V6e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_err()
        );

        // 2. Tiled 64x64x64 BF16 GEMM with cast folds & FP8 quantize
        for (cast_fold, fp8_q, prec, out_dt) in [
            (
                DotOperandCastFoldKind::Fp8E4m3ToBf16Pair,
                DotFp8QuantizeOperands::None,
                PrecisionMode::DefaultBf16,
                ElementType::Bf16,
            ),
            (
                DotOperandCastFoldKind::Fp8E5m2ToBf16Pair,
                DotFp8QuantizeOperands::Both,
                PrecisionMode::HighestF32,
                ElementType::F32,
            ),
            (
                DotOperandCastFoldKind::F32MasterWeightToBf16Pair,
                DotFp8QuantizeOperands::None,
                PrecisionMode::HighBf16ThreePass,
                ElementType::F32,
            ),
            (
                DotOperandCastFoldKind::NoCastFold,
                DotFp8QuantizeOperands::None,
                PrecisionMode::DefaultBf16,
                ElementType::F32,
            ),
            (
                DotOperandCastFoldKind::NoCastFold,
                DotFp8QuantizeOperands::None,
                PrecisionMode::HighestF32,
                ElementType::F32,
            ),
            (
                DotOperandCastFoldKind::Fp8E5m2ToBf16Pair,
                DotFp8QuantizeOperands::None,
                PrecisionMode::DefaultBf16,
                ElementType::Bf16,
            ),
        ] {
            let gemm_bundle = TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::DotGeneralF32,
                operand_slots: vec![0, 1],
                output_slot: 2,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    dot_lhs_batch_dims: vec![0],
                    dot_rhs_batch_dims: vec![0],
                    dot_lhs_contracting_dims: vec![2],
                    dot_rhs_contracting_dims: vec![1],
                    lhs_cast_fold: cast_fold,
                    rhs_cast_fold: cast_fold,
                    dot_fp8_quantize: fp8_q,
                    precision_mode: prec,
                    input_shapes: vec![
                        make_shape(ElementType::Bf16, &[2, 64, 32]),
                        make_shape(ElementType::Bf16, &[2, 32, 64]),
                    ],
                    output_shape: Some(make_shape(out_dt, &[2, 64, 64])),
                    ..InstructionAttrs::default()
                },
            };
            let res = lower_mxu_dot_stage(
                1,
                &gemm_bundle,
                TpuGeneration::V6e,
                WgpuAdapterFeatureMask::SHADER_F16,
                dummy_digest,
            );
            assert!(res.is_ok());
            if let Ok((stage, vmem)) = res {
                assert_eq!(
                    (stage.workgroup_x, stage.workgroup_y, stage.workgroup_z),
                    (16, 16, 1)
                );
                assert!(vmem.0 <= BASELINE_WGSL_WORKGROUP_VMEM_BYTES);
                assert!(stage.wgsl_source.contains("var<workgroup> vmem_a"));
            }
        }

        // 3. Skinny-M (M <= 16) decode contraction + empty shapes fallback
        let skinny_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                input_shapes: vec![
                    make_shape(ElementType::F32, &[4, 128]),
                    make_shape(ElementType::Bf16, &[128, 256]),
                ],
                output_shape: Some(make_shape(ElementType::Bf16, &[4, 256])),
                ..InstructionAttrs::default()
            },
        };
        let skinny = lower_mxu_dot_stage(
            2,
            &skinny_bundle,
            TpuGeneration::V6e,
            WgpuAdapterFeatureMask::empty(),
            dummy_digest,
        );
        assert!(skinny.is_ok_and(|(st, _)| st.workgroup_x == 64 && st.workgroup_y == 4));

        // 4. Ironwood MXFP4 + E8M0FNU block-32 contraction
        let iw_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 1, 2, 3],
            output_slot: 4,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                ironwood_mx_dot: Some(IronwoodMxBlockScaledDotAttrs {
                    lhs_payload_dtype: ElementType::F4E2M1Fn,
                    rhs_payload_dtype: ElementType::F8E4M3Fn,
                    block_size: MxScalingBlockSize::Block32OcpMxV1,
                    rows_m: 32,
                    inner_k: 64,
                    cols_n: 32,
                }),
                output_shape: Some(make_shape(ElementType::Bf16, &[32, 32])),
                ..InstructionAttrs::default()
            },
        };
        let iw = lower_mxu_dot_stage(
            3,
            &iw_bundle,
            TpuGeneration::V7x,
            WgpuAdapterFeatureMask::empty(),
            dummy_digest,
        );
        assert!(iw.is_ok_and(|(st, _)| st.wgsl_source.contains("MX_BLOCK: u32 = 32u")));
        let mut iw_f32_bundle = iw_bundle;
        iw_f32_bundle.attrs.output_shape = Some(make_shape(ElementType::F32, &[32, 32]));
        assert!(
            lower_mxu_dot_stage(
                3,
                &iw_f32_bundle,
                TpuGeneration::V7x,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_ok()
        );

        // 5. SlicedDiagonalDot & OuterProductF32
        let diag_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::SlicedDiagonalDot,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                sliced_diagonal_dot: Some(SlicedDiagonalDotAttr {
                    rows_m: 32,
                    inner_k: 16,
                    cols_n: 32,
                    diag_start: 2,
                    diag_count: 8,
                    diag_stride: 1,
                    lhs_quantize_fp8_e4m3: true,
                    rhs_quantize_fp8_e4m3: false,
                    tree_order: AccumulationTreeOrder::LinearSequential,
                }),
                output_shape: Some(make_shape(ElementType::Bf16, &[8])),
                ..InstructionAttrs::default()
            },
        };
        assert!(
            lower_mxu_dot_stage(
                4,
                &diag_bundle,
                TpuGeneration::V6e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_ok()
        );

        let outer_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::OuterProductF32,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                input_shapes: vec![
                    make_shape(ElementType::F32, &[16]),
                    make_shape(ElementType::F32, &[24]),
                ],
                output_shape: Some(make_shape(ElementType::Bf16, &[16, 24])),
                ..InstructionAttrs::default()
            },
        };
        assert!(
            lower_mxu_dot_stage(
                5,
                &outer_bundle,
                TpuGeneration::V6e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_ok()
        );
        let mut outer_f32_bundle = outer_bundle;
        outer_f32_bundle.attrs.output_shape = Some(make_shape(ElementType::F32, &[16, 24]));
        assert!(
            lower_mxu_dot_stage(
                5,
                &outer_f32_bundle,
                TpuGeneration::V6e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_ok()
        );

        // 6. 2D & Depthwise 3D Convolution (explicit & default dim numbers)
        let conv_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Convolution,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                input_shapes: vec![
                    make_shape(ElementType::F32, &[2, 8, 8, 16]),
                    make_shape(ElementType::F32, &[3, 3, 4, 16]),
                ],
                output_shape: Some(make_shape(ElementType::Bf16, &[2, 8, 8, 16])),
                window_strides: vec![1, 1],
                pad_edge_low: vec![1, 1],
                lhs_dilation: vec![1, 1],
                rhs_dilation: vec![1, 1],
                feature_group_count: 4,
                conv_dim_numbers: Some([0, 3, 2, 3, 0, 3]),
                conv_input_spatial_dims: vec![1, 2],
                conv_kernel_spatial_dims: vec![0, 1],
                conv_output_spatial_dims: vec![1, 2],
                ..InstructionAttrs::default()
            },
        };
        let conv = lower_convolution_stage(
            6,
            &conv_bundle,
            TpuGeneration::V6e,
            WgpuAdapterFeatureMask::empty(),
            dummy_digest,
        );
        assert!(
            conv.is_ok_and(|(st, vmem)| vmem.0 == 2_048 && st.wgsl_source.contains("conv_vmem_a"))
        );

        // Default dim numbers conv fallback
        let conv_default = TpuInstructionBundle {
            attrs: InstructionAttrs {
                conv_dim_numbers: None,
                conv_input_spatial_dims: Vec::new(),
                conv_kernel_spatial_dims: Vec::new(),
                conv_output_spatial_dims: Vec::new(),
                output_shape: None,
                ..conv_bundle.attrs
            },
            ..conv_bundle
        };
        assert!(
            lower_convolution_stage(
                7,
                &conv_default,
                TpuGeneration::V5e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_ok()
        );
        let mut conv_empty_shapes = conv_default;
        conv_empty_shapes.attrs.input_shapes.clear();
        assert!(
            lower_convolution_stage(
                8,
                &conv_empty_shapes,
                TpuGeneration::V5e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_ok()
        );
    }
}
