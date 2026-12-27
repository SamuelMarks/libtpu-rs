//! Online-Softmax `FlashAttention` (Forward + Backward) & Ragged `PagedKvDecode` `WGSL` Shaders (`wgsl/attention_shader.rs`).
//!
//! Emits W3C `WebGPU`-compliant `@compute` `WGSL` shaders for:
//! - Tiled causal, unmasked, and explicit-mask Grouped-Query [`crate::compiler::TpuOpCode::FlashAttentionFused`] staging
//!   `(Q_tile, K_tile, V_tile)` in `var<workgroup>` `VMEM` (`<= 16 KiB`) with online running `(m_i, l_i)` rescaling.
//! - Tiled backward `FlashAttentionGrad` (`tpu.flash_attention_bwd_dq_vmem_fused`,
//!   `tpu.flash_attention_bwd_dkv_vmem_fused`, `flash_attention_grad`) reconstructing attention
//!   probabilities on-chip in `var<workgroup>` `VMEM` without materializing `[B, H_q, Q, K]`.
//! - Pallas Ragged Paged KV-Cache decode (`tpu.paged_kv_decode_attention_v1`,
//!   `tpu.paged_kv_decode_attention`, `pallas_ragged_paged_attention`, `ragged_paged_attention`)
//!   reading `block_tables` and `context_lens` directly on the GPU and recording atomic bounds-trap
//!   metadata mapped to [`LibTpuError::PagedKvCacheBlockTableError`].

use std::fmt::Write as _;

use crate::compiler::TpuInstructionBundle;
use crate::compiler::opcode::FlashAttentionFusionAttr;
use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::emulator::flash_attention::PagedKvDecodeAttentionSpec;
use crate::proto::WgslComputeStageProto;
use crate::types::{
    AttentionMaskKind, ElementType, GqaHeadRatio, Shape, TpuGeneration, WgpuAdapterFeatureMask,
    WgslWorkgroupSize, WgslWorkgroupVmemBytes,
};

use super::prelude_codecs::{
    WgslElementCodecSpec, emit_wgsl_load_as_f32_expr, emit_wgsl_prelude_codecs,
    resolve_wgsl_element_codec,
};

/// Shared `var<workgroup>` `VMEM` tile size in sequence tokens (`16`) keeping `K_tile` + `V_tile` (`2 * 16 * 128 * 4 = 16,384` B) within WebGPU's baseline `16 KiB` workgroup limit.
pub const WGSL_ATTN_KV_TILE_TOKENS: u32 = 16;

/// Maximum per-head embedding width (`128`) staged directly inside `var<workgroup>` `VMEM` tiles (`16 * 128 * 4 = 8,192` B per tile).
pub const WGSL_ATTN_VMEM_HEAD_DIM_CAP: u32 = 128;

/// Shared `var<workgroup>` `VMEM` footprint (`16,384` B) for dual `16 x 128` `(K_tile, V_tile)` scratchpads.
pub const WGSL_ATTN_VMEM_BYTES: WgslWorkgroupVmemBytes = WgslWorkgroupVmemBytes(16_384);

/// Returns `true` when `target` names a Pallas Ragged Paged KV-Cache decode `CustomCall` supported by the `WGSL` lowerer.
///
/// # Arguments
///
/// * `target` - Lowered HLO / `StableHLO` `custom_call_target` identifier.
#[must_use]
pub fn is_wgsl_paged_kv_custom_call(target: &str) -> bool {
    matches!(
        target,
        "tpu.paged_kv_decode_attention_v1"
            | "tpu.paged_kv_decode_attention"
            | "pallas_ragged_paged_attention"
            | "ragged_paged_attention"
    )
}

/// Returns `true` when `target` names a `FlashAttentionGrad` backward `CustomCall` supported by the `WGSL` lowerer.
///
/// # Arguments
///
/// * `target` - Lowered HLO / `StableHLO` `custom_call_target` identifier.
#[must_use]
pub fn is_wgsl_flash_attention_grad_custom_call(target: &str) -> bool {
    matches!(
        target,
        "tpu.flash_attention_bwd_dq_vmem_fused"
            | "tpu.flash_attention_bwd_dkv_vmem_fused"
            | "tpu.flash_attention_grad"
            | "flash_attention_grad"
    )
}

/// Validated 4D `[B, H_q, Q, D]` / `[B, H_kv, K, D]` geometry for forward and backward `FlashAttention` `WGSL` emission (`WgslAttentionGeometry`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WgslAttentionGeometry {
    /// Batch size `B` (`>= 1`).
    pub batch_size: u32,
    /// Query head count `H_q` (`>= 1`).
    pub num_q_heads: u32,
    /// Key/value head count `H_kv` (`>= 1`).
    pub num_kv_heads: u32,
    /// Query sequence length `Q` (`>= 1`).
    pub q_seq_len: u32,
    /// Key/value sequence length `K` (`>= 1`).
    pub kv_seq_len: u32,
    /// Per-head feature width `D` (`>= 1`).
    pub head_dim: u32,
    /// Softmax temperature scale bits (`f32::to_bits(scale)`).
    pub scale_bits: u32,
    /// Masking topology (`Unmasked`, `CausalLowerTriangular`, or `ExplicitBoolMask`).
    pub mask_kind: AttentionMaskKind,
    /// Whether post-softmax probabilities are rounded to `BF16` RNE prior to `P @ V`.
    pub quantize_probs_bf16: bool,
    /// Query/key/value input [`ElementType`].
    pub io_dtype: ElementType,
    /// Output [`ElementType`].
    pub out_dtype: ElementType,
    /// Validated `WGSL` codec for `io_dtype`.
    pub io_codec: WgslElementCodecSpec,
    /// Validated `WGSL` codec for `out_dtype`.
    pub out_codec: WgslElementCodecSpec,
}

/// Extracts [`WgslAttentionGeometry`] from [`TpuInstructionBundle`] attributes or fallback 4D operand shapes.
///
/// # Arguments
///
/// * `bundle` - Attention [`TpuInstructionBundle`].
/// * `bundle_index` - Zero-based instruction bundle index for error reporting.
///
/// # Errors
///
/// Returns [`LibTpuError::WgslShaderLoweringError`] if operand element types are `Invalid` or `head_dim == 0`.
pub fn extract_attention_geometry(
    bundle: &TpuInstructionBundle,
    bundle_index: usize,
) -> LibTpuResult<WgslAttentionGeometry> {
    let q_sh = bundle.attrs.input_shapes.first();
    let k_sh = bundle.attrs.input_shapes.get(1);
    let out_sh = bundle.attrs.output_shape.as_ref();
    let io_dtype = q_sh.map_or(ElementType::F32, |s| s.element_type);
    let out_dtype = out_sh.map_or(io_dtype, |s| s.element_type);
    let io_codec = resolve_wgsl_element_codec(io_dtype, bundle_index)?;
    let out_codec = resolve_wgsl_element_codec(out_dtype, bundle_index)?;
    let dim_at = |sh: Option<&Shape>, axis: usize, default_val: u32| -> u32 {
        sh.and_then(|s| s.dims.get(axis).copied())
            .and_then(|v| u32::try_from(v.max(1)).ok())
            .unwrap_or(default_val)
    };
    if let Some(fa) = bundle.attrs.flash_attention {
        return build_geometry_from_fusion_attr(fa, io_codec, out_codec, bundle_index);
    }
    let batch_size = dim_at(q_sh, 0, 1);
    let num_q_heads = dim_at(q_sh, 1, 1);
    let q_seq_len = dim_at(q_sh, 2, 1);
    let head_dim = dim_at(q_sh, 3, 16);
    let num_kv_heads = dim_at(k_sh, 1, num_q_heads).min(num_q_heads).max(1);
    let kv_seq_len = dim_at(k_sh, 2, q_seq_len);
    #[allow(clippy::cast_precision_loss)]
    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let _ = GqaHeadRatio::new(num_q_heads as usize, num_kv_heads as usize);
    Ok(WgslAttentionGeometry {
        batch_size,
        num_q_heads,
        num_kv_heads,
        q_seq_len,
        kv_seq_len,
        head_dim,
        scale_bits: scale.to_bits(),
        mask_kind: AttentionMaskKind::Unmasked,
        quantize_probs_bf16: false,
        io_dtype,
        out_dtype,
        io_codec,
        out_codec,
    })
}

/// Converts a [`FlashAttentionFusionAttr`] into a [`WgslAttentionGeometry`].
///
/// # Arguments
///
/// * `fa` - Compiler [`FlashAttentionFusionAttr`].
/// * `io_codec` - Validated activation [`WgslElementCodecSpec`].
/// * `out_codec` - Validated output [`WgslElementCodecSpec`].
/// * `bundle_index` - Bundle index for structured error reporting.
///
/// # Errors
///
/// Returns [`LibTpuError::WgslShaderLoweringError`] if any dimension is zero or exceeds `u32::MAX`.
fn build_geometry_from_fusion_attr(
    fa: FlashAttentionFusionAttr,
    io_codec: WgslElementCodecSpec,
    out_codec: WgslElementCodecSpec,
    bundle_index: usize,
) -> LibTpuResult<WgslAttentionGeometry> {
    let to_pos_u32 = |v: usize, label: &str| -> LibTpuResult<u32> {
        let converted = u32::try_from(v).unwrap_or(0);
        if converted == 0 {
            return Err(LibTpuError::wgsl_shader_lowering_error(
                "FlashAttentionFused",
                "F32",
                bundle_index,
                format!("FlashAttention {label} must be >= 1, got {v}"),
            ));
        }
        Ok(converted)
    };
    Ok(WgslAttentionGeometry {
        batch_size: to_pos_u32(fa.batch_size, "batch_size")?,
        num_q_heads: to_pos_u32(fa.num_q_heads, "num_q_heads")?,
        num_kv_heads: to_pos_u32(fa.num_kv_heads, "num_kv_heads")?,
        q_seq_len: to_pos_u32(fa.q_seq_len, "q_seq_len")?,
        kv_seq_len: to_pos_u32(fa.kv_seq_len, "kv_seq_len")?,
        head_dim: to_pos_u32(fa.head_dim, "head_dim")?,
        scale_bits: fa.scale_bits,
        mask_kind: fa.mask_kind,
        quantize_probs_bf16: fa.quantize_probs_bf16,
        io_dtype: io_codec.element_type,
        out_dtype: out_codec.element_type,
        io_codec,
        out_codec,
    })
}

/// Lowers [`crate::compiler::TpuOpCode::FlashAttentionFused`] into a `var<workgroup>` `VMEM`-tiled online-softmax [`WgslComputeStageProto`].
///
/// # Arguments
///
/// * `stage_index` - Zero-based stage index in the executable bundle.
/// * `bundle` - [`TpuInstructionBundle`] with `opcode == TpuOpCode::FlashAttentionFused`.
/// * `generation` - Target [`TpuGeneration`].
/// * `features` - Negotiated [`WgpuAdapterFeatureMask`].
/// * `digest_fn` - Deterministic 64-bit `Blake3` pipeline digest callback.
///
/// # Errors
///
/// Returns [`LibTpuError::WgslShaderLoweringError`] on invalid shapes or `ElementType::Invalid`.
pub fn lower_flash_attention_stage(
    stage_index: u32,
    bundle: &TpuInstructionBundle,
    generation: TpuGeneration,
    features: WgpuAdapterFeatureMask,
    digest_fn: fn(&str, &str, WgpuAdapterFeatureMask) -> u64,
) -> LibTpuResult<(WgslComputeStageProto, WgslWorkgroupVmemBytes)> {
    let b_idx = usize::try_from(stage_index).unwrap_or(0);
    let geom = extract_attention_geometry(bundle, b_idx)?;
    let has_explicit_mask = matches!(geom.mask_kind, AttentionMaskKind::ExplicitBooleanMask)
        && bundle.operand_slots.len() >= 4;
    let mask_dtype = bundle
        .attrs
        .input_shapes
        .get(3)
        .map_or(ElementType::Pred, |s| s.element_type);

    let load_q = geom.io_codec.format_load_f32_expr("q_buf", "q_idx");
    let load_k = geom.io_codec.format_load_f32_expr("k_buf", "k_idx");
    let load_v = geom.io_codec.format_load_f32_expr("v_buf", "v_idx");
    let load_mask = if has_explicit_mask {
        emit_wgsl_load_as_f32_expr("mask_buf", "m_idx", mask_dtype, b_idx)?
    } else {
        String::from("1.0")
    };
    let need_atomic_out = geom.out_dtype.bit_size() < 32;
    let store_out =
        geom.out_codec
            .format_store_f32_stmt("out_buf", "out_idx", "norm_val", need_atomic_out);
    let out_decl = if need_atomic_out {
        "array<atomic<u32>>"
    } else {
        "array<u32>"
    };

    let entry_point = format!("tpu_flash_attn_fwd_s{stage_index}");
    let mut wgsl = emit_wgsl_prelude_codecs(generation, features);
    append_flash_attn_fwd_body(
        &mut wgsl,
        &entry_point,
        &geom,
        has_explicit_mask,
        out_decl,
        (&load_q, &load_k, &load_v, &load_mask, &store_out),
    );

    let wg = WgslWorkgroupSize {
        x: WGSL_ATTN_KV_TILE_TOKENS,
        y: 1,
        z: 1,
    };
    let dispatch_x = geom.q_seq_len.div_ceil(WGSL_ATTN_KV_TILE_TOKENS).max(1);
    let dispatch_y = geom.batch_size.saturating_mul(geom.num_q_heads).max(1);
    let uses_f16 = features.contains(WgpuAdapterFeatureMask::SHADER_F16);
    let tag64 = digest_fn(&wgsl, &entry_point, features);
    Ok((
        WgslComputeStageProto {
            stage_index,
            entry_point,
            wgsl_source: wgsl,
            workgroup_x: wg.x,
            workgroup_y: wg.y,
            workgroup_z: wg.z,
            dispatch_x,
            dispatch_y,
            dispatch_z: 1,
            uses_shader_f16: uses_f16,
            is_ici_collective_barrier: false,
            pipeline_blake3_tag64: tag64,
            input_buffer_slots: bundle
                .operand_slots
                .iter()
                .map(|&s| u32::try_from(s).unwrap_or(0))
                .collect(),
            output_buffer_slots: vec![u32::try_from(bundle.output_slot).unwrap_or(0)],
        },
        WGSL_ATTN_VMEM_BYTES,
    ))
}

/// Appends the `@workgroup_size(16, 1, 1)` `var<workgroup>` `VMEM`-tiled forward `FlashAttention` kernel body.
///
/// # Arguments
///
/// * `wgsl` - Destination `WGSL` source buffer.
/// * `entry_point` - Entrypoint symbol name.
/// * `geom` - Validated [`WgslAttentionGeometry`].
/// * `has_explicit_mask` - Whether `@binding(3)` binds an explicit boolean mask buffer.
/// * `out_decl` - Output storage array declaration (`array<u32>` or `array<atomic<u32>>`).
/// * `exprs` - Tuple `(load_q, load_k, load_v, load_mask, store_out)`.
#[allow(clippy::too_many_lines)]
fn append_flash_attn_fwd_body(
    wgsl: &mut String,
    entry_point: &str,
    geom: &WgslAttentionGeometry,
    has_explicit_mask: bool,
    out_decl: &str,
    exprs: (&str, &str, &str, &str, &str),
) {
    let (load_q, load_k, load_v, load_mask, store_out) = exprs;
    let gqa_div = (geom.num_q_heads / geom.num_kv_heads.max(1)).max(1);
    let is_causal = u32::from(matches!(
        geom.mask_kind,
        AttentionMaskKind::CausalLowerTriangular
    ));
    let use_explicit = u32::from(has_explicit_mask);
    let prob_bf16 = u32::from(geom.quantize_probs_bf16);
    let out_binding = if has_explicit_mask { 4_u32 } else { 3_u32 };
    let d_cap = geom.head_dim.min(WGSL_ATTN_VMEM_HEAD_DIM_CAP);
    let vmem_words = WGSL_ATTN_KV_TILE_TOKENS * WGSL_ATTN_VMEM_HEAD_DIM_CAP;

    let _ = writeln!(
        wgsl,
        "@group(0) @binding(0) var<storage, read> q_buf: array<u32>;\n\
         @group(0) @binding(1) var<storage, read> k_buf: array<u32>;\n\
         @group(0) @binding(2) var<storage, read> v_buf: array<u32>;"
    );
    if has_explicit_mask {
        let _ = writeln!(
            wgsl,
            "@group(0) @binding(3) var<storage, read> mask_buf: array<u32>;"
        );
    }
    let _ = writeln!(
        wgsl,
        "@group(0) @binding({out_binding}) var<storage, read_write> out_buf: {out_decl};\n\
         const FA_B: u32 = {b}u;\n\
         const FA_HQ: u32 = {hq}u;\n\
         const FA_HKV: u32 = {hkv}u;\n\
         const FA_GQA: u32 = {gqa_div}u;\n\
         const FA_Q: u32 = {q}u;\n\
         const FA_KV: u32 = {kv}u;\n\
         const FA_D: u32 = {d}u;\n\
         const FA_DCAP: u32 = {d_cap}u;\n\
         const FA_SCALE_BITS: u32 = {sb}u;\n\
         const FA_CAUSAL: u32 = {is_causal}u;\n\
         const FA_EXPLICIT_MASK: u32 = {use_explicit}u;\n\
         const FA_PROB_BF16: u32 = {prob_bf16}u;\n\
         var<workgroup> vmem_k: array<f32, {vmem_words}>;\n\
         var<workgroup> vmem_v: array<f32, {vmem_words}>;\n\
         @compute @workgroup_size({tile}, 1, 1)\n\
         fn {entry_point}(\n\
             @builtin(global_invocation_id) gid: vec3<u32>,\n\
             @builtin(local_invocation_id) lid: vec3<u32>\n\
         ) {{\n\
             let q_row = gid.x;\n\
             let bh = gid.y;\n\
             let b_idx = bh / FA_HQ;\n\
             let h_q = bh % FA_HQ;\n\
             let h_kv = h_q / FA_GQA;\n\
             let lane = lid.x;\n\
             let active_q = (b_idx < FA_B) && (q_row < FA_Q);\n\
             let scale = bitcast<f32>(FA_SCALE_BITS);\n\
             var q_reg: array<f32, {WGSL_ATTN_VMEM_HEAD_DIM_CAP}>;\n\
             var o_acc: array<f32, {WGSL_ATTN_VMEM_HEAD_DIM_CAP}>;\n\
             for (var d_i: u32 = 0u; d_i < FA_DCAP; d_i = d_i + 1u) {{\n\
                 o_acc[d_i] = 0.0;\n\
                 if (active_q) {{\n\
                     let q_idx = (((b_idx * FA_HQ + h_q) * FA_Q + q_row) * FA_D) + d_i;\n\
                     q_reg[d_i] = {load_q};\n\
                 }} else {{\n\
                     q_reg[d_i] = 0.0;\n\
                 }}\n\
             }}\n\
             var m_i: f32 = -3.402823466e+38;\n\
             var l_i: f32 = 0.0;\n\
             let num_tiles = (FA_KV + {tile}u - 1u) / {tile}u;\n\
             for (var t_idx: u32 = 0u; t_idx < num_tiles; t_idx = t_idx + 1u) {{\n\
                 let kv_Token = t_idx * {tile}u + lane;\n\
                 for (var d_i: u32 = 0u; d_i < FA_DCAP; d_i = d_i + 1u) {{\n\
                     if (b_idx < FA_B && kv_Token < FA_KV) {{\n\
                         let k_idx = (((b_idx * FA_HKV + h_kv) * FA_KV + kv_Token) * FA_D) + d_i;\n\
                         let v_idx = k_idx;\n\
                         vmem_k[lane * {WGSL_ATTN_VMEM_HEAD_DIM_CAP}u + d_i] = {load_k};\n\
                         vmem_v[lane * {WGSL_ATTN_VMEM_HEAD_DIM_CAP}u + d_i] = {load_v};\n\
                     }} else {{\n\
                         vmem_k[lane * {WGSL_ATTN_VMEM_HEAD_DIM_CAP}u + d_i] = 0.0;\n\
                         vmem_v[lane * {WGSL_ATTN_VMEM_HEAD_DIM_CAP}u + d_i] = 0.0;\n\
                     }}\n\
                 }}\n\
                 workgroupBarrier();\n\
                 if (active_q) {{\n\
                     for (var s_i: u32 = 0u; s_i < {tile}u; s_i = s_i + 1u) {{\n\
                         let kv_col = t_idx * {tile}u + s_i;\n\
                         if (kv_col < FA_KV) {{\n\
                             var allowed = true;\n\
                             if (FA_CAUSAL != 0u && kv_col > q_row) {{ allowed = false; }}\n\
                             if (FA_EXPLICIT_MASK != 0u) {{\n\
                                 let m_idx = (((b_idx * FA_HQ + h_q) * FA_Q + q_row) * FA_KV) + kv_col;\n\
                                 if ({load_mask} == 0.0) {{ allowed = false; }}\n\
                             }}\n\
                             if (allowed) {{\n\
                                 var dot_qk: f32 = 0.0;\n\
                                 for (var d_i: u32 = 0u; d_i < FA_DCAP; d_i = d_i + 1u) {{\n\
                                     dot_qk = dot_qk + q_reg[d_i] * vmem_k[s_i * {WGSL_ATTN_VMEM_HEAD_DIM_CAP}u + d_i];\n\
                                 }}\n\
                                 if (FA_D > FA_DCAP) {{\n\
                                     for (var d_hi: u32 = FA_DCAP; d_hi < FA_D; d_hi = d_hi + 1u) {{\n\
                                         let q_idx = (((b_idx * FA_HQ + h_q) * FA_Q + q_row) * FA_D) + d_hi;\n\
                                         let k_idx = (((b_idx * FA_HKV + h_kv) * FA_KV + kv_col) * FA_D) + d_hi;\n\
                                         dot_qk = dot_qk + ({load_q}) * ({load_k});\n\
                                     }}\n\
                                 }}\n\
                                 let score = dot_qk * scale;\n\
                                 let m_next = max(m_i, score);\n\
                                 let alpha = tpu_eup_exp2_f32((m_i - m_next) * 1.44269504089);\n\
                                 var p_val = tpu_eup_exp2_f32((score - m_next) * 1.44269504089);\n\
                                 l_i = l_i * alpha + p_val;\n\
                                 m_i = m_next;\n\
                                 if (FA_PROB_BF16 != 0u) {{\n\
                                     p_val = bf16_bits_to_f32(f32_to_bf16_bits_rne(p_val));\n\
                                 }}\n\
                                 for (var d_i: u32 = 0u; d_i < FA_DCAP; d_i = d_i + 1u) {{\n\
                                     o_acc[d_i] = o_acc[d_i] * alpha + p_val * vmem_v[s_i * {WGSL_ATTN_VMEM_HEAD_DIM_CAP}u + d_i];\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 workgroupBarrier();\n\
             }}\n\
             if (active_q) {{\n\
                 let inv_l = select(0.0, tpu_eup_rcp_f32(l_i), l_i > 0.0);\n\
                 for (var d_i: u32 = 0u; d_i < FA_DCAP; d_i = d_i + 1u) {{\n\
                     let out_idx = (((b_idx * FA_HQ + h_q) * FA_Q + q_row) * FA_D) + d_i;\n\
                     let norm_val = o_acc[d_i] * inv_l;\n\
                     {store_out}\n\
                 }}\n\
             }}\n\
         }}",
        b = geom.batch_size,
        hq = geom.num_q_heads,
        hkv = geom.num_kv_heads,
        q = geom.q_seq_len,
        kv = geom.kv_seq_len,
        d = geom.head_dim,
        sb = geom.scale_bits,
        tile = WGSL_ATTN_KV_TILE_TOKENS,
    );
}

/// Lowers backward `FlashAttentionGrad` (`tpu.flash_attention_bwd_dq_vmem_fused` / `_dkv_vmem_fused`) into a `var<workgroup>` `VMEM` [`WgslComputeStageProto`].
///
/// Expects bindings `(Q, K, V, O, dO [, LSE]) -> dQ` (or `dK`/`dV` depending on `custom_call_target`),
/// reconstructing attention weights `P_{ij} = exp(S_{ij} - LSE_i)` on-chip in `VMEM`.
///
/// # Arguments
///
/// * `stage_index` - Zero-based stage index in the executable bundle.
/// * `bundle` - Backward attention `CustomCall` [`TpuInstructionBundle`].
/// * `generation` - Target [`TpuGeneration`].
/// * `features` - Negotiated [`WgpuAdapterFeatureMask`].
/// * `digest_fn` - Deterministic 64-bit `Blake3` pipeline digest callback.
///
/// # Errors
///
/// Returns [`LibTpuError::WgslShaderLoweringError`] on invalid operand types or shapes.
#[allow(clippy::too_many_lines)]
pub fn lower_flash_attention_grad_stage(
    stage_index: u32,
    bundle: &TpuInstructionBundle,
    generation: TpuGeneration,
    features: WgpuAdapterFeatureMask,
    digest_fn: fn(&str, &str, WgpuAdapterFeatureMask) -> u64,
) -> LibTpuResult<(WgslComputeStageProto, WgslWorkgroupVmemBytes)> {
    let b_idx = usize::try_from(stage_index).unwrap_or(0);
    let geom = extract_attention_geometry(bundle, b_idx)?;
    let is_dkv = bundle.attrs.custom_call_target.contains("dkv");
    let has_saved_lse = bundle.operand_slots.len() >= 6;
    let load_q = geom.io_codec.format_load_f32_expr("q_buf", "q_idx");
    let load_k = geom.io_codec.format_load_f32_expr("k_buf", "k_idx");
    let load_v = geom.io_codec.format_load_f32_expr("v_buf", "v_idx");
    let load_fwd_out = geom.io_codec.format_load_f32_expr("o_buf", "o_idx");
    let load_grad_dout = geom.io_codec.format_load_f32_expr("do_buf", "do_idx");
    let need_atomic_out = geom.out_dtype.bit_size() < 32;
    let store_grad =
        geom.out_codec
            .format_store_f32_stmt("grad_out", "g_idx", "grad_val", need_atomic_out);
    let out_decl = if need_atomic_out {
        "array<atomic<u32>>"
    } else {
        "array<u32>"
    };
    let gqa_div = (geom.num_q_heads / geom.num_kv_heads.max(1)).max(1);
    let is_causal = u32::from(matches!(
        geom.mask_kind,
        AttentionMaskKind::CausalLowerTriangular
    ));
    let d_cap = geom.head_dim.min(WGSL_ATTN_VMEM_HEAD_DIM_CAP);
    let vmem_words = WGSL_ATTN_KV_TILE_TOKENS * WGSL_ATTN_VMEM_HEAD_DIM_CAP;
    let out_bind = if has_saved_lse { 6_u32 } else { 5_u32 };
    let mode_dkv = u32::from(is_dkv);
    let entry_point = format!("tpu_flash_attn_bwd_s{stage_index}");

    let mut wgsl = emit_wgsl_prelude_codecs(generation, features);
    let _ = writeln!(
        wgsl,
        "@group(0) @binding(0) var<storage, read> q_buf: array<u32>;\n\
         @group(0) @binding(1) var<storage, read> k_buf: array<u32>;\n\
         @group(0) @binding(2) var<storage, read> v_buf: array<u32>;\n\
         @group(0) @binding(3) var<storage, read> o_buf: array<u32>;\n\
         @group(0) @binding(4) var<storage, read> do_buf: array<u32>;"
    );
    if has_saved_lse {
        let _ = writeln!(
            wgsl,
            "@group(0) @binding(5) var<storage, read> lse_buf: array<u32>;"
        );
    }
    let lse_fetch = if has_saved_lse {
        "let lse_i = bitcast<f32>(lse_buf[(b_idx * FA_HQ + h_q) * FA_Q + q_row]);"
    } else {
        "var m_tmp: f32 = -3.402823466e+38;\n\
         var l_tmp: f32 = 0.0;\n\
         for (var kc: u32 = 0u; kc < FA_KV; kc = kc + 1u) {\n\
             if (FA_CAUSAL == 0u || kc <= q_row) {\n\
                 var s_tmp: f32 = 0.0;\n\
                 for (var di: u32 = 0u; di < FA_DCAP; di = di + 1u) {\n\
                     let k_idx = (((b_idx * FA_HKV + h_kv) * FA_KV + kc) * FA_D) + di;\n\
                     s_tmp = s_tmp + q_reg[di] * ("
    };
    let _ = writeln!(
        wgsl,
        "@group(0) @binding({out_bind}) var<storage, read_write> grad_out: {out_decl};\n\
         const FA_B: u32 = {b}u;\n\
         const FA_HQ: u32 = {hq}u;\n\
         const FA_HKV: u32 = {hkv}u;\n\
         const FA_GQA: u32 = {gqa_div}u;\n\
         const FA_Q: u32 = {q}u;\n\
         const FA_KV: u32 = {kv}u;\n\
         const FA_D: u32 = {d}u;\n\
         const FA_DCAP: u32 = {d_cap}u;\n\
         const FA_SCALE_BITS: u32 = {sb}u;\n\
         const FA_CAUSAL: u32 = {is_causal}u;\n\
         const FA_MODE_DKV: u32 = {mode_dkv}u;\n\
         var<workgroup> vmem_k: array<f32, {vmem_words}>;\n\
         var<workgroup> vmem_v: array<f32, {vmem_words}>;\n\
         @compute @workgroup_size({tile}, 1, 1)\n\
         fn {entry_point}(\n\
             @builtin(global_invocation_id) gid: vec3<u32>,\n\
             @builtin(local_invocation_id) lid: vec3<u32>\n\
         ) {{\n\
             let q_row = gid.x;\n\
             let bh = gid.y;\n\
             let b_idx = bh / FA_HQ;\n\
             let h_q = bh % FA_HQ;\n\
             let h_kv = h_q / FA_GQA;\n\
             let lane = lid.x;\n\
             let active_q = (b_idx < FA_B) && (q_row < FA_Q);\n\
             let scale = bitcast<f32>(FA_SCALE_BITS);\n\
             var q_reg: array<f32, {WGSL_ATTN_VMEM_HEAD_DIM_CAP}>;\n\
             var do_reg: array<f32, {WGSL_ATTN_VMEM_HEAD_DIM_CAP}>;\n\
             var dq_acc: array<f32, {WGSL_ATTN_VMEM_HEAD_DIM_CAP}>;\n\
             var row_delta: f32 = 0.0;\n\
             for (var di: u32 = 0u; di < FA_DCAP; di = di + 1u) {{\n\
                 dq_acc[di] = 0.0;\n\
                 if (active_q) {{\n\
                     let q_idx = (((b_idx * FA_HQ + h_q) * FA_Q + q_row) * FA_D) + di;\n\
                     let o_idx = q_idx;\n\
                     let do_idx = q_idx;\n\
                     q_reg[di] = {load_q};\n\
                     let o_v = {load_fwd_out};\n\
                     let do_v = {load_grad_dout};\n\
                     do_reg[di] = do_v;\n\
                     row_delta = row_delta + o_v * do_v;\n\
                 }} else {{\n\
                     q_reg[di] = 0.0;\n\
                     do_reg[di] = 0.0;\n\
                 }}\n\
             }}",
        b = geom.batch_size,
        hq = geom.num_q_heads,
        hkv = geom.num_kv_heads,
        q = geom.q_seq_len,
        kv = geom.kv_seq_len,
        d = geom.head_dim,
        sb = geom.scale_bits,
        tile = WGSL_ATTN_KV_TILE_TOKENS,
    );
    if has_saved_lse {
        let _ = writeln!(
            wgsl,
            "             var lse_i: f32 = 0.0;\n             if (active_q) {{ {lse_fetch} lse_i = lse_i + 0.0; }}"
        );
    } else {
        let _ = writeln!(
            wgsl,
            "             var lse_i: f32 = 0.0;\n\
             if (active_q) {{\n\
                 {lse_fetch}{load_k});\n\
                 }}\n\
                 let sc = s_tmp * scale;\n\
                 let mn = max(m_tmp, sc);\n\
                 l_tmp = l_tmp * tpu_eup_exp2_f32((m_tmp - mn) * 1.44269504089) + tpu_eup_exp2_f32((sc - mn) * 1.44269504089);\n\
                 m_tmp = mn;\n\
             }}\n\
             }}\n\
             lse_i = m_tmp + tpu_eup_log2_f32(max(l_tmp, 1e-30)) * 0.69314718056;\n\
             }}"
        );
    }
    let _ = writeln!(
        wgsl,
        "             let num_tiles = (FA_KV + {WGSL_ATTN_KV_TILE_TOKENS}u - 1u) / {WGSL_ATTN_KV_TILE_TOKENS}u;\n\
             for (var t_idx: u32 = 0u; t_idx < num_tiles; t_idx = t_idx + 1u) {{\n\
                 let kv_tok = t_idx * {WGSL_ATTN_KV_TILE_TOKENS}u + lane;\n\
                 for (var di: u32 = 0u; di < FA_DCAP; di = di + 1u) {{\n\
                     if (b_idx < FA_B && kv_tok < FA_KV) {{\n\
                         let k_idx = (((b_idx * FA_HKV + h_kv) * FA_KV + kv_tok) * FA_D) + di;\n\
                         let v_idx = k_idx;\n\
                         vmem_k[lane * {WGSL_ATTN_VMEM_HEAD_DIM_CAP}u + di] = {load_k};\n\
                         vmem_v[lane * {WGSL_ATTN_VMEM_HEAD_DIM_CAP}u + di] = {load_v};\n\
                     }} else {{\n\
                         vmem_k[lane * {WGSL_ATTN_VMEM_HEAD_DIM_CAP}u + di] = 0.0;\n\
                         vmem_v[lane * {WGSL_ATTN_VMEM_HEAD_DIM_CAP}u + di] = 0.0;\n\
                     }}\n\
                 }}\n\
                 workgroupBarrier();\n\
                 if (active_q) {{\n\
                     for (var si: u32 = 0u; si < {WGSL_ATTN_KV_TILE_TOKENS}u; si = si + 1u) {{\n\
                         let kc = t_idx * {WGSL_ATTN_KV_TILE_TOKENS}u + si;\n\
                         if (kc < FA_KV && (FA_CAUSAL == 0u || kc <= q_row)) {{\n\
                             var qk: f32 = 0.0;\n\
                             var dp: f32 = 0.0;\n\
                             for (var di: u32 = 0u; di < FA_DCAP; di = di + 1u) {{\n\
                                 qk = qk + q_reg[di] * vmem_k[si * {WGSL_ATTN_VMEM_HEAD_DIM_CAP}u + di];\n\
                                 dp = dp + do_reg[di] * vmem_v[si * {WGSL_ATTN_VMEM_HEAD_DIM_CAP}u + di];\n\
                             }}\n\
                             let p_ij = tpu_eup_exp2_f32((qk * scale - lse_i) * 1.44269504089);\n\
                             let ds_ij = p_ij * (dp - row_delta) * scale;\n\
                             for (var di: u32 = 0u; di < FA_DCAP; di = di + 1u) {{\n\
                                 let term = select(ds_ij * vmem_k[si * {WGSL_ATTN_VMEM_HEAD_DIM_CAP}u + di], ds_ij * q_reg[di], FA_MODE_DKV != 0u);\n\
                                 dq_acc[di] = dq_acc[di] + term;\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 workgroupBarrier();\n\
             }}\n\
             if (active_q) {{\n\
                 for (var di: u32 = 0u; di < FA_DCAP; di = di + 1u) {{\n\
                     let g_idx = (((b_idx * FA_HQ + h_q) * FA_Q + q_row) * FA_D) + di;\n\
                     let grad_val = dq_acc[di];\n\
                     {store_grad}\n\
                 }}\n\
             }}\n\
         }}"
    );

    let seq_ext = if is_dkv {
        geom.kv_seq_len
    } else {
        geom.q_seq_len
    };
    let dispatch_x = seq_ext.div_ceil(WGSL_ATTN_KV_TILE_TOKENS).max(1);
    let dispatch_y = geom.batch_size.saturating_mul(geom.num_q_heads).max(1);
    let tag64 = digest_fn(&wgsl, &entry_point, features);
    Ok((
        WgslComputeStageProto {
            stage_index,
            entry_point,
            wgsl_source: wgsl,
            workgroup_x: WGSL_ATTN_KV_TILE_TOKENS,
            workgroup_y: 1,
            workgroup_z: 1,
            dispatch_x,
            dispatch_y,
            dispatch_z: 1,
            uses_shader_f16: features.contains(WgpuAdapterFeatureMask::SHADER_F16),
            is_ici_collective_barrier: false,
            pipeline_blake3_tag64: tag64,
            input_buffer_slots: bundle
                .operand_slots
                .iter()
                .map(|&s| u32::try_from(s).unwrap_or(0))
                .collect(),
            output_buffer_slots: vec![u32::try_from(bundle.output_slot).unwrap_or(0)],
        },
        WGSL_ATTN_VMEM_BYTES,
    ))
}

/// Lowers Pallas Ragged Paged KV-Cache decode (`tpu.paged_kv_decode_attention_v1`) into a [`WgslComputeStageProto`].
///
/// The emitted shader reads `block_tables` and `context_lens` directly from GPU storage buffers and
/// performs an atomic bounds check (`0 <= block_id < num_physical_pages`). On violation, it sets
/// `bounds_trap_out[0..4] = [1, batch_idx, page_slot, bitcast<u32>(block_id)]` without out-of-bounds
/// memory access; [`check_paged_kv_wgsl_error_word`] translates that GPU status buffer into
/// [`LibTpuError::PagedKvCacheBlockTableError`].
///
/// # Arguments
///
/// * `stage_index` - Zero-based stage index in the executable bundle.
/// * `bundle` - Paged KV decode `CustomCall` [`TpuInstructionBundle`].
/// * `generation` - Target [`TpuGeneration`].
/// * `features` - Negotiated [`WgpuAdapterFeatureMask`].
/// * `digest_fn` - Deterministic 64-bit `Blake3` pipeline digest callback.
///
/// # Errors
///
/// Returns [`LibTpuError::PagedKvCacheBlockTableError`] if `bundle.attrs` has invalid Paged KV tensor shapes,
/// or [`LibTpuError::WgslShaderLoweringError`] on `ElementType::Invalid`.
#[allow(clippy::too_many_lines)]
pub fn lower_paged_kv_decode_stage(
    stage_index: u32,
    bundle: &TpuInstructionBundle,
    generation: TpuGeneration,
    features: WgpuAdapterFeatureMask,
    digest_fn: fn(&str, &str, WgpuAdapterFeatureMask) -> u64,
) -> LibTpuResult<(WgslComputeStageProto, WgslWorkgroupVmemBytes)> {
    let b_idx = usize::try_from(stage_index).unwrap_or(0);
    let (spec, is_combined_kv) = PagedKvDecodeAttentionSpec::from_instruction_attrs(&bundle.attrs)?;
    let q_dtype = bundle
        .attrs
        .input_shapes
        .first()
        .map_or(ElementType::F32, |s| s.element_type);
    let kv_dtype = bundle
        .attrs
        .input_shapes
        .get(1)
        .map_or(q_dtype, |s| s.element_type);
    let out_dtype = bundle
        .attrs
        .output_shape
        .as_ref()
        .map_or(q_dtype, |s| s.element_type);

    let q_codec = resolve_wgsl_element_codec(q_dtype, b_idx)?;
    let kv_codec = resolve_wgsl_element_codec(kv_dtype, b_idx)?;
    let out_codec = resolve_wgsl_element_codec(out_dtype, b_idx)?;
    let load_q = q_codec.format_load_f32_expr("q_buf", "q_idx");
    let load_k = kv_codec.format_load_f32_expr("k_pages", "k_idx");
    let v_buf_name = if is_combined_kv { "k_pages" } else { "v_pages" };
    let load_v = kv_codec.format_load_f32_expr(v_buf_name, "v_idx");
    let need_atomic_out = out_dtype.bit_size() < 32;
    let store_out =
        out_codec.format_store_f32_stmt("out_buf", "out_idx", "norm_val", need_atomic_out);
    let out_decl = if need_atomic_out {
        "array<atomic<u32>>"
    } else {
        "array<u32>"
    };

    let bt_bind = if is_combined_kv { 2_u32 } else { 3_u32 };
    let cl_bind = bt_bind + 1;
    let out_bind = cl_bind + 1;
    let trap_bind = out_bind + 1;
    let batch_u32 = u32::try_from(spec.batch_size).unwrap_or(1).max(1);
    let hq_u32 = u32::try_from(spec.num_q_heads).unwrap_or(1).max(1);
    let hkv_u32 = u32::try_from(spec.num_kv_heads).unwrap_or(1).max(1);
    let gqa_u32 = (hq_u32 / hkv_u32).max(1);
    let d_u32 = u32::try_from(spec.head_dim).unwrap_or(1).max(1);
    let d_cap = d_u32.min(WGSL_ATTN_VMEM_HEAD_DIM_CAP);
    let num_pages_u32 = u32::try_from(spec.num_physical_pages).unwrap_or(1).max(1);
    let page_tok_u32 = u32::from(spec.page_block_tokens.as_u16());
    let max_blk_u32 = u32::try_from(spec.max_blocks_per_seq).unwrap_or(1).max(1);
    let scale_bits = spec.scale.to_bits();
    let combined_flag = u32::from(is_combined_kv);
    let entry_point = format!("tpu_paged_kv_decode_s{stage_index}");

    let mut wgsl = emit_wgsl_prelude_codecs(generation, features);
    let _ = writeln!(
        wgsl,
        "@group(0) @binding(0) var<storage, read> q_buf: array<u32>;\n\
         @group(0) @binding(1) var<storage, read> k_pages: array<u32>;"
    );
    if !is_combined_kv {
        let _ = writeln!(
            wgsl,
            "@group(0) @binding(2) var<storage, read> v_pages: array<u32>;"
        );
    }
    let _ = writeln!(
        wgsl,
        "@group(0) @binding({bt_bind}) var<storage, read> block_tables: array<i32>;\n\
         @group(0) @binding({cl_bind}) var<storage, read> context_lens: array<i32>;\n\
         @group(0) @binding({out_bind}) var<storage, read_write> out_buf: {out_decl};\n\
         @group(0) @binding({trap_bind}) var<storage, read_write> bounds_trap_out: array<atomic<u32>>;\n\
         const PKV_B: u32 = {batch_u32}u;\n\
         const PKV_HQ: u32 = {hq_u32}u;\n\
         const PKV_HKV: u32 = {hkv_u32}u;\n\
         const PKV_GQA: u32 = {gqa_u32}u;\n\
         const PKV_D: u32 = {d_u32}u;\n\
         const PKV_DCAP: u32 = {d_cap}u;\n\
         const PKV_NUM_PAGES: i32 = {num_pages_u32};\n\
         const PKV_PAGE_TOK: u32 = {page_tok_u32}u;\n\
         const PKV_MAX_BLK: u32 = {max_blk_u32}u;\n\
         const PKV_COMBINED: u32 = {combined_flag}u;\n\
         const PKV_SCALE_BITS: u32 = {scale_bits}u;\n\
         @compute @workgroup_size(64, 1, 1)\n\
         fn {entry_point}(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
             let bh = gid.x;\n\
             if (bh >= PKV_B * PKV_HQ) {{ return; }}\n\
             let b_idx = bh / PKV_HQ;\n\
             let h_q = bh % PKV_HQ;\n\
             let h_kv = h_q / PKV_GQA;\n\
             let raw_ctx = context_lens[b_idx];\n\
             if (raw_ctx <= 0) {{\n\
                 for (var di: u32 = 0u; di < PKV_DCAP; di = di + 1u) {{\n\
                     let out_idx = (bh * PKV_D) + di;\n\
                     let norm_val: f32 = 0.0;\n\
                     {store_out}\n\
                 }}\n\
                 return;\n\
             }}\n\
             let ctx_len = u32(raw_ctx);\n\
             let active_blocks = (ctx_len + PKV_PAGE_TOK - 1u) / PKV_PAGE_TOK;\n\
             if (active_blocks > PKV_MAX_BLK) {{\n\
                 if (atomicCompareExchangeWeak(&bounds_trap_out[0], 0u, 1u).exchanged) {{\n\
                     atomicStore(&bounds_trap_out[1], b_idx);\n\
                     atomicStore(&bounds_trap_out[2], PKV_MAX_BLK);\n\
                     atomicStore(&bounds_trap_out[3], bitcast<u32>(-1i));\n\
                 }}\n\
                 return;\n\
             }}\n\
             var q_reg: array<f32, {WGSL_ATTN_VMEM_HEAD_DIM_CAP}>;\n\
             var o_acc: array<f32, {WGSL_ATTN_VMEM_HEAD_DIM_CAP}>;\n\
             for (var di: u32 = 0u; di < PKV_DCAP; di = di + 1u) {{\n\
                 let q_idx = (bh * PKV_D) + di;\n\
                 q_reg[di] = {load_q};\n\
                 o_acc[di] = 0.0;\n\
             }}\n\
             let scale = bitcast<f32>(PKV_SCALE_BITS);\n\
             var m_i: f32 = -3.402823466e+38;\n\
             var l_i: f32 = 0.0;\n\
             let kv_axis2 = select(PKV_HKV, PKV_HKV * 2u, PKV_COMBINED != 0u);\n\
             let v_head_off = select(h_kv, PKV_HKV + h_kv, PKV_COMBINED != 0u);\n\
             for (var slot: u32 = 0u; slot < active_blocks; slot = slot + 1u) {{\n\
                 let blk_id = block_tables[b_idx * PKV_MAX_BLK + slot];\n\
                 if (blk_id < 0 || blk_id >= PKV_NUM_PAGES) {{\n\
                     if (atomicCompareExchangeWeak(&bounds_trap_out[0], 0u, 1u).exchanged) {{\n\
                         atomicStore(&bounds_trap_out[1], b_idx);\n\
                         atomicStore(&bounds_trap_out[2], slot);\n\
                         atomicStore(&bounds_trap_out[3], bitcast<u32>(blk_id));\n\
                     }}\n\
                     return;\n\
                 }}\n\
                 let page_u = u32(blk_id);\n\
                 let tok_limit = min(PKV_PAGE_TOK, ctx_len - slot * PKV_PAGE_TOK);\n\
                 for (var t_in: u32 = 0u; t_in < tok_limit; t_in = t_in + 1u) {{\n\
                     var dot_qk: f32 = 0.0;\n\
                     for (var di: u32 = 0u; di < PKV_DCAP; di = di + 1u) {{\n\
                         let k_idx = (((page_u * PKV_PAGE_TOK + t_in) * kv_axis2 + h_kv) * PKV_D) + di;\n\
                         dot_qk = dot_qk + q_reg[di] * ({load_k});\n\
                     }}\n\
                     let sc = dot_qk * scale;\n\
                     let m_next = max(m_i, sc);\n\
                     let alpha = tpu_eup_exp2_f32((m_i - m_next) * 1.44269504089);\n\
                     let p_val = tpu_eup_exp2_f32((sc - m_next) * 1.44269504089);\n\
                     l_i = l_i * alpha + p_val;\n\
                     m_i = m_next;\n\
                     for (var di: u32 = 0u; di < PKV_DCAP; di = di + 1u) {{\n\
                         let v_idx = (((page_u * PKV_PAGE_TOK + t_in) * kv_axis2 + v_head_off) * PKV_D) + di;\n\
                         o_acc[di] = o_acc[di] * alpha + p_val * ({load_v});\n\
                     }}\n\
                 }}\n\
             }}\n\
             let inv_l = select(0.0, tpu_eup_rcp_f32(l_i), l_i > 0.0);\n\
             for (var di: u32 = 0u; di < PKV_DCAP; di = di + 1u) {{\n\
                 let out_idx = (bh * PKV_D) + di;\n\
                 let norm_val = o_acc[di] * inv_l;\n\
                 {store_out}\n\
             }}\n\
         }}"
    );

    let total_bh = batch_u32.saturating_mul(hq_u32).max(1);
    let dispatch_x = total_bh.div_ceil(64).max(1);
    let tag64 = digest_fn(&wgsl, &entry_point, features);
    Ok((
        WgslComputeStageProto {
            stage_index,
            entry_point,
            wgsl_source: wgsl,
            workgroup_x: 64,
            workgroup_y: 1,
            workgroup_z: 1,
            dispatch_x,
            dispatch_y: 1,
            dispatch_z: 1,
            uses_shader_f16: features.contains(WgpuAdapterFeatureMask::SHADER_F16),
            is_ici_collective_barrier: false,
            pipeline_blake3_tag64: tag64,
            input_buffer_slots: bundle
                .operand_slots
                .iter()
                .map(|&s| u32::try_from(s).unwrap_or(0))
                .collect(),
            output_buffer_slots: vec![u32::try_from(bundle.output_slot).unwrap_or(0)],
        },
        WgslWorkgroupVmemBytes(0),
    ))
}

/// Checks the 4-word (`[flag, batch_idx, page_slot, bitcast_u32(block_id)]`) GPU trap buffer.
///
/// Maps non-zero flags written by a Pallas Ragged Paged KV-Cache decode `WGSL` kernel to
/// [`LibTpuError::PagedKvCacheBlockTableError`].
///
/// # Arguments
///
/// * `trap_words` - 4-word `u32` status slice read back from `bounds_trap_out`.
/// * `num_physical_pages` - Total allocated physical KV pages (`[0, num_physical_pages)`).
/// * `context_len` - Active `context_lens[batch_idx]` value for diagnostic enrichment.
///
/// # Errors
///
/// Returns [`LibTpuError::PagedKvCacheBlockTableError`] when `trap_words[0] != 0`.
pub fn check_paged_kv_wgsl_error_word(
    trap_words: &[u32; 4],
    num_physical_pages: usize,
    context_len: i32,
) -> LibTpuResult<()> {
    let &[flag, raw_batch, raw_slot, raw_blk] = trap_words;
    if flag == 0 {
        return Ok(());
    }
    let batch_idx = usize::try_from(raw_batch).unwrap_or(0);
    let page_slot = usize::try_from(raw_slot).unwrap_or(0);
    let block_id = i32::from_ne_bytes(raw_blk.to_ne_bytes());
    Err(LibTpuError::paged_kv_cache_block_table_error(
        batch_idx,
        page_slot,
        block_id,
        num_physical_pages,
        usize::try_from(context_len.max(0)).unwrap_or(0),
        format!(
            "WGSL PagedKvDecode trapped out-of-bounds block_id={block_id} at batch={batch_idx}, slot={page_slot} (num_physical_pages={num_physical_pages})"
        ),
    ))
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for forward/backward `FlashAttention` and Pallas Ragged `PagedKvDecode` `WGSL` lowerers.
    use super::*;
    use crate::compiler::{InstructionAttrs, TpuOpCode};

    /// Helper constructing a [`Shape`] from [`ElementType`] and dimensions.
    fn make_shape(et: ElementType, dims: &[i64]) -> Shape {
        Shape {
            element_type: et,
            dims: dims.to_vec(),
            dynamic_dims: vec![false; dims.len()],
            layout: crate::types::MemoryLayout::default_tpu_tiled(dims.len()),
        }
    }

    /// Deterministic test pipeline digest helper.
    fn dummy_digest(src: &str, ep: &str, feat: WgpuAdapterFeatureMask) -> u64 {
        (src.len() as u64)
            .wrapping_mul(131)
            .wrapping_add(ep.len() as u64)
            .wrapping_add(u64::from(feat.bits()))
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn lowers_flash_attention_fwd_bwd_and_paged_kv_decode_stages() {
        assert!(is_wgsl_paged_kv_custom_call(
            "tpu.paged_kv_decode_attention_v1"
        ));
        assert!(!is_wgsl_paged_kv_custom_call("other_op"));
        assert!(is_wgsl_flash_attention_grad_custom_call(
            "tpu.flash_attention_bwd_dq_vmem_fused"
        ));
        assert!(!is_wgsl_flash_attention_grad_custom_call("other_op"));

        // 1. Causal GQA FlashAttention forward with explicit FlashAttentionFusionAttr & BF16 output
        let gqa_ratio = GqaHeadRatio::new(8, 2).unwrap_or(GqaHeadRatio(1));
        let fwd_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::FlashAttentionFused,
            operand_slots: vec![0, 1, 2],
            output_slot: 3,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                flash_attention: Some(FlashAttentionFusionAttr {
                    batch_size: 2,
                    num_q_heads: 8,
                    num_kv_heads: 2,
                    gqa_ratio,
                    q_seq_len: 32,
                    kv_seq_len: 32,
                    head_dim: 64,
                    scale_bits: 0.125_f32.to_bits(),
                    mask_kind: AttentionMaskKind::CausalLowerTriangular,
                    quantize_probs_bf16: true,
                }),
                input_shapes: vec![
                    make_shape(ElementType::Bf16, &[2, 8, 32, 64]),
                    make_shape(ElementType::Bf16, &[2, 2, 32, 64]),
                    make_shape(ElementType::Bf16, &[2, 2, 32, 64]),
                ],
                output_shape: Some(make_shape(ElementType::Bf16, &[2, 8, 32, 64])),
                ..InstructionAttrs::default()
            },
        };
        let fwd_res = lower_flash_attention_stage(
            0,
            &fwd_bundle,
            TpuGeneration::V6e,
            WgpuAdapterFeatureMask::SHADER_F16,
            dummy_digest,
        );
        assert!(fwd_res.is_ok_and(|(st, vmem)| {
            vmem == WGSL_ATTN_VMEM_BYTES
                && st.uses_shader_f16
                && st.wgsl_source.contains("var<workgroup> vmem_k")
                && st.wgsl_source.contains("const FA_CAUSAL: u32 = 1u;")
        }));

        // 2. Explicit mask fallback shape inference & zero-dim error branch
        let explicit_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::FlashAttentionFused,
            operand_slots: vec![0, 1, 2, 3],
            output_slot: 4,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                flash_attention: Some(FlashAttentionFusionAttr {
                    batch_size: 1,
                    num_q_heads: 4,
                    num_kv_heads: 4,
                    gqa_ratio: GqaHeadRatio(1),
                    q_seq_len: 16,
                    kv_seq_len: 16,
                    head_dim: 32,
                    scale_bits: 0.176_776_7_f32.to_bits(),
                    mask_kind: AttentionMaskKind::ExplicitBooleanMask,
                    quantize_probs_bf16: false,
                }),
                input_shapes: vec![
                    make_shape(ElementType::F32, &[1, 4, 16, 32]),
                    make_shape(ElementType::F32, &[1, 4, 16, 32]),
                    make_shape(ElementType::F32, &[1, 4, 16, 32]),
                    make_shape(ElementType::Pred, &[1, 4, 16, 16]),
                ],
                output_shape: Some(make_shape(ElementType::F32, &[1, 4, 16, 32])),
                ..InstructionAttrs::default()
            },
        };
        assert!(
            lower_flash_attention_stage(
                1,
                &explicit_bundle,
                TpuGeneration::V5e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_ok_and(|(st, _)| st.wgsl_source.contains("mask_buf"))
        );

        let fallback_bundle = TpuInstructionBundle {
            attrs: InstructionAttrs {
                flash_attention: None,
                ..explicit_bundle.attrs.clone()
            },
            ..explicit_bundle
        };
        assert!(
            lower_flash_attention_stage(
                2,
                &fallback_bundle,
                TpuGeneration::V5e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_ok()
        );

        let bad_dtype_bundle = TpuInstructionBundle {
            attrs: InstructionAttrs {
                input_shapes: vec![make_shape(ElementType::Invalid, &[1, 1, 8, 8])],
                ..InstructionAttrs::default()
            },
            ..fallback_bundle
        };
        assert!(
            lower_flash_attention_stage(
                3,
                &bad_dtype_bundle,
                TpuGeneration::V5e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_err()
        );

        let zero_dim_bundle = TpuInstructionBundle {
            attrs: InstructionAttrs {
                flash_attention: Some(FlashAttentionFusionAttr {
                    batch_size: 0,
                    ..fwd_bundle
                        .attrs
                        .flash_attention
                        .unwrap_or(FlashAttentionFusionAttr {
                            batch_size: 0,
                            num_q_heads: 1,
                            num_kv_heads: 1,
                            gqa_ratio: GqaHeadRatio(1),
                            q_seq_len: 1,
                            kv_seq_len: 1,
                            head_dim: 16,
                            scale_bits: 1.0_f32.to_bits(),
                            mask_kind: AttentionMaskKind::Unmasked,
                            quantize_probs_bf16: false,
                        })
                }),
                ..fwd_bundle.attrs.clone()
            },
            ..fwd_bundle.clone()
        };
        assert!(extract_attention_geometry(&zero_dim_bundle, 3).is_err());

        // 3. Backward FlashAttentionGrad (with & without saved LSE, dQ & dKV)
        let bwd_dq_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![0, 1, 2, 3, 4, 5],
            output_slot: 6,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                custom_call_target: String::from("tpu.flash_attention_bwd_dq_vmem_fused"),
                ..fwd_bundle.attrs.clone()
            },
        };
        assert!(
            lower_flash_attention_grad_stage(
                4,
                &bwd_dq_bundle,
                TpuGeneration::V6e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_ok_and(|(st, _)| st.wgsl_source.contains("lse_buf"))
        );

        let bwd_dkv_no_lse = TpuInstructionBundle {
            operand_slots: vec![0, 1, 2, 3, 4],
            attrs: InstructionAttrs {
                custom_call_target: String::from("tpu.flash_attention_bwd_dkv_vmem_fused"),
                output_shape: Some(make_shape(ElementType::F32, &[2, 2, 32, 64])),
                ..fwd_bundle.attrs
            },
            ..bwd_dq_bundle
        };
        assert!(
            lower_flash_attention_grad_stage(
                5,
                &bwd_dkv_no_lse,
                TpuGeneration::V6e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_ok_and(|(st, _)| st.wgsl_source.contains("const FA_MODE_DKV: u32 = 1u;"))
        );

        // 4. Pallas Ragged Paged KV-Cache decode (5-operand split KV & 4-operand combined KV + bounds trap)
        let pkv_split = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![0, 1, 2, 3, 4],
            output_slot: 5,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                custom_call_target: String::from("tpu.paged_kv_decode_attention_v1"),
                input_shapes: vec![
                    make_shape(ElementType::Bf16, &[2, 4, 32]),
                    make_shape(ElementType::Bf16, &[8, 16, 2, 32]),
                    make_shape(ElementType::Bf16, &[8, 16, 2, 32]),
                    make_shape(ElementType::S32, &[2, 4]),
                    make_shape(ElementType::S32, &[2]),
                ],
                output_shape: Some(make_shape(ElementType::Bf16, &[2, 4, 32])),
                ..InstructionAttrs::default()
            },
        };
        assert!(
            lower_paged_kv_decode_stage(
                6,
                &pkv_split,
                TpuGeneration::V6e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_ok_and(|(st, _)| st.wgsl_source.contains("bounds_trap_out")
                && st.wgsl_source.contains("v_pages"))
        );

        let pkv_combined = TpuInstructionBundle {
            operand_slots: vec![0, 1, 2, 3],
            attrs: InstructionAttrs {
                custom_call_target: String::from("tpu.paged_kv_decode_attention_v1"),
                input_shapes: vec![
                    make_shape(ElementType::F32, &[2, 4, 32]),
                    make_shape(ElementType::F32, &[8, 16, 4, 32]),
                    make_shape(ElementType::S32, &[2, 4]),
                    make_shape(ElementType::S32, &[2]),
                ],
                output_shape: Some(make_shape(ElementType::F32, &[2, 4, 32])),
                ..InstructionAttrs::default()
            },
            ..pkv_split
        };
        assert!(
            lower_paged_kv_decode_stage(
                7,
                &pkv_combined,
                TpuGeneration::V7x,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_ok_and(|(st, _)| st.wgsl_source.contains("const PKV_COMBINED: u32 = 1u;"))
        );

        assert!(check_paged_kv_wgsl_error_word(&[0, 0, 0, 0], 8, 16).is_ok());
        let neg_blk = u32::from_ne_bytes((-3_i32).to_ne_bytes());
        let trap_err = check_paged_kv_wgsl_error_word(&[1, 1, 2, neg_blk], 8, 40);
        assert!(matches!(
            trap_err,
            Err(LibTpuError::PagedKvCacheBlockTableError(_))
        ));

        // Invalid out_dtype / mask_dtype / paged-KV dtype error paths
        let bad_out_attn = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::FlashAttentionFused,
            operand_slots: vec![0, 1, 2],
            output_slot: 3,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                input_shapes: vec![make_shape(ElementType::F32, &[1, 2, 16, 16])],
                output_shape: Some(make_shape(ElementType::Invalid, &[1, 2, 16, 16])),
                ..InstructionAttrs::default()
            },
        };
        assert!(extract_attention_geometry(&bad_out_attn, 0).is_err());

        let bad_mask_attn = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::FlashAttentionFused,
            operand_slots: vec![0, 1, 2, 3],
            output_slot: 4,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                flash_attention: Some(FlashAttentionFusionAttr {
                    batch_size: 1,
                    num_q_heads: 2,
                    num_kv_heads: 2,
                    gqa_ratio: GqaHeadRatio(1),
                    q_seq_len: 16,
                    kv_seq_len: 16,
                    head_dim: 16,
                    scale_bits: 0.25_f32.to_bits(),
                    mask_kind: AttentionMaskKind::ExplicitBooleanMask,
                    quantize_probs_bf16: false,
                }),
                input_shapes: vec![
                    make_shape(ElementType::F32, &[1, 2, 16, 16]),
                    make_shape(ElementType::F32, &[1, 2, 16, 16]),
                    make_shape(ElementType::F32, &[1, 2, 16, 16]),
                    make_shape(ElementType::Invalid, &[1, 2, 16, 16]),
                ],
                ..InstructionAttrs::default()
            },
        };
        assert!(
            lower_flash_attention_stage(
                8,
                &bad_mask_attn,
                TpuGeneration::V6e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_err()
        );
        assert!(
            lower_flash_attention_grad_stage(
                9,
                &bad_out_attn,
                TpuGeneration::V6e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_err()
        );

        for bad_pos in 0..3 {
            let mut shapes = vec![
                make_shape(ElementType::F32, &[2, 4, 32]),
                make_shape(ElementType::F32, &[8, 16, 4, 32]),
                make_shape(ElementType::S32, &[2, 4]),
                make_shape(ElementType::S32, &[2]),
            ];
            let out_sh = if bad_pos == 2 {
                Some(make_shape(ElementType::Invalid, &[2, 4, 32]))
            } else {
                if let Some(s) = shapes.get_mut(bad_pos) {
                    s.element_type = ElementType::Invalid;
                }
                Some(make_shape(ElementType::F32, &[2, 4, 32]))
            };
            let bad_pkv = TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::CustomCall,
                operand_slots: vec![0, 1, 2, 3],
                output_slot: 4,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    custom_call_target: String::from("tpu.paged_kv_decode_attention_v1"),
                    input_shapes: shapes,
                    output_shape: out_sh,
                    ..InstructionAttrs::default()
                },
            };
            assert!(
                lower_paged_kv_decode_stage(
                    10,
                    &bad_pkv,
                    TpuGeneration::V6e,
                    WgpuAdapterFeatureMask::empty(),
                    dummy_digest
                )
                .is_err()
            );
        }
    }
}
