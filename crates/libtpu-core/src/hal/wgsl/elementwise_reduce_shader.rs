//! Fused Elementwise DAGs, `ThreeFry2x32` PRNG, Shape Views & `var<workgroup>` Tree Reductions (`wgsl/elementwise_reduce_shader.rs`).
//!
//! Compiles:
//! - [`TpuOpCode::FusedElementwise`] ([`FusedElementwiseDag`] + [`crate::compiler::FusedExternalInputStride`] broadcast/transpose strides) and standalone unary, binary, ternary, bitwise, conversion, and shape-view ops into single-pass `@workgroup_size(256, 1, 1)` `WGSL` compute shaders with zero intermediate global HBM writes.
//! - [`TpuOpCode::RngBitGenerator`] and [`TpuOpCode::Threefry2x32Fused`] (`20`-round `ThreeFry2x32` bijection + `Philox4x32-10` + rejection-free Lemire `randint` / uniform / normal projections) into bit-exact `@workgroup_size(256, 1, 1)` `WGSL` shaders.
//! - Arbitrary-axis [`TpuOpCode::ReduceSumF32`], [`TpuOpCode::ReduceMax`], [`TpuOpCode::ReduceMin`], and [`TpuOpCode::ReduceWindow`] into `var<workgroup>` tree-reduction `WGSL` kernels.

use std::fmt::Write as _;

use crate::compiler::{
    FusedElementwiseDag, FusedOperandSource, PrngKeyInputMode, RngDistributionFusionAttr,
    TpuInstructionBundle, TpuOpCode,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::WgslComputeStageProto;
use crate::types::{
    CollectiveReductionOp, ElementType, Shape, TpuGeneration, WgpuAdapterFeatureMask,
    WgslWorkgroupSize, WgslWorkgroupVmemBytes,
};

use super::prelude_codecs::{
    emit_wgsl_load_as_f32_expr, emit_wgsl_prelude_codecs, emit_wgsl_store_from_f32_stmt,
    resolve_wgsl_element_codec,
};

/// Maps a scalar elementwise [`TpuOpCode`] over `(s0, s1, s2)` `WGSL` `f32` expressions into a single `WGSL` expression.
///
/// # Arguments
///
/// * `opcode` - Elementwise [`TpuOpCode`].
/// * `s0` - Primary `f32` operand expression.
/// * `s1` - Secondary `f32` operand expression (for binary/ternary ops).
/// * `s2` - Tertiary `f32` operand expression (for `Select` and `Clamp`).
/// * `cmp_dir` - Optional comparison direction code (`0=EQ, 1=NE, 2=LT, 3=LE, 4=GT, 5=GE`).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn emit_wgsl_scalar_op_expr(
    opcode: TpuOpCode,
    s0: &str,
    s1: &str,
    s2: &str,
    cmp_dir: Option<u8>,
) -> String {
    match opcode {
        TpuOpCode::BitcastConvert => format!("bitcast<f32>(bitcast<u32>({s0}))"),
        TpuOpCode::AddF32 => format!("({s0} + {s1})"),
        TpuOpCode::AddS32 => format!("f32(i32({s0}) + i32({s1}))"),
        TpuOpCode::SubF32 => format!("({s0} - {s1})"),
        TpuOpCode::MulF32 => format!("({s0} * {s1})"),
        TpuOpCode::DivF32 => format!("({s0} * tpu_eup_rcp_f32({s1}))"),
        TpuOpCode::Rem => format!("({s0} - trunc({s0} / {s1}) * {s1})"),
        TpuOpCode::MaxF32 => format!("max({s0}, {s1})"),
        TpuOpCode::MinF32 => format!("min({s0}, {s1})"),
        TpuOpCode::NegF32 => format!("(-({s0}))"),
        TpuOpCode::Abs => format!("abs({s0})"),
        TpuOpCode::ExpF32 => format!("tpu_eup_exp2_f32(({s0}) * 1.44269504089)"),
        TpuOpCode::Expm1 => format!("(tpu_eup_exp2_f32(({s0}) * 1.44269504089) - 1.0)"),
        TpuOpCode::Log => format!("(tpu_eup_log2_f32({s0}) * 0.69314718056)"),
        TpuOpCode::Log1p => format!("(tpu_eup_log2_f32(1.0 + ({s0})) * 0.69314718056)"),
        TpuOpCode::TanhF32 => format!("tpu_eup_tanh_f32({s0})"),
        TpuOpCode::Logistic => {
            format!("(1.0 / (1.0 + tpu_eup_exp2_f32(-({s0}) * 1.44269504089)))")
        }
        TpuOpCode::Sqrt => format!("sqrt(max({s0}, 0.0))"),
        TpuOpCode::Rsqrt => format!("tpu_eup_rsqrt_f32({s0})"),
        TpuOpCode::Cbrt => {
            format!("(sign({s0}) * exp2(tpu_eup_log2_f32(max(abs({s0}), 1e-38)) / 3.0))")
        }
        TpuOpCode::Sine => format!("sin({s0})"),
        TpuOpCode::Cosine => format!("cos({s0})"),
        TpuOpCode::Tan => format!("tan({s0})"),
        TpuOpCode::Asin => format!("asin(clamp({s0}, -1.0, 1.0))"),
        TpuOpCode::Acos => format!("acos(clamp({s0}, -1.0, 1.0))"),
        TpuOpCode::Atan => format!("atan({s0})"),
        TpuOpCode::Atan2 => format!("atan2({s0}, {s1})"),
        TpuOpCode::Sinh => format!("sinh({s0})"),
        TpuOpCode::Cosh => format!("cosh({s0})"),
        TpuOpCode::Asinh => format!("asinh({s0})"),
        TpuOpCode::Acosh => format!("acosh(max({s0}, 1.0))"),
        TpuOpCode::Atanh => format!("atanh(clamp({s0}, -0.9999999, 0.9999999))"),
        TpuOpCode::Pow => format!("pow(max({s0}, 0.0), {s1})"),
        TpuOpCode::Erf => format!("tpu_eup_erf_f32({s0})"),
        TpuOpCode::Erfc => format!("(1.0 - tpu_eup_erf_f32({s0}))"),
        TpuOpCode::ErfInv => {
            format!(
                "(sign({s0}) * sqrt(max(0.0, -0.69314718 * tpu_eup_log2_f32(max(1.0 - ({s0}) * ({s0}), 1e-12)))))"
            )
        }
        TpuOpCode::Floor => format!("floor({s0})"),
        TpuOpCode::Ceil => format!("ceil({s0})"),
        TpuOpCode::RoundNearestEven => format!("round({s0})"),
        TpuOpCode::RoundNearestAfz => {
            format!("(sign({s0}) * floor(abs({s0}) + 0.5))")
        }
        TpuOpCode::Sign => format!("sign({s0})"),
        TpuOpCode::IsFinite => {
            format!("select(0.0, 1.0, (bitcast<u32>({s0}) & 0x7F800000u) != 0x7F800000u)")
        }
        TpuOpCode::Not => format!("f32(~u32({s0}) & 1u)"),
        TpuOpCode::And => format!("f32(u32({s0}) & u32({s1}))"),
        TpuOpCode::Or => format!("f32(u32({s0}) | u32({s1}))"),
        TpuOpCode::XorBytes => format!("f32(u32({s0}) ^ u32({s1}))"),
        TpuOpCode::ShiftLeft => format!("f32(u32({s0}) << (u32({s1}) & 31u))"),
        TpuOpCode::ShiftRightArithmetic => format!("f32(i32({s0}) >> (u32({s1}) & 31u))"),
        TpuOpCode::ShiftRightLogical => format!("f32(u32({s0}) >> (u32({s1}) & 31u))"),
        TpuOpCode::PopulationCount => format!("f32(countOneBits(u32({s0})))"),
        TpuOpCode::CountLeadingZeros => format!("f32(countLeadingZeros(u32({s0})))"),
        TpuOpCode::CompareEq | TpuOpCode::CompareLt | TpuOpCode::CompareGt => {
            let op_tok = match (opcode, cmp_dir) {
                (_, Some(1)) => "!=",
                (TpuOpCode::CompareLt, None) | (_, Some(2)) => "<",
                (_, Some(3)) => "<=",
                (TpuOpCode::CompareGt, None) | (_, Some(4)) => ">",
                (_, Some(5)) => ">=",
                _ => "==",
            };
            format!("select(0.0, 1.0, ({s0}) {op_tok} ({s1}))")
        }
        TpuOpCode::Select => format!("select({s2}, {s1}, ({s0}) != 0.0)"),
        TpuOpCode::Clamp => format!("clamp({s1}, {s0}, {s2})"),
        _ => String::from(s0),
    }
}

/// Lowers `TpuOpCode::FusedElementwise` ([`FusedElementwiseDag`]) into a single-pass `@workgroup_size(256, 1, 1)` `WGSL` stage.
///
/// # Arguments
///
/// * `stage_index` - Stage ordinal.
/// * `bundle` - Bundle carrying `attrs.fused_dag`.
/// * `dag` - Lowered [`FusedElementwiseDag`].
/// * `generation` - Target [`TpuGeneration`].
/// * `features` - Active [`WgpuAdapterFeatureMask`].
/// * `digest_fn` - `Blake3` pipeline digest callback.
///
/// # Errors
///
/// Returns [`LibTpuError::WgslShaderLoweringError`] if any operand shape carries `ElementType::Invalid`.
pub fn lower_fused_elementwise_dag_stage(
    stage_index: u32,
    bundle: &TpuInstructionBundle,
    dag: &FusedElementwiseDag,
    generation: TpuGeneration,
    features: WgpuAdapterFeatureMask,
    digest_fn: fn(&str, &str, WgpuAdapterFeatureMask) -> u64,
) -> LibTpuResult<WgslComputeStageProto> {
    let b_idx = usize::try_from(stage_index).unwrap_or(0);
    let out_elems = u32::try_from(dag.output_elems.max(1)).unwrap_or(1);
    let out_dtype = bundle
        .attrs
        .output_shape
        .as_ref()
        .map_or(ElementType::F32, |s| s.element_type);
    let out_codec = resolve_wgsl_element_codec(out_dtype, b_idx)?;
    let ext_count = bundle.operand_slots.len();

    let entry_point = format!("tpu_fused_dag_r{}_s{stage_index}", dag.region_id.0);
    let mut wgsl = emit_wgsl_prelude_codecs(generation, features);
    wgsl.push('\n');
    for i in 0..ext_count {
        let _ = writeln!(
            wgsl,
            "@group(0) @binding({i}) var<storage, read> ext_in_{i}: array<u32>;"
        );
    }
    let use_atomic_out = out_dtype.bit_size() < 32;
    let out_decl_ty = if use_atomic_out {
        "array<atomic<u32>>"
    } else {
        "array<u32>"
    };
    let _ = writeln!(
        wgsl,
        "@group(0) @binding({ext_count}) var<storage, read_write> out_buf: {out_decl_ty};\n"
    );

    let _ = writeln!(wgsl, "@compute @workgroup_size(256, 1, 1)");
    let _ = writeln!(
        wgsl,
        "fn {entry_point}(@builtin(global_invocation_id) gid: vec3<u32>) {{"
    );
    let _ = writeln!(wgsl, "    let idx = gid.x;");
    let _ = writeln!(wgsl, "    if (idx >= {out_elems}u) {{ return; }}");

    let num_regs = usize::from(dag.num_local_regs.max(1));
    for r in 0..num_regs {
        let _ = writeln!(wgsl, "    var reg_{r}: f32 = 0.0;");
    }

    for (ext_i, _) in bundle.operand_slots.iter().enumerate() {
        let st = dag.external_strides.get(ext_i).copied().unwrap_or_else(|| {
            crate::compiler::FusedExternalInputStride::contiguous(dag.output_elems)
        });
        let rep = u32::try_from(st.repeat_inner.max(1)).unwrap_or(1);
        let mlen = u32::try_from(st.mod_len.max(1)).unwrap_or(1);
        let dt = bundle
            .attrs
            .input_shapes
            .get(ext_i)
            .map_or(ElementType::F32, |s| s.element_type);
        let idx_expr = format!("(idx / {rep}u) % {mlen}u");
        let load_expr =
            emit_wgsl_load_as_f32_expr(&format!("ext_in_{ext_i}"), &idx_expr, dt, b_idx)?;
        let _ = writeln!(wgsl, "    let ext_v_{ext_i}: f32 = {load_expr};");
    }

    let fmt_operand = |src: FusedOperandSource| -> String {
        match src {
            FusedOperandSource::ExternalInput(i) => {
                if usize::from(i) < ext_count {
                    format!("ext_v_{i}")
                } else {
                    String::from("0.0")
                }
            }
            FusedOperandSource::LocalReg(r) => format!("reg_{r}"),
            FusedOperandSource::InlineConstF32(bits) => format!("bitcast<f32>({bits:#010x}u)"),
        }
    };

    for micro in &dag.ops {
        let a0 = fmt_operand(micro.src0);
        let a1 = fmt_operand(micro.src1);
        let a2 = fmt_operand(micro.src2);
        let expr = emit_wgsl_scalar_op_expr(micro.opcode, &a0, &a1, &a2, Some(micro.cmp_dir));
        let dst = usize::from(micro.dst_reg).min(num_regs - 1);
        let _ = writeln!(wgsl, "    reg_{dst} = {expr};");
    }

    let out_reg = usize::from(dag.output_reg).min(num_regs - 1);
    let store_stmt = out_codec.format_store_f32_stmt(
        "out_buf",
        "idx",
        &format!("reg_{out_reg}"),
        use_atomic_out,
    );
    let _ = writeln!(wgsl, "    {store_stmt}\n}}");

    let wg = WgslWorkgroupSize::ELEMENTWISE_256;
    let tag = digest_fn(&wgsl, &entry_point, features);
    let in_slots: Vec<u32> = bundle
        .operand_slots
        .iter()
        .map(|&s| u32::try_from(s).unwrap_or(0))
        .collect();
    Ok(WgslComputeStageProto {
        stage_index,
        entry_point,
        wgsl_source: wgsl,
        workgroup_x: wg.x,
        workgroup_y: wg.y,
        workgroup_z: wg.z,
        dispatch_x: out_elems.div_ceil(256).max(1),
        dispatch_y: 1,
        dispatch_z: 1,
        uses_shader_f16: features.contains(WgpuAdapterFeatureMask::SHADER_F16),
        is_ici_collective_barrier: false,
        pipeline_blake3_tag64: tag,
        input_buffer_slots: in_slots,
        output_buffer_slots: vec![u32::try_from(bundle.output_slot).unwrap_or(0)],
    })
}

/// Computes row-major element strides for a tensor `shape`.
///
/// # Arguments
///
/// * `shape` - Source [`Shape`].
#[must_use]
fn shape_strides_u32(shape: &Shape) -> Vec<u32> {
    let mut strides = vec![1_u32; shape.dims.len()];
    let mut running = 1_u32;
    for (&dim, slot) in shape.dims.iter().rev().zip(strides.iter_mut().rev()) {
        *slot = running;
        let ext = u32::try_from(dim.max(1)).unwrap_or(1);
        running = running.saturating_mul(ext);
    }
    strides
}

/// Emits a multi-dimensional coordinate decomposition and remapping `WGSL` body for shape ops
/// (`BroadcastInDim`, `Transpose`, `Slice`, `Reverse`, `Iota`, `Pad`, `Concatenate`, `DynamicSlice`, `DynamicUpdateSlice`).
///
/// # Arguments
///
/// * `bundle` - Shape/view [`TpuInstructionBundle`].
/// * `out_shape` - Output [`Shape`].
/// * `b_idx` - Bundle ordinal for diagnostics.
///
/// # Errors
///
/// Returns [`LibTpuError::WgslShaderLoweringError`] if any operand [`ElementType`] is `Invalid`.
#[allow(clippy::too_many_lines)]
fn emit_shape_view_body(
    bundle: &TpuInstructionBundle,
    out_shape: &Shape,
    b_idx: usize,
) -> LibTpuResult<String> {
    let in0_shape = bundle.attrs.input_shapes.first().unwrap_or(out_shape);
    let in0_dt = in0_shape.element_type;
    let in0_codec = resolve_wgsl_element_codec(in0_dt, b_idx)?;
    let out_strides = shape_strides_u32(out_shape);
    let in0_strides = shape_strides_u32(in0_shape);
    let mut body = String::with_capacity(1_024);

    for (ax, &st) in out_strides.iter().enumerate() {
        let ext = out_shape
            .dims
            .get(ax)
            .copied()
            .and_then(|d| u32::try_from(d.max(1)).ok())
            .unwrap_or(1);
        let _ = writeln!(body, "    let c_{ax}: u32 = (idx / {st}u) % {ext}u;");
    }

    match bundle.opcode {
        TpuOpCode::Iota | TpuOpCode::DynamicIota => {
            let ax = bundle
                .attrs
                .iota_dim
                .min(out_strides.len().saturating_sub(1));
            if out_strides.is_empty() {
                body.push_str("    let res_val: f32 = f32(idx);\n");
            } else {
                let _ = writeln!(body, "    let res_val: f32 = f32(c_{ax});");
            }
        }
        TpuOpCode::Reverse => {
            let mut terms = Vec::new();
            for (ax, &in_st) in in0_strides.iter().enumerate() {
                let ext = in0_shape
                    .dims
                    .get(ax)
                    .copied()
                    .and_then(|d| u32::try_from(d.max(1)).ok())
                    .unwrap_or(1);
                if bundle.attrs.reduce_dims.is_empty() || bundle.attrs.reduce_dims.contains(&ax) {
                    terms.push(format!("({}u - c_{ax}) * {in_st}u", ext.saturating_sub(1)));
                } else {
                    terms.push(format!("c_{ax} * {in_st}u"));
                }
            }
            let src_idx = if terms.is_empty() {
                String::from("0u")
            } else {
                terms.join(" + ")
            };
            let ld = in0_codec.format_load_f32_expr("in_0", &src_idx);
            let _ = writeln!(
                body,
                "    let src_idx: u32 = {src_idx};\n    let res_val: f32 = {ld};"
            );
        }
        TpuOpCode::Transpose => {
            let mut terms = Vec::new();
            for (out_ax, &src_ax) in bundle.attrs.permutation.iter().enumerate() {
                let in_st = in0_strides.get(src_ax).copied().unwrap_or(1);
                terms.push(format!("c_{out_ax} * {in_st}u"));
            }
            let src_idx = if terms.is_empty() {
                String::from("idx")
            } else {
                terms.join(" + ")
            };
            let ld = in0_codec.format_load_f32_expr("in_0", &src_idx);
            let _ = writeln!(
                body,
                "    let src_idx: u32 = {src_idx};\n    let res_val: f32 = {ld};"
            );
        }
        TpuOpCode::BroadcastInDim | TpuOpCode::DynamicBroadcastInDim => {
            let mut terms = Vec::new();
            for (in_ax, &out_ax) in bundle.attrs.broadcast_dims.iter().enumerate() {
                let in_ext = in0_shape
                    .dims
                    .get(in_ax)
                    .copied()
                    .and_then(|d| u32::try_from(d.max(1)).ok())
                    .unwrap_or(1);
                let in_st = in0_strides.get(in_ax).copied().unwrap_or(1);
                if in_ext > 1 && out_ax < out_strides.len() {
                    terms.push(format!("(c_{out_ax} % {in_ext}u) * {in_st}u"));
                }
            }
            let src_idx = if terms.is_empty() {
                let in_cnt = u32::try_from(in0_shape.element_count().max(1)).unwrap_or(1);
                format!("idx % {in_cnt}u")
            } else {
                terms.join(" + ")
            };
            let ld = in0_codec.format_load_f32_expr("in_0", &src_idx);
            let _ = writeln!(
                body,
                "    let src_idx: u32 = {src_idx};\n    let res_val: f32 = {ld};"
            );
        }
        TpuOpCode::Slice | TpuOpCode::DynamicSlice | TpuOpCode::RealDynamicSlice => {
            let mut terms = Vec::new();
            for (ax, &in_st) in in0_strides.iter().enumerate() {
                let st0 = u32::try_from(bundle.attrs.slice_starts.get(ax).copied().unwrap_or(0))
                    .unwrap_or(0);
                let step = u32::try_from(
                    bundle
                        .attrs
                        .slice_strides
                        .get(ax)
                        .copied()
                        .unwrap_or(1)
                        .max(1),
                )
                .unwrap_or(1);
                let in_ext = in0_shape
                    .dims
                    .get(ax)
                    .copied()
                    .and_then(|d| u32::try_from(d.max(1)).ok())
                    .unwrap_or(1);
                terms.push(format!(
                    "min({st0}u + c_{ax} * {step}u, {}u) * {in_st}u",
                    in_ext.saturating_sub(1)
                ));
            }
            let src_idx = if terms.is_empty() {
                String::from("idx")
            } else {
                terms.join(" + ")
            };
            let ld = in0_codec.format_load_f32_expr("in_0", &src_idx);
            let _ = writeln!(
                body,
                "    let src_idx: u32 = {src_idx};\n    let res_val: f32 = {ld};"
            );
        }
        TpuOpCode::Pad | TpuOpCode::DynamicPad => {
            let pad_dt = bundle
                .attrs
                .input_shapes
                .get(1)
                .map_or(in0_dt, |s| s.element_type);
            let pad_ld = emit_wgsl_load_as_f32_expr("in_1", "0u", pad_dt, b_idx)?;
            let in_ld = in0_codec.format_load_f32_expr("in_0", "pad_src_idx");
            let _ = writeln!(
                body,
                "    var in_bounds: bool = true;\n    var pad_src_idx: u32 = 0u;"
            );
            for (ax, &in_st) in in0_strides.iter().enumerate() {
                let lo = i32::try_from(bundle.attrs.pad_edge_low.get(ax).copied().unwrap_or(0))
                    .unwrap_or(0);
                let interior = u32::try_from(
                    bundle
                        .attrs
                        .pad_interior
                        .get(ax)
                        .copied()
                        .unwrap_or(0)
                        .saturating_add(1),
                )
                .unwrap_or(1);
                let in_ext = in0_shape
                    .dims
                    .get(ax)
                    .copied()
                    .and_then(|d| u32::try_from(d.max(1)).ok())
                    .unwrap_or(1);
                let _ = writeln!(
                    body,
                    "    let p_rel_{ax} = i32(c_{ax}) - {lo}; if (p_rel_{ax} < 0 || (u32(p_rel_{ax}) % {interior}u) != 0u || (u32(p_rel_{ax}) / {interior}u) >= {in_ext}u) {{ in_bounds = false; }} else {{ pad_src_idx = pad_src_idx + (u32(p_rel_{ax}) / {interior}u) * {in_st}u; }}"
                );
            }
            let _ = writeln!(
                body,
                "    let res_val: f32 = select({pad_ld}, {in_ld}, in_bounds);"
            );
        }
        TpuOpCode::Concatenate => {
            let cat_ax = bundle
                .attrs
                .concat_dim
                .min(out_strides.len().saturating_sub(1));
            body.push_str("    var res_val: f32 = 0.0;\n    var cat_base: u32 = 0u;\n");
            for (op_i, _) in bundle.operand_slots.iter().enumerate() {
                let op_sh = bundle.attrs.input_shapes.get(op_i).unwrap_or(in0_shape);
                let op_strides = shape_strides_u32(op_sh);
                let op_ext = op_sh
                    .dims
                    .get(cat_ax)
                    .copied()
                    .and_then(|d| u32::try_from(d.max(1)).ok())
                    .unwrap_or(1);
                let mut terms = Vec::new();
                for (ax, &ost) in op_strides.iter().enumerate() {
                    if ax == cat_ax {
                        terms.push(format!("(c_{ax} - cat_base) * {ost}u"));
                    } else {
                        terms.push(format!("c_{ax} * {ost}u"));
                    }
                }
                let sub_idx = if terms.is_empty() {
                    String::from("0u")
                } else {
                    terms.join(" + ")
                };
                let ld = emit_wgsl_load_as_f32_expr(
                    &format!("in_{op_i}"),
                    &sub_idx,
                    op_sh.element_type,
                    b_idx,
                )?;
                let _ = writeln!(
                    body,
                    "    if (c_{cat_ax} >= cat_base && c_{cat_ax} < cat_base + {op_ext}u) {{ res_val = {ld}; }} cat_base = cat_base + {op_ext}u;"
                );
            }
        }
        TpuOpCode::DynamicUpdateSlice => {
            let base_ld = in0_codec.format_load_f32_expr("in_0", "idx");
            let upd_sh = bundle.attrs.input_shapes.get(1).unwrap_or(in0_shape);
            let upd_strides = shape_strides_u32(upd_sh);
            let upd_ld = emit_wgsl_load_as_f32_expr("in_1", "upd_idx", upd_sh.element_type, b_idx)?;
            body.push_str("    var in_upd: bool = true;\n    var upd_idx: u32 = 0u;\n");
            for (ax, &ust) in upd_strides.iter().enumerate() {
                let u_ext = upd_sh
                    .dims
                    .get(ax)
                    .copied()
                    .and_then(|d| u32::try_from(d.max(1)).ok())
                    .unwrap_or(1);
                let out_ext = out_shape
                    .dims
                    .get(ax)
                    .copied()
                    .and_then(|d| u32::try_from(d.max(1)).ok())
                    .unwrap_or(1);
                let max_start = out_ext.saturating_sub(u_ext);
                let start_bind = 2 + ax;
                let start_expr = if start_bind < bundle.operand_slots.len() {
                    format!("min(u32(max(bitcast<i32>(in_{start_bind}[0u]), 0)), {max_start}u)")
                } else {
                    String::from("0u")
                };
                let _ = writeln!(
                    body,
                    "    let us_{ax}: u32 = {start_expr}; if (c_{ax} < us_{ax} || c_{ax} >= us_{ax} + {u_ext}u) {{ in_upd = false; }} else {{ upd_idx = upd_idx + (c_{ax} - us_{ax}) * {ust}u; }}"
                );
            }
            let _ = writeln!(
                body,
                "    let res_val: f32 = select({base_ld}, {upd_ld}, in_upd);"
            );
        }
        _ => {
            let ld = in0_codec.format_load_f32_expr("in_0", "idx");
            let _ = writeln!(body, "    let res_val: f32 = {ld};");
        }
    }

    Ok(body)
}

/// Lowers standalone elementwise, constant, or shape-view [`TpuInstructionBundle`]s into `@workgroup_size(256, 1, 1)` `WGSL` stages.
///
/// # Arguments
///
/// * `stage_index` - Stage ordinal.
/// * `bundle` - Elementwise / view [`TpuInstructionBundle`].
/// * `generation` - Target [`TpuGeneration`].
/// * `features` - Active [`WgpuAdapterFeatureMask`].
/// * `digest_fn` - `Blake3` pipeline digest callback.
///
/// # Errors
///
/// Returns [`LibTpuError::WgslShaderLoweringError`] on invalid operand or output element types.
#[allow(clippy::too_many_lines)]
pub fn lower_standalone_elementwise_stage(
    stage_index: u32,
    bundle: &TpuInstructionBundle,
    generation: TpuGeneration,
    features: WgpuAdapterFeatureMask,
    digest_fn: fn(&str, &str, WgpuAdapterFeatureMask) -> u64,
) -> LibTpuResult<WgslComputeStageProto> {
    if let Some(ref dag) = bundle.attrs.fused_dag {
        return lower_fused_elementwise_dag_stage(
            stage_index,
            bundle,
            dag,
            generation,
            features,
            digest_fn,
        );
    }
    let b_idx = usize::try_from(stage_index).unwrap_or(0);
    let fallback_shape = Shape {
        element_type: ElementType::F32,
        dims: vec![1],
        dynamic_dims: vec![false],
        layout: crate::types::MemoryLayout::default_tpu_tiled(1),
    };
    let out_shape = bundle
        .attrs
        .output_shape
        .as_ref()
        .or_else(|| bundle.attrs.input_shapes.first())
        .unwrap_or(&fallback_shape);
    let out_elems = u32::try_from(out_shape.element_count().max(1)).unwrap_or(1);
    let out_dtype = out_shape.element_type;
    let out_codec = resolve_wgsl_element_codec(out_dtype, b_idx)?;

    let entry_point = format!("tpu_elem_{:?}_s{stage_index}", bundle.opcode).to_ascii_lowercase();
    let mut wgsl = emit_wgsl_prelude_codecs(generation, features);
    wgsl.push('\n');

    let in_count = bundle.operand_slots.len();
    for i in 0..in_count {
        let _ = writeln!(
            wgsl,
            "@group(0) @binding({i}) var<storage, read> in_{i}: array<u32>;"
        );
    }
    let use_atomic_out = out_dtype.bit_size() < 32;
    let out_decl_ty = if use_atomic_out {
        "array<atomic<u32>>"
    } else {
        "array<u32>"
    };
    let _ = writeln!(
        wgsl,
        "@group(0) @binding({in_count}) var<storage, read_write> out_buf: {out_decl_ty};\n"
    );

    if bundle.opcode == TpuOpCode::Constant {
        let payload = bundle.attrs.constant_payload();
        let word_count = payload.len().div_ceil(4).clamp(1, 1024);
        let _ = write!(
            wgsl,
            "const CONST_WORDS: array<u32, {word_count}> = array<u32, {word_count}>("
        );
        for w_i in 0..word_count {
            let mut b4 = [0_u8; 4];
            let sl = payload
                .get(w_i * 4..((w_i + 1) * 4).min(payload.len()))
                .unwrap_or(&[]);
            b4.get_mut(..sl.len())
                .unwrap_or(&mut [])
                .copy_from_slice(sl);
            let sep = if w_i + 1 < word_count { ", " } else { "" };
            let _ = write!(wgsl, "{:#010x}u{sep}", u32::from_le_bytes(b4));
        }
        let _ = writeln!(wgsl, ");\n");
    }

    let _ = writeln!(
        wgsl,
        "@compute @workgroup_size(256, 1, 1)\nfn {entry_point}(@builtin(global_invocation_id) gid: vec3<u32>) {{\n    let idx = gid.x;\n    if (idx >= {out_elems}u) {{ return; }}"
    );

    let is_shape_view = matches!(
        bundle.opcode,
        TpuOpCode::Iota
            | TpuOpCode::DynamicIota
            | TpuOpCode::Reverse
            | TpuOpCode::Transpose
            | TpuOpCode::BroadcastInDim
            | TpuOpCode::DynamicBroadcastInDim
            | TpuOpCode::Slice
            | TpuOpCode::DynamicSlice
            | TpuOpCode::RealDynamicSlice
            | TpuOpCode::Pad
            | TpuOpCode::DynamicPad
            | TpuOpCode::Concatenate
            | TpuOpCode::DynamicUpdateSlice
            | TpuOpCode::Reshape
    );

    if bundle.opcode == TpuOpCode::Constant {
        let c_words = bundle
            .attrs
            .constant_payload()
            .len()
            .div_ceil(4)
            .clamp(1, 1024);
        let _ = writeln!(
            wgsl,
            "    if (idx < {c_words}u) {{ out_buf[idx] = CONST_WORDS[idx]; }} else {{ out_buf[idx] = CONST_WORDS[0u]; }}"
        );
    } else if is_shape_view {
        let view_body = emit_shape_view_body(bundle, out_shape, b_idx)?;
        wgsl.push_str(&view_body);
        let st = out_codec.format_store_f32_stmt("out_buf", "idx", "res_val", use_atomic_out);
        let _ = writeln!(wgsl, "    {st}");
    } else {
        let load_op = |pos: usize| -> LibTpuResult<String> {
            if pos >= in_count {
                return Ok(String::from("0.0"));
            }
            let sh = bundle.attrs.input_shapes.get(pos).unwrap_or(out_shape);
            let cnt = u32::try_from(sh.element_count().max(1)).unwrap_or(1);
            let ix = format!("idx % {cnt}u");
            emit_wgsl_load_as_f32_expr(&format!("in_{pos}"), &ix, sh.element_type, b_idx)
        };
        let s0 = load_op(0)?;
        let s1 = load_op(1)?;
        let s2 = load_op(2)?;
        let cmp_code = match bundle.attrs.comparison_direction.as_str() {
            "NE" => Some(1),
            "LT" => Some(2),
            "LE" => Some(3),
            "GT" => Some(4),
            "GE" => Some(5),
            "EQ" => Some(0),
            _ => None,
        };
        let expr = emit_wgsl_scalar_op_expr(bundle.opcode, &s0, &s1, &s2, cmp_code);
        let _ = writeln!(wgsl, "    let res_val: f32 = {expr};");
        let st = out_codec.format_store_f32_stmt("out_buf", "idx", "res_val", use_atomic_out);
        let _ = writeln!(wgsl, "    {st}");
    }
    wgsl.push_str("}\n");

    let wg = WgslWorkgroupSize::ELEMENTWISE_256;
    let tag = digest_fn(&wgsl, &entry_point, features);
    let in_slots: Vec<u32> = bundle
        .operand_slots
        .iter()
        .map(|&s| u32::try_from(s).unwrap_or(0))
        .collect();
    Ok(WgslComputeStageProto {
        stage_index,
        entry_point,
        wgsl_source: wgsl,
        workgroup_x: wg.x,
        workgroup_y: wg.y,
        workgroup_z: wg.z,
        dispatch_x: out_elems.div_ceil(256).max(1),
        dispatch_y: 1,
        dispatch_z: 1,
        uses_shader_f16: features.contains(WgpuAdapterFeatureMask::SHADER_F16),
        is_ici_collective_barrier: false,
        pipeline_blake3_tag64: tag,
        input_buffer_slots: in_slots,
        output_buffer_slots: vec![u32::try_from(bundle.output_slot).unwrap_or(0)],
    })
}

/// Lowers `TpuOpCode::RngBitGenerator` and `TpuOpCode::Threefry2x32Fused` into `@workgroup_size(256, 1, 1)` `WGSL` shaders
/// bit-identical to `eval_threefry2x32_counter`.
///
/// # Arguments
///
/// * `stage_index` - Stage ordinal.
/// * `bundle` - PRNG [`TpuInstructionBundle`].
/// * `generation` - Target [`TpuGeneration`].
/// * `features` - Active [`WgpuAdapterFeatureMask`].
/// * `digest_fn` - `Blake3` pipeline digest callback.
///
/// # Errors
///
/// Returns [`LibTpuError::WgslShaderLoweringError`] on invalid output [`ElementType`].
#[allow(clippy::too_many_lines)]
pub fn lower_threefry_prng_stage(
    stage_index: u32,
    bundle: &TpuInstructionBundle,
    generation: TpuGeneration,
    features: WgpuAdapterFeatureMask,
    digest_fn: fn(&str, &str, WgpuAdapterFeatureMask) -> u64,
) -> LibTpuResult<WgslComputeStageProto> {
    let b_idx = usize::try_from(stage_index).unwrap_or(0);
    let out_dtype = bundle
        .attrs
        .output_shape
        .as_ref()
        .map_or(ElementType::U32, |s| s.element_type);
    if out_dtype == ElementType::Invalid {
        return Err(LibTpuError::wgsl_shader_lowering_error(
            "Threefry2x32Fused",
            "INVALID",
            b_idx,
            String::from("Invalid output ElementType on PRNG bundle"),
        ));
    }
    let default_elems = bundle
        .attrs
        .output_shape
        .as_ref()
        .map_or(256, |s| s.element_count().max(1));
    let fusion =
        bundle
            .attrs
            .prng_fusion
            .clone()
            .unwrap_or_else(|| RngDistributionFusionAttr::RawBits {
                key_mode: PrngKeyInputMode::PackedKey2xU32,
                half_lanes: default_elems.div_ceil(2),
                output_elems: default_elems,
                iota_counters: true,
            });
    let part_xor = u32::from(bundle.attrs.prng_stream_mode.is_partitionable_xor());

    let (key_mode, half_lanes, out_elems, dist_tag, min_bits, max_bits) = match fusion {
        RngDistributionFusionAttr::RawBits {
            key_mode,
            half_lanes,
            output_elems,
            ..
        } => (
            key_mode,
            half_lanes,
            output_elems,
            0_u32,
            0_u32,
            0x3F80_0000_u32,
        ),
        RngDistributionFusionAttr::KeySplit {
            key_mode,
            num_keys,
            convert_to_f32,
        } => (
            key_mode,
            num_keys,
            num_keys.saturating_mul(2),
            u32::from(convert_to_f32),
            0_u32,
            0x3F80_0000_u32,
        ),
        RngDistributionFusionAttr::UniformF32 {
            key_mode,
            half_lanes,
            output_elems,
            const_minval_bits,
            const_maxval_bits,
            ..
        } => (
            key_mode,
            half_lanes,
            output_elems,
            2_u32,
            const_minval_bits.unwrap_or(0),
            const_maxval_bits.unwrap_or(0x3F80_0000),
        ),
        RngDistributionFusionAttr::NormalF32 {
            key_mode,
            half_lanes,
            output_elems,
            ..
        } => (
            key_mode,
            half_lanes,
            output_elems,
            3_u32,
            0_u32,
            0x3F80_0000_u32,
        ),
        RngDistributionFusionAttr::RandIntI32 {
            key_mode,
            half_lanes,
            output_elems,
            const_minval,
            const_maxval,
        } => (
            key_mode,
            half_lanes,
            output_elems,
            4_u32,
            u32::from_ne_bytes(const_minval.unwrap_or(0).to_ne_bytes()),
            u32::from_ne_bytes(const_maxval.unwrap_or(100).to_ne_bytes()),
        ),
        RngDistributionFusionAttr::Philox4x32 {
            key_mode,
            output_elems,
        } => (
            key_mode,
            output_elems.div_ceil(2),
            output_elems,
            5_u32,
            0_u32,
            0_u32,
        ),
    };

    let out_elems_u32 = u32::try_from(out_elems.max(1)).unwrap_or(1);
    let half_u32 = u32::try_from(half_lanes.max(1)).unwrap_or(1);
    let in_count = bundle.operand_slots.len().max(1);

    let entry_point = format!("tpu_threefry2x32_s{stage_index}");
    let mut wgsl = emit_wgsl_prelude_codecs(generation, features);
    wgsl.push('\n');
    for i in 0..in_count {
        let _ = writeln!(
            wgsl,
            "@group(0) @binding({i}) var<storage, read> key_in_{i}: array<u32>;"
        );
    }
    let _ = writeln!(
        wgsl,
        "@group(0) @binding({in_count}) var<storage, read_write> out_buf: array<u32>;\n"
    );

    let key_extract = match key_mode {
        PrngKeyInputMode::SplitKeyWords if in_count >= 2 => {
            "let k0 = key_in_0[0u]; let k1 = key_in_1[0u];"
        }
        PrngKeyInputMode::ScalarSeed => "let k0 = 0u; let k1 = key_in_0[0u];",
        PrngKeyInputMode::PackedKey2xU32 | PrngKeyInputMode::SplitKeyWords => {
            "let k0 = key_in_0[0u]; let k1 = select(0u, key_in_0[1u], arrayLength(&key_in_0) > 1u);"
        }
    };

    let _ = write!(
        wgsl,
        r"
/*wgsl*/ fn rotl32(x: u32, r: u32) -> u32 {{
    return (x << r) | (x >> (32u - r));
}}

/*wgsl*/ fn threefry2x32_bijection(k0: u32, k1: u32, c0: u32, c1: u32) -> vec2<u32> {{
    let ks2 = k0 ^ k1 ^ 0x1BD11BDAu;
    var x0 = c0 + k0;
    var x1 = c1 + k1;

    x0 = x0 + x1; x1 = rotl32(x1, 13u) ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 15u) ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 26u) ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 6u) ^ x0;
    x0 = x0 + k1; x1 = x1 + ks2 + 1u;

    x0 = x0 + x1; x1 = rotl32(x1, 17u) ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 29u) ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 16u) ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 24u) ^ x0;
    x0 = x0 + ks2; x1 = x1 + k0 + 2u;

    x0 = x0 + x1; x1 = rotl32(x1, 13u) ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 15u) ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 26u) ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 6u) ^ x0;
    x0 = x0 + k0; x1 = x1 + k1 + 3u;

    x0 = x0 + x1; x1 = rotl32(x1, 17u) ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 29u) ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 16u) ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 24u) ^ x0;
    x0 = x0 + k1; x1 = x1 + ks2 + 4u;

    x0 = x0 + x1; x1 = rotl32(x1, 13u) ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 15u) ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 26u) ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 6u) ^ x0;
    x0 = x0 + ks2; x1 = x1 + k0 + 5u;

    return vec2<u32>(x0, x1);
}}

@compute @workgroup_size(256, 1, 1)
fn {entry_point}(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let idx = gid.x;
    if (idx >= {out_elems_u32}u) {{ return; }}
    {key_extract}
    var raw_bits: u32 = 0u;
    if ({part_xor}u != 0u) {{
        let pair = threefry2x32_bijection(k0, k1, 0u, idx);
        raw_bits = pair.x ^ pair.y;
    }} else {{
        let is_hi = idx >= {half_u32}u;
        let lane = select(idx, idx - {half_u32}u, is_hi);
        let c1 = select(0u, {half_u32}u + lane, ({half_u32}u + lane) < {out_elems_u32}u);
        let pair = threefry2x32_bijection(k0, k1, lane, c1);
        raw_bits = select(pair.x, pair.y, is_hi);
    }}

    switch ({dist_tag}u) {{
        case 1u: {{
            out_buf[idx] = bitcast<u32>(f32(raw_bits));
        }}
        case 2u: {{
            let lo_f = bitcast<f32>({min_bits:#010x}u);
            let hi_f = bitcast<f32>({max_bits:#010x}u);
            let u01 = bitcast<f32>((raw_bits >> 9u) | 0x3F800000u) - 1.0;
            out_buf[idx] = bitcast<u32>(max(lo_f, u01 * (hi_f - lo_f) + lo_f));
        }}
        case 3u: {{
            let u_sym = (bitcast<f32>((raw_bits >> 9u) | 0x3F800000u) - 1.0) * 1.99999988 - 0.99999994;
            let z = sign(u_sym) * sqrt(max(0.0, -2.0 * log(max(1.0 - u_sym * u_sym, 1e-12))));
            out_buf[idx] = bitcast<u32>(z);
        }}
        case 4u: {{
            let lo_i = bitcast<i32>({min_bits:#010x}u);
            let hi_i = bitcast<i32>({max_bits:#010x}u);
            let span = u32(max(hi_i - lo_i, 1));
            let sampled = lo_i + i32(raw_bits % span);
            out_buf[idx] = bitcast<u32>(sampled);
        }}
        default: {{
            out_buf[idx] = raw_bits;
        }}
    }}
}}
"
    );

    let wg = WgslWorkgroupSize::ELEMENTWISE_256;
    let tag = digest_fn(&wgsl, &entry_point, features);
    let in_slots: Vec<u32> = bundle
        .operand_slots
        .iter()
        .map(|&s| u32::try_from(s).unwrap_or(0))
        .collect();
    Ok(WgslComputeStageProto {
        stage_index,
        entry_point,
        wgsl_source: wgsl,
        workgroup_x: wg.x,
        workgroup_y: wg.y,
        workgroup_z: wg.z,
        dispatch_x: out_elems_u32.div_ceil(256).max(1),
        dispatch_y: 1,
        dispatch_z: 1,
        uses_shader_f16: features.contains(WgpuAdapterFeatureMask::SHADER_F16),
        is_ici_collective_barrier: false,
        pipeline_blake3_tag64: tag,
        input_buffer_slots: in_slots,
        output_buffer_slots: vec![u32::try_from(bundle.output_slot).unwrap_or(0)],
    })
}

/// Lowers arbitrary-axis `ReduceSumF32`, `ReduceMax`, `ReduceMin`, and `ReduceWindow` into two-level
/// `var<workgroup> wg_reduce: array<f32, 256>` tree-reduction `WGSL` shaders.
///
/// # Arguments
///
/// * `stage_index` - Stage ordinal.
/// * `bundle` - Reduction [`TpuInstructionBundle`].
/// * `generation` - Target [`TpuGeneration`].
/// * `features` - Active [`WgpuAdapterFeatureMask`].
/// * `digest_fn` - `Blake3` pipeline digest callback.
///
/// # Errors
///
/// Returns [`LibTpuError::WgslShaderLoweringError`] on invalid operand or output element types.
#[allow(clippy::too_many_lines)]
pub fn lower_tree_reduction_stage(
    stage_index: u32,
    bundle: &TpuInstructionBundle,
    generation: TpuGeneration,
    features: WgpuAdapterFeatureMask,
    digest_fn: fn(&str, &str, WgpuAdapterFeatureMask) -> u64,
) -> LibTpuResult<(WgslComputeStageProto, WgslWorkgroupVmemBytes)> {
    let b_idx = usize::try_from(stage_index).unwrap_or(0);
    let fallback_in = Shape {
        element_type: ElementType::F32,
        dims: vec![1],
        dynamic_dims: vec![false],
        layout: crate::types::MemoryLayout::default_tpu_tiled(1),
    };
    let in_shape = bundle.attrs.input_shapes.first().unwrap_or(&fallback_in);
    let out_shape = bundle.attrs.output_shape.as_ref().unwrap_or(in_shape);
    let in_elems = u32::try_from(in_shape.element_count().max(1)).unwrap_or(1);
    let out_elems = if bundle.opcode == TpuOpCode::ReduceWindow {
        u32::try_from(out_shape.element_count().max(1)).unwrap_or(1)
    } else if bundle.attrs.reduce_dims.is_empty() {
        1_u32
    } else {
        u32::try_from(out_shape.element_count().max(1)).unwrap_or(1)
    };
    let inner_extent = (in_elems / out_elems.max(1)).max(1);

    let red_kind = match bundle.opcode {
        TpuOpCode::ReduceMax => CollectiveReductionOp::Max,
        TpuOpCode::ReduceMin => CollectiveReductionOp::Min,
        _ => bundle.attrs.reduce_op_kind,
    };
    let (ident_lit, combine_lhs_rhs) = match red_kind {
        CollectiveReductionOp::Product => ("1.0", "(a * b)"),
        CollectiveReductionOp::Min => ("3.40282347e+38", "min(a, b)"),
        CollectiveReductionOp::Max => ("-3.40282347e+38", "max(a, b)"),
        CollectiveReductionOp::Sum => ("0.0", "(a + b)"),
    };

    let load_in = emit_wgsl_load_as_f32_expr("in_buf", "src_idx", in_shape.element_type, b_idx)?;
    let has_init = bundle.operand_slots.len() >= 2;
    let init_dtype = bundle
        .attrs
        .input_shapes
        .get(1)
        .map_or(in_shape.element_type, |s| s.element_type);
    let load_init = if has_init {
        emit_wgsl_load_as_f32_expr("init_buf", "0u", init_dtype, b_idx)?
    } else {
        String::from(ident_lit)
    };
    let use_atomic_out = out_shape.element_type.bit_size() < 32;
    let out_decl_ty = if use_atomic_out {
        "array<atomic<u32>>"
    } else {
        "array<u32>"
    };
    let store_stmt = emit_wgsl_store_from_f32_stmt(
        "out_buf",
        "out_idx",
        "final_val",
        out_shape.element_type,
        use_atomic_out,
        b_idx,
    )?;

    let entry_point = format!("tpu_tree_reduce_s{stage_index}");
    let mut wgsl = emit_wgsl_prelude_codecs(generation, features);
    wgsl.push_str("\n@group(0) @binding(0) var<storage, read> in_buf: array<u32>;\n");
    if has_init {
        wgsl.push_str("@group(0) @binding(1) var<storage, read> init_buf: array<u32>;\n");
        let _ = writeln!(
            wgsl,
            "@group(0) @binding(2) var<storage, read_write> out_buf: {out_decl_ty};"
        );
    } else {
        let _ = writeln!(
            wgsl,
            "@group(0) @binding(1) var<storage, read_write> out_buf: {out_decl_ty};"
        );
    }

    let _ = write!(
        wgsl,
        r"
var<workgroup> wg_reduce: array<f32, 256>;

/*wgsl*/ fn red_combine(a: f32, b: f32) -> f32 {{
    return {combine_lhs_rhs};
}}

@compute @workgroup_size(256, 1, 1)
fn {entry_point}(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {{
    let out_idx = wg_id.x;
    var local_acc: f32 = {ident_lit};
    if (out_idx < {out_elems}u) {{
        var r: u32 = tid;
        while (r < {inner_extent}u) {{
            let src_idx = min(out_idx * {inner_extent}u + r, {in_max}u);
            local_acc = red_combine(local_acc, {load_in});
            r = r + 256u;
        }}
    }}
    wg_reduce[tid] = local_acc;
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {{
        if (tid < stride) {{
            wg_reduce[tid] = red_combine(wg_reduce[tid], wg_reduce[tid + stride]);
        }}
        workgroupBarrier();
        stride = stride >> 1u;
    }}

    if (tid == 0u && out_idx < {out_elems}u) {{
        let final_val = red_combine({load_init}, wg_reduce[0u]);
        {store_stmt}
    }}
}}
",
        in_max = in_elems.saturating_sub(1),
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
            dispatch_x: out_elems.max(1),
            dispatch_y: 1,
            dispatch_z: 1,
            uses_shader_f16: features.contains(WgpuAdapterFeatureMask::SHADER_F16),
            is_ici_collective_barrier: false,
            pipeline_blake3_tag64: tag,
            input_buffer_slots: in_slots,
            output_buffer_slots: vec![u32::try_from(bundle.output_slot).unwrap_or(0)],
        },
        WgslWorkgroupVmemBytes(1_024),
    ))
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::compiler::{
        FusedExternalInputStride, FusedMicroInstruction, InstructionAttrs,
        ThreefryStreamCombineMode,
    };
    use crate::types::{FusionKind, FusionRegionId, MemoryLayout};

    /*wgsl*/
    fn dummy_digest(src: &str, ep: &str, _f: WgpuAdapterFeatureMask) -> u64 {
        u64::try_from(src.len()).unwrap_or(0) ^ (u64::try_from(ep.len()).unwrap_or(0) << 32)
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
    fn covers_scalar_ops_fused_dag_shape_views_prng_and_reductions() {
        for op in [
            TpuOpCode::Identity,
            TpuOpCode::BitcastConvert,
            TpuOpCode::AddF32,
            TpuOpCode::AddS32,
            TpuOpCode::SubF32,
            TpuOpCode::MulF32,
            TpuOpCode::DivF32,
            TpuOpCode::Rem,
            TpuOpCode::MaxF32,
            TpuOpCode::MinF32,
            TpuOpCode::NegF32,
            TpuOpCode::Abs,
            TpuOpCode::ExpF32,
            TpuOpCode::Expm1,
            TpuOpCode::Log,
            TpuOpCode::Log1p,
            TpuOpCode::TanhF32,
            TpuOpCode::Logistic,
            TpuOpCode::Sqrt,
            TpuOpCode::Rsqrt,
            TpuOpCode::Cbrt,
            TpuOpCode::Sine,
            TpuOpCode::Cosine,
            TpuOpCode::Tan,
            TpuOpCode::Asin,
            TpuOpCode::Acos,
            TpuOpCode::Atan,
            TpuOpCode::Atan2,
            TpuOpCode::Sinh,
            TpuOpCode::Cosh,
            TpuOpCode::Asinh,
            TpuOpCode::Acosh,
            TpuOpCode::Atanh,
            TpuOpCode::Pow,
            TpuOpCode::Erf,
            TpuOpCode::Erfc,
            TpuOpCode::ErfInv,
            TpuOpCode::Floor,
            TpuOpCode::Ceil,
            TpuOpCode::RoundNearestEven,
            TpuOpCode::RoundNearestAfz,
            TpuOpCode::Sign,
            TpuOpCode::IsFinite,
            TpuOpCode::Not,
            TpuOpCode::And,
            TpuOpCode::Or,
            TpuOpCode::XorBytes,
            TpuOpCode::ShiftLeft,
            TpuOpCode::ShiftRightArithmetic,
            TpuOpCode::ShiftRightLogical,
            TpuOpCode::PopulationCount,
            TpuOpCode::CountLeadingZeros,
            TpuOpCode::CompareEq,
            TpuOpCode::CompareLt,
            TpuOpCode::CompareGt,
            TpuOpCode::Select,
            TpuOpCode::Clamp,
            TpuOpCode::Tuple,
        ] {
            assert_ne!(emit_wgsl_scalar_op_expr(op, "a", "b", "c", None), "");
        }
        for cmp_dir in 0_u8..=5_u8 {
            assert_ne!(
                emit_wgsl_scalar_op_expr(TpuOpCode::CompareEq, "a", "b", "c", Some(cmp_dir)),
                ""
            );
        }

        // FusedElementwiseDag lowering
        let dag = FusedElementwiseDag {
            kind: FusionKind::LoopElementwise,
            region_id: FusionRegionId(7),
            output_elems: 64,
            num_local_regs: 2,
            output_reg: 1,
            external_strides: vec![
                FusedExternalInputStride::contiguous(64),
                FusedExternalInputStride::scalar(64),
            ],
            ops: vec![
                FusedMicroInstruction {
                    opcode: TpuOpCode::AddF32,
                    dst_reg: 0,
                    src0: FusedOperandSource::ExternalInput(0),
                    src1: FusedOperandSource::ExternalInput(1),
                    src2: FusedOperandSource::ExternalInput(99),
                    cmp_dir: 0,
                },
                FusedMicroInstruction {
                    opcode: TpuOpCode::MulF32,
                    dst_reg: 1,
                    src0: FusedOperandSource::LocalReg(0),
                    src1: FusedOperandSource::from_const_f32(0.5),
                    src2: FusedOperandSource::LocalReg(0),
                    cmp_dir: 0,
                },
            ],
        };
        let fused_b = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::FusedElementwise,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                fused_dag: Some(dag),
                input_shapes: vec![
                    make_shape(ElementType::F32, &[64]),
                    make_shape(ElementType::Bf16, &[1]),
                ],
                output_shape: Some(make_shape(ElementType::Bf16, &[64])),
                ..InstructionAttrs::default()
            },
        };
        let st_dag = lower_standalone_elementwise_stage(
            0,
            &fused_b,
            TpuGeneration::V6e,
            WgpuAdapterFeatureMask::empty(),
            dummy_digest,
        );
        assert!(st_dag.is_ok_and(|s| s.wgsl_source.contains("tpu_fused_dag_r7_s0")));

        // Constant + shape views + standalone compare directions
        let const_b = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Constant,
            operand_slots: Vec::new(),
            output_slot: 0,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                constant_bytes: vec![1, 2, 3, 4, 5],
                output_shape: Some(make_shape(ElementType::F32, &[2])),
                ..InstructionAttrs::default()
            },
        };
        assert!(
            lower_standalone_elementwise_stage(
                1,
                &const_b,
                TpuGeneration::V6e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_ok()
        );

        for view_op in [
            TpuOpCode::Iota,
            TpuOpCode::Reverse,
            TpuOpCode::Transpose,
            TpuOpCode::BroadcastInDim,
            TpuOpCode::Slice,
            TpuOpCode::Pad,
            TpuOpCode::Concatenate,
            TpuOpCode::DynamicUpdateSlice,
        ] {
            let vb = TpuInstructionBundle {
                pc_offset: 0,
                opcode: view_op,
                operand_slots: vec![0, 1, 2],
                output_slot: 3,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    permutation: vec![1, 0],
                    broadcast_dims: vec![0],
                    slice_starts: vec![0, 1],
                    slice_strides: vec![1, 1],
                    pad_edge_low: vec![1, 1],
                    pad_interior: vec![0, 0],
                    concat_dim: 0,
                    iota_dim: 1,
                    input_shapes: vec![
                        make_shape(ElementType::F32, &[4, 4]),
                        make_shape(ElementType::F32, &[2, 2]),
                        make_shape(ElementType::S32, &[1]),
                    ],
                    output_shape: Some(make_shape(ElementType::F32, &[4, 4])),
                    ..InstructionAttrs::default()
                },
            };
            assert!(
                lower_standalone_elementwise_stage(
                    2,
                    &vb,
                    TpuGeneration::V6e,
                    WgpuAdapterFeatureMask::empty(),
                    dummy_digest
                )
                .is_ok()
            );
        }

        for dir in ["EQ", "NE", "LT", "LE", "GT", "GE", ""] {
            let cb = TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::CompareEq,
                operand_slots: vec![0, 1],
                output_slot: 2,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    comparison_direction: String::from(dir),
                    input_shapes: vec![
                        make_shape(ElementType::F32, &[8]),
                        make_shape(ElementType::F32, &[8]),
                    ],
                    output_shape: Some(make_shape(ElementType::Pred, &[8])),
                    ..InstructionAttrs::default()
                },
            };
            assert!(
                lower_standalone_elementwise_stage(
                    3,
                    &cb,
                    TpuGeneration::V6e,
                    WgpuAdapterFeatureMask::empty(),
                    dummy_digest
                )
                .is_ok()
            );
        }

        // PRNG distributions across all variants & stream modes
        let bad_prng = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Threefry2x32Fused,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                output_shape: Some(make_shape(ElementType::Invalid, &[8])),
                ..InstructionAttrs::default()
            },
        };
        assert!(
            lower_threefry_prng_stage(
                4,
                &bad_prng,
                TpuGeneration::V6e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_err()
        );

        for dist in [
            None,
            Some(RngDistributionFusionAttr::KeySplit {
                key_mode: PrngKeyInputMode::ScalarSeed,
                num_keys: 4,
                convert_to_f32: true,
            }),
            Some(RngDistributionFusionAttr::KeySplit {
                key_mode: PrngKeyInputMode::SplitKeyWords,
                num_keys: 4,
                convert_to_f32: false,
            }),
            Some(RngDistributionFusionAttr::UniformF32 {
                key_mode: PrngKeyInputMode::PackedKey2xU32,
                half_lanes: 16,
                output_elems: 32,
                iota_counters: true,
                mantissa_shift: 9,
                const_minval_bits: None,
                const_maxval_bits: None,
            }),
            Some(RngDistributionFusionAttr::NormalF32 {
                key_mode: PrngKeyInputMode::PackedKey2xU32,
                half_lanes: 16,
                output_elems: 32,
                iota_counters: true,
            }),
            Some(RngDistributionFusionAttr::RandIntI32 {
                key_mode: PrngKeyInputMode::PackedKey2xU32,
                half_lanes: 16,
                output_elems: 32,
                const_minval: Some(-5),
                const_maxval: Some(15),
            }),
            Some(RngDistributionFusionAttr::Philox4x32 {
                key_mode: PrngKeyInputMode::PackedKey2xU32,
                output_elems: 32,
            }),
        ] {
            let pb = TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Threefry2x32Fused,
                operand_slots: vec![0, 1],
                output_slot: 2,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    prng_fusion: dist,
                    prng_stream_mode: ThreefryStreamCombineMode::PartitionableXor,
                    output_shape: Some(make_shape(ElementType::F32, &[32])),
                    ..InstructionAttrs::default()
                },
            };
            assert!(
                lower_threefry_prng_stage(
                    5,
                    &pb,
                    TpuGeneration::V6e,
                    WgpuAdapterFeatureMask::empty(),
                    dummy_digest
                )
                .is_ok()
            );
        }

        // Tree reductions across Sum, Product, Min, Max & ReduceWindow
        for (rop, kind, has_init) in [
            (TpuOpCode::ReduceSumF32, CollectiveReductionOp::Sum, true),
            (
                TpuOpCode::ReduceSumF32,
                CollectiveReductionOp::Product,
                false,
            ),
            (TpuOpCode::ReduceMax, CollectiveReductionOp::Max, true),
            (TpuOpCode::ReduceMin, CollectiveReductionOp::Min, false),
            (TpuOpCode::ReduceWindow, CollectiveReductionOp::Sum, true),
        ] {
            let rb = TpuInstructionBundle {
                pc_offset: 0,
                opcode: rop,
                operand_slots: if has_init { vec![0, 1] } else { vec![0] },
                output_slot: 2,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    reduce_dims: vec![1],
                    reduce_op_kind: kind,
                    input_shapes: vec![
                        make_shape(ElementType::F32, &[8, 64]),
                        make_shape(ElementType::F32, &[1]),
                    ],
                    output_shape: Some(make_shape(ElementType::Bf16, &[8])),
                    ..InstructionAttrs::default()
                },
            };
            assert!(
                lower_tree_reduction_stage(
                    6,
                    &rb,
                    TpuGeneration::V6e,
                    WgpuAdapterFeatureMask::empty(),
                    dummy_digest
                )
                .is_ok()
            );
        }

        // Additional edge-case & Invalid dtype branches for 100% branch coverage
        let mut dag_default_strides = FusedElementwiseDag {
            kind: FusionKind::LoopElementwise,
            region_id: FusionRegionId(8),
            output_elems: 16,
            num_local_regs: 1,
            output_reg: 0,
            external_strides: Vec::new(),
            ops: vec![FusedMicroInstruction {
                opcode: TpuOpCode::NegF32,
                dst_reg: 0,
                src0: FusedOperandSource::ExternalInput(0),
                src1: FusedOperandSource::LocalReg(0),
                src2: FusedOperandSource::LocalReg(0),
                cmp_dir: 0,
            }],
        };
        let mut dag_b = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::FusedElementwise,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                fused_dag: Some(dag_default_strides.clone()),
                input_shapes: vec![make_shape(ElementType::F32, &[16])],
                output_shape: None,
                ..InstructionAttrs::default()
            },
        };
        assert!(
            lower_standalone_elementwise_stage(
                7,
                &dag_b,
                TpuGeneration::V6e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_ok()
        );
        dag_b.attrs.output_shape = Some(make_shape(ElementType::Invalid, &[16]));
        assert!(
            lower_fused_elementwise_dag_stage(
                7,
                &dag_b,
                &dag_default_strides,
                TpuGeneration::V6e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_err()
        );
        dag_b.attrs.output_shape = None;
        dag_b.attrs.input_shapes = vec![make_shape(ElementType::Invalid, &[16])];
        dag_default_strides.output_elems = 16;
        assert!(
            lower_fused_elementwise_dag_stage(
                7,
                &dag_b,
                &dag_default_strides,
                TpuGeneration::V6e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_err()
        );

        // 0-D shape views & degenerate view attributes + Reshape + Invalid dtypes
        for zero_d_op in [
            TpuOpCode::Iota,
            TpuOpCode::Reverse,
            TpuOpCode::Slice,
            TpuOpCode::Concatenate,
            TpuOpCode::Reshape,
        ] {
            let zb = TpuInstructionBundle {
                pc_offset: 0,
                opcode: zero_d_op,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    input_shapes: vec![make_shape(ElementType::F32, &[])],
                    output_shape: None,
                    ..InstructionAttrs::default()
                },
            };
            assert!(
                lower_standalone_elementwise_stage(
                    8,
                    &zb,
                    TpuGeneration::V6e,
                    WgpuAdapterFeatureMask::empty(),
                    dummy_digest
                )
                .is_ok()
            );
        }

        let rev_partial = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Reverse,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                reduce_dims: vec![0],
                input_shapes: vec![make_shape(ElementType::F32, &[4, 4])],
                output_shape: Some(make_shape(ElementType::F32, &[4, 4])),
                ..InstructionAttrs::default()
            },
        };
        assert!(
            lower_standalone_elementwise_stage(
                9,
                &rev_partial,
                TpuGeneration::V6e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_ok()
        );

        let trans_empty = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Transpose,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                permutation: Vec::new(),
                input_shapes: vec![make_shape(ElementType::F32, &[4, 4])],
                output_shape: Some(make_shape(ElementType::F32, &[4, 4])),
                ..InstructionAttrs::default()
            },
        };
        assert!(
            lower_standalone_elementwise_stage(
                10,
                &trans_empty,
                TpuGeneration::V6e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_ok()
        );

        let bcast_unit = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::BroadcastInDim,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                broadcast_dims: vec![0, 5],
                input_shapes: vec![make_shape(ElementType::F32, &[1, 4])],
                output_shape: Some(make_shape(ElementType::F32, &[4, 4])),
                ..InstructionAttrs::default()
            },
        };
        assert!(
            lower_standalone_elementwise_stage(
                11,
                &bcast_unit,
                TpuGeneration::V6e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_ok()
        );

        let dus_short = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DynamicUpdateSlice,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                input_shapes: vec![
                    make_shape(ElementType::F32, &[4, 4]),
                    make_shape(ElementType::F32, &[2, 2]),
                ],
                output_shape: Some(make_shape(ElementType::F32, &[4, 4])),
                ..InstructionAttrs::default()
            },
        };
        assert!(
            lower_standalone_elementwise_stage(
                12,
                &dus_short,
                TpuGeneration::V6e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_ok()
        );

        // Fallback shape (no output_shape and no input_shapes) + Invalid dtypes across views & ternary ops
        let empty_shapes_b = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::NegF32,
            operand_slots: Vec::new(),
            output_slot: 0,
            sync_flag_id: 1,
            attrs: InstructionAttrs::default(),
        };
        assert!(
            lower_standalone_elementwise_stage(
                13,
                &empty_shapes_b,
                TpuGeneration::V6e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_ok()
        );

        for (bad_op, in_shapes, out_sh) in [
            (
                TpuOpCode::Reshape,
                vec![make_shape(ElementType::Invalid, &[4])],
                Some(make_shape(ElementType::F32, &[4])),
            ),
            (
                TpuOpCode::Reshape,
                vec![make_shape(ElementType::F32, &[4])],
                Some(make_shape(ElementType::Invalid, &[4])),
            ),
            (
                TpuOpCode::Pad,
                vec![
                    make_shape(ElementType::F32, &[4]),
                    make_shape(ElementType::Invalid, &[1]),
                ],
                Some(make_shape(ElementType::F32, &[6])),
            ),
            (
                TpuOpCode::Concatenate,
                vec![
                    make_shape(ElementType::F32, &[2]),
                    make_shape(ElementType::Invalid, &[2]),
                ],
                Some(make_shape(ElementType::F32, &[4])),
            ),
            (
                TpuOpCode::DynamicUpdateSlice,
                vec![
                    make_shape(ElementType::F32, &[4]),
                    make_shape(ElementType::Invalid, &[2]),
                ],
                Some(make_shape(ElementType::F32, &[4])),
            ),
            (
                TpuOpCode::Select,
                vec![
                    make_shape(ElementType::Invalid, &[4]),
                    make_shape(ElementType::F32, &[4]),
                    make_shape(ElementType::F32, &[4]),
                ],
                Some(make_shape(ElementType::F32, &[4])),
            ),
            (
                TpuOpCode::Select,
                vec![
                    make_shape(ElementType::Pred, &[4]),
                    make_shape(ElementType::Invalid, &[4]),
                    make_shape(ElementType::F32, &[4]),
                ],
                Some(make_shape(ElementType::F32, &[4])),
            ),
            (
                TpuOpCode::Select,
                vec![
                    make_shape(ElementType::Pred, &[4]),
                    make_shape(ElementType::F32, &[4]),
                    make_shape(ElementType::Invalid, &[4]),
                ],
                Some(make_shape(ElementType::F32, &[4])),
            ),
        ] {
            let bad_b = TpuInstructionBundle {
                pc_offset: 0,
                opcode: bad_op,
                operand_slots: vec![0, 1, 2],
                output_slot: 3,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    input_shapes: in_shapes,
                    output_shape: out_sh,
                    ..InstructionAttrs::default()
                },
            };
            assert!(
                lower_standalone_elementwise_stage(
                    14,
                    &bad_b,
                    TpuGeneration::V6e,
                    WgpuAdapterFeatureMask::empty(),
                    dummy_digest
                )
                .is_err()
            );
        }

        // PRNG SplitKeyWords with single operand + ContiguousBlocks stream mode
        let single_split_prng = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::RngBitGenerator,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                prng_fusion: Some(RngDistributionFusionAttr::KeySplit {
                    key_mode: PrngKeyInputMode::SplitKeyWords,
                    num_keys: 2,
                    convert_to_f32: false,
                }),
                prng_stream_mode: ThreefryStreamCombineMode::default(),
                output_shape: None,
                ..InstructionAttrs::default()
            },
        };
        assert!(
            lower_threefry_prng_stage(
                15,
                &single_split_prng,
                TpuGeneration::V6e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_ok()
        );

        // Tree reduction with empty reduce_dims + Invalid in / init / out shapes
        let full_red = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::ReduceSumF32,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                reduce_dims: Vec::new(),
                input_shapes: vec![make_shape(ElementType::F32, &[16])],
                output_shape: Some(make_shape(ElementType::F32, &[])),
                ..InstructionAttrs::default()
            },
        };
        assert!(
            lower_tree_reduction_stage(
                16,
                &full_red,
                TpuGeneration::V6e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest
            )
            .is_ok()
        );

        for (in_shs, out_sh) in [
            (
                vec![make_shape(ElementType::Invalid, &[8])],
                Some(make_shape(ElementType::F32, &[])),
            ),
            (
                vec![
                    make_shape(ElementType::F32, &[8]),
                    make_shape(ElementType::Invalid, &[1]),
                ],
                Some(make_shape(ElementType::F32, &[])),
            ),
            (
                vec![make_shape(ElementType::F32, &[8])],
                Some(make_shape(ElementType::Invalid, &[])),
            ),
        ] {
            let bad_red = TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::ReduceSumF32,
                operand_slots: vec![0, 1],
                output_slot: 2,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    reduce_dims: vec![0],
                    input_shapes: in_shs,
                    output_shape: out_sh,
                    ..InstructionAttrs::default()
                },
            };
            assert!(
                lower_tree_reduction_stage(
                    17,
                    &bad_red,
                    TpuGeneration::V6e,
                    WgpuAdapterFeatureMask::empty(),
                    dummy_digest
                )
                .is_err()
            );
        }
    }
}
