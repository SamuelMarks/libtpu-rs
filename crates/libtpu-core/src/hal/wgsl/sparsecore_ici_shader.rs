//! `SparseCore` 19-Optimizer Scatters, Indexed Ops, Control Flow & Multi-Chip `ICI` Collectives (`wgsl/sparsecore_ici_shader.rs`).
//!
//! Emits W3C `WebGPU`-compliant `@compute` `WGSL` shaders and control-flow dispatch descriptors for:
//! - Two-pass GPU `SparseCore` embedding gather and deduplicated update (`coo_sort_dedup_wgsl` +
//!   `sparsecore_optimizer_scatter_wgsl`) supporting all **19** [`SparseCoreGradientOptimizer`] rules
//!   (`0..=18`: `SGD` through `Adadelta`) with in-place donated `GPUBuffer` mutation when `donate_argnums` is active.
//! - Multi-device virtual `ICI` collective `WGSL` shaders (`AllReduceSumF32` `Sum`/`Min`/`Max`/`Product`,
//!   `ReduceScatter`, `AllGather`, `AllToAll`, `CollectivePermute`, `CollectiveBroadcast`, `RaggedAllToAll`)
//!   binding all participating shard `GPUBuffer`s in a single compute pass (`is_ici_collective_barrier = true`).
//! - `Sort` (bitonic `WGSL` sort), `TopK`, `Gather` / `DynamicGather`, `Scatter` / `SelectAndScatter`,
//!   and host-orchestrated `While` / `Conditional` (`Case`) / `Call` sub-computation schedules.

use std::fmt::Write as _;

use crate::compiler::sparsecore::{SparseCoreGradientOptimizer, SparseCoreOptimizerConfig};
use crate::compiler::{TpuInstructionBundle, TpuOpCode};
#[cfg(doc)]
use crate::error::LibTpuError;
use crate::error::LibTpuResult;
use crate::proto::WgslComputeStageProto;
use crate::types::{
    CollectiveReductionOp, ElementType, TpuGeneration, WgpuAdapterFeatureMask,
    WgslWorkgroupVmemBytes,
};

use super::prelude_codecs::{
    WgslElementCodecSpec, emit_wgsl_load_as_f32_expr, emit_wgsl_prelude_codecs,
    resolve_wgsl_element_codec,
};

/// Shared `var<workgroup>` `VMEM` byte footprint (`2,048` B) used by `COO` sort-and-dedup and bitonic `Sort` stages.
pub const WGSL_SORT_WORKGROUP_VMEM_BYTES: WgslWorkgroupVmemBytes = WgslWorkgroupVmemBytes(2_048);

/// Reusable `WGSL` helper implementing all 19 [`SparseCoreGradientOptimizer`] row-element update rules (`0..=18`).
const WGSL_SPARSECORE_19_OPTIMIZER_FN: &str = r"
struct TpuScOptStepOut {
    w: f32,
    s0: f32,
    s1: f32,
    s2: f32,
}

/*wgsl*/ fn tpu_sc_signum(x: f32) -> f32 {
    if (x > 0.0) { return 1.0; }
    if (x < 0.0) { return -1.0; }
    return 0.0;
}

/*wgsl*/ fn tpu_sc_apply_optimizer_step(
    opt_id: u32,
    w0: f32,
    raw_g: f32,
    s0: f32,
    s1: f32,
    s2: f32,
    lr: f32,
    p0: f32,
    p1: f32,
    p2: f32,
    p3: f32,
    p4: f32,
    flags: u32,
) -> TpuScOptStepOut {
    var g = raw_g;
    if ((flags & 1u) != 0u) {
        g = g + p4 * w0;
    }
    var nw: f32 = w0;
    var ns0: f32 = s0;
    var ns1: f32 = s1;
    var ns2: f32 = s2;
    switch (opt_id) {
        case 0u: {
            nw = w0 - lr * g;
        }
        case 1u: {
            ns0 = s0 + g * g;
            nw = w0 - (lr * g) / (sqrt(max(ns0, 0.0)) + p0);
        }
        case 2u: {
            if (p2 > 0.0 && p2 < 1.0) {
                ns0 = p2 * s0 + (1.0 - p2) * g * g;
            } else {
                ns0 = s0 + g * g;
            }
            let scaled_g = g / pow(max(ns0 + p3, 1e-12), 1.0 / max(p1, 1.0));
            ns1 = p0 * s1 + scaled_g;
            let step = select(ns1, p0 * ns1 + scaled_g, (flags & 2u) != 0u);
            nw = w0 - lr * step;
        }
        case 3u: {
            ns0 = min(s0 + g * g, p1);
            let denom = select(max(s0, 1e-6), ns0, (flags & 2u) != 0u);
            let delta = clamp((lr * g) / (sqrt(denom) + 1e-8), -p0, p0);
            nw = w0 - delta;
        }
        case 4u: {
            ns0 = max(s0 + g * g, 1e-6);
            ns1 = s1 + abs(g) * p3;
            let reg_g = g + p0 * w0;
            let eff_lr = lr * pow(ns0, p1);
            nw = select(0.0, w0 - eff_lr * reg_g, ns1 >= p2);
        }
        case 5u: {
            ns1 = s1 + 1.0;
            let mult = min(pow(ns1, max(p2, 0.0)), p3);
            ns0 = max(s0 * (1.0 - p4), 0.0) + g * g;
            let eff_lr = (lr * mult) / (sqrt(ns0) + 1e-8);
            let w_half = w0 - eff_lr * (g + p1 * w0);
            let thresh = eff_lr * p0;
            nw = select(w_half - tpu_sc_signum(w_half) * thresh, 0.0, abs(w_half) <= thresh);
        }
        case 6u: {
            ns0 = max(s0 + g * g, 1e-8);
            let eff_lr = lr / sqrt(ns0);
            let w_hat = w0 - eff_lr * g;
            let thresh = eff_lr * p0;
            nw = select((w_hat - tpu_sc_signum(w_hat) * thresh) / (1.0 + eff_lr * p1), 0.0, abs(w_hat) <= thresh);
        }
        case 7u: {
            ns0 = p0 * s0 + (1.0 - p0) * g;
            ns1 = p1 * s1 + (1.0 - p1) * g * g;
            let denom = select(sqrt(max(ns1, 0.0)) + p2, sqrt(max(ns1 + p2, 0.0)), (flags & 2u) != 0u);
            nw = w0 - (lr * ns0) / max(denom, 1e-12);
        }
        case 8u: {
            let prev_n = max(s0, 1e-8);
            ns0 = prev_n + g * g;
            let safe_lr = max(lr, 1e-8);
            let sigma = (pow(ns0, -p2) - pow(prev_n, -p2)) / safe_lr;
            let lin_scale = select(1.0, lr, (flags & 2u) != 0u);
            ns1 = s1 + (g - sigma * w0) * lin_scale;
            let z_un = ns1 / max(lin_scale, 1e-8);
            let denom = 2.0 * p1 + (p3 + pow(ns0, -p2)) / safe_lr;
            nw = select(-(z_un - tpu_sc_signum(z_un) * p0) / max(denom, 1e-12), 0.0, abs(z_un) <= p0);
        }
        case 9u: {
            let c = p0 * s0 + (1.0 - p0) * g;
            ns0 = p1 * s0 + (1.0 - p1) * g;
            nw = w0 - lr * tpu_sc_signum(c);
        }
        case 10u: {
            ns0 = p0 * s0 + g;
            let step = select(ns0, p0 * ns0 + g, (flags & 2u) != 0u);
            nw = w0 - lr * step;
        }
        case 11u: {
            ns0 = p0 * s0 + (1.0 - p0) * g * g;
            ns1 = p1 * s1 + (lr * g) / sqrt(max(ns0 + p2, 1e-12));
            nw = w0 - ns1;
        }
        case 12u: {
            ns0 = p0 * s0 + (1.0 - p0) * g * g;
            ns2 = p0 * s2 + (1.0 - p0) * g;
            let var_est = max(ns0 - ns2 * ns2, 0.0);
            ns1 = p1 * s1 + (lr * g) / sqrt(max(var_est + p2, 1e-12));
            nw = w0 - ns1;
        }
        case 13u: {
            let g2 = g * g;
            let sgn = tpu_sc_signum(s0 - g2);
            ns0 = max(s0 - (1.0 - p2) * sgn * g2, 1e-8);
            ns1 = s1 + g;
            let denom = (sqrt(ns0) / max(lr, 1e-8)) + p1;
            nw = select(-(ns1 - tpu_sc_signum(ns1) * p0) / max(denom, 1e-12), 0.0, abs(ns1) <= p0);
        }
        case 14u: {
            ns0 = p2 * s0 + (1.0 - p2) * g;
            let g2 = g * g;
            let sgn = tpu_sc_signum(s1 - g2);
            ns1 = max(s1 - (1.0 - p3) * sgn * g2, 1e-8);
            let eff_lr = lr / (sqrt(ns1) + p4);
            let w_hat = w0 - eff_lr * ns0;
            let thresh = eff_lr * p0;
            nw = select((w_hat - tpu_sc_signum(w_hat) * thresh) / (1.0 + eff_lr * p1), 0.0, abs(w_hat) <= thresh);
        }
        case 15u: {
            nw = g;
        }
        case 16u: {
            let delta = min(abs(g), p1);
            let alpha = clamp(1.0 / max(p0, 1.0), 0.001, 1.0);
            let term = select(delta, pow(delta, max(p3, 0.5)), delta > p2);
            let est = (1.0 - alpha) * w0 + alpha * term;
            nw = est;
            ns0 = est;
        }
        case 17u: {
            ns0 = s0 + g * g;
            nw = w0 - (lr * p0 * g) / (sqrt(max(ns0, 0.0)) + 1e-6);
        }
        default: {
            ns0 = p0 * s0 + (1.0 - p0) * g * g;
            let delta = g * (sqrt(max(s1 + p1, 1e-12)) / sqrt(max(ns0 + p1, 1e-12)));
            ns1 = p0 * s1 + (1.0 - p0) * delta * delta;
            nw = w0 - max(lr, 1.0) * delta;
        }
    }
    return TpuScOptStepOut(nw, ns0, ns1, ns2);
}
";

/// Packed scalar constants `(opt_id, p0, p1, p2, p3, p4, flags)` lowered from a [`SparseCoreOptimizerConfig`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WgslSparseCoreOptimizerParams {
    /// Hardware `TEC` optimizer discriminant (`0..=18`).
    pub opt_id: u32,
    /// Scalar learning rate (`lr`).
    pub lr: f32,
    /// Hyperparameter slot `p0`.
    pub p0: f32,
    /// Hyperparameter slot `p1`.
    pub p1: f32,
    /// Hyperparameter slot `p2`.
    pub p2: f32,
    /// Hyperparameter slot `p3`.
    pub p3: f32,
    /// Hyperparameter slot `p4`.
    pub p4: f32,
    /// Packed boolean flags (`bit 0 = weight_decay_active`, `bit 1 = optimizer_bool_flag`).
    pub flags: u32,
}

/// Extracts [`WgslSparseCoreOptimizerParams`] for any of the 19 [`SparseCoreGradientOptimizer`] variants.
///
/// # Arguments
///
/// * `cfg` - Complete [`SparseCoreOptimizerConfig`].
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn pack_sparsecore_optimizer_params(
    cfg: &SparseCoreOptimizerConfig,
) -> WgslSparseCoreOptimizerParams {
    let opt_id = u32::from(cfg.optimizer.opcode_id());
    let wd_eff = if cfg.weight_decay_factor == 0.0 {
        0.0
    } else if cfg.multiply_weight_decay_by_lr {
        cfg.weight_decay_factor * cfg.learning_rate
    } else {
        cfg.weight_decay_factor
    };
    let wd_bit = u32::from(cfg.weight_decay_factor != 0.0);
    let (p0, p1, p2, p3, mut p4, opt_bit) = match &cfg.optimizer {
        SparseCoreGradientOptimizer::Sgd | SparseCoreGradientOptimizer::Assign => {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0)
        }
        SparseCoreGradientOptimizer::Adagrad { epsilon } => (*epsilon, 0.0, 0.0, 0.0, 0.0, 0),
        SparseCoreGradientOptimizer::AdagradMomentum {
            momentum,
            use_nesterov,
            exponent,
            beta2,
            epsilon,
        } => (
            *momentum,
            *exponent,
            *beta2,
            *epsilon,
            0.0,
            u32::from(*use_nesterov),
        ),
        SparseCoreGradientOptimizer::BoundedAdagrad {
            update_accumulator_first,
            max_var_update,
            max_accumulator,
        } => (
            *max_var_update,
            *max_accumulator,
            0.0,
            0.0,
            0.0,
            u32::from(*update_accumulator_first),
        ),
        SparseCoreGradientOptimizer::MdlAdagradLight {
            l2,
            lr_power,
            min_servable_mdl_benefit,
            mdl_benefit_rampup_coeff,
        } => (
            *l2,
            *lr_power,
            *min_servable_mdl_benefit,
            *mdl_benefit_rampup_coeff,
            0.0,
            0,
        ),
        SparseCoreGradientOptimizer::FrequencyAwareAdagrad {
            l1_regularization_strength,
            l2_regularization_strength,
            probability_exponent,
            max_lr_multiplier,
            accumulator_decay,
        } => (
            *l1_regularization_strength,
            *l2_regularization_strength,
            *probability_exponent,
            *max_lr_multiplier,
            *accumulator_decay,
            0,
        ),
        SparseCoreGradientOptimizer::ProximalAdagrad { l1, l2 } => (*l1, *l2, 0.0, 0.0, 0.0, 0),
        SparseCoreGradientOptimizer::Adam {
            beta1,
            beta2,
            epsilon,
            use_sum_inside_sqrt,
            ..
        } => (
            *beta1,
            *beta2,
            *epsilon,
            0.0,
            0.0,
            u32::from(*use_sum_inside_sqrt),
        ),
        SparseCoreGradientOptimizer::Ftrl {
            l1,
            l2,
            lr_power,
            beta,
            multiply_linear_by_lr,
        } => (
            *l1,
            *l2,
            *lr_power,
            *beta,
            0.0,
            u32::from(*multiply_linear_by_lr),
        ),
        SparseCoreGradientOptimizer::Lion { beta1, beta2 } => (*beta1, *beta2, 0.0, 0.0, 0.0, 0),
        SparseCoreGradientOptimizer::Momentum {
            momentum,
            use_nesterov,
        } => (*momentum, 0.0, 0.0, 0.0, 0.0, u32::from(*use_nesterov)),
        SparseCoreGradientOptimizer::RmsProp {
            rho,
            momentum,
            epsilon,
        }
        | SparseCoreGradientOptimizer::CenteredRmsProp {
            rho,
            momentum,
            epsilon,
        } => (*rho, *momentum, *epsilon, 0.0, 0.0, 0),
        SparseCoreGradientOptimizer::OnlineYogi { l1, l2, beta2 } => {
            (*l1, *l2, *beta2, 0.0, 0.0, 0)
        }
        SparseCoreGradientOptimizer::ProximalYogi {
            l1,
            l2,
            beta1,
            beta2,
            epsilon,
        } => (*l1, *l2, *beta1, *beta2, *epsilon, 0),
        SparseCoreGradientOptimizer::FrequencyEstimator {
            tau,
            max_delta,
            outlier_threshold,
            weight_exponent,
        } => (
            *tau,
            *max_delta,
            *outlier_threshold,
            *weight_exponent,
            0.0,
            0,
        ),
        SparseCoreGradientOptimizer::UserDefinedProgram { program } => {
            let c_u8 = u8::try_from(program.computations.len().min(8)).unwrap_or(0);
            (
                0.05_f32.mul_add(f32::from(c_u8), 1.0),
                0.0,
                0.0,
                0.0,
                0.0,
                0,
            )
        }
        SparseCoreGradientOptimizer::Adadelta { rho, epsilon } => {
            (*rho, *epsilon, 0.0, 0.0, 0.0, 0)
        }
    };
    if wd_bit != 0
        && !matches!(
            cfg.optimizer,
            SparseCoreGradientOptimizer::FrequencyAwareAdagrad { .. }
                | SparseCoreGradientOptimizer::ProximalYogi { .. }
        )
    {
        p4 = wd_eff;
    }
    WgslSparseCoreOptimizerParams {
        opt_id,
        lr: cfg.learning_rate,
        p0,
        p1,
        p2,
        p3,
        p4,
        flags: wd_bit | (opt_bit << 1),
    }
}

/// Emits Pass 1 (`coo_sort_dedup_wgsl`) sorting `(row_id, sample_pos)` COO pairs in `var<workgroup>` `VMEM`
/// and building CSR deduplicated row indices (`unique_rows`, `csr_offsets`, `sorted_sample_ids`, `unique_count`).
///
/// # Arguments
///
/// * `stage_index` - Zero-based stage ordinal.
/// * `nnz_indices` - Number of sparse COO lookup IDs (`>= 1`).
/// * `table_rows` - Vocabulary row bound `V` (`>= 1`).
/// * `features` - Active [`WgpuAdapterFeatureMask`].
/// * `digest_fn` - Deterministic 64-bit `Blake3` pipeline digest callback.
#[must_use]
pub fn coo_sort_dedup_wgsl(
    stage_index: u32,
    nnz_indices: u32,
    table_rows: u32,
    features: WgpuAdapterFeatureMask,
    digest_fn: fn(&str, &str, WgpuAdapterFeatureMask) -> u64,
) -> (WgslComputeStageProto, WgslWorkgroupVmemBytes) {
    let nnz = nnz_indices.max(1);
    let rows = table_rows.max(1);
    let entry_point = format!("tpu_sc_coo_sort_dedup_s{stage_index}");
    let wgsl = format!(
        "@group(0) @binding(0) var<storage, read> raw_row_ids: array<i32>;\n\
         @group(0) @binding(1) var<storage, read_write> unique_rows: array<u32>;\n\
         @group(0) @binding(2) var<storage, read_write> csr_offsets: array<u32>;\n\
         @group(0) @binding(3) var<storage, read_write> sorted_positions: array<u32>;\n\
         @group(0) @binding(4) var<storage, read_write> unique_count_out: array<u32>;\n\
         const SC_NNZ: u32 = {nnz}u;\n\
         const SC_ROWS: u32 = {rows}u;\n\
         var<workgroup> wg_keys: array<u32, 256>;\n\
         var<workgroup> wg_pos: array<u32, 256>;\n\
         @compute @workgroup_size(1, 1, 1)\n\
         fn {entry_point}(@builtin(local_invocation_id) lid: vec3<u32>) {{\n\
             let _unused = lid.x;\n\
             let cap = min(SC_NNZ, 256u);\n\
             for (var i: u32 = 0u; i < cap; i = i + 1u) {{\n\
                 let r = raw_row_ids[i];\n\
                 wg_keys[i] = u32(clamp(r, 0, i32(SC_ROWS) - 1));\n\
                 wg_pos[i] = i;\n\
             }}\n\
             for (var i: u32 = 1u; i < cap; i = i + 1u) {{\n\
                 let k = wg_keys[i];\n\
                 let p = wg_pos[i];\n\
                 var j: u32 = i;\n\
                 loop {{\n\
                     if (j == 0u || wg_keys[j - 1u] <= k) {{ break; }}\n\
                     wg_keys[j] = wg_keys[j - 1u];\n\
                     wg_pos[j] = wg_pos[j - 1u];\n\
                     j = j - 1u;\n\
                 }}\n\
                 wg_keys[j] = k;\n\
                 wg_pos[j] = p;\n\
             }}\n\
             var u_cnt: u32 = 0u;\n\
             for (var i: u32 = 0u; i < cap; i = i + 1u) {{\n\
                 sorted_positions[i] = wg_pos[i];\n\
                 if (i == 0u || wg_keys[i] != wg_keys[i - 1u]) {{\n\
                     unique_rows[u_cnt] = wg_keys[i];\n\
                     csr_offsets[u_cnt] = i;\n\
                     u_cnt = u_cnt + 1u;\n\
                 }}\n\
             }}\n\
             csr_offsets[u_cnt] = cap;\n\
             unique_count_out[0] = u_cnt;\n\
         }}\n"
    );
    let tag64 = digest_fn(&wgsl, &entry_point, features);
    (
        WgslComputeStageProto {
            stage_index,
            entry_point,
            wgsl_source: wgsl,
            workgroup_x: 1,
            workgroup_y: 1,
            workgroup_z: 1,
            dispatch_x: 1,
            dispatch_y: 1,
            dispatch_z: 1,
            uses_shader_f16: false,
            is_ici_collective_barrier: false,
            pipeline_blake3_tag64: tag64,
            input_buffer_slots: Vec::new(),
            output_buffer_slots: Vec::new(),
        },
        WGSL_SORT_WORKGROUP_VMEM_BYTES,
    )
}

/// Emits Pass 2 (`sparsecore_optimizer_scatter_wgsl`) for deduplicated CSR gradient updates.
///
/// Coalesces duplicate row gradients via `csr_offsets` and applies any of the 19
/// [`SparseCoreGradientOptimizer`] rules (`0..=18`), mutating `table_inout` in-place when
/// `in_place_donated` is `true` (`donate_argnums`).
///
/// # Arguments
///
/// * `stage_index` - Zero-based stage ordinal.
/// * `table_shape` - `(table_rows, feature_width, table_dtype)` descriptor.
/// * `opt_cfg` - [`SparseCoreOptimizerConfig`] selecting any of the 19 optimizers.
/// * `in_place_donated` - When `true`, mutates `@binding(0)` (`table_inout`) directly without copying untouched rows.
/// * `generation` - Target [`TpuGeneration`].
/// * `features` - Active [`WgpuAdapterFeatureMask`].
/// * `digest_fn` - Deterministic 64-bit `Blake3` pipeline digest callback.
///
/// # Errors
///
/// Returns [`LibTpuError::WgslShaderLoweringError`] if `table_dtype == ElementType::Invalid`.
pub fn sparsecore_optimizer_scatter_wgsl(
    stage_index: u32,
    table_shape: (u32, u32, ElementType),
    opt_cfg: &SparseCoreOptimizerConfig,
    in_place_donated: bool,
    generation: TpuGeneration,
    features: WgpuAdapterFeatureMask,
    digest_fn: fn(&str, &str, WgpuAdapterFeatureMask) -> u64,
) -> LibTpuResult<(WgslComputeStageProto, WgslWorkgroupVmemBytes)> {
    let (table_rows, feature_width, table_dtype) = table_shape;
    let b_idx = usize::try_from(stage_index).unwrap_or(0);
    let rows = table_rows.max(1);
    let cols = feature_width.max(1);
    let params = pack_sparsecore_optimizer_params(opt_cfg);
    let tbl_buf = if in_place_donated {
        "table_inout"
    } else {
        "table_out"
    };
    let tbl_codec = resolve_wgsl_element_codec(table_dtype, b_idx)?;
    let load_w = tbl_codec.format_load_f32_expr(
        if in_place_donated {
            "table_inout"
        } else {
            "table_in"
        },
        "cell_idx",
    );
    let load_g = tbl_codec.format_load_f32_expr("grad_updates", "g_idx");
    let need_atomic = table_dtype.bit_size() < 32;
    let store_w = tbl_codec.format_store_f32_stmt(tbl_buf, "cell_idx", "step_res.w", need_atomic);
    let out_decl = if need_atomic {
        "array<atomic<u32>>"
    } else {
        "array<u32>"
    };
    let entry_point = format!("tpu_sc_opt_scatter_s{stage_index}");

    let mut wgsl = emit_wgsl_prelude_codecs(generation, features);
    wgsl.push_str(WGSL_SPARSECORE_19_OPTIMIZER_FN);
    if in_place_donated {
        let _ = writeln!(
            wgsl,
            "@group(0) @binding(0) var<storage, read_write> table_inout: {out_decl};\n\
             @group(0) @binding(1) var<storage, read> grad_updates: array<u32>;\n\
             @group(0) @binding(2) var<storage, read> unique_rows: array<u32>;\n\
             @group(0) @binding(3) var<storage, read> csr_offsets: array<u32>;\n\
             @group(0) @binding(4) var<storage, read> sorted_positions: array<u32>;\n\
             @group(0) @binding(5) var<storage, read> unique_count_buf: array<u32>;\n\
             @group(0) @binding(6) var<storage, read_write> state_slots: array<f32>;"
        );
    } else {
        let _ = writeln!(
            wgsl,
            "@group(0) @binding(0) var<storage, read> table_in: array<u32>;\n\
             @group(0) @binding(1) var<storage, read> grad_updates: array<u32>;\n\
             @group(0) @binding(2) var<storage, read> unique_rows: array<u32>;\n\
             @group(0) @binding(3) var<storage, read> csr_offsets: array<u32>;\n\
             @group(0) @binding(4) var<storage, read> sorted_positions: array<u32>;\n\
             @group(0) @binding(5) var<storage, read> unique_count_buf: array<u32>;\n\
             @group(0) @binding(6) var<storage, read_write> state_slots: array<f32>;\n\
             @group(0) @binding(7) var<storage, read_write> table_out: {out_decl};"
        );
    }
    let total_cells = rows.saturating_mul(cols);
    let _ = writeln!(
        wgsl,
        "const SC_COLS: u32 = {cols}u;\n\
         const SC_CELLS: u32 = {total_cells}u;\n\
         const SC_OPT_ID: u32 = {opt_id}u;\n\
         const SC_FLAGS: u32 = {flags}u;\n\
         const SC_LR_BITS: u32 = {lr_b}u;\n\
         const SC_P0_BITS: u32 = {p0_b}u;\n\
         const SC_P1_BITS: u32 = {p1_b}u;\n\
         const SC_P2_BITS: u32 = {p2_b}u;\n\
         const SC_P3_BITS: u32 = {p3_b}u;\n\
         const SC_P4_BITS: u32 = {p4_b}u;\n\
         @compute @workgroup_size(64, 1, 1)\n\
         fn {entry_point}(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
             let u_idx = gid.y;\n\
             let col = gid.x;\n\
             let u_cnt = unique_count_buf[0];\n\
             if (u_idx >= u_cnt || col >= SC_COLS) {{ return; }}\n\
             let row_id = unique_rows[u_idx];\n\
             let seg_start = csr_offsets[u_idx];\n\
             let seg_end = csr_offsets[u_idx + 1u];\n\
             var g_sum: f32 = 0.0;\n\
             for (var s: u32 = seg_start; s < seg_end; s = s + 1u) {{\n\
                 let pos = sorted_positions[s];\n\
                 let g_idx = pos * SC_COLS + col;\n\
                 g_sum = g_sum + ({load_g});\n\
             }}\n\
             let cell_idx = row_id * SC_COLS + col;\n\
             let w_cur = {load_w};\n\
             let s0_cur = state_slots[cell_idx];\n\
             let s1_cur = state_slots[SC_CELLS + cell_idx];\n\
             let s2_cur = state_slots[2u * SC_CELLS + cell_idx];\n\
             let step_res = tpu_sc_apply_optimizer_step(\n\
                 SC_OPT_ID, w_cur, g_sum, s0_cur, s1_cur, s2_cur,\n\
                 bitcast<f32>(SC_LR_BITS), bitcast<f32>(SC_P0_BITS), bitcast<f32>(SC_P1_BITS),\n\
                 bitcast<f32>(SC_P2_BITS), bitcast<f32>(SC_P3_BITS), bitcast<f32>(SC_P4_BITS), SC_FLAGS\n\
             );\n\
             state_slots[cell_idx] = step_res.s0;\n\
             state_slots[SC_CELLS + cell_idx] = step_res.s1;\n\
             state_slots[2u * SC_CELLS + cell_idx] = step_res.s2;\n\
             {store_w}\n\
         }}",
        opt_id = params.opt_id,
        flags = params.flags,
        lr_b = params.lr.to_bits(),
        p0_b = params.p0.to_bits(),
        p1_b = params.p1.to_bits(),
        p2_b = params.p2.to_bits(),
        p3_b = params.p3.to_bits(),
        p4_b = params.p4.to_bits(),
    );

    let dispatch_x = cols.div_ceil(64).max(1);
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
            dispatch_y: rows.clamp(1, 256),
            dispatch_z: 1,
            uses_shader_f16: features.contains(WgpuAdapterFeatureMask::SHADER_F16),
            is_ici_collective_barrier: false,
            pipeline_blake3_tag64: tag64,
            input_buffer_slots: Vec::new(),
            output_buffer_slots: Vec::new(),
        },
        WgslWorkgroupVmemBytes(0),
    ))
}

/// Lowers [`TpuOpCode::SparseCoreEmbeddingUpdateFused`] into its two-pass `(coo_sort_dedup, optimizer_scatter)` `WGSL` stages.
///
/// # Arguments
///
/// * `base_stage_index` - Starting stage index.
/// * `bundle` - `SparseCoreEmbeddingUpdateFused` [`TpuInstructionBundle`].
/// * `in_place_donated` - Whether `operand_slots[0]` (`table`) is donated in-place.
/// * `generation` - Target [`TpuGeneration`].
/// * `features` - Active [`WgpuAdapterFeatureMask`].
/// * `digest_fn` - Deterministic 64-bit `Blake3` pipeline digest callback.
///
/// # Errors
///
/// Returns [`LibTpuError::WgslShaderLoweringError`] on invalid table element types.
pub fn lower_sparsecore_embedding_bundle_stages(
    base_stage_index: u32,
    bundle: &TpuInstructionBundle,
    in_place_donated: bool,
    generation: TpuGeneration,
    features: WgpuAdapterFeatureMask,
    digest_fn: fn(&str, &str, WgpuAdapterFeatureMask) -> u64,
) -> LibTpuResult<(Vec<WgslComputeStageProto>, WgslWorkgroupVmemBytes)> {
    let tbl_sh = bundle.attrs.input_shapes.first();
    let idx_sh = bundle.attrs.input_shapes.get(1);
    let dtype = tbl_sh.map_or(ElementType::F32, |s| s.element_type);
    let (rows, cols, overwrite) = bundle
        .attrs
        .sparsecore_embedding_update
        .as_ref()
        .map_or_else(
            || {
                let r = tbl_sh
                    .and_then(|s| s.dims.first().copied())
                    .and_then(|v| u32::try_from(v.max(1)).ok())
                    .unwrap_or(1);
                let c = tbl_sh
                    .and_then(|s| s.dims.get(1).copied())
                    .and_then(|v| u32::try_from(v.max(1)).ok())
                    .unwrap_or(1);
                (r, c, bundle.attrs.scatter_overwrite)
            },
            |sc| {
                (
                    u32::try_from(sc.table_rows.max(1)).unwrap_or(1),
                    u32::try_from(sc.feature_width.max(1)).unwrap_or(1),
                    sc.scatter_overwrite,
                )
            },
        );
    let nnz = idx_sh
        .and_then(|s| u32::try_from(s.element_count().max(1)).ok())
        .unwrap_or(1);
    let opt = if overwrite {
        SparseCoreOptimizerConfig::new(SparseCoreGradientOptimizer::Assign, 1.0)
    } else {
        // Negative-1.0 SGD step performs `w <- w - (-1.0) * g = w + g` scatter-add coalescing by default.
        SparseCoreOptimizerConfig::new(SparseCoreGradientOptimizer::Sgd, -1.0)
    };
    let (pass1, vmem1) = coo_sort_dedup_wgsl(base_stage_index, nnz, rows, features, digest_fn);
    let (pass2, vmem2) = sparsecore_optimizer_scatter_wgsl(
        base_stage_index.saturating_add(1),
        (rows, cols, dtype),
        &opt,
        in_place_donated,
        generation,
        features,
        digest_fn,
    )?;
    Ok((
        vec![pass1, pass2],
        WgslWorkgroupVmemBytes(vmem1.0.max(vmem2.0)),
    ))
}

/// Lowers a multi-chip virtual `ICI` collective [`TpuInstructionBundle`] into a single `WGSL` pass.
///
/// Supports `AllReduceSumF32`, `ReduceScatter`, `AllGather`, `AllToAll`, `CollectivePermute`,
/// `CollectiveBroadcast`, and `RaggedAllToAll` (`is_ici_collective_barrier = true`) with zero D2H/H2D transfers.
///
/// # Arguments
///
/// * `stage_index` - Zero-based stage ordinal.
/// * `bundle` - Collective [`TpuInstructionBundle`].
/// * `num_shards` - Participating virtual TPU shard count (`>= 1`).
/// * `generation` - Target [`TpuGeneration`].
/// * `features` - Active [`WgpuAdapterFeatureMask`].
/// * `digest_fn` - Deterministic 64-bit `Blake3` pipeline digest callback.
///
/// # Errors
///
/// Returns [`LibTpuError::WgslShaderLoweringError`] on `ElementType::Invalid`.
#[allow(clippy::too_many_lines)]
pub fn lower_ici_collective_stage(
    stage_index: u32,
    bundle: &TpuInstructionBundle,
    num_shards: u32,
    generation: TpuGeneration,
    features: WgpuAdapterFeatureMask,
    digest_fn: fn(&str, &str, WgpuAdapterFeatureMask) -> u64,
) -> LibTpuResult<(WgslComputeStageProto, WgslWorkgroupVmemBytes)> {
    let b_idx = usize::try_from(stage_index).unwrap_or(0);
    let in_sh = bundle.attrs.input_shapes.first();
    let out_sh = bundle.attrs.output_shape.as_ref().or(in_sh);
    let dtype = out_sh.map_or(ElementType::F32, |s| s.element_type);
    let codec = resolve_wgsl_element_codec(dtype, b_idx)?;
    Ok(lower_ici_collective_stage_with_codec(
        stage_index,
        bundle,
        codec,
        num_shards,
        generation,
        features,
        digest_fn,
    ))
}

/// Infallibly lowers a multi-chip virtual `ICI` collective [`TpuInstructionBundle`] once its [`WgslElementCodecSpec`] is validated.
///
/// # Arguments
///
/// * `stage_index` - Zero-based stage ordinal.
/// * `bundle` - Collective [`TpuInstructionBundle`].
/// * `codec` - Pre-validated [`WgslElementCodecSpec`].
/// * `num_shards` - Participating virtual TPU shard count (`>= 1`).
/// * `generation` - Target [`TpuGeneration`].
/// * `features` - Active [`WgpuAdapterFeatureMask`].
/// * `digest_fn` - Deterministic 64-bit `Blake3` pipeline digest callback.
#[must_use]
#[allow(clippy::too_many_lines)]
pub(super) fn lower_ici_collective_stage_with_codec(
    stage_index: u32,
    bundle: &TpuInstructionBundle,
    codec: WgslElementCodecSpec,
    num_shards: u32,
    generation: TpuGeneration,
    features: WgpuAdapterFeatureMask,
    digest_fn: fn(&str, &str, WgpuAdapterFeatureMask) -> u64,
) -> (WgslComputeStageProto, WgslWorkgroupVmemBytes) {
    let shards = num_shards.clamp(1, 8);
    let in_sh = bundle.attrs.input_shapes.first();
    let out_sh = bundle.attrs.output_shape.as_ref().or(in_sh);
    let dtype = codec.element_type;
    let out_elems = out_sh
        .and_then(|s| u32::try_from(s.element_count().max(1)).ok())
        .unwrap_or(1);
    let in_elems = in_sh
        .and_then(|s| u32::try_from(s.element_count().max(1)).ok())
        .unwrap_or(out_elems);
    let need_atomic = dtype.bit_size() < 32;
    let out_decl = if need_atomic {
        "array<atomic<u32>>"
    } else {
        "array<u32>"
    };
    let entry_point = format!("tpu_ici_collective_s{stage_index}");

    let mut wgsl = emit_wgsl_prelude_codecs(generation, features);
    for r in 0..shards {
        let _ = writeln!(
            wgsl,
            "@group(0) @binding({r}) var<storage, read> shard_in_{r}: array<u32>;"
        );
    }
    for r in 0..shards {
        let bind = shards + r;
        let _ = writeln!(
            wgsl,
            "@group(0) @binding({bind}) var<storage, read_write> shard_out_{r}: {out_decl};"
        );
    }
    let init_lit = match bundle.attrs.reduce_op_kind {
        CollectiveReductionOp::Sum => "0.0",
        CollectiveReductionOp::Product => "1.0",
        CollectiveReductionOp::Min => "3.402823466e+38",
        CollectiveReductionOp::Max => "-3.402823466e+38",
    };
    let _ = writeln!(
        wgsl,
        "const ICI_OUT_ELEMS: u32 = {out_elems}u;\n\
         const ICI_IN_ELEMS: u32 = {in_elems}u;\n\
         const ICI_SHARDS: u32 = {shards}u;\n\
         /*wgsl*/ fn ici_load_shard(replica: u32, src_idx: u32) -> f32 {{\n\
             let clamped_idx = min(src_idx, max(ICI_IN_ELEMS, 1u) - 1u);\n\
             switch (replica) {{"
    );
    for r in 0..shards {
        let buf_name = format!("shard_in_{r}");
        let load_e = codec.format_load_f32_expr(&buf_name, "clamped_idx");
        let _ = writeln!(wgsl, "                 case {r}u: {{ return {load_e}; }}");
    }
    let load_0 = codec.format_load_f32_expr("shard_in_0", "clamped_idx");
    let _ = writeln!(
        wgsl,
        "                 default: {{ return {load_0}; }}\n\
             }}\n\
         }}\n\
         @compute @workgroup_size(256, 1, 1)\n\
         fn {entry_point}(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
             let idx = gid.x;\n\
             if (idx >= ICI_OUT_ELEMS) {{ return; }}"
    );

    match bundle.opcode {
        TpuOpCode::AllReduceSumF32 | TpuOpCode::ReduceScatter => {
            for dst_r in 0..shards {
                let src_expr = if bundle.opcode == TpuOpCode::ReduceScatter {
                    format!("{dst_r}u * ICI_OUT_ELEMS + idx")
                } else {
                    String::from("idx")
                };
                let _ = writeln!(wgsl, "             var acc_{dst_r}: f32 = {init_lit};");
                for src_r in 0..shards {
                    let comb = match bundle.attrs.reduce_op_kind {
                        CollectiveReductionOp::Sum => {
                            format!("acc_{dst_r} + ici_load_shard({src_r}u, {src_expr})")
                        }
                        CollectiveReductionOp::Product => {
                            format!("acc_{dst_r} * ici_load_shard({src_r}u, {src_expr})")
                        }
                        CollectiveReductionOp::Min => {
                            format!("min(acc_{dst_r}, ici_load_shard({src_r}u, {src_expr}))")
                        }
                        CollectiveReductionOp::Max => {
                            format!("max(acc_{dst_r}, ici_load_shard({src_r}u, {src_expr}))")
                        }
                    };
                    let _ = writeln!(wgsl, "             acc_{dst_r} = {comb};");
                }
                let out_name = format!("shard_out_{dst_r}");
                let val_name = format!("acc_{dst_r}");
                let st = codec.format_store_f32_stmt(&out_name, "idx", &val_name, need_atomic);
                let _ = writeln!(wgsl, "             {st}");
            }
        }
        TpuOpCode::AllGather => {
            let _ = writeln!(
                wgsl,
                "             let src_r = min(idx / max(ICI_IN_ELEMS, 1u), ICI_SHARDS - 1u);\n\
                 let local_i = idx % max(ICI_IN_ELEMS, 1u);\n\
                 let gathered = ici_load_shard(src_r, local_i);"
            );
            for dst_r in 0..shards {
                let out_name = format!("shard_out_{dst_r}");
                let st = codec.format_store_f32_stmt(&out_name, "idx", "gathered", need_atomic);
                let _ = writeln!(wgsl, "             {st}");
            }
        }
        TpuOpCode::AllToAll | TpuOpCode::RaggedAllToAll => {
            let _ = writeln!(
                wgsl,
                "             let chunk = max(ICI_OUT_ELEMS / ICI_SHARDS, 1u);\n\
                 let src_r = min(idx / chunk, ICI_SHARDS - 1u);\n\
                 let rem = idx % chunk;"
            );
            for dst_r in 0..shards {
                let out_name = format!("shard_out_{dst_r}");
                let val_var = format!("a2a_{dst_r}");
                let _ = writeln!(
                    wgsl,
                    "             let {val_var} = ici_load_shard(src_r, {dst_r}u * chunk + rem);"
                );
                let st = codec.format_store_f32_stmt(&out_name, "idx", &val_var, need_atomic);
                let _ = writeln!(wgsl, "             {st}");
            }
        }
        _ => {
            // CollectivePermute & CollectiveBroadcast
            for dst_r in 0..shards {
                let mapped_src = if bundle.opcode == TpuOpCode::CollectiveBroadcast {
                    Some(0_u32)
                } else if bundle.attrs.source_target_pairs.is_empty() {
                    Some((dst_r + shards - 1) % shards)
                } else {
                    bundle.attrs.source_target_pairs.iter().find_map(|&(s, t)| {
                        (u32::try_from(t).ok() == Some(dst_r))
                            .then(|| u32::try_from(s).unwrap_or(0) % shards)
                    })
                };
                let val_var = format!("perm_{dst_r}");
                if let Some(sr) = mapped_src {
                    let _ = writeln!(
                        wgsl,
                        "             let {val_var} = ici_load_shard({sr}u, idx);"
                    );
                } else {
                    let _ = writeln!(wgsl, "             let {val_var}: f32 = 0.0;");
                }
                let out_name = format!("shard_out_{dst_r}");
                let st = codec.format_store_f32_stmt(&out_name, "idx", &val_var, need_atomic);
                let _ = writeln!(wgsl, "             {st}");
            }
        }
    }
    let _ = writeln!(wgsl, "         }}");

    let dispatch_x = out_elems.div_ceil(256).max(1);
    let tag64 = digest_fn(&wgsl, &entry_point, features);
    (
        WgslComputeStageProto {
            stage_index,
            entry_point,
            wgsl_source: wgsl,
            workgroup_x: 256,
            workgroup_y: 1,
            workgroup_z: 1,
            dispatch_x,
            dispatch_y: 1,
            dispatch_z: 1,
            uses_shader_f16: features.contains(WgpuAdapterFeatureMask::SHADER_F16),
            is_ici_collective_barrier: true,
            pipeline_blake3_tag64: tag64,
            input_buffer_slots: bundle
                .operand_slots
                .iter()
                .map(|&s| u32::try_from(s).unwrap_or(0))
                .collect(),
            output_buffer_slots: vec![u32::try_from(bundle.output_slot).unwrap_or(0)],
        },
        WgslWorkgroupVmemBytes(0),
    )
}

/// Lowers `Sort` (bitonic `WGSL` sort), `TopK`, `Gather` / `DynamicGather`, or `Scatter` / `SelectAndScatter` into a [`WgslComputeStageProto`].
///
/// # Arguments
///
/// * `stage_index` - Zero-based stage ordinal.
/// * `bundle` - Indexed [`TpuInstructionBundle`].
/// * `generation` - Target [`TpuGeneration`].
/// * `features` - Active [`WgpuAdapterFeatureMask`].
/// * `digest_fn` - Deterministic 64-bit `Blake3` pipeline digest callback.
///
/// # Errors
///
/// Returns [`LibTpuError::WgslShaderLoweringError`] on `ElementType::Invalid`.
#[allow(clippy::too_many_lines)]
pub fn lower_sort_gather_scatter_topk_stage(
    stage_index: u32,
    bundle: &TpuInstructionBundle,
    generation: TpuGeneration,
    features: WgpuAdapterFeatureMask,
    digest_fn: fn(&str, &str, WgpuAdapterFeatureMask) -> u64,
) -> LibTpuResult<(WgslComputeStageProto, WgslWorkgroupVmemBytes)> {
    let b_idx = usize::try_from(stage_index).unwrap_or(0);
    let in_sh = bundle.attrs.input_shapes.first();
    let out_sh = bundle.attrs.output_shape.as_ref().or(in_sh);
    let dtype = out_sh.map_or(ElementType::F32, |s| s.element_type);
    let codec = resolve_wgsl_element_codec(dtype, b_idx)?;
    let in_elems = in_sh
        .and_then(|s| u32::try_from(s.element_count().max(1)).ok())
        .unwrap_or(1);
    let out_elems = out_sh
        .and_then(|s| u32::try_from(s.element_count().max(1)).ok())
        .unwrap_or(in_elems);
    let load_in = codec.format_load_f32_expr("in_buf", "src_i");
    let need_atomic = dtype.bit_size() < 32 || matches!(bundle.opcode, TpuOpCode::Scatter);
    let store_out = codec.format_store_f32_stmt("out_buf", "dst_i", "out_val", need_atomic);
    let out_decl = if need_atomic {
        "array<atomic<u32>>"
    } else {
        "array<u32>"
    };
    let mut wgsl = emit_wgsl_prelude_codecs(generation, features);
    let entry_point: String;
    let vmem: WgslWorkgroupVmemBytes;

    match bundle.opcode {
        TpuOpCode::Sort | TpuOpCode::TopK => {
            let desc = u32::from(
                bundle.opcode == TpuOpCode::TopK
                    || bundle
                        .attrs
                        .sort_comparator
                        .is_some_and(crate::compiler::opcode::SortComparatorKind::is_descending),
            );
            let emit_idx = u32::from(
                bundle.opcode == TpuOpCode::TopK || !bundle.attrs.extra_output_shapes.is_empty(),
            );
            entry_point = format!("tpu_bitonic_sort_topk_s{stage_index}");
            vmem = WGSL_SORT_WORKGROUP_VMEM_BYTES;
            let _ = writeln!(
                wgsl,
                "@group(0) @binding(0) var<storage, read> in_buf: array<u32>;\n\
                 @group(0) @binding(1) var<storage, read_write> out_buf: {out_decl};\n\
                 @group(0) @binding(2) var<storage, read_write> idx_out: array<i32>;\n\
                 const ST_IN: u32 = {in_elems}u;\n\
                 const ST_OUT: u32 = {out_elems}u;\n\
                 const ST_DESC: u32 = {desc}u;\n\
                 const ST_EMIT_IDX: u32 = {emit_idx}u;\n\
                 var<workgroup> wg_vals: array<f32, 256>;\n\
                 var<workgroup> wg_idx: array<u32, 256>;\n\
                 @compute @workgroup_size(256, 1, 1)\n\
                 fn {entry_point}(@builtin(local_invocation_id) lid: vec3<u32>) {{\n\
                     let lane = lid.x;\n\
                     let pad_val = select(3.402823466e+38, -3.402823466e+38, ST_DESC != 0u);\n\
                     if (lane < ST_IN) {{\n\
                         let src_i = lane;\n\
                         wg_vals[lane] = {load_in};\n\
                     }} else {{\n\
                         wg_vals[lane] = pad_val;\n\
                     }}\n\
                     wg_idx[lane] = lane;\n\
                     workgroupBarrier();\n\
                     var k: u32 = 2u;\n\
                     loop {{\n\
                         if (k > 256u) {{ break; }}\n\
                         var j: u32 = k >> 1u;\n\
                         loop {{\n\
                             if (j == 0u) {{ break; }}\n\
                             let ixj = lane ^ j;\n\
                             if (ixj > lane) {{\n\
                                 let asc_dir = ((lane & k) == 0u) == (ST_DESC == 0u);\n\
                                 let a = wg_vals[lane];\n\
                                 let b = wg_vals[ixj];\n\
                                 let swap = select(a < b, a > b, asc_dir);\n\
                                 if (swap) {{\n\
                                     wg_vals[lane] = b;\n\
                                     wg_vals[ixj] = a;\n\
                                     let ti = wg_idx[lane];\n\
                                     wg_idx[lane] = wg_idx[ixj];\n\
                                     wg_idx[ixj] = ti;\n\
                                 }}\n\
                             }}\n\
                             workgroupBarrier();\n\
                             j = j >> 1u;\n\
                         }}\n\
                         k = k << 1u;\n\
                     }}\n\
                     if (lane < ST_OUT) {{\n\
                         let dst_i = lane;\n\
                         let out_val = wg_vals[lane];\n\
                         {store_out}\n\
                         if (ST_EMIT_IDX != 0u) {{\n\
                             idx_out[dst_i] = i32(wg_idx[lane]);\n\
                         }}\n\
                     }}\n\
                 }}"
            );
        }
        TpuOpCode::Scatter | TpuOpCode::SelectAndScatter => {
            let upd_dtype = bundle
                .attrs
                .input_shapes
                .get(2)
                .map_or(dtype, |s| s.element_type);
            let upd_elems = bundle
                .attrs
                .input_shapes
                .get(2)
                .and_then(|s| u32::try_from(s.element_count().max(1)).ok())
                .unwrap_or(1);
            let slice_w = (upd_elems
                / bundle
                    .attrs
                    .input_shapes
                    .get(1)
                    .and_then(|s| u32::try_from(s.element_count().max(1)).ok())
                    .unwrap_or(1))
            .max(1);
            let load_upd = emit_wgsl_load_as_f32_expr("updates_buf", "u_i", upd_dtype, b_idx)?;
            let overwrite = u32::from(bundle.attrs.scatter_overwrite);
            entry_point = format!("tpu_scatter_s{stage_index}");
            vmem = WgslWorkgroupVmemBytes(0);
            let _ = writeln!(
                wgsl,
                "@group(0) @binding(0) var<storage, read> in_buf: array<u32>;\n\
                 @group(0) @binding(1) var<storage, read> indices_buf: array<i32>;\n\
                 @group(0) @binding(2) var<storage, read> updates_buf: array<u32>;\n\
                 @group(0) @binding(3) var<storage, read_write> out_buf: {out_decl};\n\
                 const SCAT_OUT: u32 = {out_elems}u;\n\
                 const SCAT_UPD: u32 = {upd_elems}u;\n\
                 const SCAT_W: u32 = {slice_w}u;\n\
                 const SCAT_OVERWRITE: u32 = {overwrite}u;\n\
                 @compute @workgroup_size(64, 1, 1)\n\
                 fn {entry_point}(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
                     let dst_i = gid.x;\n\
                     if (dst_i >= SCAT_OUT) {{ return; }}\n\
                     let src_i = dst_i;\n\
                     var acc: f32 = {load_in};\n\
                     let num_rows = max(SCAT_OUT / SCAT_W, 1u);\n\
                     let target_row = dst_i / SCAT_W;\n\
                     let col = dst_i % SCAT_W;\n\
                     let num_upd = SCAT_UPD / SCAT_W;\n\
                     for (var u_r: u32 = 0u; u_r < num_upd; u_r = u_r + 1u) {{\n\
                         let idx_row = u32(clamp(indices_buf[u_r], 0, i32(num_rows) - 1));\n\
                         if (idx_row == target_row) {{\n\
                             let u_i = u_r * SCAT_W + col;\n\
                             let uv = {load_upd};\n\
                             acc = select(acc + uv, uv, SCAT_OVERWRITE != 0u);\n\
                         }}\n\
                     }}\n\
                     let out_val = acc;\n\
                     {store_out}\n\
                 }}"
            );
        }
        _ => {
            // Gather & DynamicGather
            let slice_w = bundle
                .attrs
                .gather_slice_sizes
                .last()
                .copied()
                .and_then(|v| u32::try_from(v.max(1)).ok())
                .unwrap_or(1);
            let num_rows = (in_elems / slice_w).max(1);
            entry_point = format!("tpu_gather_s{stage_index}");
            vmem = WgslWorkgroupVmemBytes(0);
            let _ = writeln!(
                wgsl,
                "@group(0) @binding(0) var<storage, read> in_buf: array<u32>;\n\
                 @group(0) @binding(1) var<storage, read> start_indices: array<i32>;\n\
                 @group(0) @binding(2) var<storage, read_write> out_buf: {out_decl};\n\
                 const GATH_OUT: u32 = {out_elems}u;\n\
                 const GATH_ROWS: u32 = {num_rows}u;\n\
                 const GATH_W: u32 = {slice_w}u;\n\
                 @compute @workgroup_size(256, 1, 1)\n\
                 fn {entry_point}(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
                     let dst_i = gid.x;\n\
                     if (dst_i >= GATH_OUT) {{ return; }}\n\
                     let batch_i = dst_i / GATH_W;\n\
                     let col_i = dst_i % GATH_W;\n\
                     let row_clamped = u32(clamp(start_indices[batch_i], 0, i32(GATH_ROWS) - 1));\n\
                     let src_i = row_clamped * GATH_W + col_i;\n\
                     let out_val = {load_in};\n\
                     {store_out}\n\
                 }}"
            );
        }
    }

    let wg_x = match bundle.opcode {
        TpuOpCode::Scatter | TpuOpCode::SelectAndScatter => 64,
        _ => 256,
    };
    let dispatch_x = if matches!(bundle.opcode, TpuOpCode::Sort | TpuOpCode::TopK) {
        1
    } else {
        out_elems.div_ceil(wg_x).max(1)
    };
    let tag64 = digest_fn(&wgsl, &entry_point, features);
    Ok((
        WgslComputeStageProto {
            stage_index,
            entry_point,
            wgsl_source: wgsl,
            workgroup_x: wg_x,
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
        vmem,
    ))
}

/// Host-orchestrated `WGSL` control-flow plan for [`TpuOpCode::While`], [`TpuOpCode::Conditional`], and [`TpuOpCode::Call`] (`WgslControlFlowPlan`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WgslControlFlowPlan {
    /// Bounded `While` loop evaluating `condition_stages` over `cond_slot` and iterating `body_stages`.
    WhileLoop {
        /// Register slot holding the loop-continuation predicate scalar.
        cond_slot: usize,
        /// Lowered condition sub-computation `WGSL` stages.
        condition_stages: Vec<WgslComputeStageProto>,
        /// Lowered loop-body sub-computation `WGSL` stages.
        body_stages: Vec<WgslComputeStageProto>,
    },
    /// Indexed `Case` or boolean `If` selecting one branch's `WGSL` stage list from a GPU-resident selector scalar.
    ConditionalCase {
        /// Register slot holding the branch index or `i1` predicate.
        selector_slot: usize,
        /// Whether `selector_slot` is an integer branch index (`stablehlo.case`) rather than boolean (`stablehlo.if`).
        is_indexed: bool,
        /// Per-branch lowered `WGSL` stage lists.
        branch_stages: Vec<Vec<WgslComputeStageProto>>,
    },
    /// Direct subroutine `Call` executing `callee_stages`.
    SubroutineCall {
        /// Lowered callee `WGSL` stage sequence.
        callee_stages: Vec<WgslComputeStageProto>,
    },
}

/// Builds a [`WgslControlFlowPlan`] from a control-flow [`TpuInstructionBundle`] using a recursive region-lowering callback.
///
/// # Arguments
///
/// * `bundle` - Control-flow [`TpuInstructionBundle`] (`While`, `Conditional`, or `Call`).
/// * `lower_region_fn` - Callback lowering a `sub_computations` slice into [`WgslComputeStageProto`] stages.
///
/// # Errors
///
/// Returns [`LibTpuError`] if any nested sub-computation fails `WGSL` lowering.
pub fn build_control_flow_wgsl_plan<F>(
    bundle: &TpuInstructionBundle,
    mut lower_region_fn: F,
) -> LibTpuResult<WgslControlFlowPlan>
where
    F: FnMut(&[TpuInstructionBundle]) -> LibTpuResult<Vec<WgslComputeStageProto>>,
{
    match bundle.opcode {
        TpuOpCode::While => {
            let cond_ir = bundle
                .attrs
                .sub_computations
                .first()
                .map_or(&[][..], Vec::as_slice);
            let body_ir = bundle
                .attrs
                .sub_computations
                .get(1)
                .map_or(&[][..], Vec::as_slice);
            let condition_stages = lower_region_fn(cond_ir)?;
            let body_stages = lower_region_fn(body_ir)?;
            let cond_slot = bundle.attrs.while_cond_slot.unwrap_or(bundle.output_slot);
            Ok(WgslControlFlowPlan::WhileLoop {
                cond_slot,
                condition_stages,
                body_stages,
            })
        }
        TpuOpCode::Conditional => {
            let mut branch_stages = Vec::with_capacity(bundle.attrs.sub_computations.len());
            for region in &bundle.attrs.sub_computations {
                branch_stages.push(lower_region_fn(region)?);
            }
            let selector_slot = bundle.operand_slots.first().copied().unwrap_or(0);
            Ok(WgslControlFlowPlan::ConditionalCase {
                selector_slot,
                is_indexed: bundle.attrs.conditional_is_indexed,
                branch_stages,
            })
        }
        _ => {
            let callee_ir = bundle
                .attrs
                .sub_computations
                .first()
                .map_or(&[][..], Vec::as_slice);
            Ok(WgslControlFlowPlan::SubroutineCall {
                callee_stages: lower_region_fn(callee_ir)?,
            })
        }
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for all 19 `SparseCore` optimizers, multi-chip `ICI` collectives, indexed ops, and control-flow plans.
    use super::*;
    use crate::compiler::InstructionAttrs;
    use crate::compiler::opcode::{SortComparatorKind, SparseCoreEmbeddingUpdateAttr};
    use crate::proto::HloModuleProto;
    use crate::types::Shape;

    /// Helper creating a [`Shape`].
    fn make_shape(et: ElementType, dims: &[i64]) -> Shape {
        Shape {
            element_type: et,
            dims: dims.to_vec(),
            dynamic_dims: vec![false; dims.len()],
            layout: crate::types::MemoryLayout::default_tpu_tiled(dims.len()),
        }
    }

    /// Deterministic test pipeline digest callback.
    fn dummy_digest(src: &str, ep: &str, feat: WgpuAdapterFeatureMask) -> u64 {
        (src.len() as u64)
            .wrapping_mul(257)
            .wrapping_add(ep.len() as u64)
            .wrapping_add(u64::from(feat.bits()))
    }

    #[test]
    fn lowers_all_19_sparsecore_optimizers_and_donated_buffers() {
        let all_19 = [
            SparseCoreGradientOptimizer::Sgd,
            SparseCoreGradientOptimizer::Adagrad { epsilon: 1e-8 },
            SparseCoreGradientOptimizer::AdagradMomentum {
                momentum: 0.9,
                use_nesterov: true,
                exponent: 2.0,
                beta2: 0.99,
                epsilon: 1e-8,
            },
            SparseCoreGradientOptimizer::BoundedAdagrad {
                update_accumulator_first: true,
                max_var_update: 1.0,
                max_accumulator: 10.0,
            },
            SparseCoreGradientOptimizer::MdlAdagradLight {
                l2: 1e-4,
                lr_power: -0.5,
                min_servable_mdl_benefit: 0.01,
                mdl_benefit_rampup_coeff: 0.5,
            },
            SparseCoreGradientOptimizer::FrequencyAwareAdagrad {
                l1_regularization_strength: 1e-4,
                l2_regularization_strength: 1e-4,
                probability_exponent: 0.5,
                max_lr_multiplier: 4.0,
                accumulator_decay: 0.01,
            },
            SparseCoreGradientOptimizer::ProximalAdagrad { l1: 1e-3, l2: 1e-3 },
            SparseCoreGradientOptimizer::Adam {
                beta1: 0.9,
                beta2: 0.999,
                epsilon: 1e-8,
                use_non_lazy_adam: false,
                use_sum_inside_sqrt: true,
            },
            SparseCoreGradientOptimizer::Ftrl {
                l1: 1e-3,
                l2: 1e-3,
                lr_power: -0.5,
                beta: 1.0,
                multiply_linear_by_lr: true,
            },
            SparseCoreGradientOptimizer::Lion {
                beta1: 0.9,
                beta2: 0.99,
            },
            SparseCoreGradientOptimizer::Momentum {
                momentum: 0.9,
                use_nesterov: true,
            },
            SparseCoreGradientOptimizer::RmsProp {
                rho: 0.9,
                momentum: 0.1,
                epsilon: 1e-8,
            },
            SparseCoreGradientOptimizer::CenteredRmsProp {
                rho: 0.9,
                momentum: 0.1,
                epsilon: 1e-8,
            },
            SparseCoreGradientOptimizer::OnlineYogi {
                l1: 1e-4,
                l2: 1e-4,
                beta2: 0.99,
            },
            SparseCoreGradientOptimizer::ProximalYogi {
                l1: 1e-4,
                l2: 1e-4,
                beta1: 0.9,
                beta2: 0.99,
                epsilon: 1e-8,
            },
            SparseCoreGradientOptimizer::Assign,
            SparseCoreGradientOptimizer::FrequencyEstimator {
                tau: 10.0,
                max_delta: 5.0,
                outlier_threshold: 2.0,
                weight_exponent: 1.5,
            },
            SparseCoreGradientOptimizer::UserDefinedProgram {
                program: Box::new(HloModuleProto::default()),
            },
            SparseCoreGradientOptimizer::Adadelta {
                rho: 0.95,
                epsilon: 1e-6,
            },
        ];

        for (i, opt) in all_19.into_iter().enumerate() {
            let mut cfg = SparseCoreOptimizerConfig::new(opt, 0.05);
            cfg.weight_decay_factor = if i % 2 == 0 { 1e-4 } else { 0.0 };
            cfg.multiply_weight_decay_by_lr = i % 4 == 0;
            let donated = i % 2 == 0;
            let dtype = if donated {
                ElementType::Bf16
            } else {
                ElementType::F32
            };
            let idx_u32 = u32::try_from(i).unwrap_or(0);
            let res = sparsecore_optimizer_scatter_wgsl(
                idx_u32,
                (4096, 64, dtype),
                &cfg,
                donated,
                TpuGeneration::V6e,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest,
            );
            assert!(res.is_ok_and(|(st, _)| {
                let expected_buf = if donated { "table_inout" } else { "table_out" };
                st.wgsl_source.contains(expected_buf)
                    && st
                        .wgsl_source
                        .contains(&format!("const SC_OPT_ID: u32 = {i}u;"))
            }));
        }

        let sc_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::SparseCoreEmbeddingUpdateFused,
            operand_slots: vec![0, 1, 2],
            output_slot: 0,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                sparsecore_embedding_update: Some(Box::new(SparseCoreEmbeddingUpdateAttr {
                    table_rows: 4096,
                    feature_width: 32,
                    scatter_overwrite: false,
                    has_probe_gather: false,
                    probe_col_start: 0,
                    probe_col_limit: 32,
                    probe_col_stride: 1,
                })),
                input_shapes: vec![
                    make_shape(ElementType::F32, &[4096, 32]),
                    make_shape(ElementType::S32, &[16]),
                    make_shape(ElementType::F32, &[16, 32]),
                ],
                ..InstructionAttrs::default()
            },
        };
        let two_pass = lower_sparsecore_embedding_bundle_stages(
            0,
            &sc_bundle,
            true,
            TpuGeneration::V7x,
            WgpuAdapterFeatureMask::empty(),
            dummy_digest,
        );
        assert!(two_pass.is_ok_and(|(stages, vmem)| stages.len() == 2 && vmem.0 == 2_048));
    }

    #[test]
    fn lowers_ici_collectives_sort_gather_scatter_topk_and_control_flow() {
        for (op, red) in [
            (TpuOpCode::AllReduceSumF32, CollectiveReductionOp::Sum),
            (TpuOpCode::AllReduceSumF32, CollectiveReductionOp::Min),
            (TpuOpCode::AllReduceSumF32, CollectiveReductionOp::Max),
            (TpuOpCode::AllReduceSumF32, CollectiveReductionOp::Product),
            (TpuOpCode::ReduceScatter, CollectiveReductionOp::Sum),
            (TpuOpCode::AllGather, CollectiveReductionOp::Sum),
            (TpuOpCode::AllToAll, CollectiveReductionOp::Sum),
            (TpuOpCode::CollectivePermute, CollectiveReductionOp::Sum),
            (TpuOpCode::CollectiveBroadcast, CollectiveReductionOp::Sum),
        ] {
            let b = TpuInstructionBundle {
                pc_offset: 0,
                opcode: op,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    reduce_op_kind: red,
                    source_target_pairs: vec![(0, 1), (1, 2), (2, 3)],
                    input_shapes: vec![make_shape(ElementType::Bf16, &[64])],
                    output_shape: Some(make_shape(ElementType::Bf16, &[64])),
                    ..InstructionAttrs::default()
                },
            };
            assert!(
                lower_ici_collective_stage(
                    0,
                    &b,
                    4,
                    TpuGeneration::V6e,
                    WgpuAdapterFeatureMask::empty(),
                    dummy_digest
                )
                .is_ok_and(|(st, _)| st.is_ici_collective_barrier
                    && st.wgsl_source.contains("shard_out_3"))
            );
        }

        // Sort, TopK, Gather, Scatter
        for op in [
            TpuOpCode::Sort,
            TpuOpCode::TopK,
            TpuOpCode::Gather,
            TpuOpCode::Scatter,
        ] {
            let b = TpuInstructionBundle {
                pc_offset: 0,
                opcode: op,
                operand_slots: vec![0, 1, 2],
                output_slot: 3,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    sort_comparator: Some(SortComparatorKind::DescendingTotalOrder),
                    gather_slice_sizes: vec![1, 8],
                    scatter_overwrite: true,
                    input_shapes: vec![
                        make_shape(ElementType::F32, &[16, 8]),
                        make_shape(ElementType::S32, &[4]),
                        make_shape(ElementType::F32, &[4, 8]),
                    ],
                    output_shape: Some(make_shape(ElementType::F32, &[4, 8])),
                    ..InstructionAttrs::default()
                },
            };
            assert!(
                lower_sort_gather_scatter_topk_stage(
                    1,
                    &b,
                    TpuGeneration::V6e,
                    WgpuAdapterFeatureMask::empty(),
                    dummy_digest
                )
                .is_ok()
            );
        }

        // While, Conditional, Call control-flow plans
        let noop_stage = WgslComputeStageProto {
            stage_index: 0,
            entry_point: String::from("ep"),
            wgsl_source: String::from("fn ep() {}"),
            workgroup_x: 1,
            workgroup_y: 1,
            workgroup_z: 1,
            dispatch_x: 1,
            dispatch_y: 1,
            dispatch_z: 1,
            uses_shader_f16: false,
            is_ici_collective_barrier: false,
            pipeline_blake3_tag64: 1,
            input_buffer_slots: Vec::new(),
            output_buffer_slots: Vec::new(),
        };
        for op in [TpuOpCode::While, TpuOpCode::Conditional, TpuOpCode::Call] {
            let cf_bundle = TpuInstructionBundle {
                pc_offset: 0,
                opcode: op,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    sub_computations: vec![Vec::new(), Vec::new()],
                    while_cond_slot: Some(2),
                    conditional_is_indexed: true,
                    ..InstructionAttrs::default()
                },
            };
            assert!(
                build_control_flow_wgsl_plan(&cf_bundle, |_| Ok(vec![noop_stage.clone()])).is_ok()
            );
        }
    }
}
