//! Middle-end `MegatronTpBackwardFusionPass` (`SwiGluGrad` + `RMSNormGrad`) and `FusedOptimizerStepPass`.
//!
//! Delivers three LLM-scale (`--llm-hidden-dim={4096,8192,16384}`) training optimizations:
//! 1. **`SwiGluBackward` Fusion**: Computes `dGate` and `dUp` in registers from `(d_out, gate_pre, up_pre)`
//!    and fuses them directly into `[dGate | dUp] @ [W_gate | W_up]^T` (`dX`) and
//!    `X^T @ [dGate | dUp]` (`dW_gate_up`) without writing intermediate `[B*S, D_ffn]` tensors to HBM.
//! 2. **`RMSNormBackward` + Residual Stream Addition**: Fuses `dX` and `dWeight` reduction with
//!    upstream residual gradient addition (`dResidual + dNormX`) in a single cache-resident pass.
//! 3. **`FusedOptimizerStepPass`**: Recognizes multi-tensor `SGD+Momentum`, `Adagrad`, `Adam`,
//!    `AdamW`, `Lion`, and `Adafactor` updates with [`BufferDonationPair`] (`input_output_alias`)
//!    zero-copy in-place mutation in one streaming pass.

use crate::compiler::vliw::AsyncDmaSlot;
use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::HloModuleProto;
use crate::types::{
    BufferDonationPair, DualGemmBackwardKind, FusedOptimizerKind, HibSiliconSecurityState,
    LlmHiddenDimension, MasterWeightPrecisionPolicy, OutputSlotIndex, ParameterSlotIndex,
    WholeStepFusionScheduleKind,
};

/// Frontend attribute key marking a fused `SwiGluBackward` contraction block.
pub const MEGATRON_FUSED_SWIGLU_BWD_ATTR_KEY: &str = "libtpu.megatron_fused_swiglu_bwd";

/// Frontend attribute key marking a fused `RMSNormBackward + ResidualAdd` block.
pub const MEGATRON_FUSED_RMSNORM_BWD_ATTR_KEY: &str = "libtpu.megatron_fused_rmsnorm_bwd";

/// Frontend attribute key marking a single-pass donated optimizer step block.
pub const FUSED_OPTIMIZER_STEP_ATTR_KEY: &str = "libtpu.fused_optimizer_step";

/// Frontend attribute key marking a fused TensorFlow `TPUStrategy` `ReluGrad + MatMul` dual-gradient block.
pub const MEGATRON_FUSED_TF_RELU_MLP_BWD_ATTR_KEY: &str = "libtpu.tf_fused_relu_dual_grad_bwd";

/// Output gradients `(dX, dW_gate_up_concat)` produced by [`eval_fused_swiglu_backward_f32`].
#[derive(Debug, Clone, PartialEq)]
pub struct SwiGluBackwardGradients {
    /// Input activation gradient `[num_tokens, hidden_dim]`.
    pub dx: Vec<f32>,
    /// Concatenated `[dW_gate | dW_up]` weight gradient `[hidden_dim, 2 * shard_inter_dim]`.
    pub dw_gate_up_concat: Vec<f32>,
}

/// Output gradients `(dx_with_residual, d_rms_weight)` produced by [`eval_fused_rmsnorm_backward_residual_f32`].
#[derive(Debug, Clone, PartialEq)]
pub struct RmsNormBackwardGradients {
    /// Fused `d_residual + d_rmsnorm_x` gradient `[num_tokens, hidden_dim]`.
    pub dx_with_residual: Vec<f32>,
    /// Accumulated `RMSNorm` scale parameter gradient `[hidden_dim]`.
    pub d_rms_weight: Vec<f32>,
}

/// Hyperparameters for [`apply_fused_optimizer_step_in_place`] (`FusedOptimizerHyperparams`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FusedOptimizerHyperparams {
    /// Optimizer update rule (`SgdMomentum`, `Adagrad`, `Adam`, `AdamW`, `Lion`, `Adafactor`).
    pub kind: FusedOptimizerKind,
    /// Positive learning rate `lr`.
    pub lr: f32,
    /// First-moment exponential decay `beta1` (`0.0..1.0`).
    pub beta1: f32,
    /// Second-moment exponential decay `beta2` (`0.0..1.0`).
    pub beta2: f32,
    /// Numerical stability epsilon (`> 0.0`).
    pub eps: f32,
    /// Decoupled or L2 weight decay coefficient (`>= 0.0`).
    pub weight_decay: f32,
    /// 1-based optimizer step index (`>= 1`, used for `Adam`/`AdamW` bias correction).
    pub step: u32,
}

/// Summary report emitted by [`MegatronTpBackwardFusionPass`] (`MegatronTpBackwardReport`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MegatronTpBackwardReport {
    /// Number of `SwiGluBackward` blocks fused into `[dGate | dUp]` contractions.
    pub fused_swiglu_bwd_blocks: usize,
    /// Number of `RMSNormBackward + ResidualAdd` blocks fused.
    pub fused_rmsnorm_bwd_blocks: usize,
    /// Number of TensorFlow `ReluGrad + MatMul` dual-gradient + `CrossReplicaSum` blocks fused.
    pub fused_tf_relu_dual_grad_blocks: usize,
}

/// Summary report emitted by [`FusedOptimizerStepPass`] (`FusedOptimizerStepReport`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FusedOptimizerStepReport {
    /// Number of multi-tensor optimizer parameter updates fused into a single streaming pass.
    pub fused_parameter_groups: usize,
    /// Detected [`FusedOptimizerKind`] schedule.
    pub optimizer_kind: FusedOptimizerKind,
    /// Synthesized zero-copy [`BufferDonationPair`] aliases (`param`, `exp_avg`, `exp_avg_sq`).
    pub donation_pairs: Vec<BufferDonationPair>,
}

/// Evaluates fused `SwiGluBackward` over `num_tokens` rows without materializing intermediate
/// `[num_tokens, shard_inter_dim]` `dGate` or `dUp` buffers in HBM.
///
/// # Arguments
///
/// * `x` - Forward input activations `[num_tokens, hidden_dim]`.
/// * `gate_pre` - Pre-SiLU `x @ W_gate` values `[num_tokens, shard_inter_dim]`.
/// * `up_pre` - Pre-multiply `x @ W_up` values `[num_tokens, shard_inter_dim]`.
/// * `d_out` - Upstream gradient `d(SwiGLU)` `[num_tokens, shard_inter_dim]`.
/// * `w_gate_up_concat` - Concatenated `[W_gate | W_up]` weights `[hidden_dim, 2 * shard_inter_dim]`.
/// * `num_tokens` - Flattened `B * S` token count (`>= 1`).
/// * `hidden_dim` - Model hidden dimension `H` (`>= 1`).
/// * `shard_inter_dim` - Per-shard FFN intermediate width `I` (`>= 1`).
///
/// # Errors
///
/// Returns [`LibTpuError::AutodiffBackwardFusionError`] if dimensions are zero or slices are truncated.
#[allow(clippy::too_many_arguments)]
pub fn eval_fused_swiglu_backward_f32(
    x: &[f32],
    gate_pre: &[f32],
    up_pre: &[f32],
    d_out: &[f32],
    w_gate_up_concat: &[f32],
    num_tokens: usize,
    hidden_dim: usize,
    shard_inter_dim: usize,
) -> LibTpuResult<SwiGluBackwardGradients> {
    let concat_cols = shard_inter_dim.saturating_mul(2);
    let x_needed = num_tokens.saturating_mul(hidden_dim);
    let inter_needed = num_tokens.saturating_mul(shard_inter_dim);
    let w_needed = hidden_dim.saturating_mul(concat_cols);
    if num_tokens == 0
        || hidden_dim == 0
        || shard_inter_dim == 0
        || x.len() < x_needed
        || gate_pre.len() < inter_needed
        || up_pre.len() < inter_needed
        || d_out.len() < inter_needed
        || w_gate_up_concat.len() < w_needed
    {
        return Err(LibTpuError::autodiff_backward_fusion_error(
            "MegatronTpBackwardFusionPass",
            String::from("eval_fused_swiglu_backward_f32"),
            hidden_dim,
            num_tokens,
            String::from("Zero dimension or truncated slice in SwiGluBackward"),
        ));
    }

    let mut dx = vec![0.0_f32; x_needed];
    let mut dw_gate_up_concat = vec![0.0_f32; w_needed];
    let mut d_gate_up_row = vec![0.0_f32; concat_cols];

    for tok in 0..num_tokens {
        let inter_off = tok * shard_inter_dim;
        let x_off = tok * hidden_dim;
        let g_row = gate_pre
            .get(inter_off..inter_off + shard_inter_dim)
            .unwrap_or(&[]);
        let u_row = up_pre
            .get(inter_off..inter_off + shard_inter_dim)
            .unwrap_or(&[]);
        let upstream_row = d_out
            .get(inter_off..inter_off + shard_inter_dim)
            .unwrap_or(&[]);

        // Register-resident `[dGate | dUp]` for token `tok`
        let (gate_grad_half, up_grad_half) = d_gate_up_row.split_at_mut(shard_inter_dim);
        for ((((&g, &u), &dov), dg_slot), du_slot) in g_row
            .iter()
            .zip(u_row.iter())
            .zip(upstream_row.iter())
            .zip(gate_grad_half.iter_mut())
            .zip(up_grad_half.iter_mut())
        {
            let sig = 1.0_f32 / (1.0_f32 + (-g).exp());
            let silu = g * sig;
            let d_silu = sig * g.mul_add(1.0_f32 - sig, 1.0_f32);
            *du_slot = dov * silu;
            *dg_slot = dov * u * d_silu;
        }

        let x_row = x.get(x_off..x_off + hidden_dim).unwrap_or(&[]);
        let grad_x_row = dx.get_mut(x_off..x_off + hidden_dim).unwrap_or(&mut []);
        for ((h_idx, &xv), dx_slot) in x_row.iter().enumerate().zip(grad_x_row.iter_mut()) {
            let w_off = h_idx * concat_cols;
            let w_row = w_gate_up_concat
                .get(w_off..w_off + concat_cols)
                .unwrap_or(&[]);
            let weight_grad_row = dw_gate_up_concat
                .get_mut(w_off..w_off + concat_cols)
                .unwrap_or(&mut []);
            let mut dx_acc = 0.0_f32;
            for ((&dgu, &wv), dw_slot) in d_gate_up_row
                .iter()
                .zip(w_row.iter())
                .zip(weight_grad_row.iter_mut())
            {
                dx_acc = dgu.mul_add(wv, dx_acc);
                *dw_slot = xv.mul_add(dgu, *dw_slot);
            }
            *dx_slot = dx_acc;
        }
    }

    Ok(SwiGluBackwardGradients {
        dx,
        dw_gate_up_concat,
    })
}

/// Evaluates fused `RMSNormBackward` + residual-stream gradient addition (`d_residual + d_norm_x`)
/// in a single cache-resident pass.
///
/// # Arguments
///
/// * `x` - Pre-norm activations `[num_tokens, hidden_dim]`.
/// * `rms_weight` - `RMSNorm` scale parameter `[hidden_dim]`.
/// * `d_norm_out` - Upstream gradient wrt normalized output `[num_tokens, hidden_dim]`.
/// * `d_residual` - Upstream residual-stream gradient `[num_tokens, hidden_dim]`.
/// * `eps` - Numerical stability epsilon (`> 0.0`).
/// * `num_tokens` - Flattened `B * S` token count (`>= 1`).
/// * `hidden_dim` - Hidden dimension `H` (`>= 1`).
///
/// # Errors
///
/// Returns [`LibTpuError::AutodiffBackwardFusionError`] if dimensions are zero or slices are truncated.
pub fn eval_fused_rmsnorm_backward_residual_f32(
    x: &[f32],
    rms_weight: &[f32],
    d_norm_out: &[f32],
    d_residual: &[f32],
    eps: f32,
    num_tokens: usize,
    hidden_dim: usize,
) -> LibTpuResult<RmsNormBackwardGradients> {
    let total = num_tokens.saturating_mul(hidden_dim);
    if num_tokens == 0
        || hidden_dim == 0
        || !eps.is_finite()
        || eps <= 0.0_f32
        || x.len() < total
        || rms_weight.len() < hidden_dim
        || d_norm_out.len() < total
        || d_residual.len() < total
    {
        return Err(LibTpuError::autodiff_backward_fusion_error(
            "MegatronTpBackwardFusionPass",
            String::from("eval_fused_rmsnorm_backward_residual_f32"),
            hidden_dim,
            num_tokens,
            String::from("Invalid eps or truncated buffer in RMSNormBackward"),
        ));
    }

    let mut dx_with_residual = vec![0.0_f32; total];
    let mut d_rms_weight = vec![0.0_f32; hidden_dim];
    #[allow(clippy::cast_precision_loss)]
    let inv_h = 1.0_f32 / (hidden_dim as f32);

    for tok in 0..num_tokens {
        let off = tok * hidden_dim;
        let x_row = x.get(off..off + hidden_dim).unwrap_or(&[]);
        let dy_row = d_norm_out.get(off..off + hidden_dim).unwrap_or(&[]);
        let dres_row = d_residual.get(off..off + hidden_dim).unwrap_or(&[]);

        let mut sq_sum = 0.0_f32;
        let mut dy_w_x_sum = 0.0_f32;
        for ((&xv, &dyv), &wv) in x_row.iter().zip(dy_row.iter()).zip(rms_weight.iter()) {
            sq_sum = xv.mul_add(xv, sq_sum);
            dy_w_x_sum = (dyv * wv).mul_add(xv, dy_w_x_sum);
        }
        let inv_rms = 1.0_f32 / (sq_sum.mul_add(inv_h, eps)).sqrt();
        let coeff = dy_w_x_sum * inv_h * inv_rms * inv_rms * inv_rms;

        let dx_dst = dx_with_residual
            .get_mut(off..off + hidden_dim)
            .unwrap_or(&mut []);
        for (((((&xv, &dyv), &wv), &dres), dx_slot), dw_slot) in x_row
            .iter()
            .zip(dy_row.iter())
            .zip(rms_weight.iter())
            .zip(dres_row.iter())
            .zip(dx_dst.iter_mut())
            .zip(d_rms_weight.iter_mut())
        {
            *dw_slot = (dyv * xv).mul_add(inv_rms, *dw_slot);
            let d_norm_x = (dyv * wv).mul_add(inv_rms, -(xv * coeff));
            *dx_slot = dres + d_norm_x;
        }
    }

    Ok(RmsNormBackwardGradients {
        dx_with_residual,
        d_rms_weight,
    })
}

/// Applies a single-pass in-place parameter update across donated `(param, state_m, state_v)` slices
/// for [`FusedOptimizerKind`] (`SgdMomentum`, `Adagrad`, `Adam`, `AdamW`, `Lion`, `Adafactor`).
///
/// # Arguments
///
/// * `hparams` - Validated [`FusedOptimizerHyperparams`].
/// * `param` - Mutable donated parameter slice updated in place.
/// * `state_m` - Mutable donated first-moment / momentum buffer (`len == param.len()`).
/// * `state_v` - Mutable donated second-moment / accumulator buffer (`len == param.len()`).
/// * `grad` - Immutable gradient slice (`len == param.len()`).
///
/// # Errors
///
/// Returns [`LibTpuError::AutodiffBackwardFusionError`] if slices differ in length or hyperparameters
/// are non-finite / out of range.
pub fn apply_fused_optimizer_step_in_place(
    hparams: &FusedOptimizerHyperparams,
    param: &mut [f32],
    state_m: &mut [f32],
    state_v: &mut [f32],
    grad: &[f32],
) -> LibTpuResult<()> {
    let n = param.len();
    if n == 0
        || state_m.len() != n
        || state_v.len() != n
        || grad.len() != n
        || !hparams.lr.is_finite()
        || hparams.lr <= 0.0_f32
        || !(0.0_f32..1.0_f32).contains(&hparams.beta1)
        || !(0.0_f32..1.0_f32).contains(&hparams.beta2)
        || !hparams.eps.is_finite()
        || hparams.eps <= 0.0_f32
        || !hparams.weight_decay.is_finite()
        || hparams.weight_decay < 0.0_f32
        || hparams.step == 0
    {
        return Err(LibTpuError::autodiff_backward_fusion_error(
            "FusedOptimizerStepPass",
            String::from("apply_fused_optimizer_step_in_place"),
            n,
            1,
            String::from("Invalid optimizer hyperparameters or mismatched donated state lengths"),
        ));
    }

    let step_i32 = i32::try_from(hparams.step).unwrap_or(i32::MAX);
    let bc1 = 1.0_f32 - hparams.beta1.powi(step_i32);
    let bc2 = 1.0_f32 - hparams.beta2.powi(step_i32);

    for (((p, m), v), &g) in param
        .iter_mut()
        .zip(state_m.iter_mut())
        .zip(state_v.iter_mut())
        .zip(grad.iter())
    {
        match hparams.kind {
            FusedOptimizerKind::SgdMomentum => {
                let g_wd = hparams.weight_decay.mul_add(*p, g);
                *m = hparams.beta1.mul_add(*m, g_wd);
                *p = hparams.lr.mul_add(-(*m), *p);
            }
            FusedOptimizerKind::Adagrad => {
                let g_wd = hparams.weight_decay.mul_add(*p, g);
                *v = g_wd.mul_add(g_wd, *v);
                *p -= hparams.lr * g_wd / ((*v).sqrt() + hparams.eps);
            }
            FusedOptimizerKind::Adam => {
                let g_wd = hparams.weight_decay.mul_add(*p, g);
                *m = hparams.beta1.mul_add(*m, (1.0_f32 - hparams.beta1) * g_wd);
                *v = hparams
                    .beta2
                    .mul_add(*v, (1.0_f32 - hparams.beta2) * g_wd * g_wd);
                let m_hat = (*m) / bc1;
                let v_hat = (*v) / bc2;
                *p -= hparams.lr * m_hat / (v_hat.sqrt() + hparams.eps);
            }
            FusedOptimizerKind::AdamW => {
                *p *= hparams.lr.mul_add(-hparams.weight_decay, 1.0_f32);
                *m = hparams.beta1.mul_add(*m, (1.0_f32 - hparams.beta1) * g);
                *v = hparams.beta2.mul_add(*v, (1.0_f32 - hparams.beta2) * g * g);
                let m_hat = (*m) / bc1;
                let v_hat = (*v) / bc2;
                *p -= hparams.lr * m_hat / (v_hat.sqrt() + hparams.eps);
            }
            FusedOptimizerKind::Lion => {
                *p *= hparams.lr.mul_add(-hparams.weight_decay, 1.0_f32);
                let interp = hparams.beta1.mul_add(*m, (1.0_f32 - hparams.beta1) * g);
                let sign_u = if interp > 0.0_f32 {
                    1.0_f32
                } else if interp < 0.0_f32 {
                    -1.0_f32
                } else {
                    0.0_f32
                };
                *p = hparams.lr.mul_add(-sign_u, *p);
                *m = hparams.beta2.mul_add(*m, (1.0_f32 - hparams.beta2) * g);
            }
            FusedOptimizerKind::Adafactor => {
                *p *= hparams.lr.mul_add(-hparams.weight_decay, 1.0_f32);
                *v = hparams.beta2.mul_add(
                    *v,
                    (1.0_f32 - hparams.beta2) * f32::mul_add(g, g, hparams.eps),
                );
                let rms_u = g / (*v).sqrt();
                *m = hparams.beta1.mul_add(*m, (1.0_f32 - hparams.beta1) * rms_u);
                *p = hparams.lr.mul_add(-(*m), *p);
            }
        }
    }
    Ok(())
}

/// Middle-end backward fusion pass for Megatron-LM tensor-parallel `SwiGluGrad` and `RMSNormGrad`
/// (`MegatronTpBackwardFusionPass`).
#[derive(Debug, Clone, Copy, Default)]
pub struct MegatronTpBackwardFusionPass;

impl MegatronTpBackwardFusionPass {
    /// Annotates backward `SwiGLU` and `RMSNorm + ResidualAdd` subgraphs inside `module`.
    ///
    /// # Arguments
    ///
    /// * `self` - Pass receiver.
    /// * `module` - Mutable [`HloModuleProto`] to inspect and annotate.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AutodiffBackwardFusionError`] if `megatron_bwd_hidden_dim` is invalid.
    pub fn run_on_hlo_module(
        self,
        module: &mut HloModuleProto,
    ) -> LibTpuResult<MegatronTpBackwardReport> {
        let mut report = MegatronTpBackwardReport::default();
        for comp in &mut module.computations {
            let mut has_logistic = false;
            let mut has_exp = false;
            let mut has_div = false;
            let mut has_rsqrt = false;
            let mut has_relu_grad_select = false;
            let mut has_compare_or_max = false;
            for inst in &comp.instructions {
                if let Some(fa) = &inst.frontend_attributes
                    && let Some(h_str) = fa.map.get("megatron_bwd_hidden_dim")
                {
                    let raw_h = h_str.parse::<usize>().unwrap_or(0);
                    let _ = LlmHiddenDimension::new(raw_h).map_err(|_| {
                        LibTpuError::autodiff_backward_fusion_error(
                            "MegatronTpBackwardFusionPass",
                            comp.name.clone(),
                            raw_h,
                            0,
                            format!("Invalid megatron_bwd_hidden_dim={h_str} (must be positive multiple of 64)"),
                        )
                    })?;
                }
                match inst.opcode.as_str() {
                    "logistic" => has_logistic = true,
                    "exponential" => has_exp = true,
                    "divide" => has_div = true,
                    "rsqrt" => has_rsqrt = true,
                    "compare" | "maximum" => has_compare_or_max = true,
                    "select" if has_compare_or_max => has_relu_grad_select = true,
                    _ => {}
                }
            }
            let has_silu_tree = has_logistic || (has_exp && has_div);
            for inst in &mut comp.instructions {
                if has_silu_tree && inst.opcode == "dot" {
                    let fa = inst
                        .frontend_attributes
                        .get_or_insert_with(Default::default);
                    fa.map.insert(
                        String::from(MEGATRON_FUSED_SWIGLU_BWD_ATTR_KEY),
                        String::from("true"),
                    );
                    report.fused_swiglu_bwd_blocks =
                        report.fused_swiglu_bwd_blocks.saturating_add(1);
                } else if has_relu_grad_select && inst.opcode == "dot" {
                    let fa = inst
                        .frontend_attributes
                        .get_or_insert_with(Default::default);
                    fa.map.insert(
                        String::from(MEGATRON_FUSED_TF_RELU_MLP_BWD_ATTR_KEY),
                        String::from("true"),
                    );
                    report.fused_tf_relu_dual_grad_blocks =
                        report.fused_tf_relu_dual_grad_blocks.saturating_add(1);
                } else if has_rsqrt && inst.opcode == "add" {
                    let fa = inst
                        .frontend_attributes
                        .get_or_insert_with(Default::default);
                    fa.map.insert(
                        String::from(MEGATRON_FUSED_RMSNORM_BWD_ATTR_KEY),
                        String::from("true"),
                    );
                    report.fused_rmsnorm_bwd_blocks =
                        report.fused_rmsnorm_bwd_blocks.saturating_add(1);
                }
            }
        }
        Ok(report)
    }

    /// Matches lowered `JAX 0.12.1` (`SwiGLU` `logistic` / `1/(1+exp(-x))` + `all-reduce` + `AdamW`),
    /// `PyTorch 2.15.0 + TorchTPU 0.3.0` (`RMSNorm` `rsqrt` VJP + transposed `mm` + `AdamW`), and
    /// `TensorFlow 2.22.0` (`ReluGrad` `Compare+Select` + dual `DotGeneralF32` + `CrossReplicaSum` +
    /// `ResourceApplyAdamWeightDecay`) graphs on [`crate::compiler::opcode::TpuInstructionBundle`] sequences, returning
    /// `(MegatronTpBackwardReport, FusedOptimizerStepReport)` with zero-copy [`BufferDonationPair`]s.
    ///
    /// # Arguments
    ///
    /// * `self` - Pass receiver.
    /// * `bundles` - Lowered [`crate::compiler::opcode::TpuInstructionBundle`] stream.
    /// * `parameter_shapes` - Entry parameter [`crate::types::Shape`]s.
    /// * `output_shapes` - Entry output [`crate::types::Shape`]s.
    #[must_use]
    pub fn analyze_framework_backward_bundles(
        self,
        bundles: &[crate::compiler::opcode::TpuInstructionBundle],
        parameter_shapes: &[crate::types::Shape],
        output_shapes: &[crate::types::Shape],
    ) -> (MegatronTpBackwardReport, FusedOptimizerStepReport) {
        use crate::compiler::opcode::TpuOpCode;
        let mut bwd_rep = MegatronTpBackwardReport::default();
        let mut saw_logistic = false;
        let mut saw_exp = false;
        let mut saw_div = false;
        let mut saw_rsqrt = false;
        let mut saw_cmp_or_max = false;
        let mut saw_relu_select = false;
        let mut has_adam_sqrt = false;
        let mut saw_sub = false;
        let mut dot_count = 0_usize;

        for b in bundles {
            match b.opcode {
                TpuOpCode::Logistic => saw_logistic = true,
                TpuOpCode::ExpF32 => saw_exp = true,
                TpuOpCode::DivF32 => saw_div = true,
                TpuOpCode::Rsqrt => saw_rsqrt = true,
                TpuOpCode::Sqrt => has_adam_sqrt = true,
                TpuOpCode::SubF32 => saw_sub = true,
                TpuOpCode::CompareGt | TpuOpCode::CompareLt | TpuOpCode::MaxF32 => {
                    saw_cmp_or_max = true;
                }
                TpuOpCode::Select if saw_cmp_or_max => saw_relu_select = true,
                TpuOpCode::DotGeneralF32 => {
                    dot_count = dot_count.saturating_add(1);
                    if saw_logistic || (saw_exp && saw_div) {
                        bwd_rep.fused_swiglu_bwd_blocks =
                            bwd_rep.fused_swiglu_bwd_blocks.saturating_add(1);
                    }
                    if saw_relu_select {
                        bwd_rep.fused_tf_relu_dual_grad_blocks =
                            bwd_rep.fused_tf_relu_dual_grad_blocks.saturating_add(1);
                    }
                }
                TpuOpCode::AddF32 if saw_rsqrt && dot_count > 0 => {
                    bwd_rep.fused_rmsnorm_bwd_blocks =
                        bwd_rep.fused_rmsnorm_bwd_blocks.saturating_add(1);
                }
                _ => {}
            }
        }

        let mut opt_rep = FusedOptimizerStepReport {
            fused_parameter_groups: 0,
            optimizer_kind: FusedOptimizerKind::AdamW,
            donation_pairs: Vec::new(),
        };
        if (has_adam_sqrt || saw_rsqrt) && saw_sub && output_shapes.len() >= 3 {
            let mut claimed_out = std::collections::BTreeSet::new();
            for (p_idx, p_sh) in parameter_shapes.iter().enumerate() {
                if p_sh.element_count() < 16 {
                    continue;
                }
                let p_bytes = p_sh.on_device_byte_size();
                if let Some(o_idx) = output_shapes.iter().enumerate().find_map(|(i, o_sh)| {
                    (!claimed_out.contains(&i) && o_sh.on_device_byte_size() == p_bytes)
                        .then_some(i)
                }) {
                    claimed_out.insert(o_idx);
                    opt_rep.donation_pairs.push(BufferDonationPair::new(
                        ParameterSlotIndex(u32::try_from(p_idx).unwrap_or(0)),
                        OutputSlotIndex(u32::try_from(o_idx).unwrap_or(0)),
                        false,
                    ));
                }
            }
            opt_rep.fused_parameter_groups = opt_rep.donation_pairs.len() / 3;
            if opt_rep.fused_parameter_groups == 0 && !opt_rep.donation_pairs.is_empty() {
                opt_rep.fused_parameter_groups = 1;
            }
        }
        (bwd_rep, opt_rep)
    }
}

/// Middle-end optimizer fusion pass synthesizing single-pass [`BufferDonationPair`] updates
/// (`FusedOptimizerStepPass`).
#[derive(Debug, Clone, Copy, Default)]
pub struct FusedOptimizerStepPass;

impl FusedOptimizerStepPass {
    /// Recognizes multi-tensor optimizer update subgraphs in `module` and emits [`BufferDonationPair`]
    /// aliases (`param -> out_0`, `exp_avg -> out_1`, `exp_avg_sq -> out_2`).
    ///
    /// # Arguments
    ///
    /// * `self` - Pass receiver.
    /// * `module` - Mutable [`HloModuleProto`] to inspect and annotate.
    /// * `kind` - Target [`FusedOptimizerKind`] schedule.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AutodiffBackwardFusionError`] if an explicit `optimizer_param_dim`
    /// frontend attribute is zero.
    pub fn run_on_hlo_module(
        self,
        module: &mut HloModuleProto,
        kind: FusedOptimizerKind,
    ) -> LibTpuResult<FusedOptimizerStepReport> {
        let mut report = FusedOptimizerStepReport {
            fused_parameter_groups: 0,
            optimizer_kind: kind,
            donation_pairs: Vec::new(),
        };
        for comp in &mut module.computations {
            let mut param_count = 0_u32;
            let mut has_sqrt_or_sign = false;
            for inst in &comp.instructions {
                if let Some(fa) = &inst.frontend_attributes
                    && let Some(d_str) = fa.map.get("optimizer_param_dim")
                {
                    let dim = d_str.parse::<usize>().unwrap_or(0);
                    if dim == 0 {
                        return Err(LibTpuError::autodiff_backward_fusion_error(
                            "FusedOptimizerStepPass",
                            comp.name.clone(),
                            0,
                            0,
                            format!("Invalid optimizer_param_dim={d_str}"),
                        ));
                    }
                }
                if inst.opcode == "parameter" {
                    param_count = param_count.saturating_add(1);
                } else if matches!(inst.opcode.as_str(), "sqrt" | "rsqrt" | "sign" | "subtract") {
                    has_sqrt_or_sign = true;
                }
            }
            if param_count >= 4 && has_sqrt_or_sign {
                for inst in &mut comp.instructions {
                    if inst.opcode == "subtract" || inst.opcode == "tuple" {
                        let fa = inst
                            .frontend_attributes
                            .get_or_insert_with(Default::default);
                        fa.map.insert(
                            String::from(FUSED_OPTIMIZER_STEP_ATTR_KEY),
                            kind.to_string(),
                        );
                    }
                }
                let base_slot = u32::try_from(report.donation_pairs.len()).unwrap_or(0);
                for slot_off in 0_u32..3_u32 {
                    report.donation_pairs.push(BufferDonationPair::new(
                        ParameterSlotIndex(base_slot + slot_off),
                        OutputSlotIndex(base_slot + slot_off),
                        true,
                    ));
                }
                report.fused_parameter_groups = report.fused_parameter_groups.saturating_add(1);
            }
        }
        Ok(report)
    }
}

/// Validated whole-step `(forward + backward + AllReduce + AdamW)` buffer donation plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WholeStepDonationPlan {
    /// Target framework whole-step fusion schedule.
    pub schedule: WholeStepFusionScheduleKind,
    /// Model hidden dimension `d_model`.
    pub hidden_dim: LlmHiddenDimension,
    /// Disjoint 1:1 parameter + momentum + variance -> output [`BufferDonationPair`]s.
    pub donation_pairs: Vec<BufferDonationPair>,
}

/// Lowered backward VLIW + `AsyncDmaSlot` peer-HBM ICI ring schedule for `MXU0..3` silicon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MegatronBackwardSiliconVliwSchedule {
    /// Active BAR0/HIB security state governing ungated `MXU0..3` dispatch.
    pub security_state: HibSiliconSecurityState,
    /// Dual/triple backward contraction schedule kind.
    pub dual_gemm_kind: DualGemmBackwardKind,
    /// Active systolic `MXU` array count (`4` on `AuthenticatedBareMetal`/`PreUngatedWarmSilicon`, `0` on gated guest).
    pub active_mxu_count: u8,
    /// Whether bare-metal `MXU0..3` VLIW bundles execute directly on silicon.
    pub silicon_mxu_active: bool,
    /// Overlapped `AsyncDmaSlot` peer-HBM ICI `AllReduce` ring descriptor.
    pub ici_ring_dma_slot: AsyncDmaSlot,
}

/// Validates and constructs a 1:1 disjoint [`WholeStepDonationPlan`] across `(params, m, v)`.
///
/// # Arguments
///
/// * `schedule` - [`WholeStepFusionScheduleKind`] (`JAX`, `TorchTPU`, or `TensorFlow`).
/// * `hidden_dim` - Validated [`LlmHiddenDimension`].
/// * `param_slots` - Input parameter argument slots.
/// * `momentum_slots` - First-moment (`exp_avg`) input argument slots.
/// * `variance_slots` - Second-moment (`exp_avg_sq`) input argument slots.
/// * `output_slots` - Donated output slots (`len == 3 * param_slots.len()`).
///
/// # Errors
///
/// Returns [`LibTpuError::WholeStepTrainingDonationError`] if slot counts mismatch, are empty, or
/// contain duplicate/aliased input or output slot indices.
pub fn plan_whole_step_training_donations(
    schedule: WholeStepFusionScheduleKind,
    hidden_dim: LlmHiddenDimension,
    param_slots: &[ParameterSlotIndex],
    momentum_slots: &[ParameterSlotIndex],
    variance_slots: &[ParameterSlotIndex],
    output_slots: &[OutputSlotIndex],
) -> LibTpuResult<WholeStepDonationPlan> {
    let fw_name = match schedule {
        WholeStepFusionScheduleKind::JaxShardMapValueAndGradAdamW => "jax",
        WholeStepFusionScheduleKind::TorchDynamoAotAutogradAdamW => "torchtpu",
        WholeStepFusionScheduleKind::TfXlaJitCrossReplicaAdamW => "tensorflow",
    };
    let h_u32 = u32::try_from(hidden_dim.as_usize()).unwrap_or(u32::MAX);
    let groups = param_slots.len();
    if groups == 0
        || momentum_slots.len() != groups
        || variance_slots.len() != groups
        || output_slots.len() != groups.saturating_mul(3)
    {
        return Err(LibTpuError::whole_step_training_donation_error(
            fw_name,
            h_u32,
            0,
            0,
            format!(
                "Mismatched whole-step donation arity: params={}, m={}, v={}, outputs={}",
                groups,
                momentum_slots.len(),
                variance_slots.len(),
                output_slots.len()
            ),
        ));
    }
    let mut seen_inputs = std::collections::BTreeSet::new();
    let mut seen_outputs = std::collections::BTreeSet::new();
    let mut pairs = Vec::with_capacity(output_slots.len());
    let all_inputs = param_slots
        .iter()
        .chain(momentum_slots.iter())
        .chain(variance_slots.iter());
    for (idx, (&in_slot, &out_slot)) in all_inputs.zip(output_slots.iter()).enumerate() {
        let p_owner = param_slots.get(idx % groups).copied().unwrap_or(in_slot);
        if !seen_inputs.insert(in_slot) {
            return Err(LibTpuError::whole_step_training_donation_error(
                fw_name,
                h_u32,
                p_owner.0,
                in_slot.0,
                format!("Duplicate donated input parameter/state slot {}", in_slot.0),
            ));
        }
        if !seen_outputs.insert(out_slot) {
            return Err(LibTpuError::whole_step_training_donation_error(
                fw_name,
                h_u32,
                p_owner.0,
                in_slot.0,
                format!("Conflicting donated output alias target {}", out_slot.0),
            ));
        }
        pairs.push(BufferDonationPair::new(in_slot, out_slot, true));
    }
    Ok(WholeStepDonationPlan {
        schedule,
        hidden_dim,
        donation_pairs: pairs,
    })
}

/// Applies a fused whole-step `AdamW` update over `FP32` master weights and `BF16` gradients.
///
/// Emits IEEE-754 RNE `BF16` weights directly into `packed_bf16_out` without intermediate `1.5 GiB`
/// transient `BF16` copies (`MasterWeightPrecisionPolicy::Fp32MasterFusedCastIntoPack` or
/// `Bf16InPlaceWithKahanComp`).
///
/// # Arguments
///
/// * `policy` - [`MasterWeightPrecisionPolicy`] controlling `FP32` master vs. Kahan-compensated `BF16`.
/// * `hparams` - Validated [`FusedOptimizerHyperparams`].
/// * `master_param_f32` - Mutable `FP32` master parameter buffer.
/// * `kahan_comp_f32` - Mutable Kahan rounding compensation buffer (`len == master_param_f32.len()`).
/// * `grad_bf16_bits` - Raw 16-bit `BF16` gradient words (`len == master_param_f32.len()`).
/// * `exp_avg_f32` - Mutable `FP32` first-moment buffer.
/// * `exp_avg_sq_f32` - Mutable `FP32` second-moment buffer.
/// * `packed_bf16_out` - Destination 16-bit `BF16` panel weight buffer updated in place.
///
/// # Errors
///
/// Returns [`LibTpuError::AutodiffBackwardFusionError`] if slice lengths mismatch or hyperparameters are invalid.
#[allow(clippy::too_many_arguments)]
pub fn eval_fp32_master_fused_cast_adamw_step(
    policy: MasterWeightPrecisionPolicy,
    hparams: &FusedOptimizerHyperparams,
    master_param_f32: &mut [f32],
    kahan_comp_f32: &mut [f32],
    grad_bf16_bits: &[u16],
    exp_avg_f32: &mut [f32],
    exp_avg_sq_f32: &mut [f32],
    packed_bf16_out: &mut [u16],
) -> LibTpuResult<()> {
    let n = master_param_f32.len();
    if n == 0
        || kahan_comp_f32.len() != n
        || grad_bf16_bits.len() != n
        || exp_avg_f32.len() != n
        || exp_avg_sq_f32.len() != n
        || packed_bf16_out.len() != n
        || !hparams.lr.is_finite()
        || hparams.lr <= 0.0_f32
        || !(0.0_f32..1.0_f32).contains(&hparams.beta1)
        || !(0.0_f32..1.0_f32).contains(&hparams.beta2)
        || !hparams.eps.is_finite()
        || hparams.eps <= 0.0_f32
        || hparams.step == 0
    {
        return Err(LibTpuError::autodiff_backward_fusion_error(
            "FusedOptimizerStepPass",
            String::from("eval_fp32_master_fused_cast_adamw_step"),
            n,
            1,
            String::from("Invalid hyperparameters or mismatched FP32-master AdamW slice lengths"),
        ));
    }
    let step_i32 = i32::try_from(hparams.step).unwrap_or(i32::MAX);
    let bc1 = 1.0_f32 - hparams.beta1.powi(step_i32);
    let bc2 = 1.0_f32 - hparams.beta2.powi(step_i32);
    let wd_factor = hparams.lr.mul_add(-hparams.weight_decay, 1.0_f32);

    for (((((p, comp), &g_u16), m), v), out_bf16) in master_param_f32
        .iter_mut()
        .zip(kahan_comp_f32.iter_mut())
        .zip(grad_bf16_bits.iter())
        .zip(exp_avg_f32.iter_mut())
        .zip(exp_avg_sq_f32.iter_mut())
        .zip(packed_bf16_out.iter_mut())
    {
        let g = f32::from_bits(u32::from(g_u16) << 16);
        *m = hparams.beta1.mul_add(*m, (1.0_f32 - hparams.beta1) * g);
        *v = hparams.beta2.mul_add(*v, (1.0_f32 - hparams.beta2) * g * g);
        let delta = hparams.lr * ((*m) / bc1) / (((*v) / bc2).sqrt() + hparams.eps);
        match policy {
            MasterWeightPrecisionPolicy::Fp32MasterFusedCastIntoPack => {
                let next_p = (*p).mul_add(wd_factor, -delta);
                *p = next_p;
                *out_bf16 = f32_to_bf16_rne_bits(next_p);
            }
            MasterWeightPrecisionPolicy::Bf16InPlaceWithKahanComp => {
                let decayed = (*p) * wd_factor;
                let y = -delta - *comp;
                let exact = decayed + y;
                let bf16_bits = f32_to_bf16_rne_bits(exact);
                let quantized = f32::from_bits(u32::from(bf16_bits) << 16);
                *comp = (quantized - decayed) - y;
                *p = quantized;
                *out_bf16 = bf16_bits;
            }
        }
    }
    Ok(())
}

/// Converts an IEEE-754 `f32` value to round-to-nearest-even (`RNE`) `bf16` raw 16-bit representation.
///
/// # Arguments
///
/// * `val` - Input `f32` scalar.
#[inline]
fn f32_to_bf16_rne_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    if (bits & 0x7F80_0000) == 0x7F80_0000 && (bits & 0x007F_FFFF) != 0 {
        return u16::try_from((bits >> 16) | 0x0040).unwrap_or(0x7FC0);
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF_u32 + lsb);
    u16::try_from(rounded >> 16).unwrap_or(0)
}

/// Evaluates fused TensorFlow `ReluGrad`, dual `MatMul` backward, `CrossReplicaSum`, and `AdamW`.
///
/// Implements `WholeStepFusionScheduleKind::TfXlaJitCrossReplicaAdamW` by sharing register-resident
/// `dHidden` across `dSeeded = dHidden @ W1^T` and `dW1 = Seeded^T @ dHidden`.
///
/// # Arguments
///
/// * `hparams` - Validated [`FusedOptimizerHyperparams`].
/// * `seeded_act` - Forward MLP input activations `[num_tokens, hidden_dim]`.
/// * `pre_relu_hidden` - Pre-`ReLU` `seeded_act @ W1` tensor `[num_tokens, hidden_dim]`.
/// * `upstream_dy` - Upstream gradient wrt `ReLU` output `[num_tokens, hidden_dim]`.
/// * `replica_grad_scale` - Cross-replica gradient scale (`1.0 / num_replicas`, `> 0.0`).
/// * `w1_f32` - Mutable `FP32` weight matrix `[hidden_dim, hidden_dim]` updated in place.
/// * `w1_m` - Mutable `FP32` first-moment buffer `[hidden_dim, hidden_dim]`.
/// * `w1_v` - Mutable `FP32` second-moment buffer `[hidden_dim, hidden_dim]`.
/// * `num_tokens` - Per-replica token count (`>= 1`).
/// * `hidden_dim` - Model hidden dimension `H` (`>= 1`).
///
/// # Errors
///
/// Returns [`LibTpuError::AutodiffBackwardFusionError`] if dimensions are zero or slices are truncated.
#[allow(clippy::too_many_arguments)]
pub fn eval_tf_xla_jit_fused_relu_dual_grad_cross_replica_adamw(
    hparams: &FusedOptimizerHyperparams,
    seeded_act: &[f32],
    pre_relu_hidden: &[f32],
    upstream_dy: &[f32],
    replica_grad_scale: f32,
    w1_f32: &mut [f32],
    w1_m: &mut [f32],
    w1_v: &mut [f32],
    num_tokens: usize,
    hidden_dim: usize,
) -> LibTpuResult<Vec<f32>> {
    let act_len = num_tokens.saturating_mul(hidden_dim);
    let w_len = hidden_dim.saturating_mul(hidden_dim);
    if num_tokens == 0
        || hidden_dim == 0
        || !replica_grad_scale.is_finite()
        || replica_grad_scale <= 0.0_f32
        || seeded_act.len() < act_len
        || pre_relu_hidden.len() < act_len
        || upstream_dy.len() < act_len
        || w1_f32.len() != w_len
        || w1_m.len() != w_len
        || w1_v.len() != w_len
    {
        return Err(LibTpuError::autodiff_backward_fusion_error(
            "MegatronTpBackwardFusionPass",
            String::from("eval_tf_xla_jit_fused_relu_dual_grad_cross_replica_adamw"),
            hidden_dim,
            num_tokens,
            String::from("Invalid replica_grad_scale or truncated TF XLA_TPU_JIT MLP buffer"),
        ));
    }
    let mut d_seeded = vec![0.0_f32; act_len];
    let mut dw1 = vec![0.0_f32; w_len];
    let mut d_hidden_row = vec![0.0_f32; hidden_dim];

    for tok in 0..num_tokens {
        let off = tok * hidden_dim;
        let pre_row = pre_relu_hidden.get(off..off + hidden_dim).unwrap_or(&[]);
        let upstream_row = upstream_dy.get(off..off + hidden_dim).unwrap_or(&[]);
        for ((&pre_v, &dy_v), dh_slot) in pre_row
            .iter()
            .zip(upstream_row.iter())
            .zip(d_hidden_row.iter_mut())
        {
            *dh_slot = if pre_v > 0.0_f32 {
                dy_v * replica_grad_scale
            } else {
                0.0_f32
            };
        }
        let s_row = seeded_act.get(off..off + hidden_dim).unwrap_or(&[]);
        let grad_seeded_row = d_seeded.get_mut(off..off + hidden_dim).unwrap_or(&mut []);
        for ((i, &sv), ds_slot) in s_row.iter().enumerate().zip(grad_seeded_row.iter_mut()) {
            let w_off = i * hidden_dim;
            let w_row = w1_f32.get(w_off..w_off + hidden_dim).unwrap_or(&[]);
            let grad_weight_row = dw1.get_mut(w_off..w_off + hidden_dim).unwrap_or(&mut []);
            let mut acc_dx = 0.0_f32;
            for ((&dh, &wv), dw_slot) in d_hidden_row
                .iter()
                .zip(w_row.iter())
                .zip(grad_weight_row.iter_mut())
            {
                acc_dx = dh.mul_add(wv, acc_dx);
                *dw_slot = sv.mul_add(dh, *dw_slot);
            }
            *ds_slot = acc_dx;
        }
    }
    apply_fused_optimizer_step_in_place(hparams, w1_f32, w1_m, w1_v, &dw1)?;
    Ok(d_seeded)
}

/// Reduces `replica_slices` via a balanced pairwise binary tree (`(r0 + r1) + (r2 + r3)`).
///
/// # Arguments
///
/// * `replica_slices` - Non-empty slice of equal-length per-replica `f32` buffers.
///
/// # Errors
///
/// Returns [`LibTpuError::AutodiffBackwardFusionError`] if `replica_slices` is empty or lengths differ.
pub fn reduce_replicas_binary_tree_f32(replica_slices: &[&[f32]]) -> LibTpuResult<Vec<f32>> {
    let Some(&first) = replica_slices.first() else {
        return Err(LibTpuError::autodiff_backward_fusion_error(
            "MegatronTpBackwardFusionPass",
            String::from("reduce_replicas_binary_tree_f32"),
            0,
            0,
            String::from("replica_slices cannot be empty"),
        ));
    };
    let elem_len = first.len();
    if replica_slices.iter().any(|s| s.len() != elem_len) {
        return Err(LibTpuError::autodiff_backward_fusion_error(
            "MegatronTpBackwardFusionPass",
            String::from("reduce_replicas_binary_tree_f32"),
            elem_len,
            replica_slices.len(),
            String::from("Mismatched per-replica buffer lengths in binary-tree AllReduce"),
        ));
    }
    let mut level: Vec<Vec<f32>> = replica_slices.iter().map(|s| s.to_vec()).collect();
    while level.len() > 1 {
        let mut next_level = Vec::with_capacity(level.len().div_ceil(2));
        let mut iter = level.into_iter();
        while let Some(mut left) = iter.next() {
            if let Some(right) = iter.next() {
                for (l_val, &r_val) in left.iter_mut().zip(right.iter()) {
                    *l_val += r_val;
                }
            }
            next_level.push(left);
        }
        level = next_level;
    }
    Ok(level.into_iter().next().unwrap_or_default())
}

/// Graduates lowered `MegatronTpBackwardFusionPass` contractions onto ungated `MXU0..3` silicon.
///
/// Pairs `DualGemmBackwardKind` with `AsyncDmaSlot` peer-HBM ICI `AllReduce` rings when
/// `security_state` is `PreUngatedWarmSilicon` or `AuthenticatedBareMetal`.
///
/// # Arguments
///
/// * `security_state` - Active [`HibSiliconSecurityState`].
/// * `dual_gemm_kind` - Lowered [`DualGemmBackwardKind`] schedule.
/// * `hidden_dim` - Validated [`LlmHiddenDimension`].
/// * `ici_sync_flag_id` - Hardware `SyncFlag` index for overlapped peer-HBM ICI ring completion.
#[must_use]
pub const fn lower_megatron_tp_backward_silicon_vliw(
    security_state: HibSiliconSecurityState,
    dual_gemm_kind: DualGemmBackwardKind,
    hidden_dim: LlmHiddenDimension,
    ici_sync_flag_id: u32,
) -> MegatronBackwardSiliconVliwSchedule {
    let _ = hidden_dim;
    let silicon_mxu_active = !matches!(
        security_state,
        HibSiliconSecurityState::HypervisorGatedGuest
    );
    let active_mxu_count = if silicon_mxu_active { 4 } else { 0 };
    MegatronBackwardSiliconVliwSchedule {
        security_state,
        dual_gemm_kind,
        active_mxu_count,
        silicon_mxu_active,
        ici_ring_dma_slot: AsyncDmaSlot {
            dma_opcode: 3,
            src_space: 1,
            dst_space: 0,
            collective_op: 1,
            sync_flag_id: ici_sync_flag_id,
        },
    }
}

/// Computes `64 x 64` tiles of the rank-`B` weight-gradient outer product `dW = X^T @ dY`
/// in L1 cache and fuses the in-place `AdamW` parameter update (`Phase 3` §6.2).
///
/// Streams `[hidden_k, batch_m] @ [batch_m, hidden_n]` tiles directly into
/// `(master_w, exp_avg_m, exp_avg_sq_v, packed_bf16_out)` without ever allocating or writing the
/// `[hidden_k, hidden_n]` (`1.0 GiB` FP32) `dW` matrix to DRAM.
///
/// # Arguments
///
/// * `update_kind` - [`crate::types::FusedBackwardUpdateKind`] (`StreamingOuterProductIntoFp32MasterAdamW` or `StreamingOuterProductIntoBf16KahanAdamW`).
/// * `hparams` - Validated [`crate::types::AdamWHyperparamPacket`] step hyperparameters.
/// * `act_x` - Forward activation matrix `X` of shape `[batch_m, hidden_k]`.
/// * `grad_dy` - Upstream activation gradient `dY` of shape `[batch_m, hidden_n]`.
/// * `batch_m` - Token batch extent (`1..=64`).
/// * `hidden_k` - Input feature dimension `K` (`>= 1`).
/// * `hidden_n` - Output feature dimension `N` (`>= 1`).
/// * `master_w_f32` - Mutable `[hidden_k * hidden_n]` `FP32` master parameter buffer updated in place.
/// * `kahan_comp_f32` - Mutable `[hidden_k * hidden_n]` Kahan compensation buffer (used in `StreamingOuterProductIntoBf16KahanAdamW`).
/// * `exp_avg_f32` - Mutable `[hidden_k * hidden_n]` first-moment state `M`.
/// * `exp_avg_sq_f32` - Mutable `[hidden_k * hidden_n]` second-moment state `V`.
/// * `packed_bf16_out` - Mutable `[hidden_k * hidden_n]` RNE `BF16` parameter words updated in place.
///
/// # Errors
///
/// Returns [`LibTpuError::FusedBackwardAdamWTileError`] if `update_kind == SeparateGradAndAdamW`,
/// `batch_m == 0 || batch_m > 64`, `hidden_k == 0 || hidden_n == 0`, hyperparameters are non-positive,
/// or buffer lengths do not match `hidden_k * hidden_n`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn eval_fused_outer_product_into_adamw_in_place(
    update_kind: crate::types::FusedBackwardUpdateKind,
    hparams: &crate::types::AdamWHyperparamPacket,
    act_x: &[f32],
    grad_dy: &[f32],
    batch_m: usize,
    hidden_k: usize,
    hidden_n: usize,
    master_w_f32: &mut [f32],
    kahan_comp_f32: &mut [f32],
    exp_avg_f32: &mut [f32],
    exp_avg_sq_f32: &mut [f32],
    packed_bf16_out: &mut [u16],
) -> LibTpuResult<()> {
    let master_dtype = match update_kind {
        crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW => "f32",
        crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoBf16KahanAdamW => {
            "bf16_kahan"
        }
        crate::types::FusedBackwardUpdateKind::SeparateGradAndAdamW => {
            return Err(LibTpuError::fused_backward_adamw_tile_error(
                "SeparateGradAndAdamW",
                batch_m,
                hidden_k,
                hidden_n,
                "unfused",
                String::from(
                    "eval_fused_outer_product_into_adamw_in_place requires a streaming fused update kind",
                ),
            ));
        }
    };
    let w_elems = hidden_k.saturating_mul(hidden_n);
    if batch_m == 0
        || batch_m > 64
        || w_elems == 0
        || act_x.len() < batch_m.saturating_mul(hidden_k)
        || grad_dy.len() < batch_m.saturating_mul(hidden_n)
        || master_w_f32.len() != w_elems
        || kahan_comp_f32.len() != w_elems
        || exp_avg_f32.len() != w_elems
        || exp_avg_sq_f32.len() != w_elems
        || packed_bf16_out.len() != w_elems
        || !hparams.lr.is_finite()
        || hparams.lr <= 0.0_f32
        || hparams.b1_inv <= 0.0_f32
        || hparams.b2_inv <= 0.0_f32
        || hparams.eps <= 0.0_f32
    {
        return Err(LibTpuError::fused_backward_adamw_tile_error(
            "StreamingOuterProductIntoAdamW",
            batch_m,
            hidden_k,
            hidden_n,
            master_dtype,
            String::from(
                "Invalid batch_m (must be 1..=64), buffer geometry, or AdamWHyperparamPacket",
            ),
        ));
    }

    let one_minus_b1 = 1.0_f32 - hparams.beta1;
    let one_minus_b2 = 1.0_f32 - hparams.beta2;
    let wd_factor = hparams.lr.mul_add(-hparams.weight_decay, 1.0_f32);
    let mut dw_tile = [0.0_f32; 64 * 64];

    let mut i0 = 0_usize;
    while i0 < hidden_k {
        let ti = (hidden_k - i0).min(64);
        let mut j0 = 0_usize;
        while j0 < hidden_n {
            let tj = (hidden_n - j0).min(64);
            let tile_len = ti * tj;
            let tile_sub = dw_tile.get_mut(..tile_len).unwrap_or(&mut []);
            tile_sub.fill(0.0_f32);

            for b in 0..batch_m {
                let x_row = act_x
                    .get(b * hidden_k + i0..b * hidden_k + i0 + ti)
                    .unwrap_or(&[]);
                let dy_row = grad_dy
                    .get(b * hidden_n + j0..b * hidden_n + j0 + tj)
                    .unwrap_or(&[]);
                for (ri, &xv) in x_row.iter().enumerate() {
                    let dst_r = tile_sub.get_mut(ri * tj..(ri + 1) * tj).unwrap_or(&mut []);
                    for (d, &dyv) in dst_r.iter_mut().zip(dy_row.iter()) {
                        *d = xv.mul_add(dyv, *d);
                    }
                }
            }

            for ri in 0..ti {
                let row_base = (i0 + ri) * hidden_n + j0;
                let g_row = tile_sub.get(ri * tj..(ri + 1) * tj).unwrap_or(&[]);
                let w_row = master_w_f32
                    .get_mut(row_base..row_base + tj)
                    .unwrap_or(&mut []);
                let c_row = kahan_comp_f32
                    .get_mut(row_base..row_base + tj)
                    .unwrap_or(&mut []);
                let m_row = exp_avg_f32
                    .get_mut(row_base..row_base + tj)
                    .unwrap_or(&mut []);
                let v_row = exp_avg_sq_f32
                    .get_mut(row_base..row_base + tj)
                    .unwrap_or(&mut []);
                let bf_row = packed_bf16_out
                    .get_mut(row_base..row_base + tj)
                    .unwrap_or(&mut []);

                for (((((&g, p), comp), m_st), v_st), out_bf16) in g_row
                    .iter()
                    .zip(w_row.iter_mut())
                    .zip(c_row.iter_mut())
                    .zip(m_row.iter_mut())
                    .zip(v_row.iter_mut())
                    .zip(bf_row.iter_mut())
                {
                    *m_st = hparams.beta1.mul_add(*m_st, one_minus_b1 * g);
                    *v_st = hparams.beta2.mul_add(*v_st, one_minus_b2 * g * g);
                    let m_hat = (*m_st) * hparams.b1_inv;
                    let v_hat = (*v_st) * hparams.b2_inv;
                    let delta = hparams.lr * m_hat / (v_hat.sqrt() + hparams.eps);
                    if update_kind
                        == crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW
                    {
                        let next_p = (*p).mul_add(wd_factor, -delta);
                        *p = next_p;
                        *out_bf16 = f32_to_bf16_rne_bits(next_p);
                    } else {
                        let decayed = (*p) * wd_factor;
                        let y = -delta - *comp;
                        let exact = decayed + y;
                        let bf16_bits = f32_to_bf16_rne_bits(exact);
                        let quantized = f32::from_bits(u32::from(bf16_bits) << 16);
                        *comp = (quantized - decayed) - y;
                        *p = quantized;
                        *out_bf16 = bf16_bits;
                    }
                }
            }
            j0 += tj;
        }
        i0 += ti;
    }
    Ok(())
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for `SwiGluBackward`, `RMSNormBackward + Residual`, and all 6 [`FusedOptimizerKind`]s.

    use super::*;
    use crate::proto::{FrontendAttributes, HloComputationProto, HloInstructionProto};

    /// Verifies finite-difference analytical gradients for `SwiGluBackward` and `RMSNormBackward`,
    /// all 6 `FusedOptimizerKind` in-place kernels, and HLO pass error/happy branches.
    #[test]
    #[allow(clippy::too_many_lines, clippy::many_single_char_names)]
    fn test_megatron_tp_bwd_and_fused_optimizer_exhaustive() -> LibTpuResult<()> {
        // 1. `eval_fused_swiglu_backward_f32` error guards + finite-difference gradient check
        let x = [0.4_f32, -0.3, 0.7, -0.5, 0.2, 0.6, -0.8, 0.1];
        let w = [
            0.25_f32, -0.4, 0.5, 0.2, // h=0: [g0, g1, u0, u1]
            -0.3, 0.6, -0.2, 0.35, // h=1
            0.45, 0.1, 0.3, -0.5, // h=2
            -0.15, -0.25, 0.4, 0.15, // h=3
        ];
        assert!(eval_fused_swiglu_backward_f32(&x, &x, &x, &x, &w, 0, 4, 2).is_err());

        let mut gate_pre = [0.0_f32; 4];
        let mut up_pre = [0.0_f32; 4];
        for tok in 0..2 {
            for j in 0..2 {
                let mut g = 0.0_f32;
                let mut u = 0.0_f32;
                for h in 0..4 {
                    let xv = x.get(tok * 4 + h).copied().unwrap_or(0.0);
                    let w_g = w.get(h * 4 + j).copied().unwrap_or(0.0);
                    let w_u = w.get(h * 4 + 2 + j).copied().unwrap_or(0.0);
                    g = xv.mul_add(w_g, g);
                    u = xv.mul_add(w_u, u);
                }
                if let Some(gs) = gate_pre.get_mut(tok * 2 + j) {
                    *gs = g;
                }
                if let Some(us) = up_pre.get_mut(tok * 2 + j) {
                    *us = u;
                }
            }
        }
        let d_out = [0.8_f32, -0.5, 0.3, 1.1];
        let sw_grads = eval_fused_swiglu_backward_f32(&x, &gate_pre, &up_pre, &d_out, &w, 2, 4, 2)?;
        assert_eq!(sw_grads.dx.len(), 8);
        assert_eq!(sw_grads.dw_gate_up_concat.len(), 16);

        // Finite-difference check on `x`
        let h_eps = 1.0e-3_f32;
        let eval_loss = |x_arr: &[f32; 8]| -> f32 {
            let mut loss = 0.0_f32;
            for tok in 0..2 {
                for j in 0..2 {
                    let mut g = 0.0_f32;
                    let mut u = 0.0_f32;
                    for h in 0..4 {
                        let xv = x_arr.get(tok * 4 + h).copied().unwrap_or(0.0);
                        let w_g = w.get(h * 4 + j).copied().unwrap_or(0.0);
                        let w_u = w.get(h * 4 + 2 + j).copied().unwrap_or(0.0);
                        g = xv.mul_add(w_g, g);
                        u = xv.mul_add(w_u, u);
                    }
                    let silu = g / (1.0 + (-g).exp());
                    let dov = d_out.get(tok * 2 + j).copied().unwrap_or(0.0);
                    loss = (silu * u).mul_add(dov, loss);
                }
            }
            loss
        };
        for (idx, &dx_val) in sw_grads.dx.iter().enumerate() {
            let mut xp = x;
            let mut xm = x;
            if let Some(s) = xp.get_mut(idx) {
                *s += h_eps;
            }
            if let Some(s) = xm.get_mut(idx) {
                *s -= h_eps;
            }
            let num_g = (eval_loss(&xp) - eval_loss(&xm)) / (2.0 * h_eps);
            assert!((dx_val - num_g).abs() <= 2.5e-4);
        }

        // 2. `eval_fused_rmsnorm_backward_residual_f32` error guards + finite-difference check
        let rms_w = [1.2_f32, 0.8, 1.5, 0.9];
        let d_norm = [0.5_f32, -0.2, 0.7, -0.4, -0.3, 0.9, 0.1, -0.6];
        let d_res = [0.1_f32, 0.2, -0.1, 0.3, 0.4, -0.2, 0.05, 0.15];
        assert!(
            eval_fused_rmsnorm_backward_residual_f32(&x, &rms_w, &d_norm, &d_res, 0.0, 2, 4)
                .is_err()
        );
        let rms_grads =
            eval_fused_rmsnorm_backward_residual_f32(&x, &rms_w, &d_norm, &d_res, 1.0e-5, 2, 4)?;
        let eval_rms_loss = |x_arr: &[f32; 8]| -> f32 {
            let mut loss = 0.0_f32;
            for tok in 0..2 {
                let mut sq = 0.0_f32;
                for h in 0..4 {
                    let xv = x_arr.get(tok * 4 + h).copied().unwrap_or(0.0);
                    sq = xv.mul_add(xv, sq);
                }
                let inv = 1.0_f32 / sq.mul_add(0.25, 1.0e-5).sqrt();
                for (h, &rw) in rms_w.iter().enumerate() {
                    let idx = tok * 4 + h;
                    let xv = x_arr.get(idx).copied().unwrap_or(0.0);
                    let dnv = d_norm.get(idx).copied().unwrap_or(0.0);
                    let drv = d_res.get(idx).copied().unwrap_or(0.0);
                    loss += xv.mul_add(drv, xv * inv * rw * dnv);
                }
            }
            loss
        };
        for (idx, &dx_val) in rms_grads.dx_with_residual.iter().enumerate() {
            let mut xp = x;
            let mut xm = x;
            if let Some(s) = xp.get_mut(idx) {
                *s += h_eps;
            }
            if let Some(s) = xm.get_mut(idx) {
                *s -= h_eps;
            }
            let num_g = (eval_rms_loss(&xp) - eval_rms_loss(&xm)) / (2.0 * h_eps);
            assert!((dx_val - num_g).abs() <= 2.5e-4);
        }

        // 3. `apply_fused_optimizer_step_in_place` across all 6 `FusedOptimizerKind` variants + error guard
        let bad_hp = FusedOptimizerHyperparams {
            kind: FusedOptimizerKind::AdamW,
            lr: 0.0,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1.0e-8,
            weight_decay: 0.01,
            step: 1,
        };
        assert!(
            apply_fused_optimizer_step_in_place(
                &bad_hp,
                &mut [1.0],
                &mut [0.0],
                &mut [0.0],
                &[0.1]
            )
            .is_err()
        );
        for kind in [
            FusedOptimizerKind::SgdMomentum,
            FusedOptimizerKind::Adagrad,
            FusedOptimizerKind::Adam,
            FusedOptimizerKind::AdamW,
            FusedOptimizerKind::Lion,
            FusedOptimizerKind::Adafactor,
        ] {
            let hp = FusedOptimizerHyperparams {
                kind,
                lr: 1.0e-2,
                beta1: 0.9,
                beta2: 0.99,
                eps: 1.0e-8,
                weight_decay: 0.01,
                step: 1,
            };
            let mut p = [1.0_f32, -1.0, 0.5];
            let mut m = [0.0_f32; 3];
            let mut v = [0.0_f32; 3];
            let g = [0.25_f32, -0.4, 0.0];
            apply_fused_optimizer_step_in_place(&hp, &mut p, &mut m, &mut v, &g)?;
            assert!(p.first().copied().unwrap_or(1.0_f32) < 1.0_f32);
        }

        // 4. `MegatronTpBackwardFusionPass` & `FusedOptimizerStepPass` HLO runs (happy + error branches)
        let mut bwd_fa = FrontendAttributes::default();
        bwd_fa.map.insert(
            String::from("megatron_bwd_hidden_dim"),
            String::from("8192"),
        );
        bwd_fa
            .map
            .insert(String::from("optimizer_param_dim"), String::from("8192"));
        let mut hlo = HloModuleProto {
            name: String::from("megatron_bwd_opt"),
            computations: vec![HloComputationProto {
                name: String::from("train_step"),
                instructions: vec![
                    HloInstructionProto {
                        id: 1,
                        opcode: String::from("parameter"),
                        frontend_attributes: Some(bwd_fa),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 2,
                        opcode: String::from("parameter"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 3,
                        opcode: String::from("parameter"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 4,
                        opcode: String::from("parameter"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 5,
                        opcode: String::from("logistic"),
                        operand_ids: vec![1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 6,
                        opcode: String::from("rsqrt"),
                        operand_ids: vec![1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 7,
                        opcode: String::from("dot"),
                        operand_ids: vec![5, 2],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 8,
                        opcode: String::from("add"),
                        operand_ids: vec![6, 3],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 9,
                        opcode: String::from("subtract"),
                        operand_ids: vec![1, 4],
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            }],
            ..HloModuleProto::default()
        };
        let bwd_rep = MegatronTpBackwardFusionPass.run_on_hlo_module(&mut hlo)?;
        assert_eq!(bwd_rep.fused_swiglu_bwd_blocks, 1);
        assert_eq!(bwd_rep.fused_rmsnorm_bwd_blocks, 1);
        let opt_rep =
            FusedOptimizerStepPass.run_on_hlo_module(&mut hlo, FusedOptimizerKind::AdamW)?;
        assert_eq!(opt_rep.fused_parameter_groups, 1);
        assert_eq!(opt_rep.donation_pairs.len(), 3);

        let mut bad_bwd_fa = FrontendAttributes::default();
        bad_bwd_fa
            .map
            .insert(String::from("megatron_bwd_hidden_dim"), String::from("100"));
        let mut bad_bwd_hlo = HloModuleProto {
            name: String::from("bad_bwd"),
            computations: vec![HloComputationProto {
                name: String::from("main"),
                instructions: vec![HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    frontend_attributes: Some(bad_bwd_fa),
                    ..HloInstructionProto::default()
                }],
                ..HloComputationProto::default()
            }],
            ..HloModuleProto::default()
        };
        assert!(matches!(
            MegatronTpBackwardFusionPass.run_on_hlo_module(&mut bad_bwd_hlo),
            Err(LibTpuError::AutodiffBackwardFusionError(_))
        ));

        let mut bad_opt_fa = FrontendAttributes::default();
        bad_opt_fa
            .map
            .insert(String::from("optimizer_param_dim"), String::from("0"));
        let mut bad_opt_hlo = HloModuleProto {
            name: String::from("bad_opt"),
            computations: vec![HloComputationProto {
                name: String::from("main"),
                instructions: vec![HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    frontend_attributes: Some(bad_opt_fa),
                    ..HloInstructionProto::default()
                }],
                ..HloComputationProto::default()
            }],
            ..HloModuleProto::default()
        };
        assert!(matches!(
            FusedOptimizerStepPass.run_on_hlo_module(&mut bad_opt_hlo, FusedOptimizerKind::Lion),
            Err(LibTpuError::AutodiffBackwardFusionError(_))
        ));

        // Exhaustively cover remaining parameter/slice validation guards and HLO pass branches
        assert!(
            eval_fused_swiglu_backward_f32(
                &[1.0; 4], &[1.0; 4], &[1.0; 4], &[1.0; 4], &[1.0; 16], 2, 0, 2
            )
            .is_err()
        );
        assert!(
            eval_fused_swiglu_backward_f32(
                &[1.0; 4], &[1.0; 4], &[1.0; 4], &[1.0; 4], &[1.0; 16], 2, 2, 0
            )
            .is_err()
        );
        assert!(
            eval_fused_swiglu_backward_f32(
                &[1.0; 1], &[1.0; 4], &[1.0; 4], &[1.0; 4], &[1.0; 16], 2, 2, 2
            )
            .is_err()
        );
        assert!(
            eval_fused_swiglu_backward_f32(
                &[1.0; 4], &[1.0; 1], &[1.0; 4], &[1.0; 4], &[1.0; 16], 2, 2, 2
            )
            .is_err()
        );
        assert!(
            eval_fused_swiglu_backward_f32(
                &[1.0; 4], &[1.0; 4], &[1.0; 1], &[1.0; 4], &[1.0; 16], 2, 2, 2
            )
            .is_err()
        );
        assert!(
            eval_fused_swiglu_backward_f32(
                &[1.0; 4], &[1.0; 4], &[1.0; 4], &[1.0; 1], &[1.0; 16], 2, 2, 2
            )
            .is_err()
        );
        assert!(
            eval_fused_swiglu_backward_f32(
                &[1.0; 4], &[1.0; 4], &[1.0; 4], &[1.0; 4], &[1.0; 1], 2, 2, 2
            )
            .is_err()
        );

        assert!(
            eval_fused_rmsnorm_backward_residual_f32(
                &[],
                &[1.0; 2],
                &[1.0; 4],
                &[1.0; 4],
                1e-5,
                0,
                2
            )
            .is_err()
        );
        assert!(
            eval_fused_rmsnorm_backward_residual_f32(
                &[1.0; 4],
                &[],
                &[1.0; 4],
                &[1.0; 4],
                1e-5,
                2,
                0
            )
            .is_err()
        );
        assert!(
            eval_fused_rmsnorm_backward_residual_f32(
                &[1.0; 4],
                &[1.0; 2],
                &[1.0; 4],
                &[1.0; 4],
                f32::NAN,
                2,
                2
            )
            .is_err()
        );
        assert!(
            eval_fused_rmsnorm_backward_residual_f32(
                &[1.0; 1], &[1.0; 2], &[1.0; 4], &[1.0; 4], 1e-5, 2, 2
            )
            .is_err()
        );
        assert!(
            eval_fused_rmsnorm_backward_residual_f32(
                &[1.0; 4], &[1.0; 1], &[1.0; 4], &[1.0; 4], 1e-5, 2, 2
            )
            .is_err()
        );
        assert!(
            eval_fused_rmsnorm_backward_residual_f32(
                &[1.0; 4], &[1.0; 2], &[1.0; 1], &[1.0; 4], 1e-5, 2, 2
            )
            .is_err()
        );
        assert!(
            eval_fused_rmsnorm_backward_residual_f32(
                &[1.0; 4], &[1.0; 2], &[1.0; 4], &[1.0; 1], 1e-5, 2, 2
            )
            .is_err()
        );

        let base_hp = FusedOptimizerHyperparams {
            kind: FusedOptimizerKind::AdamW,
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            step: 1,
        };
        assert!(
            apply_fused_optimizer_step_in_place(&base_hp, &mut [], &mut [], &mut [], &[]).is_err()
        );
        assert!(
            apply_fused_optimizer_step_in_place(
                &base_hp,
                &mut [1.0; 2],
                &mut [0.0; 1],
                &mut [0.0; 2],
                &[0.1; 2]
            )
            .is_err()
        );
        assert!(
            apply_fused_optimizer_step_in_place(
                &base_hp,
                &mut [1.0; 2],
                &mut [0.0; 2],
                &mut [0.0; 1],
                &[0.1; 2]
            )
            .is_err()
        );
        assert!(
            apply_fused_optimizer_step_in_place(
                &base_hp,
                &mut [1.0; 2],
                &mut [0.0; 2],
                &mut [0.0; 2],
                &[0.1; 1]
            )
            .is_err()
        );
        for bad_hp in [
            FusedOptimizerHyperparams {
                lr: f32::NAN,
                ..base_hp
            },
            FusedOptimizerHyperparams { lr: 0.0, ..base_hp },
            FusedOptimizerHyperparams {
                beta1: 1.0,
                ..base_hp
            },
            FusedOptimizerHyperparams {
                beta2: 1.0,
                ..base_hp
            },
            FusedOptimizerHyperparams {
                eps: f32::NAN,
                ..base_hp
            },
            FusedOptimizerHyperparams {
                eps: 0.0,
                ..base_hp
            },
            FusedOptimizerHyperparams {
                weight_decay: f32::NAN,
                ..base_hp
            },
            FusedOptimizerHyperparams {
                weight_decay: -0.1,
                ..base_hp
            },
            FusedOptimizerHyperparams { step: 0, ..base_hp },
        ] {
            assert!(
                apply_fused_optimizer_step_in_place(
                    &bad_hp,
                    &mut [1.0; 2],
                    &mut [0.0; 2],
                    &mut [0.0; 2],
                    &[0.1; 2],
                )
                .is_err()
            );
        }

        let mut tuple_opt_hlo = HloModuleProto {
            name: String::from("tuple_opt"),
            computations: vec![
                HloComputationProto {
                    name: String::from("non_matching"),
                    instructions: vec![HloInstructionProto {
                        id: 1,
                        opcode: String::from("parameter"),
                        ..HloInstructionProto::default()
                    }],
                    ..HloComputationProto::default()
                },
                HloComputationProto {
                    name: String::from("four_params_no_opt"),
                    instructions: vec![
                        HloInstructionProto {
                            id: 1,
                            opcode: String::from("parameter"),
                            ..HloInstructionProto::default()
                        },
                        HloInstructionProto {
                            id: 2,
                            opcode: String::from("parameter"),
                            ..HloInstructionProto::default()
                        },
                        HloInstructionProto {
                            id: 3,
                            opcode: String::from("parameter"),
                            ..HloInstructionProto::default()
                        },
                        HloInstructionProto {
                            id: 4,
                            opcode: String::from("parameter"),
                            ..HloInstructionProto::default()
                        },
                        HloInstructionProto {
                            id: 5,
                            opcode: String::from("add"),
                            operand_ids: vec![1, 2],
                            ..HloInstructionProto::default()
                        },
                    ],
                    ..HloComputationProto::default()
                },
                HloComputationProto {
                    name: String::from("tuple_step"),
                    instructions: vec![
                        HloInstructionProto {
                            id: 1,
                            opcode: String::from("parameter"),
                            ..HloInstructionProto::default()
                        },
                        HloInstructionProto {
                            id: 2,
                            opcode: String::from("parameter"),
                            ..HloInstructionProto::default()
                        },
                        HloInstructionProto {
                            id: 3,
                            opcode: String::from("parameter"),
                            ..HloInstructionProto::default()
                        },
                        HloInstructionProto {
                            id: 4,
                            opcode: String::from("parameter"),
                            ..HloInstructionProto::default()
                        },
                        HloInstructionProto {
                            id: 5,
                            opcode: String::from("sign"),
                            operand_ids: vec![4],
                            ..HloInstructionProto::default()
                        },
                        HloInstructionProto {
                            id: 6,
                            opcode: String::from("tuple"),
                            operand_ids: vec![1, 2, 3],
                            ..HloInstructionProto::default()
                        },
                    ],
                    ..HloComputationProto::default()
                },
            ],
            ..HloModuleProto::default()
        };
        let tup_rep = FusedOptimizerStepPass
            .run_on_hlo_module(&mut tuple_opt_hlo, FusedOptimizerKind::Lion)?;
        assert_eq!(tup_rep.fused_parameter_groups, 1);

        // Exercise HLO `1/(1+exp(-x))` SiLU + TensorFlow `ReluGrad` `compare -> select -> dot`
        let mut tf_silu_hlo = HloModuleProto {
            name: String::from("tf_relu_and_decomp_silu"),
            computations: vec![
                HloComputationProto {
                    name: String::from("decomp_silu"),
                    instructions: vec![
                        HloInstructionProto {
                            id: 1,
                            opcode: String::from("exponential"),
                            ..HloInstructionProto::default()
                        },
                        HloInstructionProto {
                            id: 2,
                            opcode: String::from("divide"),
                            operand_ids: vec![1],
                            ..HloInstructionProto::default()
                        },
                        HloInstructionProto {
                            id: 3,
                            opcode: String::from("multiply"),
                            operand_ids: vec![2],
                            ..HloInstructionProto::default()
                        },
                        HloInstructionProto {
                            id: 4,
                            opcode: String::from("dot"),
                            operand_ids: vec![3],
                            ..HloInstructionProto::default()
                        },
                    ],
                    ..HloComputationProto::default()
                },
                HloComputationProto {
                    name: String::from("tf_relu_grad"),
                    instructions: vec![
                        HloInstructionProto {
                            id: 10,
                            opcode: String::from("compare"),
                            ..HloInstructionProto::default()
                        },
                        HloInstructionProto {
                            id: 11,
                            opcode: String::from("select"),
                            operand_ids: vec![10],
                            ..HloInstructionProto::default()
                        },
                        HloInstructionProto {
                            id: 12,
                            opcode: String::from("dot"),
                            operand_ids: vec![11],
                            ..HloInstructionProto::default()
                        },
                    ],
                    ..HloComputationProto::default()
                },
            ],
            ..HloModuleProto::default()
        };
        let tf_rep = MegatronTpBackwardFusionPass.run_on_hlo_module(&mut tf_silu_hlo)?;
        assert_eq!(tf_rep.fused_swiglu_bwd_blocks, 1);
        assert_eq!(tf_rep.fused_tf_relu_dual_grad_blocks, 1);

        // Exercise `analyze_framework_backward_bundles` across JAX/TorchDynamo/TF + AdamW donation pairs
        let mk_b = |opcode: crate::compiler::opcode::TpuOpCode| {
            crate::compiler::opcode::TpuInstructionBundle {
                opcode,
                operand_slots: Vec::new(),
                output_slot: 0,
                pc_offset: 0,
                sync_flag_id: 0,
                attrs: crate::compiler::opcode::InstructionAttrs::default(),
            }
        };
        let fw_bundles = vec![
            mk_b(crate::compiler::opcode::TpuOpCode::ExpF32),
            mk_b(crate::compiler::opcode::TpuOpCode::DivF32),
            mk_b(crate::compiler::opcode::TpuOpCode::CompareGt),
            mk_b(crate::compiler::opcode::TpuOpCode::Select),
            mk_b(crate::compiler::opcode::TpuOpCode::Rsqrt),
            mk_b(crate::compiler::opcode::TpuOpCode::DotGeneralF32),
            mk_b(crate::compiler::opcode::TpuOpCode::AddF32),
            mk_b(crate::compiler::opcode::TpuOpCode::Sqrt),
            mk_b(crate::compiler::opcode::TpuOpCode::SubF32),
        ];
        let small_sh =
            crate::types::Shape::new(crate::types::ElementType::F32, vec![4], None, None)?;
        let weight_sh =
            crate::types::Shape::new(crate::types::ElementType::F32, vec![256, 256], None, None)?;
        let (fw_bwd_rep, opt_fw) = MegatronTpBackwardFusionPass.analyze_framework_backward_bundles(
            &fw_bundles,
            &[
                small_sh,
                weight_sh.clone(),
                weight_sh.clone(),
                weight_sh.clone(),
            ],
            &[weight_sh.clone(), weight_sh.clone(), weight_sh.clone()],
        );
        assert_eq!(fw_bwd_rep.fused_swiglu_bwd_blocks, 1);
        assert_eq!(fw_bwd_rep.fused_tf_relu_dual_grad_blocks, 1);
        assert_eq!(fw_bwd_rep.fused_rmsnorm_bwd_blocks, 1);
        assert_eq!(opt_fw.fused_parameter_groups, 1);
        assert_eq!(opt_fw.donation_pairs.len(), 3);

        let (_, single_pair_opt) = MegatronTpBackwardFusionPass.analyze_framework_backward_bundles(
            &[
                mk_b(crate::compiler::opcode::TpuOpCode::Logistic),
                mk_b(crate::compiler::opcode::TpuOpCode::DotGeneralF32),
                mk_b(crate::compiler::opcode::TpuOpCode::Sqrt),
                mk_b(crate::compiler::opcode::TpuOpCode::SubF32),
            ],
            std::slice::from_ref(&weight_sh),
            &[
                weight_sh.clone(),
                crate::types::Shape::new(crate::types::ElementType::F32, vec![2], None, None)?,
                crate::types::Shape::new(crate::types::ElementType::F32, vec![2], None, None)?,
            ],
        );
        assert_eq!(single_pair_opt.fused_parameter_groups, 1);
        assert_eq!(single_pair_opt.donation_pairs.len(), 1);
        Ok(())
    }

    /// Exercises remaining guard combinations in `run_on_hlo_module` and `analyze_framework_backward_bundles`.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_megatron_tp_bwd_select_rsqrt_and_donation_guard_branches() -> LibTpuResult<()> {
        let mut hlo = HloModuleProto {
            name: String::from("select_before_max"),
            computations: vec![HloComputationProto {
                name: String::from("main"),
                instructions: vec![
                    HloInstructionProto {
                        id: 1,
                        opcode: String::from("select"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 2,
                        opcode: String::from("maximum"),
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            }],
            ..HloModuleProto::default()
        };
        let hlo_rep = MegatronTpBackwardFusionPass.run_on_hlo_module(&mut hlo)?;
        assert_eq!(hlo_rep.fused_tf_relu_dual_grad_blocks, 0);

        let mk_b = |opcode: crate::compiler::opcode::TpuOpCode| {
            crate::compiler::opcode::TpuInstructionBundle {
                opcode,
                operand_slots: Vec::new(),
                output_slot: 0,
                pc_offset: 0,
                sync_flag_id: 0,
                attrs: crate::compiler::opcode::InstructionAttrs::default(),
            }
        };
        let (rep_a, opt_a) = MegatronTpBackwardFusionPass.analyze_framework_backward_bundles(
            &[
                mk_b(crate::compiler::opcode::TpuOpCode::Select),
                mk_b(crate::compiler::opcode::TpuOpCode::AddF32),
                mk_b(crate::compiler::opcode::TpuOpCode::DotGeneralF32),
                mk_b(crate::compiler::opcode::TpuOpCode::ExpF32),
                mk_b(crate::compiler::opcode::TpuOpCode::DotGeneralF32),
                mk_b(crate::compiler::opcode::TpuOpCode::MulF32),
            ],
            &[],
            &[],
        );
        assert_eq!(rep_a.fused_swiglu_bwd_blocks, 0);
        assert_eq!(rep_a.fused_tf_relu_dual_grad_blocks, 0);
        assert_eq!(opt_a.fused_parameter_groups, 0);

        let (rep_b, opt_b) = MegatronTpBackwardFusionPass.analyze_framework_backward_bundles(
            &[
                mk_b(crate::compiler::opcode::TpuOpCode::Rsqrt),
                mk_b(crate::compiler::opcode::TpuOpCode::AddF32),
            ],
            &[],
            &[],
        );
        assert_eq!(rep_b.fused_rmsnorm_bwd_blocks, 0);
        assert_eq!(opt_b.fused_parameter_groups, 0);

        let small_sh =
            crate::types::Shape::new(crate::types::ElementType::F32, vec![4], None, None)?;
        let weight_sh =
            crate::types::Shape::new(crate::types::ElementType::F32, vec![256, 256], None, None)?;
        let rsqrt_sub = [
            mk_b(crate::compiler::opcode::TpuOpCode::Rsqrt),
            mk_b(crate::compiler::opcode::TpuOpCode::SubF32),
        ];
        let (_, opt_short_out) = MegatronTpBackwardFusionPass.analyze_framework_backward_bundles(
            &rsqrt_sub,
            std::slice::from_ref(&weight_sh),
            std::slice::from_ref(&weight_sh),
        );
        assert_eq!(opt_short_out.fused_parameter_groups, 0);

        let (_, opt_no_match) = MegatronTpBackwardFusionPass.analyze_framework_backward_bundles(
            &rsqrt_sub,
            std::slice::from_ref(&weight_sh),
            &[small_sh.clone(), small_sh.clone(), small_sh],
        );
        assert_eq!(opt_no_match.fused_parameter_groups, 0);
        assert_eq!(opt_no_match.donation_pairs.len(), 0);

        // Whole-step donation planning across all 3 frameworks + alias conflict branches
        let h_dim = LlmHiddenDimension::new(4096)?;
        for sched in [
            WholeStepFusionScheduleKind::JaxShardMapValueAndGradAdamW,
            WholeStepFusionScheduleKind::TorchDynamoAotAutogradAdamW,
            WholeStepFusionScheduleKind::TfXlaJitCrossReplicaAdamW,
        ] {
            let plan = plan_whole_step_training_donations(
                sched,
                h_dim,
                &[ParameterSlotIndex(0), ParameterSlotIndex(1)],
                &[ParameterSlotIndex(2), ParameterSlotIndex(3)],
                &[ParameterSlotIndex(4), ParameterSlotIndex(5)],
                &[
                    OutputSlotIndex(1),
                    OutputSlotIndex(2),
                    OutputSlotIndex(3),
                    OutputSlotIndex(4),
                    OutputSlotIndex(5),
                    OutputSlotIndex(6),
                ],
            )?;
            assert_eq!(plan.schedule, sched);
            assert_eq!(plan.donation_pairs.len(), 6);
        }
        assert!(matches!(
            plan_whole_step_training_donations(
                WholeStepFusionScheduleKind::JaxShardMapValueAndGradAdamW,
                h_dim,
                &[],
                &[],
                &[],
                &[],
            ),
            Err(LibTpuError::WholeStepTrainingDonationError(_))
        ));
        assert!(matches!(
            plan_whole_step_training_donations(
                WholeStepFusionScheduleKind::TorchDynamoAotAutogradAdamW,
                h_dim,
                &[ParameterSlotIndex(0)],
                &[ParameterSlotIndex(1)],
                &[ParameterSlotIndex(1)],
                &[OutputSlotIndex(0), OutputSlotIndex(1), OutputSlotIndex(2)],
            ),
            Err(LibTpuError::WholeStepTrainingDonationError(_))
        ));
        assert!(matches!(
            plan_whole_step_training_donations(
                WholeStepFusionScheduleKind::TfXlaJitCrossReplicaAdamW,
                h_dim,
                &[ParameterSlotIndex(0)],
                &[ParameterSlotIndex(1)],
                &[ParameterSlotIndex(2)],
                &[OutputSlotIndex(0), OutputSlotIndex(0), OutputSlotIndex(1)],
            ),
            Err(LibTpuError::WholeStepTrainingDonationError(_))
        ));
        for (m_slots, v_slots, o_slots) in [
            (
                &[] as &[ParameterSlotIndex],
                &[ParameterSlotIndex(2)] as &[ParameterSlotIndex],
                &[OutputSlotIndex(0), OutputSlotIndex(1), OutputSlotIndex(2)]
                    as &[OutputSlotIndex],
            ),
            (
                &[ParameterSlotIndex(1)],
                &[],
                &[OutputSlotIndex(0), OutputSlotIndex(1), OutputSlotIndex(2)],
            ),
            (
                &[ParameterSlotIndex(1)],
                &[ParameterSlotIndex(2)],
                &[OutputSlotIndex(0), OutputSlotIndex(1)],
            ),
        ] {
            assert!(matches!(
                plan_whole_step_training_donations(
                    WholeStepFusionScheduleKind::JaxShardMapValueAndGradAdamW,
                    h_dim,
                    &[ParameterSlotIndex(0)],
                    m_slots,
                    v_slots,
                    o_slots,
                ),
                Err(LibTpuError::WholeStepTrainingDonationError(_))
            ));
        }

        // MasterWeightPrecisionPolicy fused FP32-master -> BF16 RNE & Kahan compensation
        let adamw_hp = FusedOptimizerHyperparams {
            kind: FusedOptimizerKind::AdamW,
            lr: 1.0e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1.0e-8,
            weight_decay: 1.0e-2,
            step: 1,
        };
        let mut master_p = [1.0_f32, -0.5, 0.25, -0.125];
        let mut kahan_c = [0.0_f32; 4];
        let grad_bf16 = [
            0x3DCC_CCCD_u32 >> 16,
            0xBE4C_CCCD_u32 >> 16,
            0x3E80_0000_u32 >> 16,
            0,
        ];
        let grad_bf16_u16: Vec<u16> = grad_bf16
            .iter()
            .map(|&w| u16::try_from(w).unwrap_or(0))
            .collect();
        let mut exp_m = [0.0_f32; 4];
        let mut exp_v = [0.0_f32; 4];
        let mut packed_bf16 = [0_u16; 4];
        eval_fp32_master_fused_cast_adamw_step(
            MasterWeightPrecisionPolicy::Fp32MasterFusedCastIntoPack,
            &adamw_hp,
            &mut master_p,
            &mut kahan_c,
            &grad_bf16_u16,
            &mut exp_m,
            &mut exp_v,
            &mut packed_bf16,
        )?;
        assert_ne!(packed_bf16[0], 0);
        eval_fp32_master_fused_cast_adamw_step(
            MasterWeightPrecisionPolicy::Bf16InPlaceWithKahanComp,
            &adamw_hp,
            &mut master_p,
            &mut kahan_c,
            &grad_bf16_u16,
            &mut exp_m,
            &mut exp_v,
            &mut packed_bf16,
        )?;
        assert!(
            eval_fp32_master_fused_cast_adamw_step(
                MasterWeightPrecisionPolicy::Fp32MasterFusedCastIntoPack,
                &adamw_hp,
                &mut [],
                &mut [],
                &[],
                &mut [],
                &mut [],
                &mut [],
            )
            .is_err()
        );
        assert_eq!(f32_to_bf16_rne_bits(f32::INFINITY), 0x7F80);
        assert_eq!(f32_to_bf16_rne_bits(f32::NAN) & 0x7FC0, 0x7FC0);
        assert!(
            eval_fp32_master_fused_cast_adamw_step(
                MasterWeightPrecisionPolicy::Fp32MasterFusedCastIntoPack,
                &adamw_hp,
                &mut master_p,
                &mut [0.0_f32; 2],
                &grad_bf16_u16,
                &mut exp_m,
                &mut exp_v,
                &mut packed_bf16,
            )
            .is_err()
        );
        assert!(
            eval_fp32_master_fused_cast_adamw_step(
                MasterWeightPrecisionPolicy::Fp32MasterFusedCastIntoPack,
                &adamw_hp,
                &mut master_p,
                &mut kahan_c,
                &[0_u16; 2],
                &mut exp_m,
                &mut exp_v,
                &mut packed_bf16,
            )
            .is_err()
        );
        assert!(
            eval_fp32_master_fused_cast_adamw_step(
                MasterWeightPrecisionPolicy::Fp32MasterFusedCastIntoPack,
                &adamw_hp,
                &mut master_p,
                &mut kahan_c,
                &grad_bf16_u16,
                &mut [0.0_f32; 2],
                &mut exp_v,
                &mut packed_bf16,
            )
            .is_err()
        );
        assert!(
            eval_fp32_master_fused_cast_adamw_step(
                MasterWeightPrecisionPolicy::Fp32MasterFusedCastIntoPack,
                &adamw_hp,
                &mut master_p,
                &mut kahan_c,
                &grad_bf16_u16,
                &mut exp_m,
                &mut [0.0_f32; 2],
                &mut packed_bf16,
            )
            .is_err()
        );
        assert!(
            eval_fp32_master_fused_cast_adamw_step(
                MasterWeightPrecisionPolicy::Fp32MasterFusedCastIntoPack,
                &adamw_hp,
                &mut master_p,
                &mut kahan_c,
                &grad_bf16_u16,
                &mut exp_m,
                &mut exp_v,
                &mut [0_u16; 2],
            )
            .is_err()
        );
        for bad_hp in [
            FusedOptimizerHyperparams {
                lr: f32::NAN,
                ..adamw_hp
            },
            FusedOptimizerHyperparams {
                lr: 0.0,
                ..adamw_hp
            },
            FusedOptimizerHyperparams {
                beta1: 1.0,
                ..adamw_hp
            },
            FusedOptimizerHyperparams {
                beta2: -0.1,
                ..adamw_hp
            },
            FusedOptimizerHyperparams {
                eps: f32::INFINITY,
                ..adamw_hp
            },
            FusedOptimizerHyperparams {
                eps: 0.0,
                ..adamw_hp
            },
            FusedOptimizerHyperparams {
                step: 0,
                ..adamw_hp
            },
        ] {
            assert!(
                eval_fp32_master_fused_cast_adamw_step(
                    MasterWeightPrecisionPolicy::Fp32MasterFusedCastIntoPack,
                    &bad_hp,
                    &mut master_p,
                    &mut kahan_c,
                    &grad_bf16_u16,
                    &mut exp_m,
                    &mut exp_v,
                    &mut packed_bf16,
                )
                .is_err()
            );
        }

        // TensorFlow XLA JIT ReluGrad + Dual MatMul + CrossReplicaSum + AdamW
        let seeded = [0.5_f32, -0.25, 0.75, 0.1];
        let pre_relu = [0.4_f32, -0.1, 0.3, 0.2];
        let dy = [0.2_f32, 0.5, -0.3, 0.4];
        let mut w1 = [0.3_f32, -0.2, 0.1, 0.4];
        let mut w1_m = [0.0_f32; 4];
        let mut w1_v = [0.0_f32; 4];
        let d_seeded = eval_tf_xla_jit_fused_relu_dual_grad_cross_replica_adamw(
            &adamw_hp, &seeded, &pre_relu, &dy, 0.25, &mut w1, &mut w1_m, &mut w1_v, 2, 2,
        )?;
        assert_eq!(d_seeded.len(), 4);
        assert!(
            eval_tf_xla_jit_fused_relu_dual_grad_cross_replica_adamw(
                &adamw_hp, &seeded, &pre_relu, &dy, 0.0, &mut w1, &mut w1_m, &mut w1_v, 0, 2,
            )
            .is_err()
        );
        assert!(
            eval_tf_xla_jit_fused_relu_dual_grad_cross_replica_adamw(
                &adamw_hp, &seeded, &pre_relu, &dy, 0.25, &mut w1, &mut w1_m, &mut w1_v, 2, 0,
            )
            .is_err()
        );
        assert!(
            eval_tf_xla_jit_fused_relu_dual_grad_cross_replica_adamw(
                &adamw_hp,
                &seeded,
                &pre_relu,
                &dy,
                f32::NAN,
                &mut w1,
                &mut w1_m,
                &mut w1_v,
                2,
                2,
            )
            .is_err()
        );
        assert!(
            eval_tf_xla_jit_fused_relu_dual_grad_cross_replica_adamw(
                &adamw_hp, &seeded, &pre_relu, &dy, 0.0, &mut w1, &mut w1_m, &mut w1_v, 2, 2,
            )
            .is_err()
        );
        assert!(
            eval_tf_xla_jit_fused_relu_dual_grad_cross_replica_adamw(
                &adamw_hp,
                &[0.1_f32; 2],
                &pre_relu,
                &dy,
                0.25,
                &mut w1,
                &mut w1_m,
                &mut w1_v,
                2,
                2,
            )
            .is_err()
        );
        assert!(
            eval_tf_xla_jit_fused_relu_dual_grad_cross_replica_adamw(
                &adamw_hp,
                &seeded,
                &[0.1_f32; 2],
                &dy,
                0.25,
                &mut w1,
                &mut w1_m,
                &mut w1_v,
                2,
                2,
            )
            .is_err()
        );
        assert!(
            eval_tf_xla_jit_fused_relu_dual_grad_cross_replica_adamw(
                &adamw_hp,
                &seeded,
                &pre_relu,
                &[0.1_f32; 2],
                0.25,
                &mut w1,
                &mut w1_m,
                &mut w1_v,
                2,
                2,
            )
            .is_err()
        );
        assert!(
            eval_tf_xla_jit_fused_relu_dual_grad_cross_replica_adamw(
                &adamw_hp,
                &seeded,
                &pre_relu,
                &dy,
                0.25,
                &mut [0.0_f32; 2],
                &mut w1_m,
                &mut w1_v,
                2,
                2,
            )
            .is_err()
        );
        assert!(
            eval_tf_xla_jit_fused_relu_dual_grad_cross_replica_adamw(
                &adamw_hp,
                &seeded,
                &pre_relu,
                &dy,
                0.25,
                &mut w1,
                &mut [0.0_f32; 2],
                &mut w1_v,
                2,
                2,
            )
            .is_err()
        );
        assert!(
            eval_tf_xla_jit_fused_relu_dual_grad_cross_replica_adamw(
                &adamw_hp,
                &seeded,
                &pre_relu,
                &dy,
                0.25,
                &mut w1,
                &mut w1_m,
                &mut [0.0_f32; 2],
                2,
                2,
            )
            .is_err()
        );

        // Binary-tree replica reduction + silicon VLIW graduation descriptors
        let r0 = [1.0_f32, 2.0];
        let r1 = [3.0_f32, 4.0];
        let r2 = [5.0_f32, 6.0];
        let r3 = [7.0_f32, 8.0];
        let reduced4 = reduce_replicas_binary_tree_f32(&[&r0, &r1, &r2, &r3])?;
        assert_eq!(reduced4, vec![16.0, 20.0]);
        let reduced3 = reduce_replicas_binary_tree_f32(&[&r0, &r1, &r2])?;
        assert_eq!(reduced3, vec![9.0, 12.0]);
        assert!(reduce_replicas_binary_tree_f32(&[]).is_err());
        assert!(reduce_replicas_binary_tree_f32(&[&r0, &[1.0_f32]]).is_err());

        let vliw_guest = lower_megatron_tp_backward_silicon_vliw(
            HibSiliconSecurityState::HypervisorGatedGuest,
            DualGemmBackwardKind::SwiGluGateUpDualGrad,
            h_dim,
            4,
        );
        assert!(!vliw_guest.silicon_mxu_active);
        let vliw_silicon = lower_megatron_tp_backward_silicon_vliw(
            HibSiliconSecurityState::AuthenticatedBareMetal,
            DualGemmBackwardKind::InputAndWeightGradSharedDy,
            h_dim,
            4,
        );
        assert!(vliw_silicon.silicon_mxu_active);
        assert_eq!(vliw_silicon.ici_ring_dma_slot.dma_opcode, 3);

        // Phase 3 §6.2: `eval_fused_outer_product_into_adamw_in_place` (`Fp32Master`, `Bf16Kahan`, and error guards)
        let pkt =
            crate::types::AdamWHyperparamPacket::for_step(1.0e-2, 0.9, 0.999, 1.0e-8, 0.01, 1)?;
        let act_x = vec![0.5_f32; 4 * 70];
        let grad_dy = vec![0.25_f32; 4 * 68];
        let mut mw = vec![1.0_f32; 70 * 68];
        let mut kc = vec![0.0_f32; 70 * 68];
        let mut em = vec![0.0_f32; 70 * 68];
        let mut ev = vec![0.0_f32; 70 * 68];
        let mut bf = vec![0_u16; 70 * 68];
        assert!(matches!(
            eval_fused_outer_product_into_adamw_in_place(
                crate::types::FusedBackwardUpdateKind::SeparateGradAndAdamW,
                &pkt,
                &act_x,
                &grad_dy,
                4,
                70,
                68,
                &mut mw,
                &mut kc,
                &mut em,
                &mut ev,
                &mut bf,
            ),
            Err(LibTpuError::FusedBackwardAdamWTileError(_))
        ));
        assert!(matches!(
            eval_fused_outer_product_into_adamw_in_place(
                crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW,
                &pkt,
                &act_x,
                &grad_dy,
                0,
                70,
                68,
                &mut mw,
                &mut kc,
                &mut em,
                &mut ev,
                &mut bf,
            ),
            Err(LibTpuError::FusedBackwardAdamWTileError(_))
        ));
        eval_fused_outer_product_into_adamw_in_place(
            crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW,
            &pkt,
            &act_x,
            &grad_dy,
            4,
            70,
            68,
            &mut mw,
            &mut kc,
            &mut em,
            &mut ev,
            &mut bf,
        )?;
        assert!(mw.first().copied().unwrap_or(1.0) < 1.0_f32);
        eval_fused_outer_product_into_adamw_in_place(
            crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoBf16KahanAdamW,
            &pkt,
            &act_x,
            &grad_dy,
            4,
            70,
            68,
            &mut mw,
            &mut kc,
            &mut em,
            &mut ev,
            &mut bf,
        )?;
        assert_ne!(bf.first().copied().unwrap_or(0), 0);
        // Exercise remaining geometry and AdamWHyperparamPacket validation clauses:
        for (bm, hk, hn) in [(65_usize, 4_usize, 4_usize), (4, 0, 4)] {
            assert!(
                eval_fused_outer_product_into_adamw_in_place(
                    crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW,
                    &pkt,
                    &act_x,
                    &grad_dy,
                    bm,
                    hk,
                    hn,
                    &mut mw,
                    &mut kc,
                    &mut em,
                    &mut ev,
                    &mut bf,
                )
                .is_err()
            );
        }
        assert!(
            eval_fused_outer_product_into_adamw_in_place(
                crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW,
                &pkt,
                &[],
                &grad_dy,
                4,
                70,
                68,
                &mut mw,
                &mut kc,
                &mut em,
                &mut ev,
                &mut bf,
            )
            .is_err()
        );
        assert!(
            eval_fused_outer_product_into_adamw_in_place(
                crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW,
                &pkt,
                &act_x,
                &[],
                4,
                70,
                68,
                &mut mw,
                &mut kc,
                &mut em,
                &mut ev,
                &mut bf,
            )
            .is_err()
        );
        assert!(
            eval_fused_outer_product_into_adamw_in_place(
                crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW,
                &pkt,
                &act_x,
                &grad_dy,
                4,
                70,
                68,
                &mut [],
                &mut kc,
                &mut em,
                &mut ev,
                &mut bf,
            )
            .is_err()
        );
        assert!(
            eval_fused_outer_product_into_adamw_in_place(
                crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW,
                &pkt,
                &act_x,
                &grad_dy,
                4,
                70,
                68,
                &mut mw,
                &mut [],
                &mut em,
                &mut ev,
                &mut bf,
            )
            .is_err()
        );
        assert!(
            eval_fused_outer_product_into_adamw_in_place(
                crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW,
                &pkt,
                &act_x,
                &grad_dy,
                4,
                70,
                68,
                &mut mw,
                &mut kc,
                &mut [],
                &mut ev,
                &mut bf,
            )
            .is_err()
        );
        assert!(
            eval_fused_outer_product_into_adamw_in_place(
                crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW,
                &pkt,
                &act_x,
                &grad_dy,
                4,
                70,
                68,
                &mut mw,
                &mut kc,
                &mut em,
                &mut [],
                &mut bf,
            )
            .is_err()
        );
        assert!(
            eval_fused_outer_product_into_adamw_in_place(
                crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW,
                &pkt,
                &act_x,
                &grad_dy,
                4,
                70,
                68,
                &mut mw,
                &mut kc,
                &mut em,
                &mut ev,
                &mut [],
            )
            .is_err()
        );
        for bad_pkt in [
            crate::types::AdamWHyperparamPacket {
                lr: f32::NAN,
                ..pkt
            },
            crate::types::AdamWHyperparamPacket { lr: 0.0, ..pkt },
            crate::types::AdamWHyperparamPacket { b1_inv: 0.0, ..pkt },
            crate::types::AdamWHyperparamPacket { b2_inv: 0.0, ..pkt },
            crate::types::AdamWHyperparamPacket { eps: 0.0, ..pkt },
        ] {
            assert!(
                eval_fused_outer_product_into_adamw_in_place(
                    crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW,
                    &bad_pkt,
                    &act_x,
                    &grad_dy,
                    4,
                    70,
                    68,
                    &mut mw,
                    &mut kc,
                    &mut em,
                    &mut ev,
                    &mut bf,
                )
                .is_err()
            );
        }
        Ok(())
    }
}
