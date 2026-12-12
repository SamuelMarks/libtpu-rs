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

use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::HloModuleProto;
use crate::types::{
    BufferDonationPair, FusedOptimizerKind, LlmHiddenDimension, OutputSlotIndex, ParameterSlotIndex,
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
        Ok(())
    }
}
