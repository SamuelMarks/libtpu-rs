//! Whole-step buffer donations, fused `FP32` master `AdamW`, and silicon VLIW backward schedules.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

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
pub(super) fn f32_to_bf16_rne_bits(val: f32) -> u16 {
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

/// Validated device-resident whole-step LLM training HBM schedule (`DeviceResidentWholeStepPlan`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceResidentWholeStepPlan {
    /// Originating ML framework schedule (`JAX`, `TorchTPU`, or `TensorFlow`).
    pub schedule: WholeStepFusionScheduleKind,
    /// Validated Transformer hidden dimension `H`.
    pub hidden_dim: LlmHiddenDimension,
    /// Stacked Transformer layer count.
    pub num_layers: usize,
    /// Per-chip physical HBM bytes required for donated `(W + m + v)` and working activations.
    pub required_hbm_per_chip_bytes: u64,
    /// Available physical HBM bytes per chip.
    pub available_hbm_per_chip_bytes: u64,
    /// Host D2H synchronization bytes per warm step (`4` bytes = scalar `f32` loss only).
    pub host_d2h_sync_bytes_per_step: u32,
}

/// Validates whole-step device-resident LLM training HBM capacity per chip.
///
/// Ensures `(forward + FlashAttentionGrad + MegatronTpBackward + AllReduce + donated AdamW)`
/// fits in per-chip physical HBM so donated `(W, m, v)` slabs remain 100% device-resident.
///
/// # Arguments
///
/// * `schedule` - [`WholeStepFusionScheduleKind`] (`JAX`, `TorchTPU`, or `TensorFlow`).
/// * `hidden_dim` - Validated [`LlmHiddenDimension`] (`4096`, `8192`, `16384`, etc.).
/// * `num_layers` - Number of stacked Transformer decoder layers (`>= 1`).
/// * `active_chips` - Number of tensor-parallel physical chips partitioning weights (`>= 1`).
/// * `available_hbm_per_chip_bytes` - Available `UserTensorPool` HBM bytes per chip.
///
/// # Errors
///
/// Returns [`LibTpuError::DeviceResidentWholeStepScheduleError`] if `num_layers == 0`,
/// `active_chips == 0`, or `required_hbm_per_chip_bytes > available_hbm_per_chip_bytes`.
pub fn validate_device_resident_whole_step_hbm_budget(
    schedule: WholeStepFusionScheduleKind,
    hidden_dim: LlmHiddenDimension,
    num_layers: usize,
    active_chips: u32,
    available_hbm_per_chip_bytes: u64,
) -> LibTpuResult<DeviceResidentWholeStepPlan> {
    let fw_name = match schedule {
        WholeStepFusionScheduleKind::JaxShardMapValueAndGradAdamW => "jax",
        WholeStepFusionScheduleKind::TorchDynamoAotAutogradAdamW => "torchtpu",
        WholeStepFusionScheduleKind::TfXlaJitCrossReplicaAdamW => "tensorflow",
    };
    let h = hidden_dim.as_usize();
    if num_layers == 0 || active_chips == 0 {
        return Err(LibTpuError::device_resident_whole_step_schedule_error(
            fw_name,
            h,
            num_layers,
            0,
            available_hbm_per_chip_bytes,
            String::from("num_layers and active_chips must both be >= 1"),
        ));
    }
    // Per layer: ~12 * H^2 params (`QKV + Out + Gate + Up + Down`), each carrying `BF16` param (`2 B`)
    // + `F32` master/m/v (`12 B`) = `14 B`/param partitioned across `active_chips`, plus `64 MiB` L2/VMEM workspace.
    let h_u64 = h as u64;
    let params_per_layer = 12_u64.saturating_mul(h_u64).saturating_mul(h_u64);
    let total_state_bytes = params_per_layer
        .saturating_mul(num_layers as u64)
        .saturating_mul(14);
    let chips_u64 = u64::from(active_chips);
    let required_hbm_per_chip_bytes = total_state_bytes
        .div_ceil(chips_u64)
        .saturating_add(64 * 1024 * 1024);
    if required_hbm_per_chip_bytes > available_hbm_per_chip_bytes {
        return Err(LibTpuError::device_resident_whole_step_schedule_error(
            fw_name,
            h,
            num_layers,
            required_hbm_per_chip_bytes,
            available_hbm_per_chip_bytes,
            format!(
                "Whole-step donated state ({required_hbm_per_chip_bytes} B/chip) exceeds available HBM ({available_hbm_per_chip_bytes} B/chip)"
            ),
        ));
    }
    Ok(DeviceResidentWholeStepPlan {
        schedule,
        hidden_dim,
        num_layers,
        required_hbm_per_chip_bytes,
        available_hbm_per_chip_bytes,
        host_d2h_sync_bytes_per_step: 4,
    })
}

/// Streams `[hidden_k, num_tokens] @ [num_tokens, hidden_n]` outer-product gradients into `AdamW`.
///
/// Tiles arbitrary token counts (`num_tokens >= 1`) in `64 x 64` L2/VMEM panels directly into
/// donated `AdamW` state without allocating `[hidden_k, hidden_n]` `dW` tensors in DRAM/HBM.
///
/// # Arguments
///
/// * `update_kind` - [`crate::types::FusedBackwardUpdateKind`] (`Fp32Master` or `Bf16Kahan`).
/// * `hparams` - Validated [`crate::types::AdamWHyperparamPacket`] step hyperparameters.
/// * `act_x` - Forward activation matrix `X` of shape `[num_tokens, hidden_k]`.
/// * `grad_dy` - Upstream activation gradient `dY` of shape `[num_tokens, hidden_n]`.
/// * `num_tokens` - Flattened token batch extent (`B * S >= 1`).
/// * `hidden_k` - Input feature dimension `K` (`>= 1`).
/// * `hidden_n` - Output feature dimension `N` (`>= 1`).
/// * `master_w_f32` - Mutable `[hidden_k * hidden_n]` `FP32` master parameter buffer.
/// * `kahan_comp_f32` - Mutable `[hidden_k * hidden_n]` Kahan compensation buffer.
/// * `exp_avg_f32` - Mutable `[hidden_k * hidden_n]` first-moment buffer `M`.
/// * `exp_avg_sq_f32` - Mutable `[hidden_k * hidden_n]` second-moment buffer `V`.
/// * `packed_bf16_out` - Mutable `[hidden_k * hidden_n]` RNE `BF16` parameter words.
///
/// # Errors
///
/// Returns [`LibTpuError::FusedBackwardAdamWTileError`] if `update_kind == SeparateGradAndAdamW`,
/// any dimension is `0`, hyperparameters are invalid, or buffer lengths mismatch.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn eval_streaming_outer_product_into_adamw_arbitrary_batch(
    update_kind: crate::types::FusedBackwardUpdateKind,
    hparams: &crate::types::AdamWHyperparamPacket,
    act_x: &[f32],
    grad_dy: &[f32],
    num_tokens: usize,
    hidden_k: usize,
    hidden_n: usize,
    master_w_f32: &mut [f32],
    kahan_comp_f32: &mut [f32],
    exp_avg_f32: &mut [f32],
    exp_avg_sq_f32: &mut [f32],
    packed_bf16_out: &mut [u16],
) -> LibTpuResult<()> {
    if num_tokens <= 64 {
        return eval_fused_outer_product_into_adamw_in_place(
            update_kind,
            hparams,
            act_x,
            grad_dy,
            num_tokens,
            hidden_k,
            hidden_n,
            master_w_f32,
            kahan_comp_f32,
            exp_avg_f32,
            exp_avg_sq_f32,
            packed_bf16_out,
        );
    }
    let master_dtype = match update_kind {
        crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW => "f32",
        crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoBf16KahanAdamW => {
            "bf16_kahan"
        }
        crate::types::FusedBackwardUpdateKind::SeparateGradAndAdamW => {
            return Err(LibTpuError::fused_backward_adamw_tile_error(
                "SeparateGradAndAdamW",
                num_tokens,
                hidden_k,
                hidden_n,
                "unfused",
                String::from("StreamingOuterProductIntoAdamW requires a fused update kind"),
            ));
        }
    };
    let w_elems = hidden_k.saturating_mul(hidden_n);
    if w_elems == 0
        || act_x.len() < num_tokens.saturating_mul(hidden_k)
        || grad_dy.len() < num_tokens.saturating_mul(hidden_n)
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
            num_tokens,
            hidden_k,
            hidden_n,
            master_dtype,
            String::from("Invalid buffer geometry or AdamWHyperparamPacket"),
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
            let tile_sub = dw_tile.get_mut(..ti * tj).unwrap_or(&mut []);
            tile_sub.fill(0.0_f32);

            for tok in 0..num_tokens {
                let x_row = act_x
                    .get(tok * hidden_k + i0..tok * hidden_k + i0 + ti)
                    .unwrap_or(&[]);
                let dy_row = grad_dy
                    .get(tok * hidden_n + j0..tok * hidden_n + j0 + tj)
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
                    let delta = hparams.lr * ((*m_st) * hparams.b1_inv)
                        / (((*v_st) * hparams.b2_inv).sqrt() + hparams.eps);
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

/// Unit tests covering all validation guard branches in
/// [`eval_streaming_outer_product_into_adamw_arbitrary_batch`].
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tp_bwd_optimizer_cov_tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::types::{AdamWHyperparamPacket, FusedBackwardUpdateKind};

    /// Verifies every buffer-length and hyperparameter rejection branch in
    /// [`eval_streaming_outer_product_into_adamw_arbitrary_batch`] for `num_tokens > 64`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if baseline [`AdamWHyperparamPacket`] construction fails.
    #[test]
    fn test_arbitrary_batch_streaming_outer_product_adamw_all_error_guards() -> LibTpuResult<()> {
        let (nt, hk, hn) = (65_usize, 2_usize, 2_usize);
        let w_elems = hk * hn;
        let pkt = AdamWHyperparamPacket::for_step(1.0e-2, 0.9, 0.999, 1.0e-8, 0.01, 1)?;
        let kind = FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW;
        let act_x = vec![0.5_f32; nt * hk];
        let grad_dy = vec![0.25_f32; nt * hn];
        let short_act = vec![0.5_f32; nt * hk - 1];
        let short_dy = vec![0.25_f32; nt * hn - 1];
        let mut mw = vec![1.0_f32; w_elems];
        let mut kc = vec![0.0_f32; w_elems];
        let mut em = vec![0.0_f32; w_elems];
        let mut ev = vec![0.0_f32; w_elems];
        let mut bf = vec![0_u16; w_elems];
        let mut short_f32 = [0.0_f32; 3];
        let mut tiny_bf16 = [0_u16; 3];

        assert!(
            eval_streaming_outer_product_into_adamw_arbitrary_batch(
                kind, &pkt, &short_act, &grad_dy, nt, hk, hn, &mut mw, &mut kc, &mut em, &mut ev,
                &mut bf,
            )
            .is_err()
        );
        assert!(
            eval_streaming_outer_product_into_adamw_arbitrary_batch(
                kind, &pkt, &act_x, &short_dy, nt, hk, hn, &mut mw, &mut kc, &mut em, &mut ev,
                &mut bf,
            )
            .is_err()
        );
        assert!(
            eval_streaming_outer_product_into_adamw_arbitrary_batch(
                kind,
                &pkt,
                &act_x,
                &grad_dy,
                nt,
                hk,
                hn,
                &mut short_f32,
                &mut kc,
                &mut em,
                &mut ev,
                &mut bf,
            )
            .is_err()
        );
        assert!(
            eval_streaming_outer_product_into_adamw_arbitrary_batch(
                kind,
                &pkt,
                &act_x,
                &grad_dy,
                nt,
                hk,
                hn,
                &mut mw,
                &mut short_f32,
                &mut em,
                &mut ev,
                &mut bf,
            )
            .is_err()
        );
        assert!(
            eval_streaming_outer_product_into_adamw_arbitrary_batch(
                kind,
                &pkt,
                &act_x,
                &grad_dy,
                nt,
                hk,
                hn,
                &mut mw,
                &mut kc,
                &mut short_f32,
                &mut ev,
                &mut bf,
            )
            .is_err()
        );
        assert!(
            eval_streaming_outer_product_into_adamw_arbitrary_batch(
                kind,
                &pkt,
                &act_x,
                &grad_dy,
                nt,
                hk,
                hn,
                &mut mw,
                &mut kc,
                &mut em,
                &mut short_f32,
                &mut bf,
            )
            .is_err()
        );
        assert!(
            eval_streaming_outer_product_into_adamw_arbitrary_batch(
                kind,
                &pkt,
                &act_x,
                &grad_dy,
                nt,
                hk,
                hn,
                &mut mw,
                &mut kc,
                &mut em,
                &mut ev,
                &mut tiny_bf16,
            )
            .is_err()
        );

        for bad_pkt in [
            AdamWHyperparamPacket {
                lr: f32::NAN,
                ..pkt
            },
            AdamWHyperparamPacket { lr: 0.0_f32, ..pkt },
            AdamWHyperparamPacket {
                b1_inv: 0.0_f32,
                ..pkt
            },
            AdamWHyperparamPacket {
                b2_inv: 0.0_f32,
                ..pkt
            },
            AdamWHyperparamPacket {
                eps: 0.0_f32,
                ..pkt
            },
        ] {
            assert!(
                eval_streaming_outer_product_into_adamw_arbitrary_batch(
                    kind, &bad_pkt, &act_x, &grad_dy, nt, hk, hn, &mut mw, &mut kc, &mut em,
                    &mut ev, &mut bf,
                )
                .is_err()
            );
        }
        Ok(())
    }
}
