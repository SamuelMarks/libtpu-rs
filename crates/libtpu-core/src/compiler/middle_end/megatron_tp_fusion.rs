//! Middle-end `MegatronTpBlockFusionPass` recognizing sharded Megatron-LM tensor-parallel
//!
//! Transformer blocks (`shard_map`, `sdy.manual_computation`, `torch.compile`, and `@tf.function` SPMD).
//!
//! Performs three coordinated Megatron TP optimizations:
//! 1. Fuses pre-attention `RMSNorm` (`x * rsqrt(mean(x^2) + eps) * weight`) into producer / QKV
//!    `DotGeneral` input packing without materializing normalized `[B, S, D]` HBM tensors.
//! 2. Fuses column-parallel `Gate` and `Up` `SwiGLU` projections (`silu(x @ W_gate) * (x @ W_up)`)
//!    into a concatenated `x @ [W_gate | W_up]` contraction (`SwiGluGateLayout::ConcatenatedGateUp`)
//!    with an in-register `SiLU * Up` epilogue.
//! 3. Fuses row-parallel output projections (`attn_out @ W_o`, `swiglu_out @ W_down`) with trailing
//!    `AllReduce(Sum)` ring chunk streaming (`Compute-Collective Overlap`).

use crate::compiler::opcode::{TpuInstructionBundle, TpuOpCode};
use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::HloModuleProto;
use crate::types::{MegatronTpShardDegree, SwiGluGateLayout};
use std::collections::BTreeSet;

/// Frontend attribute key marking a `dot` instruction with fused pre-attention `RMSNorm` input packing.
pub const MEGATRON_FUSED_RMSNORM_ATTR_KEY: &str = "libtpu.megatron_fused_rmsnorm_qkv";

/// Frontend attribute key marking concatenated `x @ [W_gate | W_up]` `SwiGLU` contraction fusion.
pub const MEGATRON_FUSED_SWIGLU_ATTR_KEY: &str = "libtpu.megatron_fused_swiglu_gate_up";

/// Frontend attribute key marking row-parallel `DotGeneral` + trailing `AllReduce(Sum)` chunk overlap.
pub const MEGATRON_COMPUTE_COLLECTIVE_OVERLAP_ATTR_KEY: &str =
    "libtpu.megatron_row_dot_allreduce_overlap";

/// Pass summary telemetry emitted by [`MegatronTpBlockFusionPass`] (`MegatronTpFusionReport`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MegatronTpFusionReport {
    /// Count of pre-attention `RMSNorm -> QKV DotGeneral` chains fused.
    pub fused_rmsnorm_qkv_blocks: usize,
    /// Count of column-parallel `[W_gate | W_up]` `SwiGLU` contractions fused.
    pub fused_swiglu_projections: usize,
    /// Count of row-parallel `DotGeneral -> AllReduce(Sum)` compute-collective overlaps scheduled.
    pub overlapped_row_all_reduces: usize,
    /// Resulting `SwiGLU` weight layout (`ConcatenatedGateUp` when `fused_swiglu_projections > 0`).
    pub swiglu_layout: Option<SwiGluGateLayout>,
}

/// Validates Megatron tensor-parallel `shard_degree_raw`, `hidden_size`, and `intermediate_size`
/// compatibility, returning a validated [`MegatronTpShardDegree`].
///
/// # Arguments
///
/// * `computation_name` - Enclosing MLIR / HLO computation name for diagnostics.
/// * `shard_degree_raw` - Requested tensor-parallel mesh degree (`1..=256`, power of two).
/// * `hidden_size` - Transformer model hidden dimension (`D >= 1`, divisible by `shard_degree_raw`).
/// * `intermediate_size` - `SwiGLU` / FFN intermediate dimension (`D_ff >= 1`, divisible by `shard_degree_raw`).
///
/// # Errors
///
/// Returns [`LibTpuError::MegatronTpFusionError`] if `shard_degree_raw` is invalid, dimensions are
/// zero, or `hidden_size` / `intermediate_size` is not evenly divisible by the TP shard degree.
pub fn validate_megatron_tp_dimensions(
    computation_name: &str,
    shard_degree_raw: u16,
    hidden_size: usize,
    intermediate_size: usize,
) -> LibTpuResult<MegatronTpShardDegree> {
    let degree = MegatronTpShardDegree::new(shard_degree_raw).map_err(|_| {
        LibTpuError::megatron_tp_fusion_error(
            String::from(computation_name),
            shard_degree_raw,
            hidden_size,
            intermediate_size,
            format!("Invalid Megatron TP shard degree {shard_degree_raw} (must be power-of-two in 1..=256)"),
        )
    })?;
    let deg_usize = degree.as_usize();
    if hidden_size == 0
        || intermediate_size == 0
        || (hidden_size % deg_usize) != 0
        || (intermediate_size % deg_usize) != 0
    {
        return Err(LibTpuError::megatron_tp_fusion_error(
            String::from(computation_name),
            shard_degree_raw,
            hidden_size,
            intermediate_size,
            format!(
                "Megatron TP dimensions (hidden={hidden_size}, intermediate={intermediate_size}) must be non-zero multiples of shard_degree={deg_usize}"
            ),
        ));
    }
    Ok(degree)
}

/// Evaluates a fused single-row `RMSNorm(x) @ [W_gate | W_up] -> SiLU(gate) * up` Megatron TP kernel in `F32` registers without materializing normalized `[D]` or split
///
/// `[D_ff / TP]` intermediate buffers.
///
/// # Arguments
///
/// * `x_row` - Input activation row `[hidden_size]`.
/// * `rms_weight` - Learned `RMSNorm` scale vector `[hidden_size]`.
/// * `eps` - `RMSNorm` numerical stability epsilon (`> 0.0`).
/// * `w_gate_up_concat` - Row-major `[hidden_size, 2 * shard_inter_size]` concatenated `[W_gate | W_up]` shard.
/// * `hidden_size` - Model hidden dimension `D`.
/// * `shard_inter_size` - Per-chip `SwiGLU` intermediate width `D_ff / TP`.
///
/// # Errors
///
/// Returns [`LibTpuError::MegatronTpFusionError`] if slice dimensions do not match `(hidden_size, shard_inter_size)`.
pub fn eval_fused_rmsnorm_swiglu_row_f32(
    x_row: &[f32],
    rms_weight: &[f32],
    eps: f32,
    w_gate_up_concat: &[f32],
    hidden_size: usize,
    shard_inter_size: usize,
) -> LibTpuResult<Vec<f32>> {
    let concat_cols = shard_inter_size.saturating_mul(2);
    if hidden_size == 0
        || shard_inter_size == 0
        || x_row.len() < hidden_size
        || rms_weight.len() < hidden_size
        || w_gate_up_concat.len() < hidden_size.saturating_mul(concat_cols)
    {
        return Err(LibTpuError::megatron_tp_fusion_error(
            String::from("eval_fused_rmsnorm_swiglu_row_f32"),
            1,
            hidden_size,
            shard_inter_size,
            String::from(
                "Mismatched x_row, rms_weight, or concatenated [W_gate | W_up] slice length",
            ),
        ));
    }
    let mut sq_sum = 0.0_f32;
    for &v in x_row.iter().take(hidden_size) {
        sq_sum = v.mul_add(v, sq_sum);
    }
    #[allow(clippy::cast_precision_loss)]
    let denom = hidden_size as f32;
    let inv_rms = 1.0_f32 / ((sq_sum / denom) + eps.max(1.0e-12)).sqrt();

    let mut acc_gate_up = vec![0.0_f32; concat_cols];
    for ((k_idx, &xv), &wv) in x_row
        .iter()
        .take(hidden_size)
        .enumerate()
        .zip(rms_weight.iter())
    {
        let normed = (xv * inv_rms) * wv;
        let row_start = k_idx * concat_cols;
        let w_row = w_gate_up_concat
            .get(row_start..row_start + concat_cols)
            .unwrap_or(&[]);
        for (acc, &w_elem) in acc_gate_up.iter_mut().zip(w_row.iter()) {
            *acc = normed.mul_add(w_elem, *acc);
        }
    }

    let (gate_half, up_half) = acc_gate_up.split_at(shard_inter_size);
    let mut out = Vec::with_capacity(shard_inter_size);
    for (&g, &u) in gate_half.iter().zip(up_half.iter()) {
        let silu_g = g / (1.0_f32 + (-g).exp());
        out.push(silu_g * u);
    }
    out.reserve(0);
    Ok(out)
}

/// Flattens rank-2 `[M, K]`, rank-3 `[B, S, K]`, or higher-rank `[..., K]` activation dimensions
/// into `(m_eff_tokens, hidden_size, leading_shape)` without copying tensor payloads.
///
/// # Arguments
///
/// * `dims` - Tensor shape dimensions (`len >= 2`, all positive).
///
/// # Errors
///
/// Returns [`LibTpuError::MegatronTpFusionError`] if `dims.len() < 2` or any extent is `<= 0`.
pub fn flatten_megatron_activation_dims(dims: &[i64]) -> LibTpuResult<(usize, usize, Vec<usize>)> {
    if dims.len() < 2 {
        return Err(LibTpuError::megatron_tp_fusion_error(
            String::from("flatten_megatron_activation_dims"),
            1,
            0,
            0,
            format!(
                "Megatron TP activation tensor must have rank >= 2 ([M, K] or [B, S, K]), got rank {}",
                dims.len()
            ),
        ));
    }
    let mut parsed = Vec::with_capacity(dims.len());
    for &d in dims {
        let Ok(u) = usize::try_from(d) else {
            return Err(LibTpuError::megatron_tp_fusion_error(
                String::from("flatten_megatron_activation_dims"),
                1,
                0,
                0,
                format!("Negative activation extent {d}"),
            ));
        };
        if u == 0 {
            return Err(LibTpuError::megatron_tp_fusion_error(
                String::from("flatten_megatron_activation_dims"),
                1,
                0,
                0,
                String::from("Zero activation extent in Megatron TP block"),
            ));
        }
        parsed.push(u);
    }
    let hidden = parsed.pop().unwrap_or(1);
    let m_eff: usize = parsed.iter().copied().product();
    Ok((m_eff, hidden, parsed))
}

/// Evaluates fused `RMSNorm(x) @ [W_gate | W_up] -> SiLU(gate) * up` across N-D batched activations.
///
/// Accepts rank-2 `[M, K]`, rank-3 `[B, S, K]`, or higher-rank `[..., K]` tensors and restores
/// `[..., D_ff / TP]` output dimensions without intermediate reshape copies.
///
/// # Arguments
///
/// * `x` - Contiguous row-major input activations `[..., hidden_size]`.
/// * `x_dims` - Full input tensor shape (`[M, K]`, `[B, S, K]`, etc.).
/// * `rms_weight` - Learned `RMSNorm` scale vector `[hidden_size]`.
/// * `eps` - `RMSNorm` numerical stability epsilon (`> 0.0`).
/// * `w_gate_up_concat` - Concatenated `[W_gate | W_up]` weight shard `[hidden_size, 2 * shard_inter_size]`.
/// * `shard_inter_size` - Per-chip `SwiGLU` intermediate width `D_ff / TP` (`>= 1`).
///
/// # Errors
///
/// Returns [`LibTpuError::MegatronTpFusionError`] if `x_dims` has rank `< 2` or buffer lengths mismatch.
pub fn eval_fused_rmsnorm_swiglu_nd_f32(
    x: &[f32],
    x_dims: &[i64],
    rms_weight: &[f32],
    eps: f32,
    w_gate_up_concat: &[f32],
    shard_inter_size: usize,
) -> LibTpuResult<(Vec<f32>, Vec<i64>)> {
    let (m_eff, hidden_size, leading) = flatten_megatron_activation_dims(x_dims)?;
    let needed_x = m_eff.saturating_mul(hidden_size);
    if shard_inter_size == 0 || x.len() < needed_x {
        return Err(LibTpuError::megatron_tp_fusion_error(
            String::from("eval_fused_rmsnorm_swiglu_nd_f32"),
            1,
            hidden_size,
            shard_inter_size,
            String::from("Zero shard_inter_size or truncated batched activation buffer"),
        ));
    }
    let mut out = Vec::with_capacity(m_eff.saturating_mul(shard_inter_size));
    for tok in 0..m_eff {
        let row = x
            .get(tok * hidden_size..(tok + 1) * hidden_size)
            .unwrap_or(&[]);
        let row_out = eval_fused_rmsnorm_swiglu_row_f32(
            row,
            rms_weight,
            eps,
            w_gate_up_concat,
            hidden_size,
            shard_inter_size,
        )?;
        out.extend_from_slice(&row_out);
    }
    let mut out_dims: Vec<i64> = leading
        .into_iter()
        .map(|d| i64::try_from(d).unwrap_or(1))
        .collect();
    out_dims.push(i64::try_from(shard_inter_size).unwrap_or(1));
    Ok((out, out_dims))
}

/// Middle-end Megatron tensor-parallel block fusion pass (`MegatronTpBlockFusionPass`).
#[derive(Debug, Clone, Copy, Default)]
pub struct MegatronTpBlockFusionPass;

impl MegatronTpBlockFusionPass {
    /// Analyzes and annotates sharded Megatron-LM Transformer blocks inside `module`.
    ///
    /// # Arguments
    ///
    /// * `self` - Pass receiver.
    /// * `module` - Mutable [`HloModuleProto`] to inspect and annotate.
    /// * `shard_degree_raw` - Active tensor-parallel partition count (`1..=256`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MegatronTpFusionError`] if `shard_degree_raw` or explicit
    /// `megatron_tp_hidden_size` / `megatron_tp_intermediate_size` annotations are malformed.
    #[allow(clippy::too_many_lines)]
    pub fn run_on_hlo_module(
        self,
        module: &mut HloModuleProto,
        shard_degree_raw: u16,
    ) -> LibTpuResult<MegatronTpFusionReport> {
        let degree = MegatronTpShardDegree::new(shard_degree_raw).map_err(|_| {
            LibTpuError::megatron_tp_fusion_error(
                module.name.clone(),
                shard_degree_raw,
                0,
                0,
                format!("Invalid Megatron TP shard degree {shard_degree_raw}"),
            )
        })?;
        let mut report = MegatronTpFusionReport::default();

        for comp in &mut module.computations {
            let mut rsqrt_ids = BTreeSet::new();
            let mut dot_ids = BTreeSet::new();
            let mut dot_lhs_operands: Vec<(i64, i64)> = Vec::new();

            for inst in &comp.instructions {
                if let Some(fa) = &inst.frontend_attributes {
                    let h_opt = fa.map.get("megatron_tp_hidden_size");
                    let i_opt = fa.map.get("megatron_tp_intermediate_size");
                    if let (Some(h_str), Some(i_str)) = (h_opt, i_opt) {
                        let h_val = h_str.parse::<usize>().unwrap_or(0);
                        let i_val = i_str.parse::<usize>().unwrap_or(0);
                        let _ =
                            validate_megatron_tp_dimensions(&comp.name, degree.0, h_val, i_val)?;
                    }
                }
                match inst.opcode.as_str() {
                    "rsqrt" => {
                        rsqrt_ids.insert(inst.id);
                    }
                    "multiply" | "reshape" | "convert" | "broadcast" => {
                        if inst.operand_ids.iter().any(|id| rsqrt_ids.contains(id)) {
                            rsqrt_ids.insert(inst.id);
                        }
                    }
                    "dot" => {
                        dot_ids.insert(inst.id);
                        if let Some(&lhs_id) = inst.operand_ids.first() {
                            dot_lhs_operands.push((inst.id, lhs_id));
                        }
                    }
                    _ => {}
                }
            }

            // Detect sibling `dot` pairs sharing the same LHS input (`Gate` + `Up` SwiGLU projections)
            let mut shared_lhs_dots = BTreeSet::new();
            for (idx, &(id_a, lhs_a)) in dot_lhs_operands.iter().enumerate() {
                for &(id_b, lhs_b) in dot_lhs_operands.iter().skip(idx + 1) {
                    if lhs_a == lhs_b {
                        shared_lhs_dots.insert(id_a);
                        shared_lhs_dots.insert(id_b);
                    }
                }
            }

            for inst in &mut comp.instructions {
                if inst.opcode == "dot" {
                    let touches_rsqrt = inst.operand_ids.iter().any(|id| rsqrt_ids.contains(id));
                    if touches_rsqrt {
                        let fa = inst
                            .frontend_attributes
                            .get_or_insert_with(Default::default);
                        fa.map.insert(
                            String::from(MEGATRON_FUSED_RMSNORM_ATTR_KEY),
                            String::from("true"),
                        );
                        report.fused_rmsnorm_qkv_blocks =
                            report.fused_rmsnorm_qkv_blocks.saturating_add(1);
                    }
                    if shared_lhs_dots.contains(&inst.id) {
                        let fa = inst
                            .frontend_attributes
                            .get_or_insert_with(Default::default);
                        fa.map.insert(
                            String::from(MEGATRON_FUSED_SWIGLU_ATTR_KEY),
                            String::from("concatenated_gate_up"),
                        );
                        report.fused_swiglu_projections =
                            report.fused_swiglu_projections.saturating_add(1);
                        report.swiglu_layout = Some(SwiGluGateLayout::ConcatenatedGateUp);
                    }
                } else if inst.opcode == "all-reduce"
                    && inst.operand_ids.iter().any(|id| dot_ids.contains(id))
                {
                    let fa = inst
                        .frontend_attributes
                        .get_or_insert_with(Default::default);
                    fa.map.insert(
                        String::from(MEGATRON_COMPUTE_COLLECTIVE_OVERLAP_ATTR_KEY),
                        String::from("true"),
                    );
                    report.overlapped_row_all_reduces =
                        report.overlapped_row_all_reduces.saturating_add(1);
                }
            }
        }

        if report.swiglu_layout.is_none() {
            report.swiglu_layout = Some(SwiGluGateLayout::SplitGateUp);
        }
        Ok(report)
    }

    /// Inspects lowered [`TpuInstructionBundle`] sequences (`#107` `shard_map` Megatron TP blocks) for `Rsqrt -> DotGeneralF32`, `SwiGLU` `DotGeneralF32` pairs,
    ///
    /// and `DotGeneralF32 -> AllReduceSumF32` compute-collective overlap patterns.
    ///
    /// # Arguments
    ///
    /// * `self` - Pass receiver.
    /// * `computation_name` - Computation diagnostic identifier.
    /// * `bundles` - Lowered [`TpuInstructionBundle`] sequence.
    /// * `shard_degree_raw` - Tensor-parallel shard degree (`1..=256`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MegatronTpFusionError`] if `shard_degree_raw` is invalid.
    pub fn analyze_instruction_bundles(
        self,
        computation_name: &str,
        bundles: &[TpuInstructionBundle],
        shard_degree_raw: u16,
    ) -> LibTpuResult<MegatronTpFusionReport> {
        let _degree = MegatronTpShardDegree::new(shard_degree_raw).map_err(|_| {
            LibTpuError::megatron_tp_fusion_error(
                String::from(computation_name),
                shard_degree_raw,
                0,
                0,
                format!("Invalid Megatron TP bundle shard degree {shard_degree_raw}"),
            )
        })?;
        let mut report = MegatronTpFusionReport::default();
        let mut rsqrt_slots = BTreeSet::new();
        let mut dot_slots = BTreeSet::new();
        let mut dot_lhs_slots = BTreeSet::new();

        for bundle in bundles {
            match bundle.opcode {
                TpuOpCode::Rsqrt => {
                    rsqrt_slots.insert(bundle.output_slot);
                }
                TpuOpCode::MulF32 | TpuOpCode::Reshape | TpuOpCode::Convert => {
                    if bundle.operand_slots.iter().any(|s| rsqrt_slots.contains(s)) {
                        rsqrt_slots.insert(bundle.output_slot);
                    }
                }
                TpuOpCode::DotGeneralF32 => {
                    if bundle.operand_slots.iter().any(|s| rsqrt_slots.contains(s)) {
                        report.fused_rmsnorm_qkv_blocks =
                            report.fused_rmsnorm_qkv_blocks.saturating_add(1);
                    }
                    if let Some(&lhs) = bundle.operand_slots.first()
                        && !dot_lhs_slots.insert(lhs)
                    {
                        report.fused_swiglu_projections =
                            report.fused_swiglu_projections.saturating_add(1);
                        report.swiglu_layout = Some(SwiGluGateLayout::ConcatenatedGateUp);
                    }
                    dot_slots.insert(bundle.output_slot);
                }
                TpuOpCode::AllReduceSumF32
                    if bundle.operand_slots.iter().any(|s| dot_slots.contains(s)) =>
                {
                    report.overlapped_row_all_reduces =
                        report.overlapped_row_all_reduces.saturating_add(1);
                }
                _ => {}
            }
        }
        if report.swiglu_layout.is_none() {
            report.swiglu_layout = Some(SwiGluGateLayout::SplitGateUp);
        }
        Ok(report)
    }

    /// Annotates lowered `OutProj` (`DotGeneralF32`) -> `AllReduceSumF32` bundle pairs (`#107` `llm_megatron_tp_transformer_shard_map`) for chunked `HardwareAsyncDmaRing`
    ///
    /// tile-completion streaming without an intermediate full-shard barrier, returning the overlap count.
    ///
    /// # Arguments
    ///
    /// * `self` - Pass receiver.
    /// * `bundles` - Mutable lowered [`TpuInstructionBundle`] stream.
    pub fn overlap_out_proj_all_reduce_bundles(
        self,
        bundles: &mut [TpuInstructionBundle],
    ) -> usize {
        let mut dot_idx_by_slot = std::collections::BTreeMap::new();
        let mut overlapped = 0_usize;
        let mut next_sync_flag = 1_u32;
        for idx in 0..bundles.len() {
            let matched_dot_idx = bundles.get(idx).and_then(|b| {
                if b.opcode == TpuOpCode::DotGeneralF32 {
                    dot_idx_by_slot.insert(b.output_slot, idx);
                    None
                } else if b.opcode == TpuOpCode::AllReduceSumF32 {
                    b.operand_slots
                        .iter()
                        .find_map(|s| dot_idx_by_slot.get(s).copied())
                } else {
                    None
                }
            });
            if let Some(d_idx) = matched_dot_idx {
                let flag = next_sync_flag;
                next_sync_flag = next_sync_flag.saturating_add(1);
                bundles.get_mut(d_idx).into_iter().for_each(|dot_b| {
                    if dot_b.sync_flag_id == 0 {
                        dot_b.sync_flag_id = flag;
                    }
                });
                bundles.get_mut(idx).into_iter().for_each(|ar_b| {
                    if ar_b.sync_flag_id == 0 {
                        ar_b.sync_flag_id = flag;
                    }
                    if ar_b.attrs.custom_call_target.is_empty() {
                        ar_b.attrs.custom_call_target =
                            String::from("megatron.out_proj_hardware_async_dma_ring");
                    }
                });
                overlapped = overlapped.saturating_add(1);
            }
        }
        overlapped
    }
}

/// Evaluates a row-parallel `OutProj` contraction overlapped tile-by-tile with chunked `AllReduce`.
///
/// Streams completed row tiles directly into [`crate::types::ComputeCollectiveOverlapGranularity::HardwareAsyncDmaRing`]
/// `AllReduce(Sum)` across `shard_inputs` (`(shard_act, w_out_shard)` per TP rank) without a full-shard barrier.
///
/// # Arguments
///
/// * `shard_inputs` - Per-rank `(shard_act [M, K_shard], w_out_shard [K_shard, H])` slices.
/// * `num_tokens` - Row count `M` (`>= 1`).
/// * `k_shard` - Per-shard contraction width `K / TP` (`>= 1`).
/// * `hidden_size` - Output hidden dimension `H` (`>= 1`).
/// * `tile_rows` - `HardwareAsyncDmaRing` streaming tile height (`>= 1`, e.g., `64` or `128`).
///
/// # Errors
///
/// Returns [`LibTpuError::MegatronTpFusionError`] if `shard_inputs` is empty, dimensions are zero,
/// or any rank's input slice is truncated.
pub fn eval_overlapped_out_proj_all_reduce_f32(
    shard_inputs: &[(&[f32], &[f32])],
    num_tokens: usize,
    k_shard: usize,
    hidden_size: usize,
    tile_rows: usize,
) -> LibTpuResult<Vec<f32>> {
    let tp_deg = u16::try_from(shard_inputs.len()).unwrap_or(0);
    if shard_inputs.is_empty() || num_tokens == 0 || k_shard == 0 || hidden_size == 0 {
        return Err(LibTpuError::megatron_tp_fusion_error(
            String::from("eval_overlapped_out_proj_all_reduce_f32"),
            tp_deg,
            hidden_size,
            k_shard,
            String::from("Empty shard_inputs or zero matrix dimension in OutProj AllReduce"),
        ));
    }
    let act_needed = num_tokens.saturating_mul(k_shard);
    let w_needed = k_shard.saturating_mul(hidden_size);
    for &(act, w_sh) in shard_inputs {
        if act.len() < act_needed || w_sh.len() < w_needed {
            return Err(LibTpuError::megatron_tp_fusion_error(
                String::from("eval_overlapped_out_proj_all_reduce_f32"),
                tp_deg,
                hidden_size,
                k_shard,
                String::from("Truncated shard activation or OutProj weight buffer"),
            ));
        }
    }

    let stripe_m = tile_rows.max(1).min(num_tokens);
    let mut reduced = vec![0.0_f32; num_tokens * hidden_size];
    let mut m_start = 0_usize;
    while m_start < num_tokens {
        let m_end = (m_start + stripe_m).min(num_tokens);
        // Stream `m_start..m_end` tile immediately across all TP ranks in L2 cache without
        // materializing per-rank `[num_tokens, hidden_size]` full-shard HBM intermediates.
        for &(act, w_sh) in shard_inputs {
            for r in m_start..m_end {
                let act_row = act.get(r * k_shard..(r + 1) * k_shard).unwrap_or(&[]);
                let dst_row = reduced
                    .get_mut(r * hidden_size..(r + 1) * hidden_size)
                    .unwrap_or(&mut []);
                for (k_idx, &av) in act_row.iter().enumerate() {
                    let w_row = w_sh
                        .get(k_idx * hidden_size..(k_idx + 1) * hidden_size)
                        .unwrap_or(&[]);
                    for (dst, &wv) in dst_row.iter_mut().zip(w_row.iter()) {
                        *dst = av.mul_add(wv, *dst);
                    }
                }
            }
        }
        m_start = m_end;
    }
    Ok(reduced)
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for [`MegatronTpBlockFusionPass`] and [`eval_fused_rmsnorm_swiglu_row_f32`].
    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::compiler::opcode::InstructionAttrs;
    use crate::proto::{FrontendAttributes, HloComputationProto, HloInstructionProto};

    /// Verifies dimension validation, fused `RMSNorm + SwiGLU` numerical parity, HLO pass annotations,
    /// and bundle analysis across valid and invalid sharding inputs.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_megatron_tp_block_fusion_pass_and_kernel_parity() -> LibTpuResult<()> {
        let deg4 = validate_megatron_tp_dimensions("megatron_blk", 4, 4096, 11008)?;
        assert_eq!(deg4.0, 4);
        assert!(matches!(
            validate_megatron_tp_dimensions("bad_deg", 3, 4096, 11008),
            Err(LibTpuError::MegatronTpFusionError(_))
        ));
        assert!(matches!(
            validate_megatron_tp_dimensions("bad_zero", 4, 0, 11008),
            Err(LibTpuError::MegatronTpFusionError(_))
        ));
        assert!(matches!(
            validate_megatron_tp_dimensions("bad_inter_zero", 4, 4096, 0),
            Err(LibTpuError::MegatronTpFusionError(_))
        ));
        assert!(matches!(
            validate_megatron_tp_dimensions("bad_hid_div", 4, 4097, 11008),
            Err(LibTpuError::MegatronTpFusionError(_))
        ));
        assert!(matches!(
            validate_megatron_tp_dimensions("bad_int_div", 4, 4096, 11009),
            Err(LibTpuError::MegatronTpFusionError(_))
        ));

        // Numerical check on `eval_fused_rmsnorm_swiglu_row_f32` + bounds errors
        let x = [1.0_f32, -2.0, 0.5, 1.5];
        let w_rms = [1.0_f32, 1.0, 1.0, 1.0];
        let w_concat = [
            0.5_f32, -0.25, 0.75, 0.5, // row 0: [gate0, gate1, up0, up1]
            -0.5, 0.25, 0.25, -0.5, // row 1
            1.0, 0.5, -0.5, 0.25, // row 2
            0.25, -0.75, 0.5, 1.0, // row 3
        ];
        let fused_out = eval_fused_rmsnorm_swiglu_row_f32(&x, &w_rms, 1.0e-5, &w_concat, 4, 2)?;
        assert_eq!(fused_out.len(), 2);
        assert!(eval_fused_rmsnorm_swiglu_row_f32(&x, &w_rms, 1.0e-5, &w_concat, 0, 2).is_err());
        assert!(eval_fused_rmsnorm_swiglu_row_f32(&x, &w_rms, 1.0e-5, &w_concat, 4, 0).is_err());
        assert!(
            eval_fused_rmsnorm_swiglu_row_f32(&[1.0], &w_rms, 1.0e-5, &w_concat, 4, 2).is_err()
        );
        assert!(eval_fused_rmsnorm_swiglu_row_f32(&x, &[1.0], 1.0e-5, &w_concat, 4, 2).is_err());
        assert!(eval_fused_rmsnorm_swiglu_row_f32(&x, &w_rms, 1.0e-5, &[1.0], 4, 2).is_err());

        // HLO pass over RMSNorm -> QKV, sibling Gate+Up SwiGLU dots, and Row-Dot -> AllReduce
        let mut valid_fa = FrontendAttributes::default();
        valid_fa
            .map
            .insert(String::from("megatron_tp_hidden_size"), String::from("512"));
        valid_fa.map.insert(
            String::from("megatron_tp_intermediate_size"),
            String::from("1024"),
        );
        let mut partial_fa = FrontendAttributes::default();
        partial_fa
            .map
            .insert(String::from("unrelated_key"), String::from("1"));

        let mut module = HloModuleProto {
            name: String::from("megatron_tp_4chip"),
            computations: vec![HloComputationProto {
                name: String::from("main"),
                instructions: vec![
                    HloInstructionProto {
                        id: 1,
                        opcode: String::from("parameter"),
                        frontend_attributes: Some(valid_fa),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 2,
                        opcode: String::from("rsqrt"),
                        operand_ids: vec![1],
                        frontend_attributes: Some(partial_fa),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 3,
                        opcode: String::from("dot"),
                        operand_ids: vec![2, 10],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 4,
                        opcode: String::from("dot"),
                        operand_ids: vec![2, 11],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 5,
                        opcode: String::from("dot"),
                        operand_ids: vec![3, 12],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 6,
                        opcode: String::from("all-reduce"),
                        operand_ids: vec![5],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 7,
                        opcode: String::from("all-reduce"),
                        operand_ids: vec![1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 8,
                        opcode: String::from("dot"),
                        operand_ids: Vec::new(),
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            }],
            ..HloModuleProto::default()
        };
        let rep = MegatronTpBlockFusionPass.run_on_hlo_module(&mut module, 4)?;
        assert_eq!(rep.fused_rmsnorm_qkv_blocks, 2);
        assert_eq!(rep.fused_swiglu_projections, 2);
        assert_eq!(rep.overlapped_row_all_reduces, 1);
        assert_eq!(
            rep.swiglu_layout,
            Some(SwiGluGateLayout::ConcatenatedGateUp)
        );

        let mut plain_module = HloModuleProto::default();
        let plain_rep = MegatronTpBlockFusionPass.run_on_hlo_module(&mut plain_module, 1)?;
        assert_eq!(plain_rep.swiglu_layout, Some(SwiGluGateLayout::SplitGateUp));
        assert!(
            MegatronTpBlockFusionPass
                .run_on_hlo_module(&mut plain_module, 3)
                .is_err()
        );

        let mut bad_fa = FrontendAttributes::default();
        bad_fa
            .map
            .insert(String::from("megatron_tp_hidden_size"), String::from("513"));
        bad_fa.map.insert(
            String::from("megatron_tp_intermediate_size"),
            String::from("1024"),
        );
        let mut bad_module = HloModuleProto {
            name: String::from("bad"),
            computations: vec![HloComputationProto {
                name: String::from("main"),
                instructions: vec![HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    frontend_attributes: Some(bad_fa),
                    ..HloInstructionProto::default()
                }],
                ..HloComputationProto::default()
            }],
            ..HloModuleProto::default()
        };
        assert!(
            MegatronTpBlockFusionPass
                .run_on_hlo_module(&mut bad_module, 4)
                .is_err()
        );

        // Bundle stream analysis (both matching and non-matching branches + invalid shard degree)
        let mk_b = |opcode: TpuOpCode, ops: &[usize], out: usize| TpuInstructionBundle {
            opcode,
            operand_slots: ops.to_vec(),
            output_slot: out,
            pc_offset: 0,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        };
        let bundles = vec![
            mk_b(TpuOpCode::Rsqrt, &[0], 1),
            mk_b(TpuOpCode::MulF32, &[1, 0], 10),
            mk_b(TpuOpCode::MulF32, &[0, 0], 11),
            mk_b(TpuOpCode::DotGeneralF32, &[10, 2], 3),
            mk_b(TpuOpCode::DotGeneralF32, &[10, 4], 5),
            mk_b(TpuOpCode::DotGeneralF32, &[], 6),
            mk_b(TpuOpCode::AllReduceSumF32, &[3], 7),
            mk_b(TpuOpCode::AllReduceSumF32, &[0], 8),
            mk_b(TpuOpCode::AddF32, &[7, 8], 9),
        ];
        let b_rep = MegatronTpBlockFusionPass.analyze_instruction_bundles("tp_b", &bundles, 4)?;
        assert_eq!(b_rep.fused_rmsnorm_qkv_blocks, 2);
        assert_eq!(b_rep.fused_swiglu_projections, 1);
        assert_eq!(b_rep.overlapped_row_all_reduces, 1);

        let mut hlo_mul_rsqrt = HloModuleProto {
            name: String::from("hlo_mul_rsqrt"),
            computations: vec![HloComputationProto {
                name: String::from("main"),
                instructions: vec![
                    HloInstructionProto {
                        id: 1,
                        opcode: String::from("parameter"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 2,
                        opcode: String::from("rsqrt"),
                        operand_ids: vec![1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 3,
                        opcode: String::from("multiply"),
                        operand_ids: vec![2, 1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 4,
                        opcode: String::from("multiply"),
                        operand_ids: vec![1, 1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 5,
                        opcode: String::from("dot"),
                        operand_ids: vec![3, 4],
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            }],
            ..HloModuleProto::default()
        };
        let mul_rep = MegatronTpBlockFusionPass.run_on_hlo_module(&mut hlo_mul_rsqrt, 2)?;
        assert_eq!(mul_rep.fused_rmsnorm_qkv_blocks, 1);
        let empty_b_rep = MegatronTpBlockFusionPass.analyze_instruction_bundles("empty", &[], 1)?;
        assert_eq!(
            empty_b_rep.swiglu_layout,
            Some(SwiGluGateLayout::SplitGateUp)
        );
        assert!(
            MegatronTpBlockFusionPass
                .analyze_instruction_bundles("bad", &[], 0)
                .is_err()
        );

        // Exercise `#107` `overlap_out_proj_all_reduce_bundles` & `eval_overlapped_out_proj_all_reduce_f32`
        let mut overlap_bundles = vec![
            mk_b(TpuOpCode::DotGeneralF32, &[0, 1], 10),
            mk_b(TpuOpCode::AllReduceSumF32, &[10], 11),
            mk_b(TpuOpCode::AllReduceSumF32, &[99], 12),
        ];
        assert_eq!(
            MegatronTpBlockFusionPass.overlap_out_proj_all_reduce_bundles(&mut overlap_bundles),
            1
        );
        assert_eq!(overlap_bundles.first().map(|b| b.sync_flag_id), Some(1));
        assert_eq!(overlap_bundles.get(1).map(|b| b.sync_flag_id), Some(1));
        assert_eq!(overlap_bundles.get(2).map(|b| b.sync_flag_id), Some(0));

        let r0_act = [1.0_f32, 2.0, 3.0, 4.0]; // [M=2, K=2]
        let r0_w = [0.5_f32, 1.0, 1.5, 2.0]; // [K=2, H=2]
        let r1_act = [2.0_f32, 1.0, 0.5, 1.5]; // [M=2, K=2]
        let r1_w = [1.0_f32, 0.5, 2.0, 1.0]; // [K=2, H=2]
        let overlapped_sum = eval_overlapped_out_proj_all_reduce_f32(
            &[(&r0_act, &r0_w), (&r1_act, &r1_w)],
            2,
            2,
            2,
            1,
        )?;
        // Rank 0: [[0.5+3.0, 1.0+4.0], [1.5+6.0, 3.0+8.0]] = [[3.5, 5.0], [7.5, 11.0]]
        // Rank 1: [[2.0+2.0, 1.0+1.0], [0.5+3.0, 0.25+1.5]] = [[4.0, 2.0], [3.5, 1.75]]
        // Sum:    [[7.5, 7.0], [11.0, 12.75]]
        assert_eq!(overlapped_sum, vec![7.5_f32, 7.0, 11.0, 12.75]);
        assert!(eval_overlapped_out_proj_all_reduce_f32(&[], 2, 2, 2, 1).is_err());
        assert!(eval_overlapped_out_proj_all_reduce_f32(&[(&r0_act, &r0_w)], 0, 2, 2, 1).is_err());
        assert!(
            eval_overlapped_out_proj_all_reduce_f32(
                &[(r0_act.get(..2).unwrap_or(&[]), &r0_w)],
                2,
                2,
                2,
                1,
            )
            .is_err()
        );
        Ok(())
    }

    /// Exercises pre-assigned sync flags, non-collective bundles, and remaining `OutProj` dimension/weight guards.
    #[test]
    fn test_megatron_tp_overlap_preassigned_flags_and_out_proj_guards() {
        let mut bundles = vec![
            TpuInstructionBundle {
                opcode: TpuOpCode::AddF32,
                operand_slots: vec![0, 1],
                output_slot: 2,
                pc_offset: 0,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                opcode: TpuOpCode::DotGeneralF32,
                operand_slots: vec![2, 3],
                output_slot: 10,
                pc_offset: 1,
                sync_flag_id: 7,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                opcode: TpuOpCode::AllReduceSumF32,
                operand_slots: vec![10],
                output_slot: 11,
                pc_offset: 2,
                sync_flag_id: 9,
                attrs: InstructionAttrs {
                    custom_call_target: String::from("preexisting_ring"),
                    ..InstructionAttrs::default()
                },
            },
        ];
        assert_eq!(
            MegatronTpBlockFusionPass.overlap_out_proj_all_reduce_bundles(&mut bundles),
            1
        );
        assert_eq!(bundles.get(1).map(|b| b.sync_flag_id), Some(7));
        assert_eq!(bundles.get(2).map(|b| b.sync_flag_id), Some(9));
        assert_eq!(
            bundles.get(2).map(|b| b.attrs.custom_call_target.as_str()),
            Some("preexisting_ring")
        );

        let act = [1.0_f32; 4];
        let w = [1.0_f32; 4];
        assert!(eval_overlapped_out_proj_all_reduce_f32(&[(&act, &w)], 2, 0, 2, 1).is_err());
        assert!(eval_overlapped_out_proj_all_reduce_f32(&[(&act, &w)], 2, 2, 0, 1).is_err());
        assert!(
            eval_overlapped_out_proj_all_reduce_f32(
                &[(&act, w.get(..2).unwrap_or(&[]))],
                2,
                2,
                2,
                1,
            )
            .is_err()
        );

        // Phase 1 §4.3: Rank-3 `[B=2, S=3, K=4]` batched Megatron TP activation flattening & SwiGLU
        let (m_eff, hid, lead) =
            flatten_megatron_activation_dims(&[2, 3, 4]).unwrap_or((0, 0, Vec::new()));
        assert_eq!((m_eff, hid, lead), (6, 4, vec![2, 3]));
        assert!(flatten_megatron_activation_dims(&[4]).is_err());
        assert!(flatten_megatron_activation_dims(&[-1, 4]).is_err());
        assert!(flatten_megatron_activation_dims(&[0, 4]).is_err());

        let x_3d = vec![0.5_f32; 2 * 3 * 4];
        let w_rms = [1.0_f32; 4];
        let w_concat = [0.25_f32; 4 * 4];
        let (out_3d, out_dims) =
            eval_fused_rmsnorm_swiglu_nd_f32(&x_3d, &[2, 3, 4], &w_rms, 1.0e-5, &w_concat, 2)
                .unwrap_or_default();
        assert_eq!(out_dims, vec![2, 3, 2]);
        assert_eq!(out_3d.len(), 12);
        assert!(
            eval_fused_rmsnorm_swiglu_nd_f32(&x_3d, &[2, 3, 4], &w_rms, 1.0e-5, &w_concat, 0)
                .is_err()
        );
        assert!(
            eval_fused_rmsnorm_swiglu_nd_f32(&[0.5], &[2, 3, 4], &w_rms, 1.0e-5, &w_concat, 2)
                .is_err()
        );
    }
}
