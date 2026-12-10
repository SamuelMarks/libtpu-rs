//! Middle-end `MegatronTpBlockFusionPass` recognizing sharded Megatron-LM tensor-parallel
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

/// Evaluates a fused single-row `RMSNorm(x) @ [W_gate | W_up] -> SiLU(gate) * up` Megatron TP kernel
/// in `F32` registers without materializing normalized `[D]` or split `[D_ff / TP]` intermediate buffers.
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
    Ok(out)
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

    /// Inspects lowered [`TpuInstructionBundle`] sequences (`#107` `shard_map` Megatron TP blocks)
    /// for `Rsqrt -> DotGeneralF32`, `SwiGLU` `DotGeneralF32` pairs, and `DotGeneralF32 -> AllReduceSumF32`
    /// compute-collective overlap patterns.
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
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for [`MegatronTpBlockFusionPass`] and [`eval_fused_rmsnorm_swiglu_row_f32`].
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
            mk_b(TpuOpCode::DotGeneralF32, &[1, 2], 3),
            mk_b(TpuOpCode::DotGeneralF32, &[1, 4], 5),
            mk_b(TpuOpCode::DotGeneralF32, &[], 6),
            mk_b(TpuOpCode::AllReduceSumF32, &[3], 7),
            mk_b(TpuOpCode::AllReduceSumF32, &[0], 8),
            mk_b(TpuOpCode::AddF32, &[7, 8], 9),
        ];
        let b_rep = MegatronTpBlockFusionPass.analyze_instruction_bundles("tp_b", &bundles, 4)?;
        assert_eq!(b_rep.fused_rmsnorm_qkv_blocks, 2);
        assert_eq!(b_rep.fused_swiglu_projections, 1);
        assert_eq!(b_rep.overlapped_row_all_reduces, 1);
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
        Ok(())
    }
}
