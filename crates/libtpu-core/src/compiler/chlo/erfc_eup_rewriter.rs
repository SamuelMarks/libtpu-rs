//! Direct hardware EUP folding for `jaxlib` portable-artifact `@mhlo.erf` / `@mhlo.erfc`
//! `custom_call`s and MLIR C++ `ChloLegalizeToStablehloPass` Chebyshev `erfc` expansions (`#11`).
//!
//! When JAX serializes a StableHLO portable artifact before `PJRT_Client_Compile`, MLIR C++'s
//! `ChloLegalizeToStablehloPass` rewrites `chlo.erf(%x)` into `stablehlo.custom_call @mhlo.erf(%x)`
//! and expands `chlo.erfc(%x)` into a `92`-instruction rational Chebyshev polynomial subgraph.
//! Under `direct_eup_lowering == true`, [`fold_portable_artifact_erf_erfc_in_region`] collapses both
//! patterns directly into single-instruction [`TpuOpCode::Erf`] and [`TpuOpCode::Erfc`] hardware
//! EUP operations and prunes dead polynomial temporaries.

use std::collections::{BTreeMap, BTreeSet};

use crate::compiler::ast::{
    AstOpKind, AstOperand, AstOperation, AstRegion, DenseElementsAttr, DialectKind, MlirAttribute,
};
use crate::compiler::opcode::TpuOpCode;

/// Rewrites `@mhlo.erf` / `@chlo.erf` / `@mhlo.erfc` / `@chlo.erfc` `custom_call`s and folds
/// MLIR C++ `ChloLegalizeToStablehloPass` 92-op `erfc(%x)` polynomial expansions inside `region`
/// into single [`TpuOpCode::Erf`] / [`TpuOpCode::Erfc`] operations.
///
/// # Arguments
///
/// * `region` - Mutable [`AstRegion`] to optimize when `direct_eup_lowering == true`.
pub(super) fn fold_portable_artifact_erf_erfc_in_region(region: &mut AstRegion) {
    for block in &mut region.blocks {
        for op in &mut block.operations {
            for nested in &mut op.regions {
                fold_portable_artifact_erf_erfc_in_region(nested);
            }
        }
        rewrite_block_erf_erfc_ops(&mut block.operations);
    }
}

/// Extracts the scalar `f64` splat value from a `stablehlo.constant` [`AstOperation`], if uniform.
///
/// # Arguments
///
/// * `op` - Candidate `constant` [`AstOperation`].
fn extract_splat_f64_constant(op: &AstOperation) -> Option<f64> {
    if op.mnemonic != "constant" {
        return None;
    }
    match op.attributes.get("value")? {
        MlirAttribute::Float { value, .. } => Some(*value),
        MlirAttribute::DenseElements(DenseElementsAttr {
            values_f64,
            is_splat,
            ..
        }) => {
            let &first = values_f64.first()?;
            if *is_splat || values_f64.iter().all(|&v| (v - first).abs() <= 1.0e-12) {
                Some(first)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Matches an MLIR C++ `ChloLegalizeToStablehloPass` Chebyshev `erfc(%x)` `select` root against
/// `def_op_by_ssa` and `const_by_ssa`, returning `Some(%x)` when verified.
///
/// # Arguments
///
/// * `op` - Candidate `select` root [`AstOperation`].
/// * `def_op_by_ssa` - Single-result SSA definition table for the enclosing block.
/// * `const_by_ssa` - Uniform scalar `f64` constant value table for the enclosing block.
fn match_chebyshev_erfc_select_root(
    op: &AstOperation,
    def_op_by_ssa: &BTreeMap<&str, &AstOperation>,
    const_by_ssa: &BTreeMap<String, f64>,
) -> Option<AstOperand> {
    if op.mnemonic != "select" {
        return None;
    }
    let [pred_opnd, on_true_opnd, _] = op.operands.as_slice() else {
        return None;
    };
    let cmp_op = def_op_by_ssa
        .get(pred_opnd.name.as_str())
        .copied()
        .filter(|c| c.mnemonic == "compare")?;
    let [abs_opnd, one_opnd] = cmp_op.operands.as_slice() else {
        return None;
    };
    if !const_by_ssa
        .get(&one_opnd.name)
        .is_some_and(|&v| (v - 1.0).abs() < 1.0e-6)
    {
        return None;
    }
    let abs_op = def_op_by_ssa
        .get(abs_opnd.name.as_str())
        .copied()
        .filter(|a| a.mnemonic == "abs")?;
    let [x_operand] = abs_op.operands.as_slice() else {
        return None;
    };

    let sub_op = def_op_by_ssa
        .get(on_true_opnd.name.as_str())
        .copied()
        .filter(|s| s.mnemonic == "subtract")?;
    let [sub_lhs, sub_rhs] = sub_op.operands.as_slice() else {
        return None;
    };
    if !const_by_ssa
        .get(&sub_lhs.name)
        .is_some_and(|&v| (v - 1.0).abs() < 1.0e-6)
    {
        return None;
    }
    let mul_op = def_op_by_ssa
        .get(sub_rhs.name.as_str())
        .copied()
        .filter(|m| m.mnemonic == "multiply")?;
    let [mul_lhs, mul_rhs] = mul_op.operands.as_slice() else {
        return None;
    };
    let poly_add_name = if mul_lhs.name == x_operand.name {
        mul_rhs.name.as_str()
    } else if mul_rhs.name == x_operand.name {
        mul_lhs.name.as_str()
    } else {
        return None;
    };
    let add_op = def_op_by_ssa
        .get(poly_add_name)
        .copied()
        .filter(|a| a.mnemonic == "add")?;
    let has_two_over_sqrt_pi = add_op.operands.iter().any(|o| {
        const_by_ssa
            .get(&o.name)
            .is_some_and(|&v| (v - 1.128_379_11).abs() < 1.0e-5)
    });
    has_two_over_sqrt_pi.then(|| x_operand.clone())
}

/// Rewrites `@mhlo.erf`/`@mhlo.erfc` `custom_call`s and folds `ChloLegalizeToStablehloPass`
/// `erfc` Chebyshev `select` roots in `ops`, pruning dead polynomial temporaries.
///
/// # Arguments
///
/// * `ops` - Mutable block operation list.
fn rewrite_block_erf_erfc_ops(ops: &mut Vec<AstOperation>) {
    // Pass 1: Direct `@mhlo.erf` / `@chlo.erf` / `@mhlo.erfc` / `@chlo.erfc` custom_call folding.
    for op in ops.iter_mut() {
        if op.mnemonic == "custom_call"
            && op.operands.len() == 1
            && let Some(MlirAttribute::String(target)) = op.attributes.get("call_target_name")
        {
            let mapped = match target.trim_start_matches('@') {
                "mhlo.erf" | "chlo.erf" => Some(("erf", TpuOpCode::Erf)),
                "mhlo.erfc" | "chlo.erfc" => Some(("erfc", TpuOpCode::Erfc)),
                _ => None,
            };
            if let Some((mnemonic, hw_op)) = mapped {
                op.dialect = DialectKind::StableHlo;
                op.mnemonic = String::from(mnemonic);
                op.op_kind = AstOpKind::HardwareOp(hw_op);
                op.attributes.clear();
            }
        }
    }

    // Quick exit when the block is too small to contain MLIR C++'s 92-op `erfc` expansion
    // or lacks both signature Chebyshev constants (`2 / sqrt(pi) ≈ 1.12837911` and `-88.7228394`).
    if ops.len() < 30 {
        return;
    }
    let mut const_by_ssa: BTreeMap<String, f64> = BTreeMap::new();
    let mut has_two_over_sqrt_pi = false;
    let mut has_exp_underflow_clamp = false;
    for op in ops.iter() {
        if let Some(val) = extract_splat_f64_constant(op)
            && let Some(res) = op.results.first()
        {
            if (val - 1.128_379_11).abs() < 1.0e-5 {
                has_two_over_sqrt_pi = true;
            }
            if (val - (-88.722_839_4)).abs() < 1.0e-3 {
                has_exp_underflow_clamp = true;
            }
            const_by_ssa.insert(res.name.clone(), val);
        }
    }
    if !has_two_over_sqrt_pi || !has_exp_underflow_clamp {
        return;
    }

    let rewrite_targets: Vec<(usize, AstOperand)> = {
        let mut def_op_by_ssa: BTreeMap<&str, &AstOperation> = BTreeMap::new();
        for op in ops.iter() {
            if let [single_res] = op.results.as_slice() {
                def_op_by_ssa.insert(single_res.name.as_str(), op);
            }
        }
        ops.iter()
            .enumerate()
            .filter_map(|(idx, op)| {
                match_chebyshev_erfc_select_root(op, &def_op_by_ssa, &const_by_ssa)
                    .map(|x_opnd| (idx, x_opnd))
            })
            .collect()
    };

    let folded_any = !rewrite_targets.is_empty();
    for (target_idx, x_opnd) in rewrite_targets {
        for op in ops.iter_mut().skip(target_idx).take(1) {
            let res_ty = op.signature.results.first().cloned();
            op.dialect = DialectKind::StableHlo;
            op.mnemonic = String::from("erfc");
            op.op_kind = AstOpKind::HardwareOp(TpuOpCode::Erfc);
            op.operands = vec![x_opnd.clone()];
            op.attributes.clear();
            if let Some(ty) = res_ty {
                op.signature.inputs = vec![ty];
            }
        }
    }

    if folded_any {
        prune_dead_pure_ops_reverse(ops);
    }
}

/// Backward liveness sweep pruning side-effect-free operations whose SSA results have zero users.
///
/// # Arguments
///
/// * `ops` - Mutable block operation list.
fn prune_dead_pure_ops_reverse(ops: &mut Vec<AstOperation>) {
    let mut live_ssa: BTreeSet<String> = BTreeSet::new();
    let mut keep_flags = vec![false; ops.len()];
    for (op, keep) in ops.iter().rev().zip(keep_flags.iter_mut().rev()) {
        let is_terminator_or_impure = !op.regions.is_empty()
            || op.results.is_empty()
            || matches!(
                op.mnemonic.as_str(),
                "return" | "custom_call" | "infeed" | "outfeed" | "send" | "recv"
            );
        let any_result_live = op.results.iter().any(|r| live_ssa.contains(&r.name));
        if is_terminator_or_impure || any_result_live {
            *keep = true;
            for opnd in &op.operands {
                live_ssa.insert(opnd.name.clone());
            }
        }
    }
    let mut keep_iter = keep_flags.into_iter();
    ops.retain(|_| keep_iter.next().unwrap_or(true));
}

/// Unit tests covering constant-extraction arms, Chebyshev `select`-root guards, and region liveness.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod erfc_eup_rewriter_cov_tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::compiler::ast::{AstBlock, AstFunctionType, AstOpResult};
    use crate::compiler::lexer::TokenSpan;
    use crate::types::ElementType;

    /// Builds a minimal [`AstOperand`] referencing `name`.
    ///
    /// # Arguments
    ///
    /// * `name` - SSA value identifier (e.g. `"%x"`).
    fn opnd(name: &str) -> AstOperand {
        AstOperand {
            name: String::from(name),
            result_index: None,
            span: TokenSpan::default(),
        }
    }

    /// Builds a minimal `StableHLO` [`AstOperation`] with empty signature results.
    ///
    /// # Arguments
    ///
    /// * `res` - Optional single SSA result name.
    /// * `mnemonic` - Operation mnemonic.
    /// * `operands` - Input SSA operand names.
    /// * `attrs` - Operation attribute map.
    fn make_op(
        res: Option<&str>,
        mnemonic: &str,
        operands: &[&str],
        attrs: BTreeMap<String, MlirAttribute>,
    ) -> AstOperation {
        AstOperation {
            results: res
                .into_iter()
                .map(|nm| AstOpResult {
                    name: String::from(nm),
                    count: 1,
                })
                .collect(),
            dialect: DialectKind::StableHlo,
            mnemonic: String::from(mnemonic),
            op_kind: AstOpKind::HardwareOp(TpuOpCode::Identity),
            operands: operands.iter().copied().map(opnd).collect(),
            regions: Vec::new(),
            successors: Vec::new(),
            attributes: attrs,
            signature: AstFunctionType::default(),
            location: None,
            span: TokenSpan::default(),
        }
    }

    /// Builds a `constant` [`AstOperation`] carrying a `"value"` attribute.
    ///
    /// # Arguments
    ///
    /// * `res` - Optional single SSA result name.
    /// * `val_attr` - Attribute stored under `"value"`.
    fn make_const_attr(res: Option<&str>, val_attr: MlirAttribute) -> AstOperation {
        let mut attrs = BTreeMap::new();
        attrs.insert(String::from("value"), val_attr);
        make_op(res, "constant", &[], attrs)
    }

    /// Verifies `extract_splat_f64_constant` (`Float`, non-splat uniform `DenseElements`, non-float
    /// fallback, resultless constant) and missing-clamp early exit in `rewrite_block_erf_erfc_ops`.
    #[test]
    fn test_constant_extraction_variants_and_missing_clamp_exit() {
        let mut ops = vec![
            make_const_attr(
                Some("%c_pi"),
                MlirAttribute::Float {
                    value: 1.128_379_11,
                    ty: Some(ElementType::F32),
                },
            ),
            make_const_attr(
                None,
                MlirAttribute::Float {
                    value: 1.0,
                    ty: Some(ElementType::F32),
                },
            ),
            make_const_attr(
                Some("%c_uniform"),
                MlirAttribute::DenseElements(DenseElementsAttr {
                    values_f64: vec![1.0, 1.0],
                    raw_bytes: None,
                    is_splat: false,
                    tensor_type: None,
                }),
            ),
            make_const_attr(
                Some("%c_empty_dense"),
                MlirAttribute::DenseElements(DenseElementsAttr {
                    values_f64: Vec::new(),
                    raw_bytes: None,
                    is_splat: false,
                    tensor_type: None,
                }),
            ),
            make_op(Some("%c_no_value"), "constant", &[], BTreeMap::new()),
            make_const_attr(Some("%c_str"), MlirAttribute::String(String::from("noop"))),
        ];
        while ops.len() < 32 {
            let nm = format!("%pad_{}", ops.len());
            ops.push(make_op(Some(&nm), "negate", &["%x"], BTreeMap::new()));
        }
        let mut region = AstRegion {
            blocks: vec![AstBlock {
                operations: ops,
                ..AstBlock::default()
            }],
            ..AstRegion::default()
        };
        fold_portable_artifact_erf_erfc_in_region(&mut region);
        assert_eq!(region.blocks.first().map_or(0, |b| b.operations.len()), 32);
    }

    /// Constructs the 38-op negative guard sequence for `match_chebyshev_erfc_select_root`.
    fn build_chebyshev_negative_guard_ops() -> Vec<AstOperation> {
        let f_attr = |v: f64| MlirAttribute::Float {
            value: v,
            ty: Some(ElementType::F32),
        };
        let mut neg_ops = vec![
            make_const_attr(Some("%c_pi"), f_attr(1.128_379_11)),
            make_const_attr(Some("%c_clamp"), f_attr(-88.722_839_4)),
            make_const_attr(Some("%c1"), f_attr(1.0)),
            make_const_attr(Some("%c2"), f_attr(2.0)),
            make_op(Some("%abs_ok"), "abs", &["%x"], BTreeMap::new()),
            make_op(Some("%abs_2op"), "abs", &["%x", "%x"], BTreeMap::new()),
            make_op(Some("%cmp_1op"), "compare", &["%abs_ok"], BTreeMap::new()),
            make_op(
                Some("%cmp_c2"),
                "compare",
                &["%abs_ok", "%c2"],
                BTreeMap::new(),
            ),
            make_op(
                Some("%cmp_bad_abs"),
                "compare",
                &["%abs_2op", "%c1"],
                BTreeMap::new(),
            ),
            make_op(
                Some("%cmp_ok"),
                "compare",
                &["%abs_ok", "%c1"],
                BTreeMap::new(),
            ),
            make_op(Some("%poly_add"), "add", &["%c_pi", "%x"], BTreeMap::new()),
            make_op(Some("%mul_1op"), "multiply", &["%x"], BTreeMap::new()),
            make_op(
                Some("%mul_other"),
                "multiply",
                &["%c1", "%c2"],
                BTreeMap::new(),
            ),
            make_op(
                Some("%mul_ok"),
                "multiply",
                &["%poly_add", "%x"],
                BTreeMap::new(),
            ),
            make_op(Some("%sub_1op"), "subtract", &["%c1"], BTreeMap::new()),
            make_op(
                Some("%sub_c2"),
                "subtract",
                &["%c2", "%mul_ok"],
                BTreeMap::new(),
            ),
            make_op(
                Some("%sub_mul1"),
                "subtract",
                &["%c1", "%mul_1op"],
                BTreeMap::new(),
            ),
            make_op(
                Some("%sub_mul_oth"),
                "subtract",
                &["%c1", "%mul_other"],
                BTreeMap::new(),
            ),
            make_op(Some("%not_op"), "negate", &["%x"], BTreeMap::new()),
            make_op(
                Some("%cmp_not_abs"),
                "compare",
                &["%not_op", "%c1"],
                BTreeMap::new(),
            ),
            make_op(
                Some("%sub_not_mul"),
                "subtract",
                &["%c1", "%not_op"],
                BTreeMap::new(),
            ),
            make_op(
                Some("%mul_not_add"),
                "multiply",
                &["%not_op", "%x"],
                BTreeMap::new(),
            ),
            make_op(
                Some("%sub_mul_not_add"),
                "subtract",
                &["%c1", "%mul_not_add"],
                BTreeMap::new(),
            ),
            make_op(
                Some("%s_arity"),
                "select",
                &["%cmp_ok", "%sub_c2"],
                BTreeMap::new(),
            ),
        ];
        for (res, cond, t_val) in [
            ("%s_cmp1", "%cmp_1op", "%sub_c2"),
            ("%s_cmp2", "%cmp_c2", "%sub_c2"),
            ("%s_abs2", "%cmp_bad_abs", "%sub_c2"),
            ("%s_sub1", "%cmp_ok", "%sub_1op"),
            ("%s_sub2", "%cmp_ok", "%sub_c2"),
            ("%s_mul1", "%cmp_ok", "%sub_mul1"),
            ("%s_mulo", "%cmp_ok", "%sub_mul_oth"),
            ("%s_ncmp", "%not_op", "%sub_c2"),
            ("%s_nabs", "%cmp_not_abs", "%sub_c2"),
            ("%s_nsub", "%cmp_ok", "%not_op"),
            ("%s_nmul", "%cmp_ok", "%sub_not_mul"),
            ("%s_nadd", "%cmp_ok", "%sub_mul_not_add"),
        ] {
            neg_ops.push(make_op(
                Some(res),
                "select",
                &[cond, t_val, "%x"],
                BTreeMap::new(),
            ));
        }
        while neg_ops.len() < 38 {
            let nm = format!("%fill_{}", neg_ops.len());
            neg_ops.push(make_op(Some(&nm), "negate", &["%x"], BTreeMap::new()));
        }
        neg_ops
    }

    /// Verifies all negative `match_chebyshev_erfc_select_root` guards (`folded_any == false`)
    /// as well as empty-signature folding (`res_ty == None`) and region-bearing op retention.
    #[test]
    fn test_chebyshev_select_root_negative_guards_and_empty_sig_region_keep() {
        let neg_ops = build_chebyshev_negative_guard_ops();
        let mut neg_region = AstRegion {
            blocks: vec![AstBlock {
                operations: neg_ops.clone(),
                ..AstBlock::default()
            }],
            ..AstRegion::default()
        };
        fold_portable_artifact_erf_erfc_in_region(&mut neg_region);
        assert_eq!(
            neg_region.blocks.first().map_or(0, |b| b.operations.len()),
            38
        );

        let mut pos_ops = neg_ops;
        let mut region_bearing = make_op(Some("%with_reg"), "while", &["%x"], BTreeMap::new());
        region_bearing.regions.push(AstRegion::default());
        pos_ops.push(region_bearing);
        pos_ops.push(make_op(
            Some("%sub_ok"),
            "subtract",
            &["%c1", "%mul_ok"],
            BTreeMap::new(),
        ));
        pos_ops.push(make_op(
            Some("%erfc_out"),
            "select",
            &["%cmp_ok", "%sub_ok", "%x"],
            BTreeMap::new(),
        ));
        pos_ops.push(make_op(None, "return", &["%erfc_out"], BTreeMap::new()));

        let mut pos_region = AstRegion {
            blocks: vec![AstBlock {
                operations: pos_ops,
                ..AstBlock::default()
            }],
            ..AstRegion::default()
        };
        fold_portable_artifact_erf_erfc_in_region(&mut pos_region);
        let empty_slice: &[AstOperation] = &[];
        let final_ops = pos_region
            .blocks
            .first()
            .map_or(empty_slice, |b| b.operations.as_slice());
        assert!(final_ops.iter().any(|o| o.mnemonic == "erfc"));
        assert!(final_ops.iter().any(|o| o.mnemonic == "while"));
    }
}
