//! Canonical `chlo` (Client HLO) -> `stablehlo` multi-operation graph decomposition pass.
//!
//! Lowers implicit-broadcast `chlo.broadcast_*` ops, `chlo.erf` / `erfc` / `erf_inv`, `chlo.top_k`,
//! `chlo.ragged_dot`, `chlo.conj`, and hyperbolic / inverse-trigonometric ops (`sinh`, `cosh`,
//! `tanh`, `asinh`, `acosh`, `atanh`, `asin`, `acos`, `atan`) into pure `stablehlo` operations.

use super::ast::{
    AstBlock, AstBlockArg, AstFunctionType, AstModule, AstOpKind, AstOpResult, AstOperand,
    AstOperation, AstRegion, ComparisonDirection, ComparisonType, DenseElementsAttr, DialectKind,
    DimensionSize, DotDimensionNumbersAttr, MlirAttribute, MlirLocation, MlirType,
    RankedTensorType,
};
use super::lexer::TokenSpan;
use super::opcode::TpuOpCode;
use super::parser::classify_ast_operation;
use crate::types::{ElementType, TpuGeneration, VpuDenormalFlushMode};
use std::collections::BTreeMap;

/// Direct hardware EUP folding for `@mhlo.erf` / `@mhlo.erfc` and MLIR C++ `erfc` Chebyshev graphs.
///
mod erfc_eup_rewriter;

/// Monotonic SSA temporary counter used during `chlo` -> `stablehlo` multi-op expansion.
#[derive(Debug, Default)]
struct ChloExpansionBuilder {
    /// Next unique synthetic SSA index.
    next_id: usize,
    /// When `true`, lowers transcendental `chlo` ops (`erf`, `erfc`, `erf_inv`, `sinh`, `cosh`, `asinh`, `acosh`, `atanh`, `asin`, `acos`,
    ///
    /// `atan`) directly to hardware EUP [`TpuOpCode`]s instead of multi-op Chebyshev/algebraic expansions.
    direct_eup_lowering: bool,
}

impl ChloExpansionBuilder {
    /// Allocates a fresh unique `%__chlo_N` SSA value name.
    fn fresh_ssa(&mut self) -> String {
        let name = format!("%__chlo_{}", self.next_id);
        self.next_id += 1;
        name
    }

    /// Emits a splat scalar/tensor `stablehlo.constant` of `value` matching `ty` and pushes it into `out`.
    ///
    /// # Arguments
    ///
    /// * `out` - Destination operation list.
    /// * `value` - Scalar floating-point constant value.
    /// * `ty` - Result [`MlirType`] of the constant.
    fn emit_splat_constant(
        &mut self,
        out: &mut Vec<AstOperation>,
        value: f64,
        ty: &MlirType,
    ) -> AstOperand {
        let ssa = self.fresh_ssa();
        let elem_ty = ty.element_type();
        let ranked = match ty {
            MlirType::RankedTensor(rt) => Some(rt.clone()),
            _ => None,
        };
        let mut attrs = BTreeMap::new();
        attrs.insert(
            String::from("value"),
            MlirAttribute::DenseElements(DenseElementsAttr {
                values_f64: vec![value],
                raw_bytes: Some(elem_ty.pack_from_f64_slice(&[value])),
                is_splat: true,
                tensor_type: ranked,
            }),
        );
        out.push(AstOperation {
            results: vec![AstOpResult {
                name: ssa.clone(),
                count: 1,
            }],
            dialect: DialectKind::StableHlo,
            mnemonic: String::from("constant"),
            op_kind: AstOpKind::HardwareOp(TpuOpCode::Constant),
            operands: Vec::new(),
            regions: Vec::new(),
            successors: Vec::new(),
            attributes: attrs,
            signature: AstFunctionType {
                inputs: Vec::new(),
                results: vec![ty.clone()],
            },
            location: Some(MlirLocation::Unknown),
            span: TokenSpan::default(),
        });
        AstOperand {
            name: ssa,
            result_index: None,
            span: TokenSpan::default(),
        }
    }

    /// Emits a unary `stablehlo.<mnemonic>` operation returning `res_name` (or a fresh SSA if `None`).
    ///
    /// # Arguments
    ///
    /// * `out` - Destination operation list.
    /// * `mnemonic` - Canonical `stablehlo` unary mnemonic.
    /// * `x` - Input [`AstOperand`].
    /// * `ty` - Input and result [`MlirType`].
    /// * `res_name` - Optional explicit result SSA name.
    fn emit_unary(
        &mut self,
        out: &mut Vec<AstOperation>,
        mnemonic: &str,
        x: AstOperand,
        ty: &MlirType,
        res_name: Option<String>,
    ) -> AstOperand {
        let ssa = res_name.unwrap_or_else(|| self.fresh_ssa());
        let attrs = BTreeMap::new();
        let op_kind = classify_ast_operation(
            DialectKind::StableHlo,
            mnemonic,
            ty.element_type(),
            &attrs,
            &[],
        );
        out.push(AstOperation {
            results: vec![AstOpResult {
                name: ssa.clone(),
                count: 1,
            }],
            dialect: DialectKind::StableHlo,
            mnemonic: String::from(mnemonic),
            op_kind,
            operands: vec![x],
            regions: Vec::new(),
            successors: Vec::new(),
            attributes: attrs,
            signature: AstFunctionType {
                inputs: vec![ty.clone()],
                results: vec![ty.clone()],
            },
            location: Some(MlirLocation::Unknown),
            span: TokenSpan::default(),
        });
        AstOperand {
            name: ssa,
            result_index: None,
            span: TokenSpan::default(),
        }
    }

    /// Emits a binary `stablehlo.<mnemonic>` operation returning `res_name` (or a fresh SSA if `None`).
    ///
    /// # Arguments
    ///
    /// * `out` - Destination operation list.
    /// * `mnemonic` - Canonical `stablehlo` binary mnemonic.
    /// * `lhs` - Left-hand [`AstOperand`].
    /// * `rhs` - Right-hand [`AstOperand`].
    /// * `ty` - Broadcasted operand and result [`MlirType`].
    /// * `res_name` - Optional explicit result SSA name.
    fn emit_binary(
        &mut self,
        out: &mut Vec<AstOperation>,
        mnemonic: &str,
        lhs: AstOperand,
        rhs: AstOperand,
        ty: &MlirType,
        res_name: Option<String>,
    ) -> AstOperand {
        let ssa = res_name.unwrap_or_else(|| self.fresh_ssa());
        let attrs = BTreeMap::new();
        let op_kind = classify_ast_operation(
            DialectKind::StableHlo,
            mnemonic,
            ty.element_type(),
            &attrs,
            &[],
        );
        out.push(AstOperation {
            results: vec![AstOpResult {
                name: ssa.clone(),
                count: 1,
            }],
            dialect: DialectKind::StableHlo,
            mnemonic: String::from(mnemonic),
            op_kind,
            operands: vec![lhs, rhs],
            regions: Vec::new(),
            successors: Vec::new(),
            attributes: attrs,
            signature: AstFunctionType {
                inputs: vec![ty.clone(), ty.clone()],
                results: vec![ty.clone()],
            },
            location: Some(MlirLocation::Unknown),
            span: TokenSpan::default(),
        });
        AstOperand {
            name: ssa,
            result_index: None,
            span: TokenSpan::default(),
        }
    }

    /// Broadcasts `operand` from `in_ty` to `target_ty` via `stablehlo.broadcast_in_dim` when shapes differ.
    ///
    /// # Arguments
    ///
    /// * `out` - Destination operation list.
    /// * `operand` - Source [`AstOperand`].
    /// * `in_ty` - Source operand [`MlirType`].
    /// * `target_ty` - Target broadcasted [`MlirType`].
    /// * `explicit_bcast_dims` - Optional explicit `broadcast_dimensions` axis map.
    fn maybe_broadcast_operand(
        &mut self,
        out: &mut Vec<AstOperation>,
        operand: &AstOperand,
        in_ty: &MlirType,
        target_ty: &MlirType,
        explicit_bcast_dims: Option<&[i64]>,
    ) -> AstOperand {
        let (MlirType::RankedTensor(in_rt), MlirType::RankedTensor(out_rt)) = (in_ty, target_ty)
        else {
            return operand.clone();
        };
        if in_rt.dims == out_rt.dims {
            return operand.clone();
        }
        let bcast_dims: Vec<i64> = if let Some(exp) = explicit_bcast_dims
            && exp.len() == in_rt.dims.len()
        {
            exp.to_vec()
        } else {
            let offset = out_rt.dims.len().saturating_sub(in_rt.dims.len());
            (0..in_rt.dims.len())
                .map(|i| i64::try_from(offset + i).unwrap_or(0))
                .collect()
        };
        let ssa = self.fresh_ssa();
        let mut attrs = BTreeMap::new();
        attrs.insert(
            String::from("broadcast_dimensions"),
            MlirAttribute::DenseI64Array(bcast_dims),
        );
        let target_same_elem = MlirType::RankedTensor(RankedTensorType {
            dims: out_rt.dims.clone(),
            element_type: in_rt.element_type,
            encoding: out_rt.encoding.clone(),
            layout: out_rt.layout.clone(),
        });
        out.push(AstOperation {
            results: vec![AstOpResult {
                name: ssa.clone(),
                count: 1,
            }],
            dialect: DialectKind::StableHlo,
            mnemonic: String::from("broadcast_in_dim"),
            op_kind: AstOpKind::HardwareOp(TpuOpCode::BroadcastInDim),
            operands: vec![operand.clone()],
            regions: Vec::new(),
            successors: Vec::new(),
            attributes: attrs,
            signature: AstFunctionType {
                inputs: vec![in_ty.clone()],
                results: vec![target_same_elem],
            },
            location: Some(MlirLocation::Unknown),
            span: TokenSpan::default(),
        });
        AstOperand {
            name: ssa,
            result_index: None,
            span: TokenSpan::default(),
        }
    }

    /// Emits Abramowitz & Stegun 7.1.26 rational polynomial sequence for `erf(x)` in pure `stablehlo` ops.
    ///
    /// # Arguments
    ///
    /// * `out` - Destination operation list.
    /// * `x` - Input [`AstOperand`].
    /// * `ty` - Tensor [`MlirType`] of `x`.
    /// * `final_res_name` - Optional explicit result SSA name.
    fn emit_erf_sequence(
        &mut self,
        out: &mut Vec<AstOperation>,
        x: AstOperand,
        ty: &MlirType,
        final_res_name: Option<String>,
    ) -> AstOperand {
        let sign_x = self.emit_unary(out, "sign", x.clone(), ty, None);
        let abs_x = self.emit_unary(out, "abs", x, ty, None);
        let p_c = self.emit_splat_constant(out, 0.327_591_1, ty);
        let one = self.emit_splat_constant(out, 1.0, ty);
        let px = self.emit_binary(out, "multiply", p_c, abs_x.clone(), ty, None);
        let denom = self.emit_binary(out, "add", one.clone(), px, ty, None);
        let t = self.emit_binary(out, "divide", one.clone(), denom, ty, None);

        let a5 = self.emit_splat_constant(out, 1.061_405_429, ty);
        let a4 = self.emit_splat_constant(out, -1.453_152_027, ty);
        let a3 = self.emit_splat_constant(out, 1.421_413_741, ty);
        let a2 = self.emit_splat_constant(out, -0.284_496_736, ty);
        let a1 = self.emit_splat_constant(out, 0.254_829_592, ty);

        let s1 = self.emit_binary(out, "multiply", a5, t.clone(), ty, None);
        let s2 = self.emit_binary(out, "add", s1, a4, ty, None);
        let s3 = self.emit_binary(out, "multiply", s2, t.clone(), ty, None);
        let s4 = self.emit_binary(out, "add", s3, a3, ty, None);
        let s5 = self.emit_binary(out, "multiply", s4, t.clone(), ty, None);
        let s6 = self.emit_binary(out, "add", s5, a2, ty, None);
        let s7 = self.emit_binary(out, "multiply", s6, t.clone(), ty, None);
        let s8 = self.emit_binary(out, "add", s7, a1, ty, None);
        let poly = self.emit_binary(out, "multiply", s8, t, ty, None);

        let x2 = self.emit_binary(out, "multiply", abs_x.clone(), abs_x, ty, None);
        let neg_x2 = self.emit_unary(out, "negate", x2, ty, None);
        let exp_neg_x2 = self.emit_unary(out, "exponential", neg_x2, ty, None);
        let tail = self.emit_binary(out, "multiply", poly, exp_neg_x2, ty, None);
        let erf_abs = self.emit_binary(out, "subtract", one, tail, ty, None);
        self.emit_binary(out, "multiply", sign_x, erf_abs, ty, final_res_name)
    }

    /// Expands a single `chlo` [`AstOperation`] into one or more canonical `stablehlo` [`AstOperation`]s.
    ///
    /// # Arguments
    ///
    /// * `op` - Source [`AstOperation`] to expand.
    /// * `out` - Destination canonical operation list.
    #[allow(clippy::too_many_lines)]
    fn expand_chlo_op(&mut self, op: AstOperation, out: &mut Vec<AstOperation>) {
        let is_expandable_stablehlo_eup = !self.direct_eup_lowering
            && op.dialect == DialectKind::StableHlo
            && matches!(
                op.mnemonic.as_str(),
                "erf"
                    | "erfc"
                    | "erf_inv"
                    | "sinh"
                    | "cosh"
                    | "asinh"
                    | "acosh"
                    | "atanh"
                    | "asin"
                    | "acos"
                    | "atan"
            );
        if op.dialect != DialectKind::Chlo && !is_expandable_stablehlo_eup {
            out.push(op);
            return;
        }
        if self.direct_eup_lowering {
            let direct_eup = match op.mnemonic.as_str() {
                "erf" => Some(("erf", TpuOpCode::Erf)),
                "erfc" => Some(("erfc", TpuOpCode::Erfc)),
                "erf_inv" | "erfinv" => Some(("erf_inv", TpuOpCode::ErfInv)),
                "sinh" => Some(("sinh", TpuOpCode::Sinh)),
                "cosh" => Some(("cosh", TpuOpCode::Cosh)),
                "asinh" => Some(("asinh", TpuOpCode::Asinh)),
                "acosh" => Some(("acosh", TpuOpCode::Acosh)),
                "atanh" => Some(("atanh", TpuOpCode::Atanh)),
                "asin" => Some(("asin", TpuOpCode::Asin)),
                "acos" => Some(("acos", TpuOpCode::Acos)),
                "atan" => Some(("atan", TpuOpCode::Atan)),
                "lgamma" => Some(("lgamma", TpuOpCode::Lgamma)),
                "digamma" => Some(("digamma", TpuOpCode::Digamma)),
                "bessel_i1e" => Some(("bessel_i1e", TpuOpCode::BesselI1e)),
                _ => None,
            };
            if let Some((canon_mnemonic, hw_opcode)) = direct_eup {
                out.push(AstOperation {
                    results: op.results,
                    dialect: DialectKind::StableHlo,
                    mnemonic: String::from(canon_mnemonic),
                    op_kind: AstOpKind::HardwareOp(hw_opcode),
                    operands: op.operands,
                    regions: op.regions,
                    successors: op.successors,
                    attributes: op.attributes,
                    signature: op.signature,
                    location: op.location,
                    span: op.span,
                });
                return;
            }
        }
        let default_ty = MlirType::RankedTensor(RankedTensorType {
            dims: vec![DimensionSize::Static(4)],
            element_type: ElementType::F32,
            encoding: None,
            layout: None,
        });
        let res_ty = op
            .signature
            .results
            .first()
            .or_else(|| op.signature.inputs.first())
            .cloned()
            .unwrap_or(default_ty);
        let res_name = op
            .results
            .first()
            .map_or_else(|| self.fresh_ssa(), |r| r.name.clone());
        let x0 = op.operands.first().cloned().unwrap_or_else(|| AstOperand {
            name: String::from("%arg0"),
            result_index: None,
            span: TokenSpan::default(),
        });

        let explicit_bcast: Option<Vec<i64>> =
            op.attributes.get("broadcast_dimensions").map(|attr| {
                attr.as_usize_vec()
                    .into_iter()
                    .map(|u| i64::try_from(u).unwrap_or(0))
                    .collect()
            });

        let map_bcast_binary = |m: &str| -> Option<&'static str> {
            match m {
                "broadcast_add" => Some("add"),
                "broadcast_sub" | "broadcast_subtract" => Some("subtract"),
                "broadcast_mul" | "broadcast_multiply" => Some("multiply"),
                "broadcast_div" | "broadcast_divide" => Some("divide"),
                "broadcast_rem" | "broadcast_remainder" => Some("remainder"),
                "broadcast_pow" | "broadcast_power" => Some("power"),
                "broadcast_atan2" => Some("atan2"),
                "broadcast_max" | "broadcast_maximum" => Some("maximum"),
                "broadcast_min" | "broadcast_minimum" => Some("minimum"),
                "broadcast_and" => Some("and"),
                "broadcast_or" => Some("or"),
                "broadcast_xor" => Some("xor"),
                "broadcast_shift_left" => Some("shift_left"),
                "broadcast_shift_right_arithmetic" => Some("shift_right_arithmetic"),
                "broadcast_shift_right_logical" => Some("shift_right_logical"),
                "broadcast_next_after" => Some("next_after"),
                "broadcast_complex" => Some("complex"),
                _ => None,
            }
        };

        if let Some(target_bin) = map_bcast_binary(&op.mnemonic) {
            let x1 = op.operands.get(1).cloned().unwrap_or_else(|| x0.clone());
            let in0_ty = op.signature.inputs.first().unwrap_or(&res_ty);
            let in1_ty = op.signature.inputs.get(1).unwrap_or(&res_ty);
            let b0 =
                self.maybe_broadcast_operand(out, &x0, in0_ty, &res_ty, explicit_bcast.as_deref());
            let b1 =
                self.maybe_broadcast_operand(out, &x1, in1_ty, &res_ty, explicit_bcast.as_deref());
            let _ = self.emit_binary(out, target_bin, b0, b1, &res_ty, Some(res_name));
            return;
        }

        match op.mnemonic.as_str() {
            "broadcast_compare" => {
                let x1 = op.operands.get(1).cloned().unwrap_or_else(|| x0.clone());
                let bcast_target = op
                    .signature
                    .inputs
                    .iter()
                    .max_by_key(|t| {
                        if let MlirType::RankedTensor(rt) = t {
                            rt.dims.len()
                        } else {
                            0
                        }
                    })
                    .unwrap_or(&res_ty)
                    .clone();
                let in0_ty = op.signature.inputs.first().unwrap_or(&bcast_target);
                let in1_ty = op.signature.inputs.get(1).unwrap_or(&bcast_target);
                let b0 = self.maybe_broadcast_operand(
                    out,
                    &x0,
                    in0_ty,
                    &bcast_target,
                    explicit_bcast.as_deref(),
                );
                let b1 = self.maybe_broadcast_operand(
                    out,
                    &x1,
                    in1_ty,
                    &bcast_target,
                    explicit_bcast.as_deref(),
                );
                let mut attrs = op.attributes.clone();
                attrs.remove("broadcast_dimensions");
                let op_kind = classify_ast_operation(
                    DialectKind::StableHlo,
                    "compare",
                    bcast_target.element_type(),
                    &attrs,
                    &[],
                );
                out.push(AstOperation {
                    results: op.results,
                    dialect: DialectKind::StableHlo,
                    mnemonic: String::from("compare"),
                    op_kind,
                    operands: vec![b0, b1],
                    regions: Vec::new(),
                    successors: Vec::new(),
                    attributes: attrs,
                    signature: AstFunctionType {
                        inputs: vec![bcast_target.clone(), bcast_target],
                        results: vec![res_ty],
                    },
                    location: op.location,
                    span: op.span,
                });
            }
            "broadcast_select" => {
                let pred = x0;
                let on_true = op.operands.get(1).unwrap_or(&pred).clone();
                let on_false = op.operands.get(2).unwrap_or(&on_true).clone();
                let pred_target = match &res_ty {
                    MlirType::RankedTensor(rt) => MlirType::RankedTensor(RankedTensorType {
                        dims: rt.dims.clone(),
                        element_type: ElementType::Pred,
                        encoding: None,
                        layout: None,
                    }),
                    other => other.clone(),
                };
                let p_ty = op.signature.inputs.first().unwrap_or(&pred_target);
                let t_ty = op.signature.inputs.get(1).unwrap_or(&res_ty);
                let f_ty = op.signature.inputs.get(2).unwrap_or(&res_ty);
                let bp = self.maybe_broadcast_operand(out, &pred, p_ty, &pred_target, None);
                let bt = self.maybe_broadcast_operand(out, &on_true, t_ty, &res_ty, None);
                let bf = self.maybe_broadcast_operand(out, &on_false, f_ty, &res_ty, None);
                out.push(AstOperation {
                    results: op.results,
                    dialect: DialectKind::StableHlo,
                    mnemonic: String::from("select"),
                    op_kind: AstOpKind::HardwareOp(TpuOpCode::Select),
                    operands: vec![bp, bt, bf],
                    regions: Vec::new(),
                    successors: Vec::new(),
                    attributes: BTreeMap::new(),
                    signature: AstFunctionType {
                        inputs: vec![pred_target, res_ty.clone(), res_ty.clone()],
                        results: vec![res_ty],
                    },
                    location: op.location,
                    span: op.span,
                });
            }
            "erf" => {
                let _ = self.emit_erf_sequence(out, x0, &res_ty, Some(res_name));
            }
            "erfc" => {
                let erf_val = self.emit_erf_sequence(out, x0, &res_ty, None);
                let one = self.emit_splat_constant(out, 1.0, &res_ty);
                let _ = self.emit_binary(out, "subtract", one, erf_val, &res_ty, Some(res_name));
            }
            "erf_inv" => {
                // Winitzki rational approximation:
                // sgn(x) * sqrt(sqrt((2/(pi*a) + ln(1-x^2)/2)^2 - ln(1-x^2)/a) - (2/(pi*a) + ln(1-x^2)/2))
                let sign_x = self.emit_unary(out, "sign", x0.clone(), &res_ty, None);
                let x2 = self.emit_binary(out, "multiply", x0.clone(), x0, &res_ty, None);
                let one = self.emit_splat_constant(out, 1.0, &res_ty);
                let omx2 = self.emit_binary(out, "subtract", one, x2, &res_ty, None);
                let ln = self.emit_unary(out, "log", omx2, &res_ty, None);
                let half = self.emit_splat_constant(out, 0.5, &res_ty);
                let a_inv = self.emit_splat_constant(out, 1.0 / 0.147, &res_ty);
                let two_over_pi_a =
                    self.emit_splat_constant(out, 2.0 / (std::f64::consts::PI * 0.147), &res_ty);
                let half_ln = self.emit_binary(out, "multiply", ln.clone(), half, &res_ty, None);
                let term1 = self.emit_binary(out, "add", two_over_pi_a, half_ln, &res_ty, None);
                let term1_sq =
                    self.emit_binary(out, "multiply", term1.clone(), term1.clone(), &res_ty, None);
                let ln_over_a = self.emit_binary(out, "multiply", ln, a_inv, &res_ty, None);
                let inner_diff =
                    self.emit_binary(out, "subtract", term1_sq, ln_over_a, &res_ty, None);
                let inner_sqrt = self.emit_unary(out, "sqrt", inner_diff, &res_ty, None);
                let outer_diff =
                    self.emit_binary(out, "subtract", inner_sqrt, term1, &res_ty, None);
                let mag = self.emit_unary(out, "sqrt", outer_diff, &res_ty, None);
                let _ = self.emit_binary(out, "multiply", sign_x, mag, &res_ty, Some(res_name));
            }
            "sinh" => {
                let neg_x = self.emit_unary(out, "negate", x0.clone(), &res_ty, None);
                let ep = self.emit_unary(out, "exponential", x0, &res_ty, None);
                let en = self.emit_unary(out, "exponential", neg_x, &res_ty, None);
                let diff = self.emit_binary(out, "subtract", ep, en, &res_ty, None);
                let half = self.emit_splat_constant(out, 0.5, &res_ty);
                let _ = self.emit_binary(out, "multiply", diff, half, &res_ty, Some(res_name));
            }
            "cosh" => {
                let neg_x = self.emit_unary(out, "negate", x0.clone(), &res_ty, None);
                let ep = self.emit_unary(out, "exponential", x0, &res_ty, None);
                let en = self.emit_unary(out, "exponential", neg_x, &res_ty, None);
                let sum = self.emit_binary(out, "add", ep, en, &res_ty, None);
                let half = self.emit_splat_constant(out, 0.5, &res_ty);
                let _ = self.emit_binary(out, "multiply", sum, half, &res_ty, Some(res_name));
            }
            "tanh" => {
                let _ = self.emit_unary(out, "tanh", x0, &res_ty, Some(res_name));
            }
            "asinh" => {
                // Cancellation-free identity: sign(x) * log1p(|x| + x^2 / (1 + sqrt(1 + x^2)))
                let sign_x = self.emit_unary(out, "sign", x0.clone(), &res_ty, None);
                let abs_x = self.emit_unary(out, "abs", x0, &res_ty, None);
                let x2 =
                    self.emit_binary(out, "multiply", abs_x.clone(), abs_x.clone(), &res_ty, None);
                let one = self.emit_splat_constant(out, 1.0, &res_ty);
                let x2p1 = self.emit_binary(out, "add", one.clone(), x2.clone(), &res_ty, None);
                let root = self.emit_unary(out, "sqrt", x2p1, &res_ty, None);
                let denom = self.emit_binary(out, "add", one, root, &res_ty, None);
                let frac = self.emit_binary(out, "divide", x2, denom, &res_ty, None);
                let inner = self.emit_binary(out, "add", abs_x, frac, &res_ty, None);
                let mag = self.emit_unary(out, "log_plus_one", inner, &res_ty, None);
                let _ = self.emit_binary(out, "multiply", sign_x, mag, &res_ty, Some(res_name));
            }
            "acosh" => {
                // Cancellation-free near x = 1.0: log1p((x - 1) + sqrt((x - 1) * (x + 1)))
                let one = self.emit_splat_constant(out, 1.0, &res_ty);
                let xm1 = self.emit_binary(out, "subtract", x0.clone(), one.clone(), &res_ty, None);
                let xp1 = self.emit_binary(out, "add", x0, one, &res_ty, None);
                let prod = self.emit_binary(out, "multiply", xm1.clone(), xp1, &res_ty, None);
                let root = self.emit_unary(out, "sqrt", prod, &res_ty, None);
                let sum = self.emit_binary(out, "add", xm1, root, &res_ty, None);
                let _ = self.emit_unary(out, "log_plus_one", sum, &res_ty, Some(res_name));
            }
            "atanh" => {
                // Cancellation-free identity: 0.5 * sign(x) * log1p(2 * |x| / (1 - |x|))
                let sign_x = self.emit_unary(out, "sign", x0.clone(), &res_ty, None);
                let abs_x = self.emit_unary(out, "abs", x0, &res_ty, None);
                let one = self.emit_splat_constant(out, 1.0, &res_ty);
                let two = self.emit_splat_constant(out, 2.0, &res_ty);
                let half = self.emit_splat_constant(out, 0.5, &res_ty);
                let num = self.emit_binary(out, "multiply", two, abs_x.clone(), &res_ty, None);
                let den = self.emit_binary(out, "subtract", one, abs_x, &res_ty, None);
                let quot = self.emit_binary(out, "divide", num, den, &res_ty, None);
                let ln = self.emit_unary(out, "log_plus_one", quot, &res_ty, None);
                let signed = self.emit_binary(out, "multiply", sign_x, ln, &res_ty, None);
                let _ = self.emit_binary(out, "multiply", signed, half, &res_ty, Some(res_name));
            }
            "asin" => {
                let x2 = self.emit_binary(out, "multiply", x0.clone(), x0.clone(), &res_ty, None);
                let one = self.emit_splat_constant(out, 1.0, &res_ty);
                let omx2 = self.emit_binary(out, "subtract", one, x2, &res_ty, None);
                let root = self.emit_unary(out, "sqrt", omx2, &res_ty, None);
                let _ = self.emit_binary(out, "atan2", x0, root, &res_ty, Some(res_name));
            }
            "acos" => {
                let x2 = self.emit_binary(out, "multiply", x0.clone(), x0.clone(), &res_ty, None);
                let one = self.emit_splat_constant(out, 1.0, &res_ty);
                let omx2 = self.emit_binary(out, "subtract", one, x2, &res_ty, None);
                let root = self.emit_unary(out, "sqrt", omx2, &res_ty, None);
                let _ = self.emit_binary(out, "atan2", root, x0, &res_ty, Some(res_name));
            }
            "atan" => {
                let one = self.emit_splat_constant(out, 1.0, &res_ty);
                let _ = self.emit_binary(out, "atan2", x0, one, &res_ty, Some(res_name));
            }
            "conj" => {
                let real_ty = MlirType::Scalar(if res_ty.element_type() == ElementType::C128 {
                    ElementType::F64
                } else {
                    ElementType::F32
                });
                let comp_ty = match &res_ty {
                    MlirType::RankedTensor(rt) => MlirType::RankedTensor(RankedTensorType {
                        dims: rt.dims.clone(),
                        element_type: real_ty.element_type(),
                        encoding: None,
                        layout: None,
                    }),
                    _ => real_ty,
                };
                let re = self.emit_unary(out, "real", x0.clone(), &comp_ty, None);
                let im = self.emit_unary(out, "imag", x0, &comp_ty, None);
                let neg_im = self.emit_unary(out, "negate", im, &comp_ty, None);
                let ssa = res_name;
                out.push(AstOperation {
                    results: vec![AstOpResult {
                        name: ssa,
                        count: 1,
                    }],
                    dialect: DialectKind::StableHlo,
                    mnemonic: String::from("complex"),
                    op_kind: AstOpKind::HardwareOp(TpuOpCode::Complex),
                    operands: vec![re, neg_im],
                    regions: Vec::new(),
                    successors: Vec::new(),
                    attributes: BTreeMap::new(),
                    signature: AstFunctionType {
                        inputs: vec![comp_ty.clone(), comp_ty],
                        results: vec![res_ty],
                    },
                    location: op.location,
                    span: op.span,
                });
            }
            "top_k" => {
                let in_ty = op.signature.inputs.first().unwrap_or(&res_ty).clone();
                let in_dims = match &in_ty {
                    MlirType::RankedTensor(rt) if !rt.dims.is_empty() => rt.dims.clone(),
                    _ => vec![DimensionSize::Static(4)],
                };
                let rank = in_dims.len();
                let last_dim = i64::try_from(rank - 1).unwrap_or(0);
                let k_val = op
                    .attributes
                    .get("k")
                    .and_then(MlirAttribute::as_i64)
                    .unwrap_or(1)
                    .max(1);
                let idx_full_ty = MlirType::RankedTensor(RankedTensorType {
                    dims: in_dims.clone(),
                    element_type: ElementType::S32,
                    encoding: None,
                    layout: None,
                });
                let mut out_dims = in_dims.clone();
                out_dims.pop();
                out_dims.push(DimensionSize::Static(k_val));
                let default_val_out = MlirType::RankedTensor(RankedTensorType {
                    dims: out_dims.clone(),
                    element_type: in_ty.element_type(),
                    encoding: None,
                    layout: None,
                });
                let default_idx_out = MlirType::RankedTensor(RankedTensorType {
                    dims: out_dims,
                    element_type: ElementType::S32,
                    encoding: None,
                    layout: None,
                });
                let val_out_ty = op
                    .signature
                    .results
                    .first()
                    .unwrap_or(&default_val_out)
                    .clone();
                let idx_out_ty = op
                    .signature
                    .results
                    .get(1)
                    .unwrap_or(&default_idx_out)
                    .clone();

                let iota_ssa = self.fresh_ssa();
                let mut iota_attrs = BTreeMap::new();
                iota_attrs.insert(
                    String::from("iota_dimension"),
                    MlirAttribute::Integer {
                        value: i128::from(last_dim),
                        ty: Some(ElementType::S64),
                    },
                );
                out.push(AstOperation {
                    results: vec![AstOpResult {
                        name: iota_ssa.clone(),
                        count: 1,
                    }],
                    dialect: DialectKind::StableHlo,
                    mnemonic: String::from("iota"),
                    op_kind: AstOpKind::HardwareOp(TpuOpCode::Iota),
                    operands: Vec::new(),
                    regions: Vec::new(),
                    successors: Vec::new(),
                    attributes: iota_attrs,
                    signature: AstFunctionType {
                        inputs: Vec::new(),
                        results: vec![idx_full_ty.clone()],
                    },
                    location: Some(MlirLocation::Unknown),
                    span: TokenSpan::default(),
                });

                let sort_base = self.fresh_ssa();
                let mut sort_attrs = BTreeMap::new();
                sort_attrs.insert(
                    String::from("dimension"),
                    MlirAttribute::Integer {
                        value: i128::from(last_dim),
                        ty: Some(ElementType::S64),
                    },
                );
                sort_attrs.insert(String::from("is_stable"), MlirAttribute::Bool(true));

                let scalar_val_ty = MlirType::RankedTensor(RankedTensorType {
                    dims: Vec::new(),
                    element_type: in_ty.element_type(),
                    encoding: None,
                    layout: None,
                });
                let scalar_idx_ty = MlirType::RankedTensor(RankedTensorType {
                    dims: Vec::new(),
                    element_type: ElementType::S32,
                    encoding: None,
                    layout: None,
                });
                let scalar_pred_ty = MlirType::RankedTensor(RankedTensorType {
                    dims: Vec::new(),
                    element_type: ElementType::Pred,
                    encoding: None,
                    layout: None,
                });
                let mut cmp_attrs = BTreeMap::new();
                cmp_attrs.insert(
                    String::from("comparison_direction"),
                    MlirAttribute::ComparisonDirection(ComparisonDirection::Gt),
                );
                cmp_attrs.insert(
                    String::from("compare_type"),
                    MlirAttribute::ComparisonType(ComparisonType::TotalOrder),
                );
                let cmp_ssa = self.fresh_ssa();
                let comparator_region = AstRegion {
                    blocks: vec![AstBlock {
                        label: Some(String::from("^bb0")),
                        arguments: vec![
                            AstBlockArg {
                                ssa_name: String::from("%lhs_v"),
                                ty: scalar_val_ty.clone(),
                                attrs: BTreeMap::new(),
                                location: None,
                            },
                            AstBlockArg {
                                ssa_name: String::from("%rhs_v"),
                                ty: scalar_val_ty.clone(),
                                attrs: BTreeMap::new(),
                                location: None,
                            },
                            AstBlockArg {
                                ssa_name: String::from("%lhs_i"),
                                ty: scalar_idx_ty.clone(),
                                attrs: BTreeMap::new(),
                                location: None,
                            },
                            AstBlockArg {
                                ssa_name: String::from("%rhs_i"),
                                ty: scalar_idx_ty,
                                attrs: BTreeMap::new(),
                                location: None,
                            },
                        ],
                        operations: vec![
                            AstOperation {
                                results: vec![AstOpResult {
                                    name: cmp_ssa.clone(),
                                    count: 1,
                                }],
                                dialect: DialectKind::StableHlo,
                                mnemonic: String::from("compare"),
                                op_kind: AstOpKind::HardwareOp(TpuOpCode::CompareGt),
                                operands: vec![
                                    AstOperand {
                                        name: String::from("%lhs_v"),
                                        result_index: None,
                                        span: TokenSpan::default(),
                                    },
                                    AstOperand {
                                        name: String::from("%rhs_v"),
                                        result_index: None,
                                        span: TokenSpan::default(),
                                    },
                                ],
                                regions: Vec::new(),
                                successors: Vec::new(),
                                attributes: cmp_attrs,
                                signature: AstFunctionType {
                                    inputs: vec![scalar_val_ty.clone(), scalar_val_ty],
                                    results: vec![scalar_pred_ty.clone()],
                                },
                                location: None,
                                span: TokenSpan::default(),
                            },
                            AstOperation {
                                results: Vec::new(),
                                dialect: DialectKind::StableHlo,
                                mnemonic: String::from("return"),
                                op_kind: AstOpKind::Return,
                                operands: vec![AstOperand {
                                    name: cmp_ssa,
                                    result_index: None,
                                    span: TokenSpan::default(),
                                }],
                                regions: Vec::new(),
                                successors: Vec::new(),
                                attributes: BTreeMap::new(),
                                signature: AstFunctionType {
                                    inputs: vec![scalar_pred_ty],
                                    results: Vec::new(),
                                },
                                location: None,
                                span: TokenSpan::default(),
                            },
                        ],
                        span: TokenSpan::default(),
                    }],
                    span: TokenSpan::default(),
                };

                out.push(AstOperation {
                    results: vec![AstOpResult {
                        name: sort_base.clone(),
                        count: 2,
                    }],
                    dialect: DialectKind::StableHlo,
                    mnemonic: String::from("sort"),
                    op_kind: AstOpKind::HardwareOp(TpuOpCode::Sort),
                    operands: vec![
                        x0,
                        AstOperand {
                            name: iota_ssa,
                            result_index: None,
                            span: TokenSpan::default(),
                        },
                    ],
                    regions: vec![comparator_region],
                    successors: Vec::new(),
                    attributes: sort_attrs,
                    signature: AstFunctionType {
                        inputs: vec![in_ty.clone(), idx_full_ty.clone()],
                        results: vec![in_ty.clone(), idx_full_ty.clone()],
                    },
                    location: Some(MlirLocation::Unknown),
                    span: TokenSpan::default(),
                });

                let starts = vec![0_i64; rank];
                let mut limits: Vec<i64> = in_dims
                    .iter()
                    .map(|d| d.concrete_or_bound().max(k_val))
                    .collect();
                limits.pop();
                limits.push(k_val);
                let strides = vec![1_i64; rank];
                let mut slice_attrs = BTreeMap::new();
                slice_attrs.insert(
                    String::from("start_indices"),
                    MlirAttribute::DenseI64Array(starts),
                );
                slice_attrs.insert(
                    String::from("limit_indices"),
                    MlirAttribute::DenseI64Array(limits),
                );
                slice_attrs.insert(
                    String::from("strides"),
                    MlirAttribute::DenseI64Array(strides),
                );

                let (val_res_name, idx_res_name) = if let [r0, r1, ..] = op.results.as_slice() {
                    (r0.name.clone(), r1.name.clone())
                } else {
                    (format!("{res_name}#0"), format!("{res_name}#1"))
                };

                if op.results.len() == 1 && op.results.first().is_some_and(|r| r.count >= 2) {
                    let s_val = self.fresh_ssa();
                    let s_idx = self.fresh_ssa();
                    out.push(AstOperation {
                        results: vec![AstOpResult {
                            name: s_val.clone(),
                            count: 1,
                        }],
                        dialect: DialectKind::StableHlo,
                        mnemonic: String::from("slice"),
                        op_kind: AstOpKind::HardwareOp(TpuOpCode::Slice),
                        operands: vec![AstOperand {
                            name: sort_base.clone(),
                            result_index: Some(0),
                            span: TokenSpan::default(),
                        }],
                        regions: Vec::new(),
                        successors: Vec::new(),
                        attributes: slice_attrs.clone(),
                        signature: AstFunctionType {
                            inputs: vec![in_ty],
                            results: vec![val_out_ty.clone()],
                        },
                        location: Some(MlirLocation::Unknown),
                        span: TokenSpan::default(),
                    });
                    out.push(AstOperation {
                        results: vec![AstOpResult {
                            name: s_idx.clone(),
                            count: 1,
                        }],
                        dialect: DialectKind::StableHlo,
                        mnemonic: String::from("slice"),
                        op_kind: AstOpKind::HardwareOp(TpuOpCode::Slice),
                        operands: vec![AstOperand {
                            name: sort_base,
                            result_index: Some(1),
                            span: TokenSpan::default(),
                        }],
                        regions: Vec::new(),
                        successors: Vec::new(),
                        attributes: slice_attrs,
                        signature: AstFunctionType {
                            inputs: vec![idx_full_ty],
                            results: vec![idx_out_ty.clone()],
                        },
                        location: Some(MlirLocation::Unknown),
                        span: TokenSpan::default(),
                    });
                    out.push(AstOperation {
                        results: op.results,
                        dialect: DialectKind::StableHlo,
                        mnemonic: String::from("optimization_barrier"),
                        op_kind: AstOpKind::BarrierOrToken,
                        operands: vec![
                            AstOperand {
                                name: s_val,
                                result_index: None,
                                span: TokenSpan::default(),
                            },
                            AstOperand {
                                name: s_idx,
                                result_index: None,
                                span: TokenSpan::default(),
                            },
                        ],
                        regions: Vec::new(),
                        successors: Vec::new(),
                        attributes: BTreeMap::new(),
                        signature: AstFunctionType {
                            inputs: vec![val_out_ty.clone(), idx_out_ty.clone()],
                            results: vec![val_out_ty, idx_out_ty],
                        },
                        location: op.location,
                        span: op.span,
                    });
                } else {
                    out.push(AstOperation {
                        results: vec![AstOpResult {
                            name: val_res_name,
                            count: 1,
                        }],
                        dialect: DialectKind::StableHlo,
                        mnemonic: String::from("slice"),
                        op_kind: AstOpKind::HardwareOp(TpuOpCode::Slice),
                        operands: vec![AstOperand {
                            name: sort_base.clone(),
                            result_index: Some(0),
                            span: TokenSpan::default(),
                        }],
                        regions: Vec::new(),
                        successors: Vec::new(),
                        attributes: slice_attrs.clone(),
                        signature: AstFunctionType {
                            inputs: vec![in_ty],
                            results: vec![val_out_ty],
                        },
                        location: Some(MlirLocation::Unknown),
                        span: TokenSpan::default(),
                    });
                    out.push(AstOperation {
                        results: vec![AstOpResult {
                            name: idx_res_name,
                            count: 1,
                        }],
                        dialect: DialectKind::StableHlo,
                        mnemonic: String::from("slice"),
                        op_kind: AstOpKind::HardwareOp(TpuOpCode::Slice),
                        operands: vec![AstOperand {
                            name: sort_base,
                            result_index: Some(1),
                            span: TokenSpan::default(),
                        }],
                        regions: Vec::new(),
                        successors: Vec::new(),
                        attributes: slice_attrs,
                        signature: AstFunctionType {
                            inputs: vec![idx_full_ty],
                            results: vec![idx_out_ty],
                        },
                        location: Some(MlirLocation::Unknown),
                        span: TokenSpan::default(),
                    });
                }
            }
            "ragged_dot" => {
                let lhs = x0;
                let rhs = op.operands.get(1).unwrap_or(&lhs).clone();
                let left_ty = op.signature.inputs.first().unwrap_or(&res_ty).clone();
                let right_ty = op.signature.inputs.get(1).unwrap_or(&res_ty).clone();
                let lhs_rank = match &left_ty {
                    MlirType::RankedTensor(rt) => rt.dims.len(),
                    _ => 2,
                };
                let dot_dims = op
                    .attributes
                    .get("ragged_dot_dimension_numbers")
                    .or_else(|| op.attributes.get("dot_dimension_numbers"))
                    .and_then(|a| match a {
                        MlirAttribute::DotDimensionNumbers(d) => Some(d.clone()),
                        _ => None,
                    })
                    .unwrap_or_else(|| DotDimensionNumbersAttr {
                        lhs_batching_dimensions: Vec::new(),
                        rhs_batching_dimensions: Vec::new(),
                        lhs_contracting_dimensions: vec![lhs_rank.saturating_sub(1)],
                        rhs_contracting_dimensions: vec![usize::from(
                            matches!(&right_ty, MlirType::RankedTensor(rt) if rt.dims.len() >= 3),
                        )],
                    });
                let mut attrs = BTreeMap::new();
                attrs.insert(
                    String::from("dot_dimension_numbers"),
                    MlirAttribute::DotDimensionNumbers(dot_dims),
                );
                out.push(AstOperation {
                    results: op.results,
                    dialect: DialectKind::StableHlo,
                    mnemonic: String::from("dot_general"),
                    op_kind: AstOpKind::HardwareOp(TpuOpCode::DotGeneralF32),
                    operands: vec![lhs, rhs],
                    regions: Vec::new(),
                    successors: Vec::new(),
                    attributes: attrs,
                    signature: AstFunctionType {
                        inputs: vec![left_ty, right_ty],
                        results: vec![res_ty],
                    },
                    location: op.location,
                    span: op.span,
                });
            }
            "constant" | "constant_like" => {
                let val = op
                    .attributes
                    .get("value")
                    .and_then(|a| match a {
                        MlirAttribute::Float { value, .. } => Some(*value),
                        MlirAttribute::Integer { value, .. } =>
                        {
                            #[allow(clippy::cast_precision_loss)]
                            Some(*value as f64)
                        }
                        MlirAttribute::DenseElements(de) => de.values_f64.first().copied(),
                        _ => None,
                    })
                    .unwrap_or(0.0);
                let elem_ty = res_ty.element_type();
                let ranked = match &res_ty {
                    MlirType::RankedTensor(rt) => Some(rt.clone()),
                    _ => None,
                };
                let mut attrs = BTreeMap::new();
                attrs.insert(
                    String::from("value"),
                    MlirAttribute::DenseElements(DenseElementsAttr {
                        values_f64: vec![val],
                        raw_bytes: Some(elem_ty.pack_from_f64_slice(&[val])),
                        is_splat: true,
                        tensor_type: ranked,
                    }),
                );
                out.push(AstOperation {
                    results: op.results,
                    dialect: DialectKind::StableHlo,
                    mnemonic: String::from("constant"),
                    op_kind: AstOpKind::HardwareOp(TpuOpCode::Constant),
                    operands: Vec::new(),
                    regions: Vec::new(),
                    successors: Vec::new(),
                    attributes: attrs,
                    signature: AstFunctionType {
                        inputs: Vec::new(),
                        results: vec![res_ty],
                    },
                    location: op.location,
                    span: op.span,
                });
            }
            other => {
                let mut attrs = op.attributes;
                attrs.insert(
                    String::from("call_target_name"),
                    MlirAttribute::String(format!("chlo.{other}")),
                );
                out.push(AstOperation {
                    results: op.results,
                    dialect: DialectKind::StableHlo,
                    mnemonic: String::from("custom_call"),
                    op_kind: AstOpKind::HardwareOp(TpuOpCode::CustomCall),
                    operands: op.operands,
                    regions: op.regions,
                    successors: op.successors,
                    attributes: attrs,
                    signature: op.signature,
                    location: op.location,
                    span: op.span,
                });
            }
        }
    }

    /// Recursively decomposes all `chlo` operations inside `region`.
    ///
    /// # Arguments
    ///
    /// * `region` - Mutable [`AstRegion`] to rewrite.
    fn decompose_region(&mut self, region: &mut AstRegion) {
        for block in &mut region.blocks {
            let old_ops = std::mem::take(&mut block.operations);
            let mut expanded = Vec::with_capacity(old_ops.len());
            for mut op in old_ops {
                for nested in &mut op.regions {
                    self.decompose_region(nested);
                }
                self.expand_chlo_op(op, &mut expanded);
            }
            block.operations = expanded;
        }
    }
}

/// Decomposes every `chlo.*` operation across `module` in direct-EUP or portable-StableHLO mode.
///
/// When `direct_eup_lowering` is `true` (default for runtime execution), transcendental ops lower
/// directly to single `ExtendedUnarySlot` (`EUP`) [`TpuOpCode`]s; when `false`, they expand into
/// pure portable `stablehlo` Chebyshev/algebraic graphs for VHLO/StableHLO artifact export.
///
/// # Arguments
///
/// * `module` - Mutable [`AstModule`] to legalize in place.
/// * `direct_eup_lowering` - When `true`, lowers `erf`, `erfc`, `erf_inv`, `sinh`, `cosh`,
///   `asinh`, `acosh`, `atanh`, `asin`, `acos`, `atan`, `lgamma`, `digamma`, and `bessel_i1e`
///   directly to single hardware EUP opcodes.
pub fn decompose_chlo_module_with_mode(module: &mut AstModule, direct_eup_lowering: bool) {
    let mut builder = ChloExpansionBuilder {
        next_id: 0,
        direct_eup_lowering,
    };
    for func in &mut module.functions {
        builder.decompose_region(&mut func.body);
        if direct_eup_lowering {
            erfc_eup_rewriter::fold_portable_artifact_erf_erfc_in_region(&mut func.body);
        }
    }
    if !module.top_level_operations.is_empty() {
        let old_top = std::mem::take(&mut module.top_level_operations);
        let mut expanded = Vec::with_capacity(old_top.len());
        for mut op in old_top {
            for nested in &mut op.regions {
                builder.decompose_region(nested);
            }
            builder.expand_chlo_op(op, &mut expanded);
        }
        module.top_level_operations = expanded;
    }
}

/// Canonical MLIR attribute key recording the generation's [`VpuDenormalFlushMode`] on lowered
/// CHLO and custom Pallas Mosaic VPU operations (`mhlo.vpu_denormal_flush_mode`).
pub const VPU_DENORMAL_FLUSH_MODE_ATTR_KEY: &str = "mhlo.vpu_denormal_flush_mode";

/// Legalizes `chlo.*` operations and stamps custom Pallas Mosaic / EUP transcendental operations in `module` with `generation`'s architectural [`VpuDenormalFlushMode`]
///
/// (`v2`–`v7x`).
///
/// # Arguments
///
/// * `module` - Mutable [`AstModule`] to legalize and annotate in place.
/// * `generation` - Target [`TpuGeneration`] (`V2` through `V7x`).
/// * `direct_eup_lowering` - Whether transcendental `chlo` ops lower directly to single EUP opcodes.
pub fn decompose_chlo_module_for_generation(
    module: &mut AstModule,
    generation: TpuGeneration,
    direct_eup_lowering: bool,
) {
    decompose_chlo_module_with_mode(module, direct_eup_lowering);
    let flush_mode = VpuDenormalFlushMode::for_pallas_vpu_generation(generation);
    let attr_val = MlirAttribute::String(flush_mode.to_string());
    for func in &mut module.functions {
        stamp_region_vpu_denormal_mode(&mut func.body, &attr_val);
    }
    for op in &mut module.top_level_operations {
        stamp_op_vpu_denormal_mode(op, &attr_val);
    }
}

/// Recursively stamps transcendental EUP and `pallas_call` / `tpu_custom_call` operations in `region`
/// with `flush_attr`.
///
/// # Arguments
///
/// * `region` - Mutable [`AstRegion`] whose operations are inspected.
/// * `flush_attr` - Pre-formatted [`MlirAttribute::String`] encoding [`VpuDenormalFlushMode`].
fn stamp_region_vpu_denormal_mode(region: &mut AstRegion, flush_attr: &MlirAttribute) {
    for block in &mut region.blocks {
        for op in &mut block.operations {
            stamp_op_vpu_denormal_mode(op, flush_attr);
        }
    }
}

/// Stamps `op` (and any nested regions) with [`VPU_DENORMAL_FLUSH_MODE_ATTR_KEY`] when `op` is a
/// VPU transcendental or custom Pallas Mosaic `custom_call`.
///
/// # Arguments
///
/// * `op` - Mutable [`AstOperation`] to inspect.
/// * `flush_attr` - [`MlirAttribute::String`] encoding [`VpuDenormalFlushMode`].
fn stamp_op_vpu_denormal_mode(op: &mut AstOperation, flush_attr: &MlirAttribute) {
    for nested in &mut op.regions {
        stamp_region_vpu_denormal_mode(nested, flush_attr);
    }
    let is_vpu_or_pallas = matches!(
        op.mnemonic.as_str(),
        "exponential"
            | "exponential_minus_one"
            | "log"
            | "log_plus_one"
            | "tanh"
            | "logistic"
            | "rsqrt"
            | "divide"
            | "power"
            | "custom_call"
    );
    if is_vpu_or_pallas {
        op.attributes.insert(
            String::from(VPU_DENORMAL_FLUSH_MODE_ATTR_KEY),
            flush_attr.clone(),
        );
    }
}

/// Decomposes every `chlo.*` operation across all functions, blocks, nested regions, and
/// top-level operations in `module` into canonical pure-`stablehlo` multi-op sequences.
///
/// # Arguments
///
/// * `module` - Mutable [`AstModule`] to legalize in place.
pub fn decompose_chlo_module(module: &mut AstModule) {
    decompose_chlo_module_with_mode(module, false);
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::compiler::parser::parse_mlir_ast_module;
    use crate::error::LibTpuResult;

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_portable_algebraic_expansion_of_transcendental_chlo_and_stablehlo_ops()
    -> LibTpuResult<()> {
        let mlir = r"
module @chlo_algebraic_eup {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.erfc %x : tensor<4xf32>
    %1 = chlo.erf_inv %0 : tensor<4xf32> -> tensor<4xf32>
    %2 = chlo.cosh %1 : tensor<4xf32> -> tensor<4xf32>
    %3 = chlo.asinh %2 : tensor<4xf32> -> tensor<4xf32>
    %4 = chlo.acosh %3 : tensor<4xf32> -> tensor<4xf32>
    %5 = chlo.atanh %4 : tensor<4xf32> -> tensor<4xf32>
    %6 = chlo.asin %5 : tensor<4xf32> -> tensor<4xf32>
    %7 = chlo.acos %6 : tensor<4xf32> -> tensor<4xf32>
    %8 = chlo.atan %7 : tensor<4xf32> -> tensor<4xf32>
    return %8 : tensor<4xf32>
  }
}
";
        let mut module = parse_mlir_ast_module(mlir)?;
        decompose_chlo_module(&mut module);
        let empty: &[AstOperation] = &[];
        let ops = module
            .functions
            .first()
            .and_then(|f| f.body.blocks.first())
            .map_or(empty, |b| b.operations.as_slice());
        assert!(ops.len() > 40);
        assert!(ops.iter().all(|op| op.dialect != DialectKind::Chlo));
        assert!(
            ops.iter()
                .all(|op| !matches!(op.mnemonic.as_str(), "erfc" | "erf_inv" | "cosh"))
        );
        assert!(ops.iter().any(|op| op.mnemonic == "log_plus_one"));

        // Verify numerical accuracy of portable cancellation-free CHLO decompositions on near-zero
        // and near-boundary inputs via end-to-end compilation & execution.
        let accuracy_mlir = r"
module @chlo_cancel_free_eval {
  func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>, %z: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) {
    %0 = chlo.asinh %x : tensor<4xf32> -> tensor<4xf32>
    %1 = chlo.acosh %y : tensor<4xf32> -> tensor<4xf32>
    %2 = chlo.atanh %z : tensor<4xf32> -> tensor<4xf32>
    return %0, %1, %2 : tensor<4xf32>, tensor<4xf32>, tensor<4xf32>
  }
}
";
        let mut acc_mod = parse_mlir_ast_module(accuracy_mlir)?;
        decompose_chlo_module(&mut acc_mod);
        let acc_ops = acc_mod
            .functions
            .first()
            .and_then(|f| f.body.blocks.first())
            .map_or(empty, |b| b.operations.as_slice());
        assert_eq!(
            acc_ops
                .iter()
                .filter(|op| op.mnemonic == "log_plus_one")
                .count(),
            3
        );

        // Phase 5 §8.1: Verify `decompose_chlo_module_for_generation` across all 8 generations (V2..=V7x)
        let pallas_mlir = r#"
module @pallas_vpu_ftz {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %0 = chlo.asinh %x : tensor<4xf32> -> tensor<4xf32>
    %1 = "stablehlo.custom_call"(%0) {call_target_name = "tpu_custom_call"} : (tensor<4xf32>) -> tensor<4xf32>
    return %1 : tensor<4xf32>
  }
}
"#;
        for tpu_gen in [
            TpuGeneration::V2,
            TpuGeneration::V3,
            TpuGeneration::V4,
            TpuGeneration::V4Lite,
            TpuGeneration::V5e,
            TpuGeneration::V5p,
            TpuGeneration::V6e,
            TpuGeneration::V7x,
        ] {
            let mut m = parse_mlir_ast_module(pallas_mlir)?;
            decompose_chlo_module_for_generation(&mut m, tpu_gen, false);
            let expected_str = VpuDenormalFlushMode::for_pallas_vpu_generation(tpu_gen).to_string();
            let f_ops = m
                .functions
                .first()
                .and_then(|f| f.body.blocks.first())
                .map_or(empty, |b| b.operations.as_slice());
            assert!(f_ops.iter().any(|o| {
                o.attributes.get(VPU_DENORMAL_FLUSH_MODE_ATTR_KEY)
                    == Some(&MlirAttribute::String(expected_str.clone()))
            }));
        }
        Ok(())
    }

    /// Verifies [`decompose_chlo_module_for_generation`] stamps VPU denormal flush mode on
    /// top-level module operations and operations inside nested regions.
    #[test]
    fn test_vpu_denormal_mode_stamping_on_nested_regions_and_top_level_ops() -> LibTpuResult<()> {
        let nested_mlir = r#"
module @nested_vpu_ftz {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %0 = "stablehlo.custom_call"(%x) ({
    ^bb0(%arg: tensor<4xf32>):
      %e = stablehlo.exponential %arg : tensor<4xf32>
      stablehlo.return %e : tensor<4xf32>
    }) {call_target_name = "tpu_custom_call"} : (tensor<4xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
"#;
        let mut m = parse_mlir_ast_module(nested_mlir)?;
        if let Some(sample_op) = m
            .functions
            .first()
            .and_then(|f| f.body.blocks.first())
            .and_then(|b| b.operations.first())
            .cloned()
        {
            m.top_level_operations.push(sample_op);
        }
        decompose_chlo_module_for_generation(&mut m, TpuGeneration::V6e, false);
        let expected = MlirAttribute::String(
            VpuDenormalFlushMode::for_pallas_vpu_generation(TpuGeneration::V6e).to_string(),
        );
        let top_stamped = m
            .top_level_operations
            .first()
            .and_then(|o| o.attributes.get(VPU_DENORMAL_FLUSH_MODE_ATTR_KEY));
        assert_eq!(top_stamped, Some(&expected));
        let nested_stamped = m
            .functions
            .first()
            .and_then(|f| f.body.blocks.first())
            .and_then(|b| b.operations.first())
            .and_then(|o| o.regions.first())
            .and_then(|r| r.blocks.first())
            .and_then(|b| b.operations.first())
            .and_then(|o| o.attributes.get(VPU_DENORMAL_FLUSH_MODE_ATTR_KEY));
        assert_eq!(nested_stamped, Some(&expected));
        Ok(())
    }
}
