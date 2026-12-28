//! Static & dynamic shape/type verifier and lossless `StableHLO` <-> `xla::HloModuleProto` converter.
//!
//! Implements:
//! - Static, dynamic (`?`), and bounded (`<=N`) tensor dimension compatibility and op-level verification.
//! - Lossless bidirectional conversion between `StableHLO` [`AstModule`] (`func.func` + `stablehlo.*`)
//!   and `OpenXLA` [`HloModuleProto`] (preserving constants via `LiteralProto`, dynamic/bounded shapes,
//!   nested regions as `HloComputationProto`s, tuple outputs, shardings, and dimension numbers).
#![allow(unused_imports)]

use super::ast::{
    AstBlock, AstBlockArg, AstFunction, AstFunctionType, AstModule, AstOpKind, AstOpResult,
    AstOperand, AstOperation, AstRegion, ComparisonDirection, ComparisonType,
    ConvDimensionNumbersAttr, DenseElementsAttr, DialectKind, DimensionSize,
    DotDimensionNumbersAttr, GatherDimensionNumbersAttr, MlirAttribute, MlirLocation, MlirType,
    RankedTensorType, ScatterDimensionNumbersAttr, Visibility,
};
use super::lexer::TokenSpan;
use super::opcode::TpuOpCode;
use super::parser::classify_ast_operation;
use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::{
    ConvolutionDimensionNumbers, DotDimensionNumbers, GatherDimensionNumbers, HloComputationProto,
    HloInstructionProto, HloModuleProto, HloSliceDimensionsProto, LayoutProto, LiteralProto,
    PaddingConfig, PaddingConfigDimension, ProgramShapeProto, ReplicaGroup,
    ScatterDimensionNumbers, ShapeProto,
};
use crate::types::{ElementType, MemoryLayout};
use std::collections::{BTreeMap, BTreeSet};

/// Checks whether two [`DimensionSize`] extents (`Static`, `Dynamic`, or `Bounded`) can unify at runtime.
///
/// # Arguments
///
/// * `lhs` - Left-hand dimension size.
/// * `rhs` - Right-hand dimension size.
#[must_use]
pub const fn are_dimensions_compatible(lhs: DimensionSize, rhs: DimensionSize) -> bool {
    match (lhs, rhs) {
        (DimensionSize::Static(a), DimensionSize::Static(b)) => a == b,
        (DimensionSize::Static(s), DimensionSize::Bounded(b))
        | (DimensionSize::Bounded(b), DimensionSize::Static(s)) => s >= 0 && s <= b,
        (DimensionSize::Bounded(_), DimensionSize::Bounded(_))
        | (DimensionSize::Dynamic, _)
        | (_, DimensionSize::Dynamic) => true,
    }
}

/// Checks whether two [`RankedTensorType`]s have equal rank, identical element type, and compatible per-axis dimensions.
///
/// # Arguments
///
/// * `lhs` - Left-hand ranked tensor type.
/// * `rhs` - Right-hand ranked tensor type.
#[must_use]
pub fn are_tensor_shapes_compatible(lhs: &RankedTensorType, rhs: &RankedTensorType) -> bool {
    lhs.element_type == rhs.element_type
        && lhs.dims.len() == rhs.dims.len()
        && lhs
            .dims
            .iter()
            .zip(&rhs.dims)
            .all(|(&a, &b)| are_dimensions_compatible(a, b))
}

/// Computes `Some(product)` if every dimension in `dims` is [`DimensionSize::Static`], or `None` if any axis is dynamic/bounded.
///
/// # Arguments
///
/// * `dims` - Slice of tensor [`DimensionSize`] extents.
#[must_use]
pub(super) fn static_element_product(dims: &[DimensionSize]) -> Option<i64> {
    let mut prod = 1_i64;
    for d in dims {
        match d {
            DimensionSize::Static(v) => {
                prod = prod.checked_mul(*v)?;
            }
            DimensionSize::Dynamic | DimensionSize::Bounded(_) => return None,
        }
    }
    Some(prod)
}

/// Validates that a `dot_general` contraction's batching/contracting axes and implied output shape
/// `[..batch_extents, ..lhs_free_extents, ..rhs_free_extents]` satisfy the `StableHLO` / `XLA` contract.
///
/// Negative dimension values (`< 0`) represent dynamic (`?`) extents and unify with any static extent.
///
/// # Arguments
///
/// * `lhs_dims` - Left-hand-side operand shape extents.
/// * `rhs_dims` - Right-hand-side operand shape extents.
/// * `out_dims` - Declared result tensor shape extents (empty slice skips output-extent checking).
/// * `lhs_batch_dims` - Left-hand-side batching dimension indices.
/// * `rhs_batch_dims` - Right-hand-side batching dimension indices.
/// * `lhs_contracting_dims` - Left-hand-side contracting dimension indices.
/// * `rhs_contracting_dims` - Right-hand-side contracting dimension indices.
///
/// # Errors
///
/// Returns [`LibTpuError::DotGeneralDimensionContractMismatch`] if axis counts, bounds, uniqueness,
/// batching/contracting extents, or implied output rank/extents violate the contraction contract.
#[allow(clippy::too_many_arguments)]
pub fn validate_dot_general_shape_contract(
    lhs_dims: &[i64],
    rhs_dims: &[i64],
    out_dims: &[i64],
    lhs_batch_dims: &[usize],
    rhs_batch_dims: &[usize],
    lhs_contracting_dims: &[usize],
    rhs_contracting_dims: &[usize],
) -> LibTpuResult<()> {
    let fail = |reason: String| {
        Err(LibTpuError::dot_general_dimension_contract_mismatch(
            lhs_dims.to_vec(),
            rhs_dims.to_vec(),
            out_dims.to_vec(),
            lhs_batch_dims.to_vec(),
            rhs_batch_dims.to_vec(),
            lhs_contracting_dims.to_vec(),
            rhs_contracting_dims.to_vec(),
            reason,
        ))
    };

    if lhs_batch_dims.len() != rhs_batch_dims.len()
        || lhs_contracting_dims.len() != rhs_contracting_dims.len()
    {
        return fail(String::from(
            "batching or contracting dimension count mismatch between LHS and RHS",
        ));
    }

    let mut lhs_seen = BTreeSet::new();
    for &ax in lhs_batch_dims.iter().chain(lhs_contracting_dims) {
        if ax >= lhs_dims.len() || !lhs_seen.insert(ax) {
            return fail(format!(
                "invalid or duplicate LHS batching/contracting axis {ax} for rank {}",
                lhs_dims.len()
            ));
        }
    }
    let mut rhs_seen = BTreeSet::new();
    for &ax in rhs_batch_dims.iter().chain(rhs_contracting_dims) {
        if ax >= rhs_dims.len() || !rhs_seen.insert(ax) {
            return fail(format!(
                "invalid or duplicate RHS batching/contracting axis {ax} for rank {}",
                rhs_dims.len()
            ));
        }
    }

    for (&lb, &rb) in lhs_batch_dims.iter().zip(rhs_batch_dims) {
        let ld = lhs_dims.get(lb).copied().unwrap_or(-1);
        let rd = rhs_dims.get(rb).copied().unwrap_or(-1);
        if ld >= 0 && rd >= 0 && ld != rd {
            return fail(format!(
                "batching dimension mismatch: lhs[{lb}]={ld} != rhs[{rb}]={rd}"
            ));
        }
    }

    for (&lc, &rc) in lhs_contracting_dims.iter().zip(rhs_contracting_dims) {
        let ld = lhs_dims.get(lc).copied().unwrap_or(-1);
        let rd = rhs_dims.get(rc).copied().unwrap_or(-1);
        if ld >= 0 && rd >= 0 && ld != rd {
            return fail(format!(
                "contracting dimension mismatch: lhs[{lc}]={ld} != rhs[{rc}]={rd}"
            ));
        }
    }

    if !out_dims.is_empty() {
        let mut implied = Vec::with_capacity(
            lhs_dims
                .len()
                .saturating_add(rhs_dims.len())
                .saturating_sub(lhs_batch_dims.len()),
        );
        for (&lb, &rb) in lhs_batch_dims.iter().zip(rhs_batch_dims) {
            let ld = lhs_dims.get(lb).copied().unwrap_or(-1);
            let rd = rhs_dims.get(rb).copied().unwrap_or(-1);
            implied.push(if ld >= 0 { ld } else { rd });
        }
        for (ax, &ext) in lhs_dims.iter().enumerate() {
            if !lhs_seen.contains(&ax) {
                implied.push(ext);
            }
        }
        for (ax, &ext) in rhs_dims.iter().enumerate() {
            if !rhs_seen.contains(&ax) {
                implied.push(ext);
            }
        }
        if implied.len() != out_dims.len()
            || implied
                .iter()
                .zip(out_dims)
                .any(|(&imp, &out)| imp >= 0 && out >= 0 && imp != out)
        {
            return fail(format!(
                "implied dot_general output shape {implied:?} does not match declared result shape {out_dims:?}"
            ));
        }
    }

    Ok(())
}

/// Verifies static and dynamic (`?` / `<=N`) shape, arity, and type invariants on a single [`AstOperation`].
///
/// # Arguments
///
/// * `op` - Parsed [`AstOperation`] to verify.
///
/// # Errors
///
/// Returns [`LibTpuError::ShapeInferenceError`] or [`LibTpuError::DialectVerificationError`] if any
/// arity, element-type, rank, contracting-axis, slice, permutation, or volume constraint is violated.
#[allow(clippy::too_many_lines)]
pub fn verify_operation_static_and_dynamic_types(op: &AstOperation) -> LibTpuResult<()> {
    let fq_name = format!("{}.{}", op.dialect.as_str(), op.mnemonic);

    if matches!(
        op.op_kind,
        AstOpKind::MosaicDmaStart | AstOpKind::MosaicDmaWait
    ) && op.operands.len() < 2
    {
        return Err(LibTpuError::DialectVerificationError {
            dialect: String::from("tpu"),
            op: op.mnemonic.clone(),
            reason: format!(
                "{fq_name} requires at least memref and semaphore operands, found {}",
                op.operands.len()
            ),
            line: op.span.line,
            column: op.span.column,
        });
    }

    if let AstOpKind::HardwareOp(
        TpuOpCode::AddF32
        | TpuOpCode::AddS32
        | TpuOpCode::SubF32
        | TpuOpCode::MulF32
        | TpuOpCode::DivF32
        | TpuOpCode::MaxF32
        | TpuOpCode::MinF32
        | TpuOpCode::Pow
        | TpuOpCode::Atan2
        | TpuOpCode::Rem,
    ) = op.op_kind
    {
        if op.operands.len() != 2 {
            return Err(LibTpuError::ShapeInferenceError {
                op: fq_name,
                reason: format!(
                    "binary operation requires 2 operands, found {}",
                    op.operands.len()
                ),
                line: op.span.line,
                column: op.span.column,
            });
        }
        if op.dialect != DialectKind::Chlo
            && let [MlirType::RankedTensor(lhs), MlirType::RankedTensor(rhs)] =
                op.signature.inputs.as_slice()
            && !are_tensor_shapes_compatible(lhs, rhs)
        {
            return Err(LibTpuError::ShapeInferenceError {
                op: fq_name,
                reason: format!(
                    "incompatible binary operand types: {:?}/{:?} vs {:?}/{:?}",
                    lhs.dims, lhs.element_type, rhs.dims, rhs.element_type
                ),
                line: op.span.line,
                column: op.span.column,
            });
        }
    }

    if op.op_kind == AstOpKind::HardwareOp(TpuOpCode::DotGeneralF32)
        && let [MlirType::RankedTensor(lhs), MlirType::RankedTensor(rhs), ..] =
            op.signature.inputs.as_slice()
        && let Some(MlirAttribute::DotDimensionNumbers(d)) =
            op.attributes.get("dot_dimension_numbers")
    {
        let to_signed_dims = |dims: &[DimensionSize]| -> Vec<i64> {
            dims.iter()
                .map(|dim| match dim {
                    DimensionSize::Static(v) => *v,
                    DimensionSize::Dynamic | DimensionSize::Bounded(_) => -1,
                })
                .collect()
        };
        let lhs_i64 = to_signed_dims(&lhs.dims);
        let rhs_i64 = to_signed_dims(&rhs.dims);
        let out_i64 = match op.signature.results.first() {
            Some(MlirType::RankedTensor(out_rt)) => to_signed_dims(&out_rt.dims),
            _ => Vec::new(),
        };
        validate_dot_general_shape_contract(
            &lhs_i64,
            &rhs_i64,
            &out_i64,
            &d.lhs_batching_dimensions,
            &d.rhs_batching_dimensions,
            &d.lhs_contracting_dimensions,
            &d.rhs_contracting_dimensions,
        )?;
    }

    if op.mnemonic == "reshape"
        && let (Some(MlirType::RankedTensor(in_rt)), Some(MlirType::RankedTensor(out_rt))) =
            (op.signature.inputs.first(), op.signature.results.first())
        && let (Some(in_vol), Some(out_vol)) = (
            static_element_product(&in_rt.dims),
            static_element_product(&out_rt.dims),
        )
        && in_vol != out_vol
    {
        return Err(LibTpuError::ShapeInferenceError {
            op: fq_name,
            reason: format!("reshape static element count mismatch: {in_vol} vs {out_vol}"),
            line: op.span.line,
            column: op.span.column,
        });
    }

    if op.mnemonic == "transpose"
        && let Some(MlirType::RankedTensor(in_rt)) = op.signature.inputs.first()
        && let Some(perm_attr) = op.attributes.get("permutation")
    {
        let perm = perm_attr.as_usize_vec();
        if !perm.is_empty() {
            let expected: BTreeSet<usize> = (0..in_rt.dims.len()).collect();
            let actual: BTreeSet<usize> = perm.iter().copied().collect();
            if perm.len() != in_rt.dims.len() || actual != expected {
                return Err(LibTpuError::ShapeInferenceError {
                    op: fq_name,
                    reason: format!(
                        "transpose permutation {perm:?} is not a bijection over rank {}",
                        in_rt.dims.len()
                    ),
                    line: op.span.line,
                    column: op.span.column,
                });
            }
        }
    }

    if op.mnemonic == "slice" {
        let starts = op
            .attributes
            .get("start_indices")
            .map(MlirAttribute::as_usize_vec)
            .unwrap_or_default();
        let limits = op
            .attributes
            .get("limit_indices")
            .map(MlirAttribute::as_usize_vec)
            .unwrap_or_default();
        let strides = op
            .attributes
            .get("strides")
            .map(MlirAttribute::as_usize_vec)
            .unwrap_or_default();
        for (&s, &l) in starts.iter().zip(&limits) {
            if s > l {
                return Err(LibTpuError::ShapeInferenceError {
                    op: fq_name,
                    reason: format!("slice start_index {s} exceeds limit_index {l}"),
                    line: op.span.line,
                    column: op.span.column,
                });
            }
        }
        if strides.contains(&0) {
            return Err(LibTpuError::ShapeInferenceError {
                op: fq_name,
                reason: String::from("slice stride must be >= 1"),
                line: op.span.line,
                column: op.span.column,
            });
        }
    }

    if op.mnemonic == "concatenate"
        && let Some(axis) = op
            .attributes
            .get("dimension")
            .and_then(MlirAttribute::as_usize)
        && let Some(MlirType::RankedTensor(first_rt)) = op.signature.inputs.first()
    {
        if axis >= first_rt.dims.len() {
            return Err(LibTpuError::ShapeInferenceError {
                op: fq_name,
                reason: format!(
                    "concatenate dimension {axis} out of bounds for rank {}",
                    first_rt.dims.len()
                ),
                line: op.span.line,
                column: op.span.column,
            });
        }
        for other_ty in op.signature.inputs.iter().skip(1) {
            if let MlirType::RankedTensor(other_rt) = other_ty {
                if other_rt.dims.len() != first_rt.dims.len() {
                    return Err(LibTpuError::ShapeInferenceError {
                        op: fq_name,
                        reason: String::from("concatenate inputs must have equal rank"),
                        line: op.span.line,
                        column: op.span.column,
                    });
                }
                for (dim_idx, (&d0, &d1)) in first_rt.dims.iter().zip(&other_rt.dims).enumerate() {
                    if dim_idx != axis && !are_dimensions_compatible(d0, d1) {
                        return Err(LibTpuError::ShapeInferenceError {
                            op: fq_name,
                            reason: format!(
                                "concatenate non-concat dimension {dim_idx} mismatch: {d0:?} vs {d1:?}"
                            ),
                            line: op.span.line,
                            column: op.span.column,
                        });
                    }
                }
            }
        }
    }

    if op.mnemonic == "select"
        && let [
            MlirType::RankedTensor(pred_rt),
            MlirType::RankedTensor(true_rt),
            MlirType::RankedTensor(false_rt),
        ] = op.signature.inputs.as_slice()
    {
        if pred_rt.element_type != ElementType::Pred {
            return Err(LibTpuError::ShapeInferenceError {
                op: fq_name,
                reason: format!(
                    "select predicate must have element type PRED (i1), found {:?}",
                    pred_rt.element_type
                ),
                line: op.span.line,
                column: op.span.column,
            });
        }
        if !are_tensor_shapes_compatible(true_rt, false_rt) {
            return Err(LibTpuError::ShapeInferenceError {
                op: fq_name,
                reason: String::from("select on_true and on_false shapes/types are incompatible"),
                line: op.span.line,
                column: op.span.column,
            });
        }
    }

    if let AstOpKind::GetTupleElement { index } = op.op_kind
        && let Some(MlirType::Tuple(elems)) = op.signature.inputs.first()
        && index >= elems.len()
    {
        return Err(LibTpuError::ShapeInferenceError {
            op: fq_name,
            reason: format!(
                "get_tuple_element index {index} out of bounds for tuple of {} elements",
                elems.len()
            ),
            line: op.span.line,
            column: op.span.column,
        });
    }

    Ok(())
}

/// Converts an [`MlirType`] losslessly into an `OpenXLA` [`ShapeProto`] (preserving `Static`, `Bounded`, and `Dynamic`).
///
/// # Arguments
///
/// * `ty` - Source [`MlirType`].
#[must_use]
pub fn mlir_type_to_xla_shape_proto(ty: &MlirType) -> ShapeProto {
    match ty {
        MlirType::Tuple(elems) => ShapeProto {
            element_type: i32::from(ElementType::Tuple),
            tuple_shapes: elems.iter().map(mlir_type_to_xla_shape_proto).collect(),
            ..ShapeProto::default()
        },
        MlirType::Token => ShapeProto {
            element_type: i32::from(ElementType::Token),
            ..ShapeProto::default()
        },
        MlirType::RankedTensor(rt) => {
            let dimensions: Vec<i64> = rt
                .dims
                .iter()
                .map(|d| match d {
                    DimensionSize::Static(v) | DimensionSize::Bounded(v) => *v,
                    DimensionSize::Dynamic => -1,
                })
                .collect();
            let is_dynamic_dimension: Vec<bool> = rt
                .dims
                .iter()
                .map(|d| matches!(d, DimensionSize::Dynamic | DimensionSize::Bounded(_)))
                .collect();
            let rank = dimensions.len();
            let default_m2m: Vec<i64> = (0..rank)
                .rev()
                .map(|i| i64::try_from(i).unwrap_or(0))
                .collect();
            let minor_to_major = rt.layout.as_ref().map_or(default_m2m, |l| match l {
                MemoryLayout::Tiled { minor_to_major, .. }
                | MemoryLayout::Strides {
                    byte_strides: minor_to_major,
                    ..
                } => minor_to_major.clone(),
            });
            ShapeProto {
                element_type: i32::from(rt.element_type),
                dimensions,
                is_dynamic_dimension,
                layout: Some(Box::new(LayoutProto {
                    minor_to_major,
                    ..LayoutProto::default()
                })),
                ..ShapeProto::default()
            }
        }
        MlirType::Scalar(et) => ShapeProto {
            element_type: i32::from(*et),
            ..ShapeProto::default()
        },
        other => {
            let et = other.element_type();
            ShapeProto {
                element_type: i32::from(et),
                dimensions: vec![1],
                is_dynamic_dimension: vec![false],
                ..ShapeProto::default()
            }
        }
    }
}

/// Converts an `OpenXLA` [`ShapeProto`] losslessly into an [`MlirType`].
///
/// # Arguments
///
/// * `sp` - Source [`ShapeProto`].
#[must_use]
pub fn xla_shape_proto_to_mlir_type(sp: &ShapeProto) -> MlirType {
    let elem = ElementType::from_raw(sp.element_type).unwrap_or(ElementType::F32);
    if elem == ElementType::Tuple || !sp.tuple_shapes.is_empty() {
        return MlirType::Tuple(
            sp.tuple_shapes
                .iter()
                .map(xla_shape_proto_to_mlir_type)
                .collect(),
        );
    }
    if elem == ElementType::Token {
        return MlirType::Token;
    }
    let dims: Vec<DimensionSize> = sp
        .dimensions
        .iter()
        .enumerate()
        .map(|(idx, &d)| {
            let is_dyn = sp.is_dynamic_dimension.get(idx).copied().unwrap_or(d < 0);
            if is_dyn {
                if d > 0 {
                    DimensionSize::Bounded(d)
                } else {
                    DimensionSize::Dynamic
                }
            } else {
                DimensionSize::Static(d)
            }
        })
        .collect();
    let layout = sp.layout.as_ref().and_then(|lp| {
        (!lp.minor_to_major.is_empty()).then(|| MemoryLayout::Tiled {
            minor_to_major: lp.minor_to_major.clone(),
            tile_dims: vec![8, 128],
            tile_dim_sizes: vec![2],
        })
    });
    MlirType::RankedTensor(RankedTensorType {
        dims,
        element_type: elem,
        encoding: None,
        layout,
    })
}

/// Encodes a borrowed [`super::ast::AlignedTensorSlab`] + result [`ShapeProto`] directly into an
/// `OpenXLA` [`LiteralProto`] without allocating an intermediate `Vec<f64>`.
///
/// # Arguments
///
/// * `slab` - Source [`super::ast::AlignedTensorSlab`].
/// * `shape` - Result [`ShapeProto`] describing element type and extents.
pub(super) fn borrowed_slab_to_literal_proto(
    slab: &super::ast::AlignedTensorSlab,
    shape: &ShapeProto,
) -> LiteralProto {
    let elem = ElementType::from_raw(shape.element_type).unwrap_or(ElementType::F32);
    let raw = slab.as_slice();
    let mut lit = LiteralProto {
        shape: Some(shape.clone()),
        ..LiteralProto::default()
    };
    match elem {
        ElementType::Bf16 => lit.bf16s = raw.to_vec(),
        ElementType::F16 => lit.f16s = raw.to_vec(),
        ElementType::F32 => {
            lit.f32s = raw
                .chunks_exact(4)
                .map(|c| {
                    let mut b = [0_u8; 4];
                    b.copy_from_slice(c);
                    f32::from_le_bytes(b)
                })
                .collect();
        }
        ElementType::F64 => {
            lit.f64s = raw
                .chunks_exact(8)
                .map(|c| {
                    let mut b = [0_u8; 8];
                    b.copy_from_slice(c);
                    f64::from_le_bytes(b)
                })
                .collect();
        }
        ElementType::S32 => {
            lit.s32s = raw
                .chunks_exact(4)
                .map(|c| {
                    let mut b = [0_u8; 4];
                    b.copy_from_slice(c);
                    i32::from_le_bytes(b)
                })
                .collect();
        }
        ElementType::U32 => {
            lit.u32s = raw
                .chunks_exact(4)
                .map(|c| {
                    let mut b = [0_u8; 4];
                    b.copy_from_slice(c);
                    u32::from_le_bytes(b)
                })
                .collect();
        }
        _ => lit.u8s = raw.to_vec(),
    }
    lit
}
/// Encodes a [`DenseElementsAttr`] + result [`ShapeProto`] into an `OpenXLA` [`LiteralProto`].
///
/// # Arguments
///
/// * `dense` - Source [`DenseElementsAttr`].
/// * `shape` - Result [`ShapeProto`] describing element type and extents.
pub(super) fn dense_elements_to_literal_proto(
    dense: &DenseElementsAttr,
    shape: &ShapeProto,
) -> LiteralProto {
    let elem = ElementType::from_raw(shape.element_type).unwrap_or(ElementType::F32);
    let count: usize = shape
        .dimensions
        .iter()
        .map(|&d| usize::try_from(d.max(1)).unwrap_or(1))
        .product::<usize>()
        .max(1);
    let base_vals = dense.raw_bytes.as_ref().map_or_else(
        || dense.values_f64.clone(),
        |raw| elem.unpack_to_f64_vec(raw),
    );
    let vals = if base_vals.len() == 1 && count > 1 {
        vec![base_vals.first().copied().unwrap_or(0.0); count]
    } else {
        base_vals
    };

    let mut lit = LiteralProto {
        shape: Some(shape.clone()),
        ..LiteralProto::default()
    };
    match elem {
        ElementType::Pred => {
            lit.preds = vals.iter().map(|&v| v != 0.0).collect();
        }
        ElementType::F32 => {
            #[allow(clippy::cast_possible_truncation)]
            {
                lit.f32s = vals.iter().map(|&v| v as f32).collect();
            }
        }
        ElementType::F64 => {
            lit.f64s = vals;
        }
        ElementType::S32 => {
            #[allow(clippy::cast_possible_truncation)]
            {
                lit.s32s = vals.iter().map(|&v| v as i32).collect();
            }
        }
        ElementType::S64 => {
            #[allow(clippy::cast_possible_truncation)]
            {
                lit.s64s = vals.iter().map(|&v| v as i64).collect();
            }
        }
        ElementType::U32 => {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                lit.u32s = vals.iter().map(|&v| v as u32).collect();
            }
        }
        ElementType::U64 => {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                lit.u64s = vals.iter().map(|&v| v as u64).collect();
            }
        }
        ElementType::Bf16 => {
            lit.bf16s = elem.pack_from_f64_slice(&vals);
        }
        ElementType::F16 => {
            lit.f16s = elem.pack_from_f64_slice(&vals);
        }
        _ => {
            lit.u8s = elem.pack_from_f64_slice(&vals);
        }
    }
    lit
}

/// Decodes an `OpenXLA` [`LiteralProto`] back into a [`DenseElementsAttr`].
///
/// # Arguments
///
/// * `lit` - Source [`LiteralProto`].
/// * `fallback_ty` - Fallback [`MlirType`] if `lit.shape` is absent.
pub(super) fn literal_proto_to_dense_elements(
    lit: &LiteralProto,
    fallback_ty: &MlirType,
) -> DenseElementsAttr {
    let mlir_ty = lit
        .shape
        .as_ref()
        .map_or_else(|| fallback_ty.clone(), xla_shape_proto_to_mlir_type);
    let ranked = match &mlir_ty {
        MlirType::RankedTensor(rt) => Some(rt.clone()),
        _ => None,
    };
    let elem = mlir_ty.element_type();
    let values_f64: Vec<f64> = if !lit.f32s.is_empty() {
        lit.f32s.iter().map(|&v| f64::from(v)).collect()
    } else if !lit.f64s.is_empty() {
        lit.f64s.clone()
    } else if !lit.s32s.is_empty() {
        lit.s32s.iter().map(|&v| f64::from(v)).collect()
    } else if !lit.s64s.is_empty() {
        #[allow(clippy::cast_precision_loss)]
        {
            lit.s64s.iter().map(|&v| v as f64).collect()
        }
    } else if !lit.u32s.is_empty() {
        lit.u32s.iter().map(|&v| f64::from(v)).collect()
    } else if !lit.u64s.is_empty() {
        #[allow(clippy::cast_precision_loss)]
        {
            lit.u64s.iter().map(|&v| v as f64).collect()
        }
    } else if !lit.preds.is_empty() {
        lit.preds
            .iter()
            .map(|&b| if b { 1.0 } else { 0.0 })
            .collect()
    } else if !lit.bf16s.is_empty() {
        ElementType::Bf16.unpack_to_f64_vec(&lit.bf16s)
    } else if !lit.f16s.is_empty() {
        ElementType::F16.unpack_to_f64_vec(&lit.f16s)
    } else if !lit.u8s.is_empty() {
        elem.unpack_to_f64_vec(&lit.u8s)
    } else {
        vec![0.0]
    };
    let raw_bytes = Some(elem.pack_from_f64_slice(&values_f64));
    DenseElementsAttr {
        values_f64,
        raw_bytes,
        is_splat: false,
        tensor_type: ranked,
    }
}

/// Mnemonic mapping table, `StableHloToProtoBuilder`, and `stablehlo_to_hlo_module_proto`.
///
mod stablehlo_to_hlo_proto;
pub use self::stablehlo_to_hlo_proto::*;
/// `HloModuleProto` -> `StableHLO` `AstModule` converter, fast binary decoder, and donations.
///
mod hlo_proto_to_mlir;
pub use self::hlo_proto_to_mlir::*;

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for [`stablehlo_to_hlo_module_proto`] type fallback on [`MlirAttribute::BorrowedDenseSlab`].
    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::compiler::ast::AlignedTensorSlab;

    /// Verifies [`stablehlo_to_hlo_module_proto`] infers the result tensor shape from
    /// [`MlirAttribute::BorrowedDenseSlab`] when `op.signature.results` is empty.
    #[test]
    fn test_stablehlo_to_hlo_proto_borrowed_dense_slab_type_fallback() -> LibTpuResult<()> {
        let rt = RankedTensorType {
            dims: vec![DimensionSize::Static(4)],
            element_type: ElementType::F32,
            encoding: None,
            layout: None,
        };
        let mut attrs = BTreeMap::new();
        attrs.insert(
            String::from("value"),
            MlirAttribute::BorrowedDenseSlab {
                slab: AlignedTensorSlab::from_vec(vec![0_u8; 16]),
                tensor_type: Some(rt),
            },
        );
        let op = AstOperation {
            results: vec![AstOpResult {
                name: String::from("%0"),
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
                results: Vec::new(),
            },
            location: None,
            span: TokenSpan::default(),
        };
        let ast = AstModule {
            name: Some(String::from("borrowed_slab_bridge")),
            top_level_operations: vec![op],
            ..AstModule::default()
        };
        let proto = stablehlo_to_hlo_module_proto(&ast)?;
        let inst_dims = proto
            .computations
            .first()
            .and_then(|c| c.instructions.first())
            .and_then(|i| i.shape.as_ref())
            .map(|s| s.dimensions.as_slice());
        assert_eq!(inst_dims, Some([4_i64].as_slice()));
        Ok(())
    }

    /// Verifies `>= 256`-element splat `DenseElementsAttr` constants lower into a `0-D` scalar `"constant"` + `"broadcast"`,
    ///
    /// while non-splat and `BorrowedDenseSlab` constants stay direct.
    #[test]
    fn test_stablehlo_to_hlo_proto_splat_constant_broadcast_lowering() -> LibTpuResult<()> {
        let big_rt = RankedTensorType {
            dims: vec![DimensionSize::Static(16), DimensionSize::Static(16)],
            element_type: ElementType::F32,
            encoding: None,
            layout: None,
        };
        let mk_big_const = |res_name: &str, attr_val: MlirAttribute| AstOperation {
            results: vec![AstOpResult {
                name: String::from(res_name),
                count: 1,
            }],
            dialect: DialectKind::StableHlo,
            mnemonic: String::from("constant"),
            op_kind: AstOpKind::HardwareOp(TpuOpCode::Constant),
            operands: Vec::new(),
            regions: Vec::new(),
            successors: Vec::new(),
            attributes: BTreeMap::from([(String::from("value"), attr_val)]),
            signature: AstFunctionType {
                inputs: Vec::new(),
                results: vec![MlirType::RankedTensor(big_rt.clone())],
            },
            location: None,
            span: TokenSpan::default(),
        };
        let splat_f64_op = mk_big_const(
            "%s0",
            MlirAttribute::DenseElements(DenseElementsAttr {
                values_f64: vec![0.9],
                raw_bytes: None,
                is_splat: true,
                tensor_type: Some(big_rt.clone()),
            }),
        );
        let splat_raw_op = mk_big_const(
            "%s1",
            MlirAttribute::DenseElements(DenseElementsAttr {
                values_f64: Vec::new(),
                raw_bytes: Some(0.5_f32.to_le_bytes().to_vec()),
                is_splat: true,
                tensor_type: Some(big_rt.clone()),
            }),
        );
        let nonsplat_raw_op = mk_big_const(
            "%s2",
            MlirAttribute::DenseElements(DenseElementsAttr {
                values_f64: Vec::new(),
                raw_bytes: Some(vec![0_u8; 16 * 16 * 4]),
                is_splat: false,
                tensor_type: Some(big_rt.clone()),
            }),
        );
        let big_slab_op = mk_big_const(
            "%s3",
            MlirAttribute::BorrowedDenseSlab {
                slab: AlignedTensorSlab::from_vec(vec![0_u8; 16 * 16 * 4]),
                tensor_type: Some(big_rt.clone()),
            },
        );
        let splat_ast = AstModule {
            name: Some(String::from("splat_bcast_bridge")),
            top_level_operations: vec![splat_f64_op, splat_raw_op, nonsplat_raw_op, big_slab_op],
            ..AstModule::default()
        };
        let splat_proto = stablehlo_to_hlo_module_proto(&splat_ast)?;
        let comp_insts = splat_proto
            .computations
            .first()
            .map_or(&[][..], |c| c.instructions.as_slice());
        assert_eq!(comp_insts.len(), 6);
        assert_eq!(
            comp_insts.first().map(|i| i.opcode.as_str()),
            Some("constant")
        );
        assert_eq!(
            comp_insts.get(1).map(|i| i.opcode.as_str()),
            Some("broadcast")
        );
        Ok(())
    }
}
