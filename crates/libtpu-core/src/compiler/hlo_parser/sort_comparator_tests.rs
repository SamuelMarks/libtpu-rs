//! Unit tests for canonical sort comparator detection, Shardy shapes, and constant slabs.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use crate::compiler::ast::{AstBlock, AstFunctionType, AstOpKind, AstOperation, AstRegion};
use crate::compiler::lexer::TokenSpan;
use crate::compiler::opcode::SortComparatorKind;

#[test]
#[allow(clippy::too_many_lines)]
fn test_detect_canonical_sort_comparator_all_branches() -> LibTpuResult<()> {
    // 1. Empty region -> None
    assert_eq!(
        detect_canonical_sort_comparator_kind(&AstRegion::default()),
        None
    );

    // 2. Non-compare op in region -> None (falls back to generic sub_computations lowering)
    let non_cmp_mlir = r#"module @s_non_cmp {
      func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
        %0 = "stablehlo.sort"(%x) ({
        ^bb0(%a: tensor<f32>, %b: tensor<f32>):
          %c = stablehlo.constant dense<true> : tensor<i1>
          stablehlo.return %c : tensor<i1>
        }) {dimension = 0 : i64} : (tensor<4xf32>) -> tensor<4xf32>
        return %0 : tensor<4xf32>
      }
    }"#;
    let ast_nc = parse_unified_ast_module(non_cmp_mlir)?;
    let lowered_nc = lower_ast_module_to_parsed_hlo(&ast_nc)?;
    assert_eq!(
        lowered_nc
            .bundles
            .first()
            .and_then(|b| b.attrs.sort_comparator),
        None
    );

    // 3. Ascending (`LT`) + secondary `EQ` tie-breaker (`decided == true` skip) and Descending (`GT`)
    for (dir_str, expected_kind, expected_dir) in [
        ("LT", SortComparatorKind::AscendingTotalOrder, "LT"),
        ("GT", SortComparatorKind::DescendingTotalOrder, "GT"),
        ("EQ", SortComparatorKind::AscendingTotalOrder, "LT"),
    ] {
        let sort_mlir = format!(
            r#"module @s_cmp {{
              func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {{
                %0 = "stablehlo.sort"(%x) ({{
                ^bb0(%a: tensor<f32>, %b: tensor<f32>):
                  %p0 = stablehlo.compare {dir_str}, %a, %b : (tensor<f32>, tensor<f32>) -> tensor<i1>
                  %p1 = stablehlo.compare LT, %a, %b : (tensor<f32>, tensor<f32>) -> tensor<i1>
                  stablehlo.return %p0 : tensor<i1>
                }}) {{dimension = 0 : i64}} : (tensor<4xf32>) -> tensor<4xf32>
                return %0 : tensor<4xf32>
              }}
            }}"#
        );
        let ast_s = parse_unified_ast_module(&sort_mlir)?;
        let lowered_s = lower_ast_module_to_parsed_hlo(&ast_s)?;
        assert_eq!(
            lowered_s
                .bundles
                .first()
                .and_then(|b| b.attrs.sort_comparator),
            Some(expected_kind)
        );
        assert_eq!(
            lowered_s
                .bundles
                .first()
                .map(|b| b.attrs.comparison_direction.as_str()),
            Some(expected_dir)
        );
    }

    // 4. HardwareOp CompareGt / CompareLt / CompareEq without `comparison_direction` attribute
    for (op_code, expected) in [
        (
            TpuOpCode::CompareGt,
            SortComparatorKind::DescendingTotalOrder,
        ),
        (
            TpuOpCode::CompareLt,
            SortComparatorKind::AscendingTotalOrder,
        ),
        (
            TpuOpCode::CompareEq,
            SortComparatorKind::AscendingTotalOrder,
        ),
    ] {
        let reg = AstRegion {
            blocks: vec![AstBlock {
                label: Some(String::from("^bb0")),
                arguments: Vec::new(),
                operations: vec![AstOperation {
                    results: Vec::new(),
                    dialect: DialectKind::StableHlo,
                    mnemonic: String::from("hw_cmp"),
                    op_kind: AstOpKind::HardwareOp(op_code),
                    operands: Vec::new(),
                    regions: Vec::new(),
                    successors: Vec::new(),
                    attributes: BTreeMap::new(),
                    signature: AstFunctionType {
                        inputs: Vec::new(),
                        results: Vec::new(),
                    },
                    location: None,
                    span: TokenSpan::default(),
                }],
                span: TokenSpan::default(),
            }],
            span: TokenSpan::default(),
        };
        assert_eq!(detect_canonical_sort_comparator_kind(&reg), Some(expected));
    }
    Ok(())
}

/// Verifies variadic and single-result Shardy `xla.sdy.GlobalToLocalShape` / `LocalToGlobalShape` lowering.
#[test]
fn test_variadic_sdy_global_local_shape_lowering() -> LibTpuResult<()> {
    let sdy_mlir = r#"
      module @sdy_var {
        func.func @main(%a: tensor<8xf32>) -> tensor<8xf32> {
          %pre = stablehlo.add %a, %a : tensor<8xf32>
          %sh = "stablehlo.custom_call"(%pre) {call_target_name = "Sharding"} : (tensor<8xf32>) -> tensor<8xf32>
          %0:2 = "stablehlo.custom_call"(%sh) {call_target_name = "xla.sdy.GlobalToLocalShape"} : (tensor<8xf32>) -> (tensor<2xf32>)
          %1 = stablehlo.add %0#0, %0#1 : tensor<2xf32>
          %2 = "stablehlo.custom_call"(%1) {call_target_name = "xla.sdy.LocalToGlobalShape"} : (tensor<2xf32>) -> tensor<8xf32>
          return %2 : tensor<8xf32>
        }
      }
    "#;
    let sdy_ast = parse_unified_ast_module(sdy_mlir)?;
    let sdy_parsed = lower_ast_module_to_parsed_hlo(&sdy_ast)?;
    assert!(sdy_parsed.bundles.iter().any(|b| {
        b.opcode == TpuOpCode::Identity
            && b.attrs.custom_call_target == "SPMDFullToShardShape"
            && b.attrs.extra_output_shapes.is_empty()
    }));
    assert!(sdy_parsed.bundles.iter().any(|b| {
        b.opcode == TpuOpCode::Identity && b.attrs.custom_call_target == "SPMDShardToFullShape"
    }));
    Ok(())
}

/// Builds a `stablehlo.constant` [`AstOperation`] with an empty result signature for fallback shape tests.
///
/// # Arguments
///
/// * `name` - SSA result name (e.g., `"%c0"`).
/// * `val` - Constant `"value"` [`MlirAttribute`].
fn make_untyped_const_op(name: &str, val: MlirAttribute) -> AstOperation {
    let mut attributes = BTreeMap::new();
    attributes.insert(String::from("value"), val);
    AstOperation {
        results: vec![AstOpResult {
            name: String::from(name),
            count: 1,
        }],
        dialect: DialectKind::StableHlo,
        mnemonic: String::from("constant"),
        op_kind: AstOpKind::HardwareOp(TpuOpCode::Constant),
        operands: Vec::new(),
        regions: Vec::new(),
        successors: Vec::new(),
        attributes,
        signature: AstFunctionType {
            inputs: Vec::new(),
            results: Vec::new(),
        },
        location: None,
        span: TokenSpan::default(),
    }
}

/// Verifies constant lowering across [`MlirAttribute::BorrowedDenseSlab`] (`Some`/`None`/zero-element `tensor_type`) and `>= 4 KiB` raw/packed
///
/// [`MlirAttribute::DenseElements`] payloads.
#[test]
fn test_constant_slab_and_large_dense_elements_lowering() -> LibTpuResult<()> {
    use crate::compiler::ast::{
        AlignedTensorSlab, DenseElementsAttr, ZERO_COPY_DENSE_SLAB_MIN_BYTES,
    };

    let rt = |dim: i64| RankedTensorType {
        dims: vec![DimensionSize::Static(dim)],
        element_type: ElementType::F32,
        encoding: None,
        layout: None,
    };
    let slab_4k = AlignedTensorSlab::from_vec(vec![0_u8; ZERO_COPY_DENSE_SLAB_MIN_BYTES]);
    let ops = vec![
        make_untyped_const_op(
            "%c0",
            MlirAttribute::DenseElements(DenseElementsAttr {
                values_f64: vec![1.0; 4],
                raw_bytes: None,
                is_splat: false,
                tensor_type: Some(rt(4)),
            }),
        ),
        make_untyped_const_op(
            "%c1",
            MlirAttribute::BorrowedDenseSlab {
                slab: slab_4k.clone(),
                tensor_type: Some(rt(4)),
            },
        ),
        make_untyped_const_op(
            "%c2",
            MlirAttribute::BorrowedDenseSlab {
                slab: slab_4k.clone(),
                tensor_type: None,
            },
        ),
        make_untyped_const_op(
            "%c3",
            MlirAttribute::BorrowedDenseSlab {
                slab: slab_4k,
                tensor_type: Some(rt(0)),
            },
        ),
        make_untyped_const_op(
            "%c4",
            MlirAttribute::DenseElements(DenseElementsAttr {
                values_f64: vec![1.0],
                raw_bytes: Some(vec![0_u8; ZERO_COPY_DENSE_SLAB_MIN_BYTES]),
                is_splat: false,
                tensor_type: Some(rt(1024)),
            }),
        ),
        make_untyped_const_op(
            "%c5",
            MlirAttribute::DenseElements(DenseElementsAttr {
                values_f64: vec![2.0],
                raw_bytes: None,
                is_splat: true,
                tensor_type: Some(rt(1024)),
            }),
        ),
    ];
    let ast = AstModule {
        name: Some(String::from("slab_constants")),
        top_level_operations: ops,
        ..AstModule::default()
    };
    let lowered = lower_ast_module_to_parsed_hlo(&ast)?;
    assert_eq!(lowered.bundles.len(), 6);
    assert_eq!(
        lowered
            .bundles
            .iter()
            .filter(|b| b.attrs.constant_slab.is_some())
            .count(),
        4
    );
    Ok(())
}

/// Verifies `func.call` lowering when a private helper function has an empty `tuple<>` parameter (`MlirType::to_shape() == None`,
///
/// falling back to caller slot shape) and an `Identity`-only body (`ir_arc.primary_op == TpuOpCode::Identity`).
#[test]
fn test_call_lowering_empty_tuple_param_fallback_and_identity_callee() -> LibTpuResult<()> {
    let mlir = concat!(
        "module @call_empty_tuple_id {\n",
        "  func.func private @id_empty(%u: tuple<>) -> tuple<> {\n",
        "    return %u : tuple<>\n",
        "  }\n",
        "  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %u = stablehlo.tuple : tuple<>\n",
        "    %r = func.call @id_empty(%u) : (tuple<>) -> tuple<>\n",
        "    return %x : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let ast = parse_unified_ast_module(mlir)?;
    let lowered = lower_ast_module_to_parsed_hlo(&ast)?;
    assert_eq!(lowered.primary_op, TpuOpCode::Identity);
    assert_eq!(lowered.output_shapes.len(), 1);

    let dyn_sdy_mlir = concat!(
        "module @dyn_sdy {\n",
        "  sdy.mesh @mesh = <[\"tp\"=2]>\n",
        "  func.func @main(%a: tensor<4x0xf32>, %b: tensor<8x4xf32>) -> tensor<4x4xf32> {\n",
        "    %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<4x0xf32>, tensor<8x4xf32>) -> tensor<4x4xf32>\n",
        "    return %0 : tensor<4x4xf32>\n",
        "  }\n",
        "}\n",
    );
    let dyn_ast = parse_unified_ast_module(dyn_sdy_mlir)?;
    assert!(lower_ast_module_to_parsed_hlo(&dyn_ast).is_ok());
    Ok(())
}
