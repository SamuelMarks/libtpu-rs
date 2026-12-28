//! Regression tests for JAX `0.12.2` 5-property `stablehlo.dot_general` (`batch_matmul_transpose_lhs_rhs`),
//! `vhlo.dot_general_v3` (`14` and `15` properties + `ext_operands`), structured-first MLIR v6 property
//! layouts (`ConvDims`, `FftType`, `dynamic_gather`, `scatter`, `select_and_scatter`, `ragged_dot`),
//! `validate_dot_general_shape_contract`, and cross-SIMD (`ScalarPortable`..`WasmSimd128`) parity.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use crate::compiler::{CompiledProgram, validate_dot_general_shape_contract};
use crate::config::TpuInitConfig;
use crate::hal::emulator::SimdIsaLevel;
use crate::hal::{SimulatedTpuHal, TpuHal as _};
use crate::types::{ByteSize, DeviceId, ElementType, MemoryKind, PrecisionMode, Shape};

/// Computes the exact IEEE-754 `f64` reference for `batch_matmul_transpose_lhs_rhs`:
/// `a = arange(48, f32).reshape(2, 4, 6) * 0.1`, `b = arange(40, f32).reshape(2, 5, 4) * 0.1`,
/// `einsum('bki,bjk->bij', a, b)` -> shape `(2, 6, 5)` (`sum == 1405.8001708984375`).
fn compute_batch_matmul_transpose_lhs_rhs_reference() -> (Vec<f32>, Vec<f32>, Vec<f32>, f64) {
    #[allow(clippy::cast_precision_loss)]
    let a: Vec<f32> = (0..48).map(|i| (i as f32) * 0.1_f32).collect();
    #[allow(clippy::cast_precision_loss)]
    let b: Vec<f32> = (0..40).map(|i| (i as f32) * 0.1_f32).collect();
    let mut expected = vec![0.0_f32; 2 * 6 * 5];
    let mut total_f64 = 0.0_f64;
    for batch in 0..2_usize {
        for i in 0..6_usize {
            for j in 0..5_usize {
                let mut acc = 0.0_f64;
                for k in 0..4_usize {
                    let av = f64::from(a.get(batch * 24 + k * 6 + i).copied().unwrap_or(0.0));
                    let bv = f64::from(b.get(batch * 20 + j * 4 + k).copied().unwrap_or(0.0));
                    acc = f64::mul_add(av, bv, acc);
                }
                if let Some(dst) = expected.get_mut(batch * 30 + i * 5 + j) {
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        *dst = acc as f32;
                    }
                }
                total_f64 += acc;
            }
        }
    }
    (a, b, expected, total_f64)
}

/// Verifies `batch_matmul_transpose_lhs_rhs` across 3-prop (`JAX 0.12.1`) `stablehlo.dot_general`,
/// 5-prop (`JAX 0.12.2`) `stablehlo.dot_general`, 5-prop `vhlo.dot_general_v1`, 12-prop `vhlo.dot_general_v2`,
/// 14-prop `vhlo.dot_general_v3`, and 15-prop segmented `vhlo.dot_general_v3`, across both `DefaultBf16`
/// and `HighestF32` precisions and all `SimdIsaLevel` tiers including `SimdIsaLevel::WasmSimd128`.
#[test]
fn test_jax_0122_batch_matmul_transpose_lhs_rhs_all_bytecode_layouts_and_isas() -> LibTpuResult<()>
{
    let (a, b, expected, ref_sum) = compute_batch_matmul_transpose_lhs_rhs_reference();
    assert!((ref_sum - 1_405.800_04).abs() < 1e-3);

    let i64_bytes = |v: i64| v.to_le_bytes().to_vec();
    let seg_2_0: Vec<u8> = [2_i32.to_le_bytes(), 0_i32.to_le_bytes()].concat();

    let tables = V6Tables {
        attrs: vec![
            RawV6Attr::Unit,                                        // 0: None / placeholder
            RawV6Attr::DotDims(vec![0], vec![0], vec![1], vec![2]), // 1: structured DotDims
            RawV6Attr::Precision("DEFAULT"),                        // 2
            RawV6Attr::Precision("HIGHEST"),                        // 3
            RawV6Attr::Array(vec![2, 2]),                           // 4: [DEFAULT, DEFAULT]
            RawV6Attr::Array(vec![3, 3]),                           // 5: [HIGHEST, HIGHEST]
            RawV6Attr::DenseArray(1, i64_bytes(0)),                 // 6: [0] (batch)
            RawV6Attr::DenseArray(1, i64_bytes(1)),                 // 7: [1] (lhs_contract)
            RawV6Attr::DenseArray(1, i64_bytes(2)),                 // 8: [2] (rhs_contract)
            RawV6Attr::DenseArray(2, seg_2_0),                      // 9: operandSegmentSizes [2, 0]
            RawV6Attr::Str(String::from("main")),                   // 10
            RawV6Attr::TypeRef(4),                                  // 11: fn type
            RawV6Attr::Str(String::from("dot_dimension_numbers")),  // 12
            RawV6Attr::Dict(vec![(12, 1)]),                         // 13: dict fallback DotDims
        ],
        types: vec![
            RawV6Type::Float("f32"),              // 0
            RawV6Type::Tensor(vec![2, 4, 6], 0),  // 1: LHS
            RawV6Type::Tensor(vec![2, 5, 4], 0),  // 2: RHS
            RawV6Type::Tensor(vec![2, 6, 5], 0),  // 3: OUT
            RawV6Type::Func(vec![1, 2], vec![3]), // 4
        ],
        props: vec![
            // 0: func.func @main
            vec![0, 11, 0, 10],
            // 1: JAX 0.12.1 3-prop stablehlo.dot_general (DEFAULT): [alg=0, dot_dims=1, prec=(4<<1)|1]
            vec![0, 1, (4 << 1) | 1],
            // 2: JAX 0.12.2 5-prop stablehlo.dot_general (DEFAULT): [alg=0, block_scale=0, dot_dims=1, prec=(4<<1)|1, sparsity=0]
            vec![0, 0, 1, (4 << 1) | 1, 0],
            // 3: JAX 0.12.2 5-prop stablehlo.dot_general (HIGHEST) with optional `(1<<1)|1` DotDims
            vec![0, 0, (1 << 1) | 1, (5 << 1) | 1, 0],
            // 4: 5-prop vhlo.dot_general_v1: [lb=6, lc=7, prec=4, rb=6, rc=8]
            vec![6, 7, 4, 6, 8],
            // 5: 12-prop vhlo.dot_general_v2: [0,0, lb=6, 0, lc=7, 0,0, prec=5, rb=6, 0, rc=8, 0]
            vec![0, 0, 6, 0, 7, 0, 0, 5, 6, 0, 8, 0],
            // 6: 14-prop vhlo.dot_general_v3: [0,0,0, lb=6, 0, lc=7, 0,0, prec=4, rb=6, 0, rc=8, 0,0]
            vec![0, 0, 0, 6, 0, 7, 0, 0, 4, 6, 0, 8, 0, 0],
            // 7: 15-prop segmented vhlo.dot_general_v3 (`operandSegmentSizes` at slot 8):
            //    [0,0,0, lb=6, 0, lc=7, 0,0, seg=9, prec=5, rb=6, 0, rc=8, 0,0]
            vec![0, 0, 0, 6, 0, 7, 0, 0, 9, 5, 6, 0, 8, 0, 0],
            // 8: 0-prop dict_attr_idx fallback DotDims
            Vec::new(),
        ],
    };

    for (prop_idx, dict_idx, is_highest) in [
        (1_usize, None, false),
        (2, None, false),
        (3, None, true),
        (4, None, false),
        (5, None, true),
        (6, None, false),
        (7, None, true),
        (8, Some(13_usize), false),
    ] {
        let dot_op = V6OpNode {
            name: String::from("stablehlo.dot_general"),
            dict_attr_idx: dict_idx,
            prop_idx: Some(prop_idx),
            result_types: vec![3],
            operands: vec![0, 1],
            regions: Vec::new(),
        };
        let ret_op = V6OpNode {
            name: String::from("func.return"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: Vec::new(),
            operands: vec![2],
            regions: Vec::new(),
        };
        let fn_op = V6OpNode {
            name: String::from("func.func"),
            dict_attr_idx: None,
            prop_idx: Some(0),
            result_types: Vec::new(),
            operands: Vec::new(),
            regions: vec![V6Region {
                is_isolated: true,
                arg_types: vec![1, 2],
                ops: vec![dot_op, ret_op],
            }],
        };
        let root_op = V6OpNode {
            name: String::from("builtin.module"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: Vec::new(),
            operands: Vec::new(),
            regions: vec![V6Region {
                is_isolated: true,
                arg_types: Vec::new(),
                ops: vec![fn_op],
            }],
        };

        let mlir_text = render_v6_module_text(&tables, &root_op);
        assert!(
            mlir_text.contains(
                "lhs_batching_dimensions = [0], rhs_batching_dimensions = [0], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [2]"
            ),
            "prop_idx={prop_idx} emitted wrong dims: {mlir_text}"
        );

        let prog = CompiledProgram::compile("mlir", mlir_text.as_bytes(), &[])?;
        assert_eq!(
            prog.output_shapes.first().map(|s| s.dims.as_slice()),
            Some([2_i64, 6, 5].as_slice())
        );

        // Execute via `SimulatedTpuHal` (virtual VFIO/Gasket runtime):
        let hal = SimulatedTpuHal::new(&TpuInitConfig::default());
        let dev0 = DeviceId(0);
        let a_bytes = bytemuck::cast_slice::<f32, u8>(&a);
        let b_bytes = bytemuck::cast_slice::<f32, u8>(&b);
        let a_dev =
            hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(a_bytes.len()))?;
        let b_dev =
            hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(b_bytes.len()))?;
        let c_dev =
            hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(2 * 6 * 5 * 4))?;
        hal.write_device_memory(dev0, a_dev, a_bytes)?;
        hal.write_device_memory(dev0, b_dev, b_bytes)?;
        hal.execute_program(dev0, &prog, &[a_dev, b_dev], &[c_dev])?;
        let mut out_raw = vec![0_u8; 2 * 6 * 5 * 4];
        hal.read_device_memory(dev0, c_dev, &mut out_raw)?;
        let out_f32: Vec<f32> = out_raw
            .chunks_exact(4)
            .map(|c| {
                let mut arr = [0_u8; 4];
                arr.copy_from_slice(c);
                f32::from_le_bytes(arr)
            })
            .collect();
        let sum_val: f64 = out_f32.iter().map(|&v| f64::from(v)).sum();
        let sum_tol = if is_highest { 1e-3 } else { 0.3 };
        let elem_tol = if is_highest { 1e-4_f32 } else { 0.15_f32 };
        assert!(
            (sum_val - 1405.8002).abs() < sum_tol,
            "prop_idx={prop_idx} sum={sum_val} deviated from 1405.8002"
        );
        for (&got, &exp) in out_f32.iter().zip(&expected) {
            assert!(
                (got - exp).abs() < elem_tol,
                "prop_idx={prop_idx} element {got} != {exp}"
            );
        }
    }

    // Also verify all `SimdIsaLevel` tiers (including `WasmSimd128` and `ScalarPortable`):
    let mut dot_attrs = crate::compiler::InstructionAttrs {
        input_shapes: vec![
            Shape::new(ElementType::F32, vec![2, 4, 6], None, None)?,
            Shape::new(ElementType::F32, vec![2, 5, 4], None, None)?,
        ],
        output_shape: Some(Shape::new(ElementType::F32, vec![2, 6, 5], None, None)?),
        dot_lhs_batch_dims: vec![0],
        dot_rhs_batch_dims: vec![0],
        dot_lhs_contracting_dims: vec![1],
        dot_rhs_contracting_dims: vec![2],
        precision_mode: PrecisionMode::DefaultBf16,
        ..crate::compiler::InstructionAttrs::default()
    };
    let a_raw = bytemuck::cast_slice::<f32, u8>(&a);
    let b_raw = bytemuck::cast_slice::<f32, u8>(&b);
    for isa in [
        SimdIsaLevel::ScalarPortable,
        SimdIsaLevel::WasmSimd128,
        SimdIsaLevel::Aarch64Neon,
        SimdIsaLevel::Aarch64NeonBf16,
        SimdIsaLevel::X86Avx2Fma,
        SimdIsaLevel::X86Avx512Bf16,
        SimdIsaLevel::X86AmxBf16,
    ] {
        for pmode in [PrecisionMode::DefaultBf16, PrecisionMode::HighestF32] {
            dot_attrs.precision_mode = pmode;
            let bytes = crate::hal::emulator::tiled_gemm::eval_dot_general_bytes_fast_with_isa(
                ElementType::F32,
                ElementType::F32,
                a_raw,
                b_raw,
                &dot_attrs,
                Some(isa),
            );
            assert!(bytes.is_some());
            if let Some(raw) = bytes {
                let vals: Vec<f32> = raw
                    .chunks_exact(4)
                    .map(|c| {
                        let mut arr = [0_u8; 4];
                        arr.copy_from_slice(c);
                        f32::from_le_bytes(arr)
                    })
                    .collect();
                let s: f64 = vals.iter().map(|&v| f64::from(v)).sum();
                assert!(
                    (s - 1405.8002).abs() < 0.3,
                    "isa={isa:?} pmode={pmode:?} sum={s}"
                );
            }
        }
    }
    Ok(())
}

/// Verifies `vhlo.dot_general_v3` version table upgrade/downgrade, trailing `ext_operands`
/// (`IronwoodMxBlockScalePort` MX block scales vs sparse `1:m` rejection), `validate_dot_general_shape_contract`
/// errors, 0-contracting-axis outer products, and structured-first `ConvDims`/`FftType`/`dynamic_gather`/`scatter`/`select_and_scatter`/`ragged_dot`.
#[test]
fn test_vhlo_v3_ext_operands_shape_contract_and_structured_v6_ops() -> LibTpuResult<()> {
    use crate::compiler::mlir_bytecode::{
        VhloVersion, lookup_vhlo_op_by_name, select_vhlo_op_for_stablehlo,
    };

    assert!(lookup_vhlo_op_by_name("vhlo.dot_general_v3").is_some());
    assert_eq!(
        select_vhlo_op_for_stablehlo("dot_general", VhloVersion::V1_27_1)?.vhlo_name,
        "vhlo.dot_general_v3"
    );
    assert_eq!(
        select_vhlo_op_for_stablehlo("dot_general_v3", VhloVersion::V1_11_0)?.vhlo_name,
        "vhlo.dot_general_v2"
    );
    assert_eq!(
        select_vhlo_op_for_stablehlo("dot_general_v3", VhloVersion::V1_0_0)?.vhlo_name,
        "vhlo.dot_general_v1"
    );

    // `validate_dot_general_shape_contract` catches mismatched output shape and corrupted empty axes:
    assert!(matches!(
        validate_dot_general_shape_contract(&[2, 4, 6], &[2, 5, 4], &[2, 6, 5], &[], &[], &[], &[],),
        Err(LibTpuError::DotGeneralDimensionContractMismatch(_))
    ));
    assert!(matches!(
        validate_dot_general_shape_contract(
            &[2, 4, 6],
            &[2, 5, 4],
            &[2, 99, 5],
            &[0],
            &[0],
            &[1],
            &[2],
        ),
        Err(LibTpuError::DotGeneralDimensionContractMismatch(_))
    ));
    // Legitimate 0-contracting-axis outer product `[3] x [4] -> [3, 4]`:
    validate_dot_general_shape_contract(&[3], &[4], &[3, 4], &[], &[], &[], &[])?;
    let outer_mlir = br"
module @outer_prod {
  func.func @main(%x: tensor<3xf32>, %y: tensor<4xf32>) -> tensor<3x4xf32> {
    %0 = stablehlo.dot_general %x, %y, #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [], rhs_contracting_dimensions = []> : (tensor<3xf32>, tensor<4xf32>) -> tensor<3x4xf32>
    return %0 : tensor<3x4xf32>
  }
}
";
    let outer_prog = CompiledProgram::compile("mlir", outer_mlir, &[])?;
    let outer_out = SimulatedTpuHal::eval_dot_general(
        ElementType::F32,
        &[1.0, 2.0, 3.0],
        &[10.0, 20.0, 30.0, 40.0],
        &outer_prog
            .instruction_bundles
            .first()
            .map(|b| b.attrs.clone())
            .unwrap_or_default(),
    );
    assert_eq!(outer_out.len(), 3 * 4 * 4);

    // Trailing `ext_operands`: 4-operand MX block-scaled `dot_general_ext` vs 3-operand sparse 1:m rejection
    let mx_ext_mlir = br"
module @mx_dot_ext {
  func.func @main(%a: tensor<4x32xf8E4M3FN>, %b: tensor<32x4xf8E4M3FN>, %asc: tensor<4x1xf8E8M0FNU>, %bsc: tensor<4x1xf8E8M0FNU>) -> tensor<4x4xf32> {
    %0 = stablehlo.dot_general %a, %b, %asc, %bsc, #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]> : () -> tensor<4x4xf32>
    return %0 : tensor<4x4xf32>
  }
}
";
    let mx_prog = CompiledProgram::compile("mlir", mx_ext_mlir, &[])?;
    assert!(
        mx_prog
            .instruction_bundles
            .iter()
            .any(|b| b.attrs.ironwood_mx_dot.is_some())
    );

    let mx_ext_64_mlir = br"
module @mx_dot_ext64 {
  func.func @main(%a: tensor<4x64xf8E4M3FN>, %b: tensor<64x4xf8E4M3FN>, %asc: tensor<4x1xf8E8M0FNU>, %bsc: tensor<4x1xf8E8M0FNU>) -> tensor<4x4xf32> {
    %0 = stablehlo.dot_general %a, %b, %asc, %bsc, #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]> : () -> tensor<4x4xf32>
    return %0 : tensor<4x4xf32>
  }
}
";
    assert!(CompiledProgram::compile("mlir", mx_ext_64_mlir, &[]).is_ok());

    let bad_mx_scale_mlir = br"
module @bad_mx_scale {
  func.func @main(%a: tensor<4x32xf8E4M3FN>, %b: tensor<32x4xf8E4M3FN>, %asc: tensor<4x7xf8E8M0FNU>, %bsc: tensor<4x7xf8E8M0FNU>) -> tensor<4x4xf32> {
    %0 = stablehlo.dot_general %a, %b, %asc, %bsc, #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]> : () -> tensor<4x4xf32>
    return %0 : tensor<4x4xf32>
  }
}
";
    assert!(matches!(
        CompiledProgram::compile("mlir", bad_mx_scale_mlir, &[]),
        Err(LibTpuError::CompilationFailed { .. })
    ));

    let sparse_ext_mlir = br"
module @sparse_dot_ext {
  func.func @main(%a: tensor<4x16xf32>, %b: tensor<32x4xf32>, %meta: tensor<4x2xi32>) -> tensor<4x4xf32> {
    %0 = stablehlo.dot_general %a, %b, %meta, #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]> : () -> tensor<4x4xf32>
    return %0 : tensor<4x4xf32>
  }
}
";
    assert!(matches!(
        CompiledProgram::compile("mlir", sparse_ext_mlir, &[]),
        Err(LibTpuError::CompilationFailed { .. })
    ));

    // Decode & emit structured `ConvDims` (tag 3), `FftType` (tag 6 & vhlo tag 7), `dynamic_gather`,
    // `scatter` optional/dict, `select_and_scatter` 2-region, `ragged_dot`, and collectives:
    let conv_bytes = [
        uv(3),
        sv(0),
        sv(3),
        slist(&[1, 2]),
        sv(2),
        sv(3),
        slist(&[0, 1]),
        sv(0),
        sv(3),
        slist(&[1, 2]),
    ]
    .concat();
    let decoded_conv = decode_v6_attr("stablehlo", &conv_bytes, &[])?;
    assert!(matches!(
        decoded_conv,
        RawV6Attr::ConvDims { in_feature: 3, .. }
    ));

    for (code, exp_fft) in [(0_u64, "FFT"), (1, "IFFT"), (2, "RFFT"), (3, "IRFFT")] {
        assert!(matches!(
            decode_v6_attr("stablehlo", &[uv(6), uv(code)].concat(), &[]),
            Ok(RawV6Attr::FftType(k)) if k == exp_fft
        ));
        assert!(matches!(
            decode_v6_attr("vhlo", &[uv(7), uv(code)].concat(), &[]),
            Ok(RawV6Attr::FftType(k)) if k == exp_fft
        ));
    }

    let tables = V6Tables {
        attrs: vec![
            RawV6Attr::Int(1),                                                             // 0
            decoded_conv,                                                                  // 1
            RawV6Attr::Precision("HIGH"),                                                  // 2
            RawV6Attr::Array(vec![2, 2]),                                                  // 3
            RawV6Attr::DenseArray(2, [1_i64.to_le_bytes(), 1_i64.to_le_bytes()].concat()), // 4
            RawV6Attr::FftType("RFFT"),                                                    // 5
            RawV6Attr::GatherDims(vec![1], vec![0], vec![], vec![], vec![0], 1),           // 6
            RawV6Attr::ScatterDims(vec![1], vec![0], vec![], vec![], vec![0], 1),          // 7
            RawV6Attr::DotDims(vec![0], vec![0], vec![2], vec![1]),                        // 8
            RawV6Attr::Str(String::from("dimension_numbers")),                             // 9
            RawV6Attr::Str(String::from("fft_type")),                                      // 10
            RawV6Attr::Str(String::from("fft_length")),                                    // 11
            RawV6Attr::Str(String::from("scatter_dimension_numbers")),                     // 12
            RawV6Attr::Dict(vec![(9, 1)]),           // 13: conv dict
            RawV6Attr::Dict(vec![(10, 5), (11, 4)]), // 14: fft dict
            RawV6Attr::Dict(vec![(12, 7)]),          // 15: scatter dict
            RawV6Attr::Dict(vec![(9, 6)]),           // 16: gather dict
        ],
        types: vec![RawV6Type::Float("f32"), RawV6Type::Tensor(vec![2, 4], 0)],
        props: vec![
            vec![
                0,
                1,
                0,
                (4 << 1) | 1,
                (4 << 1) | 1,
                (3 << 1) | 1,
                (4 << 1) | 1,
                0,
                (4 << 1) | 1,
            ], // 0: 9-prop conv
            vec![(5 << 1) | 1, 4],     // 1: fft optional kind + len
            vec![(6 << 1) | 1],        // 2: dynamic_gather optional GatherDims
            vec![4, 0, 0, 4, 4, 4, 4], // 3: 7-prop vhlo.dynamic_gather_v2
            vec![4, 0, 0, 4, 4],       // 4: 5-prop vhlo.dynamic_gather_v1
            vec![(7 << 1) | 1],        // 5: scatter optional ScatterDims
            vec![4, 4, 4],             // 6: select_and_scatter 3-prop
            vec![8, (3 << 1) | 1],     // 7: ragged_dot
        ],
    };

    let empty_reg = V6Region {
        is_isolated: false,
        arg_types: vec![0, 0],
        ops: Vec::new(),
    };
    let ops = vec![
        V6OpNode {
            name: String::from("stablehlo.convolution"),
            dict_attr_idx: None,
            prop_idx: Some(0),
            result_types: vec![1],
            operands: vec![0, 0],
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.convolution"),
            dict_attr_idx: Some(13),
            prop_idx: None,
            result_types: vec![1],
            operands: vec![0, 0],
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.fft"),
            dict_attr_idx: None,
            prop_idx: Some(1),
            result_types: vec![1],
            operands: vec![0],
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.fft"),
            dict_attr_idx: Some(14),
            prop_idx: None,
            result_types: vec![1],
            operands: vec![0],
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.dynamic_gather"),
            dict_attr_idx: None,
            prop_idx: Some(2),
            result_types: vec![1],
            operands: vec![0, 0, 0],
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.dynamic_gather"),
            dict_attr_idx: Some(16),
            prop_idx: None,
            result_types: vec![1],
            operands: vec![0, 0, 0],
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.dynamic_gather"),
            dict_attr_idx: None,
            prop_idx: Some(3),
            result_types: vec![1],
            operands: vec![0, 0, 0],
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.dynamic_gather"),
            dict_attr_idx: None,
            prop_idx: Some(4),
            result_types: vec![1],
            operands: vec![0, 0, 0],
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.scatter"),
            dict_attr_idx: None,
            prop_idx: Some(5),
            result_types: vec![1],
            operands: vec![0, 0, 0],
            regions: vec![empty_reg.clone()],
        },
        V6OpNode {
            name: String::from("stablehlo.scatter"),
            dict_attr_idx: Some(15),
            prop_idx: None,
            result_types: vec![1],
            operands: vec![0, 0, 0],
            regions: vec![empty_reg.clone()],
        },
        V6OpNode {
            name: String::from("stablehlo.select_and_scatter"),
            dict_attr_idx: None,
            prop_idx: Some(6),
            result_types: vec![1],
            operands: vec![0, 0, 0],
            regions: vec![empty_reg.clone(), empty_reg],
        },
        V6OpNode {
            name: String::from("stablehlo.ragged_dot"),
            dict_attr_idx: None,
            prop_idx: Some(7),
            result_types: vec![1],
            operands: vec![0, 0, 0],
            regions: Vec::new(),
        },
    ];
    let mut ssa = vec![String::from("%arg0")];
    let mut tmp = 0_usize;
    let mut out = String::new();
    emit_v6_ops(&ops, &tables, &mut ssa, &mut tmp, 2, &mut out);
    assert!(out.contains("conv_dims = array<i64: 0, 3, 2, 3, 0, 3>"));
    assert!(out.contains("type = RFFT, length = [1, 1]"));
    assert!(out.contains("\"stablehlo.dynamic_gather\""));
    assert!(out.contains("\"stablehlo.select_and_scatter\""));
    assert!(out.contains("\"stablehlo.ragged_dot\""));
    Ok(())
}

/// Covers all remaining boundary branches across `validate_dot_general_shape_contract`,
/// `verify_operation_static_and_dynamic_types` (dynamic `?` `dot_general`), `region_op_lowerer`
/// (interleaved 4-operand MX & unannotated malformed `dot_general`), `vhlo` `"_v"` suffix stripping,
/// `table_decoder::extract_precision_config`, `collectives_control_flow`, and `dot_conv_gather_scatter`.
#[test]
fn test_llvm_v6_bridge_vhlo_and_region_lowerer_exhaustive_branches() -> LibTpuResult<()> {
    // 1. `validate_dot_general_shape_contract`: duplicate LHS axis, OOB/duplicate RHS axis, and `-1` dynamic dims
    assert!(
        validate_dot_general_shape_contract(&[2, 4], &[2, 4], &[2], &[0], &[0], &[0], &[1])
            .is_err()
    );
    assert!(
        validate_dot_general_shape_contract(&[2, 4], &[2, 4], &[2], &[0], &[5], &[1], &[1])
            .is_err()
    );
    assert!(
        validate_dot_general_shape_contract(&[2, 4], &[2, 4], &[2], &[0], &[0], &[1], &[0])
            .is_err()
    );
    validate_dot_general_shape_contract(
        &[-1, 4, -1],
        &[2, -1, 5],
        &[-1, -1, 5],
        &[0],
        &[0],
        &[2],
        &[1],
    )?;
    validate_dot_general_shape_contract(
        &[2, -1, 4],
        &[-1, 4, -1],
        &[2, 3, 5],
        &[0],
        &[0],
        &[2],
        &[1],
    )?;
    validate_dot_general_shape_contract(
        &[2, 3, 4],
        &[2, -1, 5],
        &[2, 3, 5],
        &[0],
        &[0],
        &[2],
        &[1],
    )?;

    // 2. Dynamic `?` dimension in `verify_operation_static_and_dynamic_types` (generic syntax) + interleaved/invalid 4-operand MX & unannotated `dot_general`
    let dyn_mlir = br#"
module @dyn_dot {
  func.func @main(%a: tensor<?x4xf32>, %b: tensor<4x5xf32>) -> tensor<?x5xf32> {
    %0 = "stablehlo.dot_general"(%a, %b) {dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>} : (tensor<?x4xf32>, tensor<4x5xf32>) -> tensor<?x5xf32>
    return %0 : tensor<?x5xf32>
  }
}
"#;
    assert!(CompiledProgram::compile("mlir", dyn_mlir, &[]).is_ok());

    let bad_4op_ext_mlir = br#"
module @bad_4op_ext {
  func.func @main(%a: tensor<4x32xf32>, %b: tensor<32x4xf32>, %c: tensor<4x1xf32>, %d: tensor<4x1xf32>) -> tensor<4x4xf32> {
    %0 = "stablehlo.dot_general"(%a, %b, %c, %d) {dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>} : (tensor<4x32xf32>, tensor<32x4xf32>, tensor<4x1xf32>, tensor<4x1xf32>) -> tensor<4x4xf32>
    return %0 : tensor<4x4xf32>
  }
}
"#;
    assert!(CompiledProgram::compile("mlir", bad_4op_ext_mlir, &[]).is_err());

    let interleaved_mx_mlir = br#"
module @interleaved_mx {
  func.func @main(%a: tensor<4x32xf8E4M3FN>, %as: tensor<4x1xf8E8M0FNU>, %b: tensor<32x4xf8E4M3FN>, %bs: tensor<4x1xf8E8M0FNU>) -> tensor<4x4xf32> {
    %0 = "stablehlo.dot_general"(%a, %as, %b, %bs) {dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>} : (tensor<4x32xf8E4M3FN>, tensor<4x1xf8E8M0FNU>, tensor<32x4xf8E4M3FN>, tensor<4x1xf8E8M0FNU>) -> tensor<4x4xf32>
    return %0 : tensor<4x4xf32>
  }
}
"#;
    assert!(CompiledProgram::compile("mlir", interleaved_mx_mlir, &[]).is_ok());

    let unannot_bad_dot = br#"
module @unannot_bad {
  func.func @main(%a: tensor<2x4x6xf32>, %b: tensor<2x5x4xf32>) -> tensor<2x6x5xf32> {
    %0 = "stablehlo.dot_general"(%a, %b) : (tensor<2x4x6xf32>, tensor<2x5x4xf32>) -> tensor<2x6x5xf32>
    return %0 : tensor<2x6x5xf32>
  }
}
"#;
    assert!(CompiledProgram::compile("mlir", unannot_bad_dot, &[]).is_err());

    let unannot_outer_ok = br#"
module @unannot_outer_ok {
  func.func @main(%a: tensor<2xf32>, %b: tensor<3xf32>) -> tensor<2x3xf32> {
    %0 = "stablehlo.dot_general"(%a, %b) : (tensor<2xf32>, tensor<3xf32>) -> tensor<2x3xf32>
    return %0 : tensor<2x3xf32>
  }
}
"#;
    assert!(CompiledProgram::compile("mlir", unannot_outer_ok, &[]).is_ok());

    let unannot_outer_bad = br#"
module @unannot_outer_bad {
  func.func @main(%a: tensor<2xf32>, %b: tensor<3xf32>) -> tensor<2x4xf32> {
    %0 = "stablehlo.dot_general"(%a, %b) : (tensor<2xf32>, tensor<3xf32>) -> tensor<2x4xf32>
    return %0 : tensor<2x4xf32>
  }
}
"#;
    assert!(CompiledProgram::compile("mlir", unannot_outer_bad, &[]).is_err());

    let non_ranked_res_dot = br#"
module @non_ranked_dot {
  func.func @main(%a: tensor<2x4xf32>, %b: tensor<4x5xf32>) -> !stablehlo.token {
    %0 = "stablehlo.dot_general"(%a, %b) {dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>} : (tensor<2x4xf32>, tensor<4x5xf32>) -> !stablehlo.token
    return %0 : !stablehlo.token
  }
}
"#;
    let _ = CompiledProgram::compile("mlir", non_ranked_res_dot, &[]);

    // 3. `vhlo::upgrade_vhlo_to_stablehlo` on trailing `"_v"` without digits and non-digit `"_vx"`
    let mut vhlo_ast = crate::compiler::parser::parse_mlir_ast_module(
        r#"module @v { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { %0 = "vhlo.custom_v"(%x) : (tensor<4xf32>) -> tensor<4xf32> %1 = "vhlo.custom_vx"(%0) : (tensor<4xf32>) -> tensor<4xf32> return %1 : tensor<4xf32> } }"#,
    )?;
    upgrade_vhlo_to_stablehlo(&mut vhlo_ast)?;

    // 4. `table_decoder::extract_precision_config`, `collectives_control_flow`, and `dot_conv_gather_scatter` branches
    let i64_b = |v: i64| v.to_le_bytes().to_vec();
    let neg_seg: Vec<u8> = [2_i32.to_le_bytes(), (-1_i32).to_le_bytes()].concat();
    let tables = V6Tables {
        attrs: vec![
            RawV6Attr::Unit,                                                               // 0
            RawV6Attr::Str(String::from("channel_id")),                                    // 1
            RawV6Attr::Int(7),                                                             // 2
            RawV6Attr::Str(String::from("fft_type")),                                      // 3
            RawV6Attr::FftType("IFFT"),                                                    // 4
            RawV6Attr::Str(String::from("fft_length")),                                    // 5
            RawV6Attr::DenseArray(1, i64_b(8)),                                            // 6
            RawV6Attr::Str(String::from("dimension_numbers")),                             // 7
            RawV6Attr::GatherDims(vec![1], vec![0], vec![], vec![], vec![0], 1),           // 8
            RawV6Attr::Str(String::from("slice_sizes")),                                   // 9
            RawV6Attr::DenseArray(2, [i64_b(1), i64_b(4)].concat()),                       // 10
            RawV6Attr::Dict(Vec::new()), // 11: empty dict
            RawV6Attr::Dict(vec![(1, 2), (3, 4), (5, 6), (7, 8), (9, 10)]), // 12: populated dict
            RawV6Attr::Dict(vec![(7, 0), (3, 0)]), // 13: wrong-variant Unit dict
            RawV6Attr::DenseArray(3, [1_i32.to_le_bytes(), 1_i32.to_le_bytes()].concat()), // 14: len != cnt
            RawV6Attr::DenseArray(2, neg_seg), // 15: negative segment
            RawV6Attr::Precision("DEFAULT"),   // 16
            RawV6Attr::Array(vec![16, 16]),    // 17: [DEFAULT, DEFAULT]
        ],
        types: vec![RawV6Type::Float("f32"), RawV6Type::Tensor(vec![4], 0)],
        props: Vec::new(),
    };
    assert_eq!(
        tables.extract_precision_config(&[], &[99], &[], None).len(),
        0
    );

    let empty_reg = V6Region {
        is_isolated: false,
        arg_types: Vec::new(),
        ops: Vec::new(),
    };
    let ssa = vec![String::from("%x"), String::from("%y")];
    let opnds = vec![String::from("%x"), String::from("%y")];
    let res1 = vec![String::from("tensor<4xf32>")];
    let res2 = vec![String::from("tensor<4xf32>"), String::from("tensor<4xf32>")];
    let mut tmp = 0_usize;
    let mut buf = String::new();

    // `collectives_control_flow`: `send`/`recv` with None, empty dict, and populated dict; 1-prop `reduce_scatter`; 2-result fallback
    for (nm, di, regs, rt) in [
        ("stablehlo.send", None, Vec::new(), &res1),
        ("stablehlo.send", Some(11), Vec::new(), &res1),
        ("stablehlo.send", Some(12), Vec::new(), &res1),
        ("stablehlo.recv", Some(12), Vec::new(), &res1),
        (
            "stablehlo.reduce_scatter",
            None,
            vec![empty_reg.clone()],
            &res1,
        ),
        ("stablehlo.after_all", None, Vec::new(), &res2),
    ] {
        let op = V6OpNode {
            name: String::from(nm),
            dict_attr_idx: di,
            prop_idx: None,
            result_types: vec![1],
            operands: vec![0],
            regions: regs,
        };
        let props: &[u64] = if nm == "stablehlo.reduce_scatter" {
            &[2]
        } else {
            &[]
        };
        emit_collective_or_channel_v6(
            &op,
            "",
            "%r = ",
            &opnds[..1],
            props,
            rt,
            &tables,
            &ssa,
            &mut tmp,
            0,
            &mut buf,
        );
    }

    // `dot_conv_gather_scatter`: 15-prop malformed DenseArray segments, DEFAULT `ragged_dot`, `fft` dict + duplicate props,
    // 1-region `select_and_scatter`, short `dynamic_gather`, static `gather` duplicate props + dict `slice_sizes`, wrong-variant dicts
    let dot_op = V6OpNode {
        name: String::from("stablehlo.dot_general"),
        dict_attr_idx: Some(11),
        prop_idx: None,
        result_types: vec![1],
        operands: vec![0, 1],
        regions: Vec::new(),
    };
    let mut seg15 = [0_u64; 15];
    seg15[0] = 14;
    seg15[1] = 15;
    let _ = classify_and_decode_dot_general_v6(&dot_op, &seg15, &tables);
    emit_ragged_dot_v6(
        &dot_op,
        "",
        "%r = ",
        &opnds,
        &[17],
        &res1,
        &tables,
        &mut buf,
    );

    let fft_dict_op = V6OpNode {
        name: String::from("stablehlo.fft"),
        dict_attr_idx: Some(12),
        ..dot_op.clone()
    };
    emit_fft_v6(
        &fft_dict_op,
        "",
        "%r = ",
        &opnds[..1],
        &[],
        &res1,
        &tables,
        &mut buf,
    );
    emit_fft_v6(
        &fft_dict_op,
        "",
        "%r = ",
        &opnds[..1],
        &[4, 4, 6, 6],
        &res1,
        &tables,
        &mut buf,
    );
    let fft_bad_dict = V6OpNode {
        dict_attr_idx: Some(13),
        ..fft_dict_op
    };
    emit_fft_v6(
        &fft_bad_dict,
        "",
        "%r = ",
        &opnds[..1],
        &[],
        &res1,
        &tables,
        &mut buf,
    );

    let sas_1reg = V6OpNode {
        name: String::from("stablehlo.select_and_scatter"),
        regions: vec![empty_reg.clone()],
        ..dot_op.clone()
    };
    emit_reduce_window_v6(
        &sas_1reg,
        "",
        "%r = ",
        &opnds,
        &[],
        &res1,
        &tables,
        &ssa,
        &mut tmp,
        0,
        &mut buf,
    );

    let dg_short = V6OpNode {
        name: String::from("stablehlo.dynamic_gather"),
        dict_attr_idx: None,
        ..dot_op.clone()
    };
    emit_gather_v6(
        &dg_short,
        "",
        "%r = ",
        &opnds,
        &[0, 0],
        &res1,
        &tables,
        &mut buf,
    );

    let g_static = V6OpNode {
        name: String::from("stablehlo.gather"),
        dict_attr_idx: Some(12),
        ..dot_op.clone()
    };
    emit_gather_v6(
        &g_static,
        "",
        "%r = ",
        &opnds,
        &[],
        &res1,
        &tables,
        &mut buf,
    );
    emit_gather_v6(
        &g_static,
        "",
        "%r = ",
        &opnds,
        &[8, 8, 10, 10],
        &res1,
        &tables,
        &mut buf,
    );

    let sc_bad_dict = V6OpNode {
        name: String::from("stablehlo.scatter"),
        dict_attr_idx: Some(13),
        regions: vec![empty_reg],
        ..dot_op.clone()
    };
    emit_scatter_v6(
        &sc_bad_dict,
        "",
        "%r = ",
        &opnds,
        &[],
        &res1,
        &tables,
        &ssa,
        &mut tmp,
        0,
        &mut buf,
    );
    let conv_bad_dict = V6OpNode {
        name: String::from("stablehlo.convolution"),
        dict_attr_idx: Some(13),
        ..dot_op
    };
    emit_convolution_v6(
        &conv_bad_dict,
        "",
        "%r = ",
        &opnds,
        &[],
        &res1,
        &tables,
        &mut buf,
    );
    assert!(buf.contains("channel_id = 7") && buf.contains("type = IFFT, length = [8]"));
    Ok(())
}
