//! Unit tests for tiling validation, causal MHA/GQA MLIR fusion, and `BundleDefIndex`.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
fn test_validate_flash_attention_tiling_ok_and_errors() {
    let ok_gqa = validate_flash_attention_tiling("gqa_ok", 8, 2, 256, 256, 64, 16_384);
    assert_eq!(
        ok_gqa.ok().map(|(r, bq, bkv)| (r.as_usize(), bq, bkv)),
        Some((4, 64, 64))
    );
    let ok_default_vmem = validate_flash_attention_tiling("def_vmem", 4, 4, 32, 32, 64, 0);
    assert_eq!(
        ok_default_vmem
            .ok()
            .map(|(r, bq, bkv)| (r.as_usize(), bq, bkv)),
        Some((1, 32, 32))
    );

    // Zero dim error
    assert!(matches!(
        validate_flash_attention_tiling("zero_dim", 8, 2, 256, 256, 0, 16_384),
        Err(LibTpuError::FlashAttentionTilingError(_))
    ));
    // Non-divisible GQA head ratio error
    assert!(matches!(
        validate_flash_attention_tiling("bad_ratio", 7, 2, 256, 256, 64, 16_384),
        Err(LibTpuError::FlashAttentionTilingError(_))
    ));
    // VMEM scratchpad overflow error (1 KiB limit vs ~132 KiB tile working set)
    assert!(matches!(
        validate_flash_attention_tiling("vmem_small", 8, 2, 256, 256, 64, 1),
        Err(LibTpuError::FlashAttentionTilingError(_))
    ));
}

#[test]
fn test_gqa_causal_flash_attention_mlir_pattern_fusion_and_vmem_fallback() {
    let gqa_mlir = r"
module @gqa_flash_test {
  func.func @main(
%qf: tensor<2x8x256x64xbf16>,
%kf: tensor<2x2x256x64xbf16>,
%vf: tensor<2x2x256x64xbf16>
  ) -> tensor<16x4xf32> {
%kb = stablehlo.broadcast_in_dim %kf, dims = [0, 1, 3, 4] : (tensor<2x2x256x64xbf16>) -> tensor<2x2x4x256x64xbf16>
%kr = stablehlo.reshape %kb : (tensor<2x2x4x256x64xbf16>) -> tensor<2x8x256x64xbf16>
%vb = stablehlo.broadcast_in_dim %vf, dims = [0, 1, 3, 4] : (tensor<2x2x256x64xbf16>) -> tensor<2x2x4x256x64xbf16>
%vr = stablehlo.reshape %vb : (tensor<2x2x4x256x64xbf16>) -> tensor<2x8x256x64xbf16>
%raw_sc = stablehlo.dot_general %qf, %kr, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3] : (tensor<2x8x256x64xbf16>, tensor<2x8x256x64xbf16>) -> tensor<2x8x256x256xf32>
%c_scale = stablehlo.constant dense<0.125> : tensor<f32>
%b_scale = stablehlo.broadcast_in_dim %c_scale, dims = [] : (tensor<f32>) -> tensor<2x8x256x256xf32>
%sc = stablehlo.multiply %raw_sc, %b_scale : tensor<2x8x256x256xf32>
%i0 = stablehlo.iota dim = 0 : tensor<256x256xi32>
%i1 = stablehlo.iota dim = 1 : tensor<256x256xi32>
%tril = stablehlo.compare GE, %i0, %i1 : (tensor<256x256xi32>, tensor<256x256xi32>) -> tensor<256x256xi1>
%mask4 = stablehlo.broadcast_in_dim %tril, dims = [2, 3] : (tensor<256x256xi1>) -> tensor<2x8x256x256xi1>
%c_neg = stablehlo.constant dense<-1.0e9> : tensor<f32>
%b_neg = stablehlo.broadcast_in_dim %c_neg, dims = [] : (tensor<f32>) -> tensor<2x8x256x256xf32>
%msc = stablehlo.select %mask4, %sc, %b_neg : (tensor<2x8x256x256xi1>, tensor<2x8x256x256xf32>, tensor<2x8x256x256xf32>) -> tensor<2x8x256x256xf32>
%ninf = stablehlo.constant dense<0xFF800000> : tensor<f32>
%rmax0 = stablehlo.reduce(%msc init: %ninf) applies stablehlo.maximum across dimensions = [3] : (tensor<2x8x256x256xf32>, tensor<f32>) -> tensor<2x8x256xf32>
%bninf = stablehlo.broadcast_in_dim %ninf, dims = [] : (tensor<f32>) -> tensor<2x8x256xf32>
%rmax = stablehlo.maximum %bninf, %rmax0 : tensor<2x8x256xf32>
%bmax = stablehlo.broadcast_in_dim %rmax, dims = [0, 1, 2] : (tensor<2x8x256xf32>) -> tensor<2x8x256x256xf32>
%sh = stablehlo.subtract %msc, %bmax : tensor<2x8x256x256xf32>
%ex = stablehlo.exponential %sh : tensor<2x8x256x256xf32>
%cz = stablehlo.constant dense<0.0> : tensor<f32>
%rsum = stablehlo.reduce(%ex init: %cz) applies stablehlo.add across dimensions = [3] : (tensor<2x8x256x256xf32>, tensor<f32>) -> tensor<2x8x256xf32>
%bsum = stablehlo.broadcast_in_dim %rsum, dims = [0, 1, 2] : (tensor<2x8x256xf32>) -> tensor<2x8x256x256xf32>
%probs = stablehlo.divide %ex, %bsum : tensor<2x8x256x256xf32>
%w_bf16 = stablehlo.convert %probs : (tensor<2x8x256x256xf32>) -> tensor<2x8x256x256xbf16>
%o = stablehlo.dot_general %w_bf16, %vr, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<2x8x256x256xbf16>, tensor<2x8x256x64xbf16>) -> tensor<2x8x256x64xf32>
%sl = stablehlo.slice %o [0:1, 0:1, 0:16, 0:4] : (tensor<2x8x256x64xf32>) -> tensor<1x1x16x4xf32>
%out = stablehlo.reshape %sl : (tensor<1x1x16x4xf32>) -> tensor<16x4xf32>
func.return %out : tensor<16x4xf32>
  }
}
";
    let prog = CompiledProgram::compile("mlir", gqa_mlir.as_bytes(), b"");
    assert!(prog.is_ok());
    if let Ok(mut p) = prog {
        let mut fallback_bundles = p.instruction_bundles.clone();
        let fb_rep = FlashAttentionPatternFusionPass.fuse_instruction_bundles(
            &mut fallback_bundles,
            &p.output_slots,
            1,
        );
        // If `CompiledProgram::compile` already fused it, `p.instruction_bundles` has `FlashAttentionFused`;
        // otherwise `fuse_instruction_bundles` with `16_384` fuses it now!
        let already_fused = p
            .instruction_bundles
            .iter()
            .any(|b| b.opcode == TpuOpCode::FlashAttentionFused);
        if !already_fused {
            assert_eq!(fb_rep.vmem_fallback_count, 1);
            let rep = FlashAttentionPatternFusionPass.fuse_instruction_bundles(
                &mut p.instruction_bundles,
                &p.output_slots,
                16_384,
            );
            assert_eq!(rep.fused_attention_ops, 1);
            assert_eq!(rep.elided_gqa_kv_repeats, 2);
            assert_eq!(rep.folded_causal_masks, 1);
        }
        assert!(
            p.instruction_bundles
                .iter()
                .any(|b| b.opcode == TpuOpCode::FlashAttentionFused)
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_jax_012_multifunc_call_tril_where_gqa_flash_attention_fusion() {
    let jax_012_gqa = r"
module @jit__gqa_flash {
  func.func public @main(%arg0: tensor<2x8x256x64xbf16>, %arg1: tensor<2x2x256x64xbf16>, %arg2: tensor<2x2x256x64xbf16>) -> tensor<16x4xf32> {
%0 = stablehlo.broadcast_in_dim %arg1, dims = [0, 1, 3, 4] : (tensor<2x2x256x64xbf16>) -> tensor<2x2x4x256x64xbf16>
%1 = stablehlo.reshape %0 : (tensor<2x2x4x256x64xbf16>) -> tensor<2x8x256x64xbf16>
%2 = stablehlo.broadcast_in_dim %arg2, dims = [0, 1, 3, 4] : (tensor<2x2x256x64xbf16>) -> tensor<2x2x4x256x64xbf16>
%3 = stablehlo.reshape %2 : (tensor<2x2x4x256x64xbf16>) -> tensor<2x8x256x64xbf16>
%4 = stablehlo.dot_general %arg0, %1, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3] : (tensor<2x8x256x64xbf16>, tensor<2x8x256x64xbf16>) -> tensor<2x8x256x256xf32>
%cst = stablehlo.constant dense<1.250000e-01> : tensor<f32>
%5 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<2x8x256x256xf32>
%6 = stablehlo.multiply %4, %5 : tensor<2x8x256x256xf32>
%c = stablehlo.constant dense<true> : tensor<i1>
%7 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i1>) -> tensor<256x256xi1>
%8 = call @tril(%7) : (tensor<256x256xi1>) -> tensor<256x256xi1>
%cst_0 = stablehlo.constant dense<-1.000000e+09> : tensor<f32>
%9 = call @_where(%8, %6, %cst_0) : (tensor<256x256xi1>, tensor<2x8x256x256xf32>, tensor<f32>) -> tensor<2x8x256x256xf32>
%cst_1 = stablehlo.constant dense<0xFF800000> : tensor<f32>
%10 = stablehlo.reduce(%9 init: %cst_1) applies stablehlo.maximum across dimensions = [3] : (tensor<2x8x256x256xf32>, tensor<f32>) -> tensor<2x8x256xf32>
%cst_2 = stablehlo.constant dense<0xFF800000> : tensor<f32>
%11 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<2x8x256xf32>
%12 = stablehlo.maximum %11, %10 : tensor<2x8x256xf32>
%13 = stablehlo.broadcast_in_dim %12, dims = [0, 1, 2] : (tensor<2x8x256xf32>) -> tensor<2x8x256x1xf32>
%14 = stablehlo.broadcast_in_dim %13, dims = [0, 1, 2, 3] : (tensor<2x8x256x1xf32>) -> tensor<2x8x256x256xf32>
%15 = stablehlo.subtract %9, %14 : tensor<2x8x256x256xf32>
%16 = stablehlo.exponential %15 : tensor<2x8x256x256xf32>
%cst_3 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
%17 = stablehlo.reduce(%16 init: %cst_3) applies stablehlo.add across dimensions = [3] : (tensor<2x8x256x256xf32>, tensor<f32>) -> tensor<2x8x256xf32>
%18 = stablehlo.broadcast_in_dim %17, dims = [0, 1, 2] : (tensor<2x8x256xf32>) -> tensor<2x8x256x1xf32>
%19 = stablehlo.broadcast_in_dim %18, dims = [0, 1, 2, 3] : (tensor<2x8x256x1xf32>) -> tensor<2x8x256x256xf32>
%20 = stablehlo.divide %16, %19 : tensor<2x8x256x256xf32>
%21 = stablehlo.convert %20 : (tensor<2x8x256x256xf32>) -> tensor<2x8x256x256xbf16>
%22 = stablehlo.dot_general %21, %3, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<2x8x256x256xbf16>, tensor<2x8x256x64xbf16>) -> tensor<2x8x256x64xf32>
%23 = stablehlo.slice %22 [0:1, 0:1, 0:16, 0:4] : (tensor<2x8x256x64xf32>) -> tensor<1x1x16x4xf32>
%24 = stablehlo.reshape %23 : (tensor<1x1x16x4xf32>) -> tensor<16x4xf32>
return %24 : tensor<16x4xf32>
  }
  func.func private @tril(%arg0: tensor<256x256xi1>) -> tensor<256x256xi1> {
%0 = stablehlo.iota dim = 0 : tensor<256x256xi32>
%c = stablehlo.constant dense<0> : tensor<i32>
%1 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i32>) -> tensor<256x256xi32>
%2 = stablehlo.add %0, %1 : tensor<256x256xi32>
%3 = stablehlo.iota dim = 1 : tensor<256x256xi32>
%4 = stablehlo.compare GE, %2, %3, SIGNED : (tensor<256x256xi32>, tensor<256x256xi32>) -> tensor<256x256xi1>
%c_0 = stablehlo.constant dense<false> : tensor<i1>
%5 = stablehlo.broadcast_in_dim %c_0, dims = [] : (tensor<i1>) -> tensor<256x256xi1>
%6 = stablehlo.select %4, %arg0, %5 : tensor<256x256xi1>, tensor<256x256xi1>
return %6 : tensor<256x256xi1>
  }
  func.func private @_where(%arg0: tensor<256x256xi1>, %arg1: tensor<2x8x256x256xf32>, %arg2: tensor<f32>) -> tensor<2x8x256x256xf32> {
%0 = stablehlo.broadcast_in_dim %arg0, dims = [2, 3] : (tensor<256x256xi1>) -> tensor<2x8x256x256xi1>
%1 = stablehlo.broadcast_in_dim %arg2, dims = [] : (tensor<f32>) -> tensor<2x8x256x256xf32>
%2 = stablehlo.select %0, %arg1, %1 : tensor<256x256xi1>, tensor<2x8x256x256xf32>
return %2 : tensor<2x8x256x256xf32>
  }
}
";
    let jax_prog = CompiledProgram::compile("mlir", jax_012_gqa.as_bytes(), b"");
    assert!(jax_prog.is_ok());
    if let Ok(jp) = jax_prog {
        assert!(jp.instruction_bundles.len() <= 3);
        assert_eq!(
            jp.instruction_bundles.first().map(|b| b.opcode),
            Some(TpuOpCode::FlashAttentionFused)
        );
    }

    // Cover `validate_flash_attention_tiling` zero-dim / bad-ratio / VMEM-limit rejections,
    // `BundleDefIndex` helpers (`peel_identity`, `uniform_scalar_f32` non-uniform, `peel_gqa_head_repeat` guards,
    // `is_static_causal_tril_mask` `And`/const/LE, `iota_axis_of` 1D/SubF32), rank-2/rank-3 SDPA, explicit boolean mask,
    // `MaxF32` clamp on `ReduceMax`, `DivF32` post-dot scale, pre-scaled Q `c * Q`, and `prune_dead_pure_bundles` empty output_slots:
    assert!(validate_flash_attention_tiling("t", 4, 2, 0, 16, 16, 0).is_err());
    assert!(validate_flash_attention_tiling("t", 3, 2, 16, 16, 16, 0).is_err());
    assert!(validate_flash_attention_tiling("t", 4, 2, 64, 64, 64, 1).is_err());

    let mut empty_prune = Vec::new();
    prune_dead_pure_bundles(&mut empty_prune, &[]);

    // Rank-2 SDPA with `DivF32(dot1, inv_scale)`, explicit boolean mask, `MaxF32(-1e37, ReduceMax)`, and VMEM overflow fallback
    let rank2_explicit_sdpa = r"
module @sdpa_r2 {
  func.func public @main(%q: tensor<8x16xf32>, %k: tensor<8x16xf32>, %v: tensor<8x16xf32>, %m: tensor<8x8xi1>) -> tensor<8x16xf32> {
%sc = stablehlo.constant dense<4.0> : tensor<8x16xf32>
%qs = stablehlo.multiply %sc, %q : tensor<8x16xf32>
%kt = stablehlo.transpose %k, dims = [1, 0] : (tensor<8x16xf32>) -> tensor<16x8xf32>
%d1 = stablehlo.dot_general %qs, %kt, contracting_dims = [1] x [0] : (tensor<8x16xf32>, tensor<16x8xf32>) -> tensor<8x8xf32>
%dv = stablehlo.constant dense<2.0> : tensor<8x8xf32>
%ds = stablehlo.divide %d1, %dv : tensor<8x8xf32>
%ninf = stablehlo.constant dense<-1.0e9> : tensor<8x8xf32>
%ms = stablehlo.select %m, %ds, %ninf : tensor<8x8xi1>, tensor<8x8xf32>
%init_min = stablehlo.constant dense<-3.4e38> : tensor<f32>
%rmax = stablehlo.reduce(%ms init: %init_min) applies stablehlo.maximum across dimensions = [1] : (tensor<8x8xf32>, tensor<f32>) -> tensor<8xf32>
%rb = stablehlo.broadcast_in_dim %rmax, dims = [0] : (tensor<8xf32>) -> tensor<8x8xf32>
%clamp_c = stablehlo.constant dense<-1.0e32> : tensor<8x8xf32>
%rc = stablehlo.maximum %clamp_c, %rb : tensor<8x8xf32>
%sh = stablehlo.subtract %ms, %rc : tensor<8x8xf32>
%ex = stablehlo.exponential %sh : tensor<8x8xf32>
%init_z = stablehlo.constant dense<0.0> : tensor<f32>
%rsum = stablehlo.reduce(%ex init: %init_z) applies stablehlo.add across dimensions = [1] : (tensor<8x8xf32>, tensor<f32>) -> tensor<8xf32>
%sb = stablehlo.broadcast_in_dim %rsum, dims = [0] : (tensor<8xf32>) -> tensor<8x8xf32>
%pr = stablehlo.divide %ex, %sb : tensor<8x8xf32>
%out = stablehlo.dot_general %pr, %v, contracting_dims = [1] x [0] : (tensor<8x8xf32>, tensor<8x16xf32>) -> tensor<8x16xf32>
return %out : tensor<8x16xf32>
  }
}
";
    let r2_prog = CompiledProgram::compile("mlir", rank2_explicit_sdpa.as_bytes(), b"");
    assert!(r2_prog.is_ok());

    // Rank-3 SDPA with constant lower-triangular causal mask wrapped in `And(all_ones, mask)` and VMEM fallback (`scoped_vmem_limit_kib = 1`)
    let rank3_const_tril = r"
module @sdpa_r3 {
  func.func public @main(%q: tensor<2x4x8xf32>, %k: tensor<2x4x8xf32>, %v: tensor<2x4x8xf32>) -> tensor<2x4x8xf32> {
%d1 = stablehlo.dot_general %q, %k, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<2x4x8xf32>, tensor<2x4x8xf32>) -> tensor<2x4x4xf32>
%tr = stablehlo.constant dense<[[true, false, false, false], [true, true, false, false], [true, true, true, false], [true, true, true, true]]> : tensor<4x4xi1>
%ones = stablehlo.constant dense<true> : tensor<4x4xi1>
%and_m = stablehlo.and %ones, %tr : tensor<4x4xi1>
%mb = stablehlo.broadcast_in_dim %and_m, dims = [1, 2] : (tensor<4x4xi1>) -> tensor<2x4x4xi1>
%ninf = stablehlo.constant dense<-1.0e9> : tensor<2x4x4xf32>
%ms = stablehlo.select %mb, %d1, %ninf : tensor<2x4x4xi1>, tensor<2x4x4xf32>
%init_min = stablehlo.constant dense<-3.4e38> : tensor<f32>
%rmax = stablehlo.reduce(%ms init: %init_min) applies stablehlo.maximum across dimensions = [2] : (tensor<2x4x4xf32>, tensor<f32>) -> tensor<2x4xf32>
%rb = stablehlo.broadcast_in_dim %rmax, dims = [0, 1] : (tensor<2x4xf32>) -> tensor<2x4x4xf32>
%sh = stablehlo.subtract %ms, %rb : tensor<2x4x4xf32>
%ex = stablehlo.exponential %sh : tensor<2x4x4xf32>
%init_z = stablehlo.constant dense<0.0> : tensor<f32>
%rsum = stablehlo.reduce(%ex init: %init_z) applies stablehlo.add across dimensions = [2] : (tensor<2x4x4xf32>, tensor<f32>) -> tensor<2x4xf32>
%sb = stablehlo.broadcast_in_dim %rsum, dims = [0, 1] : (tensor<2x4xf32>) -> tensor<2x4x4xf32>
%pr = stablehlo.divide %ex, %sb : tensor<2x4x4xf32>
%out = stablehlo.dot_general %pr, %v, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x4x4xf32>, tensor<2x4x8xf32>) -> tensor<2x4x8xf32>
return %out : tensor<2x4x8xf32>
  }
}
";
    let r3_prog = CompiledProgram::compile("mlir", rank3_const_tril.as_bytes(), b"");
    assert!(r3_prog.is_ok());

    // Direct `BundleDefIndex` unit checks on edge branches
    let fallback_sh2 = Shape {
        element_type: ElementType::F32,
        dims: vec![2],
        dynamic_dims: vec![false],
        layout: MemoryLayout::default_tpu_tiled(1),
    };
    let sh_2 = Shape::new(ElementType::F32, vec![2], None, None).unwrap_or(fallback_sh2);
    let sh_4d =
        Shape::new(ElementType::F32, vec![1, 4, 2, 2], None, None).unwrap_or_else(|_| sh_2.clone());
    let mut non_unif_bytes = Vec::new();
    non_unif_bytes.extend_from_slice(&1.0_f32.to_le_bytes());
    non_unif_bytes.extend_from_slice(&2.0_f32.to_le_bytes());
    let idx_bundles = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Constant,
            operand_slots: Vec::new(),
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                constant_bytes: non_unif_bytes,
                output_shape: Some(sh_2.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::Identity,
            operand_slots: vec![1],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 2,
            opcode: TpuOpCode::BroadcastInDim,
            operand_slots: vec![1],
            output_slot: 3,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![sh_4d.clone()],
                output_shape: Some(sh_4d.clone()),
                broadcast_dims: vec![1, 0, 2, 3], // non-monotonic `broadcast_dims`
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 3,
            opcode: TpuOpCode::Iota,
            operand_slots: Vec::new(),
            output_slot: 4,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                iota_dim: 0,
                output_shape: Some(sh_2.clone()), // 1D Iota
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 4,
            opcode: TpuOpCode::BroadcastInDim,
            operand_slots: vec![4],
            output_slot: 5,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                broadcast_dims: vec![1],
                output_shape: Some(
                    Shape::new(ElementType::F32, vec![2, 2], None, None)
                        .unwrap_or_else(|_| sh_2.clone()),
                ),
                ..InstructionAttrs::default()
            },
        },
    ];
    let def_idx = BundleDefIndex::new(&idx_bundles);
    assert_eq!(def_idx.peel_identity(2), 1);
    assert_eq!(def_idx.uniform_scalar_f32(2), None);
    assert_eq!(def_idx.peel_gqa_head_repeat(2, &sh_2), None);
    assert_eq!(def_idx.peel_gqa_head_repeat(3, &sh_4d), None);
    assert_eq!(def_idx.iota_axis_of(4), Some(0));
    assert_eq!(def_idx.iota_axis_of(5), Some(1));
}

#[test]
#[allow(
    clippy::too_many_lines,
    clippy::large_stack_arrays,
    clippy::similar_names
)]
fn test_flash_attention_fusion_exhaustive_branch_and_guard_matrix() {
    let mk_sh = |et: ElementType, dims: &[i64]| -> Shape {
        Shape {
            element_type: et,
            dynamic_dims: vec![false; dims.len()],
            layout: MemoryLayout::default_tpu_tiled(dims.len()),
            dims: dims.to_vec(),
        }
    };
    let mk_b = |op: TpuOpCode,
                ops: &[usize],
                out: usize,
                attrs: InstructionAttrs|
     -> TpuInstructionBundle {
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: op,
            operand_slots: ops.to_vec(),
            output_slot: out,
            sync_flag_id: 0,
            attrs,
        }
    };
    let mk_const_f32 = |out: usize, v: f32| -> TpuInstructionBundle {
        mk_b(
            TpuOpCode::Constant,
            &[],
            out,
            InstructionAttrs {
                constant_bytes: v.to_le_bytes().to_vec(),
                output_shape: Some(mk_sh(ElementType::F32, &[1])),
                ..InstructionAttrs::default()
            },
        )
    };

    // 1. `validate_flash_attention_tiling` `kv_seq_len == 0`
    assert!(validate_flash_attention_tiling("kv_zero", 4, 2, 16, 0, 16, 0).is_err());

    // 2. `BundleDefIndex` exhaustive helper coverage (`peel_identity`, `peel_bcast_or_reshape`,
    // `uniform_scalar_f32`, `peel_gqa_head_repeat`, `peel_kv_source`, `is_static_causal_tril_mask`, `iota_axis_of`)
    let sh_4d_q = mk_sh(ElementType::F32, &[2, 4, 4, 8]);
    let sh_4d_kv = mk_sh(ElementType::F32, &[2, 2, 4, 8]);
    let sh_4d_kv_bf16 = mk_sh(ElementType::Bf16, &[2, 2, 4, 8]);
    let sh_5d_mid = mk_sh(ElementType::F32, &[2, 2, 2, 4, 8]);
    let mut helper_bundles = vec![
        mk_b(TpuOpCode::Identity, &[], 10, InstructionAttrs::default()),
        mk_b(TpuOpCode::Reshape, &[], 11, InstructionAttrs::default()),
        mk_b(TpuOpCode::NegF32, &[0], 12, InstructionAttrs::default()),
        mk_b(TpuOpCode::Constant, &[], 13, InstructionAttrs::default()),
    ];
    // 9-step `Reshape` chain `20 -> 21 -> ... -> 29` hitting loop exhaustion `L191`
    for step in 0..9_usize {
        helper_bundles.push(mk_b(
            TpuOpCode::Reshape,
            &[20 + step],
            21 + step,
            InstructionAttrs {
                input_shapes: vec![sh_4d_q.clone()],
                output_shape: Some(sh_4d_q.clone()),
                ..InstructionAttrs::default()
            },
        ));
    }
    // GQA repeat rejection cases
    helper_bundles.extend([
        // slot 30: BroadcastInDim with `bdims.len() != in_sh.dims.len()`
        mk_b(
            TpuOpCode::BroadcastInDim,
            &[0],
            30,
            InstructionAttrs {
                input_shapes: vec![sh_4d_kv.clone()],
                output_shape: Some(sh_5d_mid.clone()),
                broadcast_dims: vec![0, 1],
                ..InstructionAttrs::default()
            },
        ),
        // slot 31: BroadcastInDim with `out_d == 1` AND `suffix_prod != sd_prod`
        mk_b(
            TpuOpCode::BroadcastInDim,
            &[0],
            31,
            InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, &[1, 2, 4, 8])],
                output_shape: Some(mk_sh(ElementType::F32, &[1, 2, 4, 8, 2])),
                broadcast_dims: vec![0, 1, 2, 3],
                ..InstructionAttrs::default()
            },
        ),
        // slot 32..37: Reshape into various mismatched 4D shapes (`b`, `s`, `d`, `hkv=0`, `hkv=hq`, `hq%hkv!=0`)
        mk_b(
            TpuOpCode::Reshape,
            &[12],
            32,
            InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, &[1, 2, 4, 8])],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Reshape,
            &[32],
            33,
            InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, &[2, 2, 3, 8])],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Reshape,
            &[33],
            34,
            InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, &[2, 2, 4, 7])],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Reshape,
            &[34],
            35,
            InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, &[2, 0, 4, 8])],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Reshape,
            &[35],
            36,
            InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, &[2, 4, 4, 8])],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Reshape,
            &[36],
            37,
            InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, &[2, 3, 4, 8])],
                ..InstructionAttrs::default()
            },
        ),
    ]);
    // 11-step Reshape chain `40..51` for `peel_gqa_head_repeat` loop exhaustion `L297`
    for step in 0..11_usize {
        helper_bundles.push(mk_b(
            TpuOpCode::Reshape,
            &[40 + step],
            41 + step,
            InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, &[2, 3, 4, 8])],
                ..InstructionAttrs::default()
            },
        ));
    }
    // `peel_kv_source`: inner Convert(Bf16->F32) -> GQA repeat -> Transpose -> outer Convert
    helper_bundles.extend([
        // slot 60: inner Convert(Bf16 -> F32) from param slot 1
        mk_b(
            TpuOpCode::Convert,
            &[1],
            60,
            InstructionAttrs {
                input_shapes: vec![sh_4d_kv_bf16],
                output_shape: Some(sh_4d_kv.clone()),
                ..InstructionAttrs::default()
            },
        ),
        // slot 61: BroadcastInDim `[2,2,4,8] -> [2,2,2,4,8]` (with axis 0 = 1 test in another)
        mk_b(
            TpuOpCode::BroadcastInDim,
            &[60],
            61,
            InstructionAttrs {
                input_shapes: vec![sh_4d_kv],
                output_shape: Some(sh_5d_mid.clone()),
                broadcast_dims: vec![0, 1, 3, 4],
                ..InstructionAttrs::default()
            },
        ),
        // slot 62: Reshape `[2,2,2,4,8] -> [2,4,4,8]`
        mk_b(
            TpuOpCode::Reshape,
            &[61],
            62,
            InstructionAttrs {
                input_shapes: vec![sh_5d_mid],
                output_shape: Some(sh_4d_q.clone()),
                ..InstructionAttrs::default()
            },
        ),
        // slot 63: Transpose `[2,4,4,8] -> [2,4,8,4]` (`[0, 1, 3, 2]`)
        mk_b(
            TpuOpCode::Transpose,
            &[62],
            63,
            InstructionAttrs {
                input_shapes: vec![sh_4d_q.clone()],
                output_shape: Some(mk_sh(ElementType::F32, &[2, 4, 8, 4])),
                permutation: vec![0, 1, 3, 2],
                ..InstructionAttrs::default()
            },
        ),
        // slot 64: outer Convert
        mk_b(
            TpuOpCode::Convert,
            &[63],
            64,
            InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, &[2, 4, 8, 4])],
                output_shape: Some(mk_sh(ElementType::F32, &[2, 4, 8, 4])),
                ..InstructionAttrs::default()
            },
        ),
        // Extra `peel_kv_source` edge cases: empty Convert, bad Transposes, mismatched inner Convert
        mk_b(TpuOpCode::Convert, &[], 65, InstructionAttrs::default()),
        mk_b(TpuOpCode::Transpose, &[], 66, InstructionAttrs::default()),
        mk_b(
            TpuOpCode::Transpose,
            &[1],
            67,
            InstructionAttrs {
                permutation: vec![0],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Transpose,
            &[1],
            68,
            InstructionAttrs {
                permutation: vec![0, 1, 2, 3],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Transpose,
            &[1],
            69,
            InstructionAttrs {
                permutation: vec![0, 1, 3, 3],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Transpose,
            &[1],
            70,
            InstructionAttrs {
                permutation: vec![1, 0, 3, 2],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Convert,
            &[1],
            71,
            InstructionAttrs {
                input_shapes: Vec::new(),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Reshape,
            &[71],
            72,
            InstructionAttrs {
                input_shapes: vec![sh_4d_q.clone()],
                output_shape: Some(sh_4d_q.clone()),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Convert,
            &[1],
            73,
            InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::Bf16, &[2, 4, 4, 9])],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Reshape,
            &[73],
            74,
            InstructionAttrs {
                input_shapes: vec![sh_4d_q.clone()],
                output_shape: Some(sh_4d_q.clone()),
                ..InstructionAttrs::default()
            },
        ),
    ]);
    // Causal mask & `iota_axis_of` edge cases (`80..115`)
    helper_bundles.extend([
        mk_const_f32(80, 0.0),
        mk_const_f32(81, 1.0),
        // slot 82: 2D row Iota, slot 83: 2D col Iota
        mk_b(
            TpuOpCode::Iota,
            &[],
            82,
            InstructionAttrs {
                iota_dim: 0,
                output_shape: Some(mk_sh(ElementType::S32, &[4, 4])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Iota,
            &[],
            83,
            InstructionAttrs {
                iota_dim: 1,
                output_shape: Some(mk_sh(ElementType::S32, &[4, 4])),
                ..InstructionAttrs::default()
            },
        ),
        // slot 84: `AddS32(0, col_iota)` (`s0 == 0` branch), slot 85: `Reshape(row_iota)`
        mk_b(
            TpuOpCode::AddS32,
            &[80, 83],
            84,
            InstructionAttrs::default(),
        ),
        mk_b(TpuOpCode::Reshape, &[82], 85, InstructionAttrs::default()),
        // slot 86: `CompareLt` with `LE` on `(col, row)` (`ax_l == 1, ax_r == 0`)
        mk_b(
            TpuOpCode::CompareLt,
            &[84, 85],
            86,
            InstructionAttrs {
                comparison_direction: String::from("LE"),
                ..InstructionAttrs::default()
            },
        ),
        // slot 87: `And(cmp, ones)` (`s1 != 0.0` branch!)
        mk_b(TpuOpCode::And, &[86, 81], 87, InstructionAttrs::default()),
        // Rejection masks (`88..105`)
        mk_b(
            TpuOpCode::Select,
            &[86, 81],
            88,
            InstructionAttrs::default(),
        ),
        mk_b(
            TpuOpCode::Select,
            &[86, 80, 80],
            89,
            InstructionAttrs::default(),
        ),
        mk_b(
            TpuOpCode::Select,
            &[86, 81, 81],
            90,
            InstructionAttrs::default(),
        ),
        mk_b(TpuOpCode::And, &[86], 91, InstructionAttrs::default()),
        mk_b(TpuOpCode::And, &[86, 80], 92, InstructionAttrs::default()),
        mk_b(
            TpuOpCode::Constant,
            &[],
            93,
            InstructionAttrs {
                constant_bytes: vec![1_u8; 3],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(TpuOpCode::CompareEq, &[82], 94, InstructionAttrs::default()),
        mk_b(
            TpuOpCode::CompareEq,
            &[12, 83],
            95,
            InstructionAttrs::default(),
        ),
        mk_b(
            TpuOpCode::CompareGt,
            &[83, 83],
            96,
            InstructionAttrs {
                comparison_direction: String::from("GE"),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::CompareGt,
            &[82, 82],
            97,
            InstructionAttrs {
                comparison_direction: String::from("GE"),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::CompareLt,
            &[82, 83],
            98,
            InstructionAttrs {
                comparison_direction: String::from("LE"),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::CompareLt,
            &[83, 83],
            99,
            InstructionAttrs {
                comparison_direction: String::from("LE"),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::CompareEq,
            &[82, 83],
            100,
            InstructionAttrs {
                comparison_direction: String::from("EQ"),
                ..InstructionAttrs::default()
            },
        ),
        // `iota_axis_of` rejections: 4D `iota_dim=0`, non-iota bcast, 2D-iota bcast, 2-dim bcast, `mapped=0` on 4D, 1-arg Add, `SubF32(0, x)`, `AddS32(1, x)`
        mk_b(
            TpuOpCode::Iota,
            &[],
            101,
            InstructionAttrs {
                iota_dim: 0,
                output_shape: Some(sh_4d_q.clone()),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::BroadcastInDim,
            &[12],
            102,
            InstructionAttrs::default(),
        ),
        mk_b(
            TpuOpCode::BroadcastInDim,
            &[82],
            103,
            InstructionAttrs {
                broadcast_dims: vec![0, 1],
                output_shape: Some(sh_4d_q.clone()),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Iota,
            &[],
            104,
            InstructionAttrs {
                iota_dim: 0,
                output_shape: Some(mk_sh(ElementType::S32, &[4])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::BroadcastInDim,
            &[104],
            105,
            InstructionAttrs {
                broadcast_dims: vec![0, 1],
                output_shape: Some(sh_4d_q.clone()),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::BroadcastInDim,
            &[104],
            106,
            InstructionAttrs {
                broadcast_dims: vec![0],
                output_shape: Some(sh_4d_q.clone()),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(TpuOpCode::AddS32, &[82], 107, InstructionAttrs::default()),
        mk_b(
            TpuOpCode::SubF32,
            &[80, 82],
            108,
            InstructionAttrs::default(),
        ),
        mk_b(
            TpuOpCode::AddS32,
            &[81, 82],
            109,
            InstructionAttrs::default(),
        ),
    ]);
    for step in 0..7_usize {
        helper_bundles.push(mk_b(
            TpuOpCode::Reshape,
            &[110 + step],
            111 + step,
            InstructionAttrs::default(),
        ));
    }

    let h_idx = BundleDefIndex::new(&helper_bundles);
    assert_eq!(h_idx.peel_identity(10), 10);
    assert_eq!(h_idx.peel_bcast_or_reshape(11), 11);
    assert_eq!(h_idx.peel_bcast_or_reshape(29), 21);
    assert_eq!(h_idx.uniform_scalar_f32(12), None);
    assert_eq!(h_idx.uniform_scalar_f32(13), None);
    for s in [30, 31, 32, 37, 51] {
        assert_eq!(h_idx.peel_gqa_head_repeat(s, &sh_4d_q), None);
    }
    let (kv_s, kv_sh, kv_rep, kv_tr) =
        h_idx.peel_kv_source(64, &mk_sh(ElementType::F32, &[2, 4, 8, 4]));
    assert_eq!(
        (kv_s, kv_sh.element_type, kv_rep, kv_tr),
        (1, ElementType::Bf16, true, true)
    );
    for s in [65, 66, 67, 68, 69, 70, 72, 74] {
        let _ = h_idx.peel_kv_source(s, &sh_4d_q);
    }
    // `peel_kv_source` inner `Convert` with empty `input_shapes` (`358 F`) and mismatched `in_sh.dims` (`359 F`),
    // plus 4-deep `And(1.0, ... -> 999)` in `is_static_causal_tril_mask` (`408 F -> 409`):
    let kv_and_mask_edges = vec![
        mk_const_f32(1, 1.0),
        mk_b(TpuOpCode::Convert, &[0], 2, InstructionAttrs::default()),
        mk_b(
            TpuOpCode::Convert,
            &[0],
            3,
            InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::Bf16, &[1, 1, 9, 9])],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(TpuOpCode::And, &[1, 999], 4, InstructionAttrs::default()),
        mk_b(TpuOpCode::And, &[1, 4], 5, InstructionAttrs::default()),
        mk_b(TpuOpCode::And, &[1, 5], 6, InstructionAttrs::default()),
        mk_b(TpuOpCode::And, &[1, 6], 7, InstructionAttrs::default()),
        mk_b(
            TpuOpCode::Transpose,
            &[2],
            8,
            InstructionAttrs {
                permutation: vec![0, 1, 3, 2],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Transpose,
            &[3],
            9,
            InstructionAttrs {
                permutation: vec![0, 1, 3, 2],
                ..InstructionAttrs::default()
            },
        ),
    ];
    let km_idx = BundleDefIndex::new(&kv_and_mask_edges);
    let _ = km_idx.peel_kv_source(8, &sh_4d_q);
    let _ = km_idx.peel_kv_source(9, &sh_4d_q);
    assert!(!km_idx.is_static_causal_tril_mask(7, 4, 4));

    assert!(h_idx.is_static_causal_tril_mask(87, 4, 4));
    assert!(!h_idx.is_static_causal_tril_mask(999, 4, 4));
    for s in [88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100] {
        assert!(!h_idx.is_static_causal_tril_mask(s, 4, 4));
    }
    for s in [103, 105, 106] {
        assert_eq!(h_idx.iota_axis_of(s), Some(0));
    }
    for s in [101, 102, 107, 108, 109, 117] {
        assert_eq!(h_idx.iota_axis_of(s), None);
    }
    // `BroadcastInDim` with `out_d == 1` succeeding in `peel_gqa_head_repeat`
    let bcast_unit_bundles = vec![mk_b(
        TpuOpCode::BroadcastInDim,
        &[1],
        2,
        InstructionAttrs {
            input_shapes: vec![mk_sh(ElementType::F32, &[1, 1, 4, 8])],
            output_shape: Some(mk_sh(ElementType::F32, &[1, 2, 4, 8])),
            broadcast_dims: vec![0, 1, 2, 3],
            ..InstructionAttrs::default()
        },
    )];
    let bu_idx = BundleDefIndex::new(&bcast_unit_bundles);
    // `out_d == 1` on axis 0 when `bdims` omits axis 0
    let bcast_unit_ax0 = vec![mk_b(
        TpuOpCode::BroadcastInDim,
        &[1],
        2,
        InstructionAttrs {
            input_shapes: vec![mk_sh(ElementType::F32, &[1, 4, 8])],
            output_shape: Some(mk_sh(ElementType::F32, &[1, 1, 4, 8])),
            broadcast_dims: vec![1, 2, 3],
            ..InstructionAttrs::default()
        },
    )];
    let _ = bu_idx.peel_gqa_head_repeat(2, &mk_sh(ElementType::F32, &[1, 2, 4, 8]));
    let _ = BundleDefIndex::new(&bcast_unit_ax0)
        .peel_gqa_head_repeat(2, &mk_sh(ElementType::F32, &[1, 2, 4, 8]));
}
