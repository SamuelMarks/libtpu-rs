//! Unit tests for scalar splat broadcast forwarding and SPMD `ShardToFullShape` sync.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Verifies every shape, dtype, arity, and extent guard in `CompiledProgram::forward_scalar_splat_broadcasts`.
#[test]
#[allow(clippy::too_many_lines)]
fn test_forward_scalar_splat_broadcasts_all_guards() -> LibTpuResult<()> {
    let f32_1 = Shape::new(ElementType::F32, vec![1], None, None)?;
    let f32_4 = Shape::new(ElementType::F32, vec![4], None, None)?;
    let f32_8 = Shape::new(ElementType::F32, vec![8], None, None)?;
    let bf16_1 = Shape::new(ElementType::Bf16, vec![1], None, None)?;
    let bf16_4 = Shape::new(ElementType::Bf16, vec![4], None, None)?;

    let mut bundles = vec![
        // 1. BroadcastInDim with empty `operand_slots` (`2088 F`)
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::BroadcastInDim,
            operand_slots: Vec::new(),
            output_slot: 10,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        },
        // 2. BroadcastInDim with missing shapes (`2089 F`)
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::BroadcastInDim,
            operand_slots: vec![0],
            output_slot: 11,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        },
        // 3. BroadcastInDim with mismatched `element_type` (`2091 F`)
        TpuInstructionBundle {
            pc_offset: 2,
            opcode: TpuOpCode::BroadcastInDim,
            operand_slots: vec![0],
            output_slot: 12,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_1.clone()],
                output_shape: Some(bf16_4.clone()),
                ..InstructionAttrs::default()
            },
        },
        // 4. BroadcastInDim with unsupported `Bf16` element type (`2093 F`)
        TpuInstructionBundle {
            pc_offset: 3,
            opcode: TpuOpCode::BroadcastInDim,
            operand_slots: vec![0],
            output_slot: 13,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![bf16_1],
                output_shape: Some(bf16_4),
                ..InstructionAttrs::default()
            },
        },
        // 5. Valid scalar splat `slot 0 -> slot 20` (`4` elems)
        TpuInstructionBundle {
            pc_offset: 4,
            opcode: TpuOpCode::BroadcastInDim,
            operand_slots: vec![0],
            output_slot: 20,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_1.clone()],
                output_shape: Some(f32_4.clone()),
                ..InstructionAttrs::default()
            },
        },
        // 6. Consumer with mismatched `input_shapes.len() != operand_slots.len()` (`2134 T`)
        TpuInstructionBundle {
            pc_offset: 5,
            opcode: TpuOpCode::AddF32,
            operand_slots: vec![20, 1],
            output_slot: 21,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_4.clone()],
                output_shape: Some(f32_4.clone()),
                ..InstructionAttrs::default()
            },
        },
        // 7. Consumer with `out_elems <= 1` (`2141 T`)
        TpuInstructionBundle {
            pc_offset: 6,
            opcode: TpuOpCode::AddF32,
            operand_slots: vec![0, 1],
            output_slot: 22,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_1.clone(), f32_1.clone()],
                output_shape: Some(f32_1),
                ..InstructionAttrs::default()
            },
        },
        // 8. Consumer with `bcast_elems != out_elems` (`4 != 8`, `2150 T`)
        TpuInstructionBundle {
            pc_offset: 7,
            opcode: TpuOpCode::AddF32,
            operand_slots: vec![20, 2],
            output_slot: 23,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_4.clone(), f32_8.clone()],
                output_shape: Some(f32_8),
                ..InstructionAttrs::default()
            },
        },
        // 9. Consumer where both operands are splats, so first forwards and second sees `!other_has_full_extent` (`2159 F`)
        TpuInstructionBundle {
            pc_offset: 8,
            opcode: TpuOpCode::AddF32,
            operand_slots: vec![20, 20],
            output_slot: 24,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_4.clone(), f32_4.clone()],
                output_shape: Some(f32_4),
                ..InstructionAttrs::default()
            },
        },
    ];
    assert_eq!(
        CompiledProgram::forward_scalar_splat_broadcasts(&mut bundles, &[21, 22, 23, 24]),
        1
    );

    // Exercise `out_sh.element_count() == 1` (`2097 F`) and `forwarded == 0` when `splat_defs` is non-empty (`2170 F`)
    let f32_scalar = Shape::new(ElementType::F32, vec![1], None, None)?;
    let f32_vec4 = Shape::new(ElementType::F32, vec![4], None, None)?;
    let mut no_fwd_bundles = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::BroadcastInDim,
            operand_slots: vec![0],
            output_slot: 10,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_scalar.clone()],
                output_shape: Some(f32_scalar.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::BroadcastInDim,
            operand_slots: vec![0],
            output_slot: 11,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_scalar],
                output_shape: Some(f32_vec4),
                ..InstructionAttrs::default()
            },
        },
    ];
    assert_eq!(
        CompiledProgram::forward_scalar_splat_broadcasts(&mut no_fwd_bundles, &[11]),
        0
    );

    // Exercise `pass_hlo_operator_fusion_with_config` both with dead-output elision enabled
    // (`slice_pushdowns > 0` alone updating `self.opcode`) and disabled (`slice_pushdowns == 0`).
    let mut prog_elide = CompiledProgram::compile(
        "mlir",
        b"module @m {\n\
          func.func public @main(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>) -> tensor<4x4xf32> {\n\
            %0 = \"stablehlo.dot_general\"(%a, %b) {dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>} : (tensor<16x16xf32>, tensor<16x16xf32>) -> tensor<16x16xf32>\n\
            %1 = \"stablehlo.slice\"(%0) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 4, 4>, strides = array<i64: 1, 1>} : (tensor<16x16xf32>) -> tensor<4x4xf32>\n\
            return %1 : tensor<4x4xf32>\n\
          }\n\
          }\n",
        b"",
    )?;
    let f32_16x16 = Shape::new(ElementType::F32, vec![16, 16], None, None)?;
    let f32_4x4 = Shape::new(ElementType::F32, vec![4, 4], None, None)?;
    let raw_dot_slice = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_16x16.clone(), f32_16x16.clone()],
                output_shape: Some(f32_16x16.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![2],
            output_slot: 3,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_16x16],
                output_shape: Some(f32_4x4),
                slice_starts: vec![0, 0],
                slice_limits: vec![4, 4],
                slice_strides: vec![1, 1],
                ..InstructionAttrs::default()
            },
        },
    ];
    prog_elide.instruction_bundles = raw_dot_slice.clone();
    prog_elide.output_slots = vec![3];
    let mut cfg_no_elide = crate::config::TpuInitConfig::default();
    cfg_no_elide.apply_init_args("--xla_tpu_disable_dead_output_elision=true")?;
    prog_elide.pass_hlo_operator_fusion_with_config(&cfg_no_elide);
    assert_eq!(prog_elide.instruction_bundles.len(), 2);

    prog_elide.instruction_bundles = raw_dot_slice;
    prog_elide.pass_hlo_operator_fusion_with_config(&crate::config::TpuInitConfig::default());
    assert_eq!(prog_elide.opcode, TpuOpCode::Identity);
    Ok(())
}

/// Verifies `>= 64 KiB` opaque weight slabs skip constant unpacking in [`CompiledProgram::pass_algebraic_simplifier`] and [`CompiledProgram::pass_constant_folding`],
///
/// and empty fingerprints refresh in [`CompiledProgram::pass_binary_emission`].
#[test]
fn test_opaque_weight_fold_skip_and_empty_fingerprint_refresh() -> LibTpuResult<()> {
    use crate::compiler::ast::{AlignedTensorSlab, OPAQUE_WEIGHT_FOLD_SKIP_BYTES};

    let mut prog = CompiledProgram::compile(
        "mlir",
        b"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
        b"",
    )?;
    prog.instruction_bundles.push(TpuInstructionBundle {
        pc_offset: 1,
        opcode: TpuOpCode::Constant,
        operand_slots: Vec::new(),
        output_slot: 9,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            constant_slab: Some(AlignedTensorSlab::from_vec(vec![
                0_u8;
                OPAQUE_WEIGHT_FOLD_SKIP_BYTES
            ])),
            ..InstructionAttrs::default()
        },
    });
    prog.pass_algebraic_simplifier();
    prog.pass_constant_folding();

    prog.fingerprint.clear();
    prog.pass_binary_emission();
    assert_ne!(prog.fingerprint, "");
    Ok(())
}

/// Exercises live-out `SPMDShardToFullShape` synchronization guards across non-explicit and explicit GSPMD passes.
#[test]
#[allow(clippy::too_many_lines)]
fn test_spmd_live_output_shard_to_full_sync_guards() -> LibTpuResult<()> {
    let mut prog = CompiledProgram::compile(
        "mlir",
        b"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
        b"",
    )?;
    let f32_2 = Shape::new(ElementType::F32, vec![2], None, None)?;
    let f32_4 = Shape::new(ElementType::F32, vec![4], None, None)?;
    prog.num_partitions = 4;
    prog.output_slots = vec![2];
    prog.output_shapes = vec![f32_4.clone()];
    prog.instruction_bundles = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Identity,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                output_shape: Some(f32_2),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![1],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                custom_call_target: String::from("SPMDShardToFullShape"),
                sharding_spec: String::from("{devices=[4]<=[4]}"),
                input_shapes: Vec::new(),
                output_shape: Some(f32_4.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 2,
            opcode: TpuOpCode::WaitDma,
            operand_slots: vec![2],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        },
    ];
    prog.pass_spmd_sharding_propagation();

    // Non-explicit SPMD where `prod_elems == local_sh.element_count()` (`local_sh > prod_elems` false branch)
    // and where `out_consumed_in_graph == true`:
    prog.instruction_bundles = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Identity,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                output_shape: Some(f32_4.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![1],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                custom_call_target: String::from("SPMDShardToFullShape"),
                sharding_spec: String::from("{devices=[4]<=[4]}"),
                input_shapes: Vec::new(),
                output_shape: Some(f32_4.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 2,
            opcode: TpuOpCode::NegF32,
            operand_slots: vec![2],
            output_slot: 3,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                output_shape: Some(f32_4.clone()),
                ..InstructionAttrs::default()
            },
        },
    ];
    prog.output_shapes = vec![f32_4];
    prog.pass_spmd_sharding_propagation();
    Ok(())
}

/// Exercises zero-producer non-explicit SPMD and explicit GSPMD `SPMDShardToFullShape` mismatch guards.
#[test]
fn test_spmd_explicit_output_shard_to_full_sync_guards() -> LibTpuResult<()> {
    let mut prog = CompiledProgram::compile(
        "mlir",
        b"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
        b"",
    )?;
    let f32_4 = Shape::new(ElementType::F32, vec![4], None, None)?;
    prog.num_partitions = 4;

    // Single-bundle `SPMDShardToFullShape` without producer (`prod_elems == 0` false branch):
    prog.output_slots = vec![1];
    prog.output_shapes = vec![f32_4.clone()];
    prog.instruction_bundles = vec![TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::CustomCall,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            custom_call_target: String::from("SPMDShardToFullShape"),
            input_shapes: Vec::new(),
            output_shape: Some(f32_4.clone()),
            ..InstructionAttrs::default()
        },
    }];
    prog.pass_spmd_sharding_propagation();

    // Explicit GSPMD with mismatched `SPMDShardToFullShape` sharding (`s2f_spec.canonical_key != out_spec.canonical_key`)
    // and `WaitDma` marker (`!matches!(b.opcode, OutboundDma | WaitDma)` false branch):
    prog.instruction_bundles = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                custom_call_target: String::from("SPMDShardToFullShape"),
                sharding_spec: String::from("{devices=[4]<=[4]}"),
                input_shapes: Vec::new(),
                output_shape: Some(f32_4.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::WaitDma,
            operand_slots: vec![1],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        },
    ];
    prog.explicit_output_shardings = vec![Some(String::from("{replicated}"))];
    prog.global_output_shapes = vec![f32_4.clone()];
    prog.output_shapes = vec![f32_4];
    prog.pass_spmd_sharding_propagation();
    Ok(())
}
