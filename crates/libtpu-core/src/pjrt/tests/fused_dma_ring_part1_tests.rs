//! Unit tests for fused DMA-ring collectives, large meshes, and Safetensors P2P errors.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::{CompileOptionsProtoExt as _, ProtoSchemaMessage as _};

/// Exercises fused single-launch `HardwareAsyncDmaRing` 4-device `AllReduceSumF32` fast-path and fallback collective predicates,
///
/// `> 16`-device non-lightweight SPMD parallel worker dispatch, large-buffer `copy_to_device` D2D failure propagation, and missing-tensor `load_safetensors_sharded_p2p` error propagation.
///
/// # Errors
///
/// Returns [`LibTpuError`] if simulated client initialization, buffer creation, or expected-ok
/// multi-device collective execution fails.
#[test]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn test_pjrt_fused_dma_ring_collectives_large_mesh_and_d2d_safetensors_errors() -> LibTpuResult<()>
{
    use crate::compiler::{InstructionAttrs, TpuInstructionBundle, TpuOpCode};
    use crate::hal::encode_safetensors_checkpoint_bytes;
    use crate::types::{
        CheckpointShardPlacementSpec, ChipCoordinates, CollectiveReductionOp, TpuGeneration,
    };

    let hal = Arc::new(SimulatedTpuHal::new(&TpuInitConfig {
        generation: TpuGeneration::V6e,
        chips_per_host_bounds: ChipCoordinates::new(3, 3, 2),
        ..TpuInitConfig::default()
    }));
    let client = PjrtCoreClient::new(hal, ProcessIndex(0))?;
    let base_exec = client.compile_and_load("mlir", b"module @add { stablehlo.add }", b"")?;
    let base_prog = base_exec.executable.program;

    // 1. Large-buffer (`> MAX_INLINE_SMALL_TENSOR_BYTES`) `copy_to_device` D2D failure (`?` on L1066)
    let big_f32_sh = Shape::new(ElementType::F32, vec![16_385], None, None)?;
    let bogus_big = PjrtCoreBuffer::new(
        DeviceId(0),
        MemorySpaceId(0),
        big_f32_sh,
        DeviceAddress(0xDEAD_BEEF_0000),
        Arc::clone(&client.hal),
    );
    assert!(
        bogus_big
            .copy_to_device(DeviceId(1), MemorySpaceId(0))
            .is_err()
    );

    // 2. Missing tensor name in `load_safetensors_sharded_p2p` (`?` on L4373)
    let st_tmp = std::env::temp_dir().join(format!("libtpu_pjrt_st_cov_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&st_tmp);
    let st_file = st_tmp.join("cov.safetensors");
    let st_bytes =
        encode_safetensors_checkpoint_bytes(&[("present", "F32", &[1], &1.0_f32.to_le_bytes())]);
    let _ = std::fs::write(&st_file, &st_bytes);
    assert!(
        client
            .load_safetensors_sharded_p2p(
                &st_file,
                "missing_tensor",
                &[DeviceId(0)],
                CheckpointShardPlacementSpec::ReplicatedAllChips,
                false,
            )
            .is_err()
    );
    let _ = std::fs::remove_dir_all(&st_tmp);

    // Build a heavy `DotGeneralF32` bundle (`out_elems = 1024`, `k_mult = 2048` => `2,097,152 >= 2,097,152`)
    // so `is_lightweight_spmd_span` evaluates to `false` with tiny memory footprint.
    let dot_lhs_sh = Shape::new(ElementType::F32, vec![32, 2048], None, None)?;
    let dot_rhs_sh = Shape::new(ElementType::F32, vec![2048, 32], None, None)?;
    let dot_out_sh = Shape::new(ElementType::F32, vec![32, 32], None, None)?;
    let heavy_dot = TpuInstructionBundle {
        pc_offset: 64,
        opcode: TpuOpCode::DotGeneralF32,
        operand_slots: vec![2, 3],
        output_slot: 4,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![dot_lhs_sh, dot_rhs_sh],
            output_shape: Some(dot_out_sh),
            ..InstructionAttrs::default()
        },
    };

    let u32_1_sh = Shape::new(ElementType::U32, vec![1], None, None)?;
    let f32_1_sh = Shape::new(ElementType::F32, vec![1], None, None)?;
    let f32_0_sh = Shape::new(ElementType::F32, vec![0], None, None)?;
    let s32_1_sh = Shape::new(ElementType::S32, vec![1], None, None)?;
    let u8_3_sh = Shape::new(ElementType::U8, vec![3], None, None)?;

    let replica_id_bundle = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::ReplicaId,
        operand_slots: Vec::new(),
        output_slot: 1,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            output_shape: Some(u32_1_sh.clone()),
            ..InstructionAttrs::default()
        },
    };

    // 3. `num_devs = 18 > 16` (`can_fuse_single_launch_dma_ring == false`) + `!is_lightweight_spmd_span`
    //    covers `L2992(F)`, `L3305(F)`, and the parallel worker closure at `L3325..3349`.
    let devs18: Vec<DeviceId> = (0..18_u32).map(DeviceId).collect();
    let prog_18 = CompiledProgram {
        name: String::from("spmd_18_heavy"),
        opcode: TpuOpCode::ReplicaId,
        parameter_shapes: Vec::new(),
        output_shapes: vec![u32_1_sh.clone()],
        output_slots: vec![1],
        instruction_bundles: vec![heavy_dot.clone(), replica_id_bundle.clone()],
        ..base_prog.clone()
    };
    let exec_18 = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(prog_18),
        devs18,
        Arc::clone(&client.hal),
    );
    let empty_18: [&[&PjrtCoreBuffer]; 18] = [&[]; 18];
    let outs_18 = exec_18.execute_all_devices(MemorySpaceId(0), &empty_18)?;
    assert_eq!(outs_18.len(), 18);

    // 4. Fused `can_fuse_single_launch_dma_ring == true`: `fast_f32_sum4` (`output_slots` non-empty & empty)
    //    plus collective-first (`span_end == cur`) and trailing non-collective (`bundles.get(cur) == None`).
    let devs4 = vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)];
    let devs2 = vec![DeviceId(0), DeviceId(1)];
    let f0 = client.buffer_from_host(DeviceId(0), f32_1_sh.clone(), &1.0_f32.to_le_bytes())?;
    let f1 = client.buffer_from_host(DeviceId(1), f32_1_sh.clone(), &2.0_f32.to_le_bytes())?;
    let f2 = client.buffer_from_host(DeviceId(2), f32_1_sh.clone(), &3.0_f32.to_le_bytes())?;
    let f3 = client.buffer_from_host(DeviceId(3), f32_1_sh.clone(), &4.0_f32.to_le_bytes())?;
    let f_inputs: [&[&PjrtCoreBuffer]; 4] = [&[&f0], &[&f1], &[&f2], &[&f3]];

    let ar_f32_sum = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::AllReduceSumF32,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![f32_1_sh.clone()],
            output_shape: Some(f32_1_sh.clone()),
            reduce_op_kind: CollectiveReductionOp::Sum,
            ..InstructionAttrs::default()
        },
    };
    let prog_sum4_trailing = CompiledProgram {
        name: String::from("sum4_trailing_dot"),
        opcode: TpuOpCode::AllReduceSumF32,
        parameter_shapes: vec![f32_1_sh.clone()],
        output_shapes: vec![f32_1_sh.clone()],
        output_slots: vec![1],
        instruction_bundles: vec![ar_f32_sum.clone(), heavy_dot.clone()],
        ..base_prog.clone()
    };
    let exec_sum4_trailing = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(prog_sum4_trailing),
        devs4.clone(),
        Arc::clone(&client.hal),
    );
    let sum4_outs = exec_sum4_trailing.execute_all_devices(MemorySpaceId(0), &f_inputs)?;
    assert_eq!(
        sum4_outs
            .first()
            .and_then(|v| v.first())
            .map(PjrtCoreBuffer::to_host_bytes),
        Some(Ok(10.0_f32.to_le_bytes().to_vec()))
    );

    // `fast_f32_sum4` with `prog.output_slots.is_empty()` (`L3136(T)`)
    let prog_sum4_no_slots = CompiledProgram {
        name: String::from("sum4_empty_output_slots"),
        opcode: TpuOpCode::AllReduceSumF32,
        parameter_shapes: vec![f32_1_sh.clone()],
        output_shapes: vec![f32_1_sh.clone()],
        output_slots: Vec::new(),
        instruction_bundles: vec![heavy_dot.clone(), ar_f32_sum.clone()],
        ..base_prog.clone()
    };
    let exec_sum4_no_slots = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(prog_sum4_no_slots),
        devs4.clone(),
        Arc::clone(&client.hal),
    );
    let sum4_empty_slots_outs =
        exec_sum4_no_slots.execute_all_devices(MemorySpaceId(0), &f_inputs)?;
    assert_eq!(sum4_empty_slots_outs.len(), 4);

    // 5. Fallback collective branches inside `can_fuse_single_launch_dma_ring`:
    // (a) `num_devs == 2 != 4` (`L3089(F)`), `l == 0` (`L3149(T)`), `output_slots.is_empty()` (`L3171(T)`)
    let prog_rep2 = CompiledProgram {
        name: String::from("rep2_empty_slots"),
        opcode: TpuOpCode::ReplicaId,
        parameter_shapes: Vec::new(),
        output_shapes: vec![u32_1_sh.clone()],
        output_slots: Vec::new(),
        instruction_bundles: vec![heavy_dot.clone(), replica_id_bundle.clone()],
        ..base_prog.clone()
    };
    let exec_rep2 = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(prog_rep2),
        devs2,
        Arc::clone(&client.hal),
    );
    assert_eq!(
        exec_rep2
            .execute_all_devices(MemorySpaceId(0), &[&[], &[]])?
            .len(),
        2
    );

    // (b) `num_devs == 4`, `opcode != AllReduceSumF32` (`L3090(F)`)
    let prog_rep4 = CompiledProgram {
        name: String::from("rep4"),
        opcode: TpuOpCode::ReplicaId,
        parameter_shapes: Vec::new(),
        output_shapes: vec![u32_1_sh],
        output_slots: vec![1],
        instruction_bundles: vec![replica_id_bundle, heavy_dot.clone()],
        ..base_prog.clone()
    };
    let exec_rep4 = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(prog_rep4),
        devs4.clone(),
        Arc::clone(&client.hal),
    );
    assert_eq!(
        exec_rep4
            .execute_all_devices(MemorySpaceId(0), &[&[], &[], &[], &[]])?
            .len(),
        4
    );

    // (c) `elem_ty == S32 != F32` (`L3091(F)`)
    let s0 = client.buffer_from_host(DeviceId(0), s32_1_sh.clone(), &5_i32.to_le_bytes())?;
    let s1 = client.buffer_from_host(DeviceId(1), s32_1_sh.clone(), &6_i32.to_le_bytes())?;
    let s2 = client.buffer_from_host(DeviceId(2), s32_1_sh.clone(), &7_i32.to_le_bytes())?;
    let s3 = client.buffer_from_host(DeviceId(3), s32_1_sh.clone(), &8_i32.to_le_bytes())?;
    let mut ar_s32 = ar_f32_sum.clone();
    ar_s32.attrs.input_shapes = vec![s32_1_sh.clone()];
    ar_s32.attrs.output_shape = Some(s32_1_sh.clone());
    let exec_s32 = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(CompiledProgram {
            name: String::from("ar_s32_4"),
            parameter_shapes: vec![s32_1_sh.clone()],
            output_shapes: vec![s32_1_sh],
            output_slots: vec![1],
            instruction_bundles: vec![ar_s32, heavy_dot.clone()],
            ..base_prog.clone()
        }),
        devs4.clone(),
        Arc::clone(&client.hal),
    );
    assert_eq!(
        exec_s32
            .execute_all_devices(MemorySpaceId(0), &[&[&s0], &[&s1], &[&s2], &[&s3]])?
            .len(),
        4
    );

    // (d) `reduce_op_kind == Max != Sum` (`L3092(F)`)
    let mut ar_max = ar_f32_sum.clone();
    ar_max.attrs.reduce_op_kind = CollectiveReductionOp::Max;
    let exec_max = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(CompiledProgram {
            name: String::from("ar_max_4"),
            parameter_shapes: vec![f32_1_sh.clone()],
            output_shapes: vec![f32_1_sh.clone()],
            output_slots: vec![1],
            instruction_bundles: vec![ar_max, heavy_dot.clone()],
            ..base_prog.clone()
        }),
        devs4.clone(),
        Arc::clone(&client.hal),
    );
    assert_eq!(
        exec_max
            .execute_all_devices(MemorySpaceId(0), &f_inputs)?
            .len(),
        4
    );

    // (e) `src_len == 0` (`L3094(F)`)
    let mut ar_zero_len = ar_f32_sum.clone();
    ar_zero_len.attrs.input_shapes = vec![f32_0_sh.clone()];
    ar_zero_len.attrs.output_shape = Some(f32_0_sh.clone());
    let exec_zero_len = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(CompiledProgram {
            name: String::from("ar_zero_4"),
            parameter_shapes: Vec::new(),
            output_shapes: vec![f32_0_sh],
            output_slots: vec![1],
            instruction_bundles: vec![ar_zero_len, heavy_dot.clone()],
            ..base_prog.clone()
        }),
        devs4.clone(),
        Arc::clone(&client.hal),
    );
    assert_eq!(
        exec_zero_len
            .execute_all_devices(MemorySpaceId(0), &[&[], &[], &[], &[]])?
            .len(),
        4
    );

    // (f) `src_len == 3` (`(src_len % 4) != 0`, `L3095(F)`)
    let u0 = client.buffer_from_host(DeviceId(0), u8_3_sh.clone(), &[1, 2, 3])?;
    let u1 = client.buffer_from_host(DeviceId(1), u8_3_sh.clone(), &[1, 2, 3])?;
    let u2 = client.buffer_from_host(DeviceId(2), u8_3_sh.clone(), &[1, 2, 3])?;
    let u3 = client.buffer_from_host(DeviceId(3), u8_3_sh.clone(), &[1, 2, 3])?;
    let exec_odd_bytes = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(CompiledProgram {
            name: String::from("ar_3bytes_4"),
            parameter_shapes: vec![u8_3_sh],
            output_shapes: vec![f32_1_sh.clone()],
            output_slots: vec![1],
            instruction_bundles: vec![ar_f32_sum.clone(), heavy_dot.clone()],
            ..base_prog.clone()
        }),
        devs4.clone(),
        Arc::clone(&client.hal),
    );
    assert_eq!(
        exec_odd_bytes
            .execute_all_devices(MemorySpaceId(0), &[&[&u0], &[&u1], &[&u2], &[&u3]])?
            .len(),
        4
    );

    // (g) `output_shape: None` (`shared_reduce_len == 0 < src_len`, `L3096(F)`) + subgroup `replica_groups`
    assert!(PjrtCoreLoadedExecutable::is_full_world_4_replica_sum_groups(&[]));
    assert!(PjrtCoreLoadedExecutable::is_full_world_4_replica_sum_groups(&[vec![0, 1, 2, 3]]));
    assert!(!PjrtCoreLoadedExecutable::is_full_world_4_replica_sum_groups(&[vec![0, 1]]));
    let mut ar_subgrp = ar_f32_sum.clone();
    ar_subgrp.attrs.replica_groups = vec![vec![0, 1], vec![2, 3]];
    let exec_subgrp = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(CompiledProgram {
            name: String::from("ar_subgrp_4"),
            parameter_shapes: vec![f32_1_sh.clone()],
            output_shapes: vec![f32_1_sh.clone()],
            output_slots: vec![1],
            instruction_bundles: vec![ar_subgrp, heavy_dot.clone()],
            ..base_prog.clone()
        }),
        devs4.clone(),
        Arc::clone(&client.hal),
    );
    assert_eq!(
        exec_subgrp
            .execute_all_devices(MemorySpaceId(0), &f_inputs)?
            .len(),
        4
    );
    let mut ar_no_out_sh = ar_f32_sum;
    ar_no_out_sh.attrs.output_shape = None;
    let exec_no_out_sh = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(CompiledProgram {
            name: String::from("ar_no_out_sh_4"),
            parameter_shapes: vec![f32_1_sh.clone()],
            output_shapes: vec![f32_1_sh.clone(), f32_1_sh],
            output_slots: vec![1, 1],
            instruction_bundles: vec![ar_no_out_sh, heavy_dot],
            ..base_prog
        }),
        devs4,
        Arc::clone(&client.hal),
    );
    assert_eq!(
        exec_no_out_sh
            .execute_all_devices(MemorySpaceId(0), &f_inputs)?
            .len(),
        4
    );
    let ep_before = crate::runtime_state::current_hal_hbm_write_epoch();
    let host_4k = vec![0x3F_u8; 4096];
    let b4k_a = client.buffer_from_host(
        DeviceId(0),
        Shape::new(ElementType::Bf16, vec![32, 64], None, None)?,
        &host_4k,
    )?;
    let b4k_b = client.buffer_from_host(
        DeviceId(1),
        Shape::new(ElementType::Bf16, vec![32, 64], None, None)?,
        &host_4k,
    )?;
    assert!(crate::runtime_state::current_hal_hbm_write_epoch() >= ep_before);
    assert_eq!(
        b4k_a.content_lineage_id.load(Ordering::Relaxed),
        b4k_b.content_lineage_id.load(Ordering::Relaxed),
    );
    assert!(b4k_a.content_lineage_id.load(Ordering::Relaxed) >= (1_u64 << 63));
    let host_128k = vec![0x3F_u8; 131_072];
    let b128k = client.buffer_from_host(
        DeviceId(0),
        Shape::new(ElementType::Bf16, vec![256, 256], None, None)?,
        &host_128k,
    )?;
    assert!(b128k.content_lineage_id.load(Ordering::Relaxed) < (1_u64 << 63));

    // (h) Deferred large (`>= 262_144` B) donated SPMD output round-trip:
    // covers `new_deferred_hbm`, `take_deferred_hbm_vec_for_donation` (unique & shared `Arc`),
    // `to_host_bytes`, `read_into_host_slice`, `copy_to_device` (`flush_dirty_hbm_if_needed`),
    // and `delete` (`recycle_large_hbm_slab`).
    let big_sh = Shape::new(ElementType::F32, vec![65_536], None, None)?; // 262,144 B
    let big_init = vec![3_u8; 262_144];
    let mut big_ar = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::AllReduceSumF32,
        operand_slots: vec![0],
        output_slot: 0,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![big_sh.clone()],
            output_shape: Some(big_sh.clone()),
            ..InstructionAttrs::default()
        },
    };
    big_ar.attrs.reduce_op_kind = CollectiveReductionOp::Max;
    let exec_big_don = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(CompiledProgram {
            name: String::from("big_spmd_donated"),
            opcode: TpuOpCode::AllReduceSumF32,
            parameter_shapes: vec![big_sh.clone()],
            output_shapes: vec![big_sh.clone()],
            output_slots: vec![0],
            buffer_donations: vec![crate::types::BufferDonationPair::new(
                crate::types::ParameterSlotIndex(0),
                crate::types::OutputSlotIndex(0),
                false,
            )],
            instruction_bundles: vec![big_ar],
            ..CompiledProgram::compile(
                "mlir",
                b"module { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
                b"",
            )?
        }),
        vec![DeviceId(0), DeviceId(1)],
        Arc::clone(&client.hal),
    );
    let d0 = client.buffer_from_host(DeviceId(0), big_sh.clone(), &big_init)?;
    let d1 = client.buffer_from_host(DeviceId(1), big_sh, &big_init)?;
    let step1_outs = exec_big_don.execute_all_devices(MemorySpaceId(0), &[&[&d0], &[&d1]])?;
    let s1_0 =
        step1_outs
            .first()
            .and_then(|v| v.first())
            .ok_or_else(|| LibTpuError::InvalidArgument {
                parameter: "s1_0",
                reason: String::from("missing shard 0"),
            })?;
    let s1_1 =
        step1_outs
            .get(1)
            .and_then(|v| v.first())
            .ok_or_else(|| LibTpuError::InvalidArgument {
                parameter: "s1_1",
                reason: String::from("missing shard 1"),
            })?;
    assert_eq!(s1_0.to_host_bytes()?.len(), 262_144);
    let mut probe8 = [0_u8; 8];
    assert_eq!(s1_0.read_into_host_slice(&mut probe8)?, 8);
    let extra_shared = s1_1.deferred_hbm_bytes.lock().clone();
    let step2_outs = exec_big_don.execute_all_devices(MemorySpaceId(0), &[&[s1_0], &[s1_1]])?;
    drop(extra_shared);
    for (s_idx, dev_vec) in step2_outs.into_iter().enumerate() {
        for b in dev_vec {
            let copied = b.copy_to_device(DeviceId(0), MemorySpaceId(0))?;
            copied.delete()?;
            let held_on_del = (s_idx == 1).then(|| b.deferred_hbm_bytes.lock().clone());
            b.delete()?;
            drop(held_on_del);
        }
    }

    // (i) Stationary alias (`src == dst` & `src != dst`), overwritten alias, stationary `Slice`
    //     memoization across cold/warm runs, in-place collective (`src_slot == cb.output_slot`),
    //     and dead collective operand recycling (`slot_last_uses.get(src_slot) == Some(&cur)`).
    let f32_4_sh = Shape::new(ElementType::F32, vec![4], None, None)?;
    let f32_2_sh = Shape::new(ElementType::F32, vec![2], None, None)?;
    let alias_self = TpuInstructionBundle {
        pc_offset: 1,
        opcode: TpuOpCode::Identity,
        operand_slots: vec![0],
        output_slot: 0,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![f32_4_sh.clone()],
            output_shape: Some(f32_4_sh.clone()),
            ..InstructionAttrs::default()
        },
    };
    let alias_copy = TpuInstructionBundle {
        pc_offset: 2,
        opcode: TpuOpCode::CustomCall,
        operand_slots: vec![0],
        output_slot: 5,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            custom_call_target: String::from("Sharding"),
            input_shapes: vec![f32_4_sh.clone()],
            output_shape: Some(f32_4_sh.clone()),
            ..InstructionAttrs::default()
        },
    };
    let alias_overwritten = TpuInstructionBundle {
        pc_offset: 3,
        opcode: TpuOpCode::Identity,
        operand_slots: vec![0],
        output_slot: 6,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![f32_4_sh.clone()],
            output_shape: Some(f32_4_sh.clone()),
            ..InstructionAttrs::default()
        },
    };
    let stat_slice = TpuInstructionBundle {
        pc_offset: 4,
        opcode: TpuOpCode::Slice,
        operand_slots: vec![5],
        output_slot: 7,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![f32_4_sh.clone()],
            output_shape: Some(f32_2_sh.clone()),
            slice_starts: vec![0],
            slice_limits: vec![2],
            slice_strides: vec![1],
            ..InstructionAttrs::default()
        },
    };
    let overwrite_6 = TpuInstructionBundle {
        pc_offset: 5,
        opcode: TpuOpCode::AddF32,
        operand_slots: vec![7, 7],
        output_slot: 6,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![f32_2_sh.clone(), f32_2_sh.clone()],
            output_shape: Some(f32_2_sh.clone()),
            ..InstructionAttrs::default()
        },
    };
    let dot_heavy_2 = TpuInstructionBundle {
        pc_offset: 6,
        opcode: TpuOpCode::DotGeneralF32,
        operand_slots: vec![2, 3],
        output_slot: 8,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![
                Shape::new(ElementType::F32, vec![32, 2048], None, None)?,
                Shape::new(ElementType::F32, vec![2048, 32], None, None)?,
            ],
            output_shape: Some(Shape::new(ElementType::F32, vec![32, 32], None, None)?),
            ..InstructionAttrs::default()
        },
    };
    let ar_consume_6 = TpuInstructionBundle {
        pc_offset: 7,
        opcode: TpuOpCode::AllReduceSumF32,
        operand_slots: vec![6],
        output_slot: 9,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![f32_2_sh.clone()],
            output_shape: Some(f32_2_sh.clone()),
            reduce_op_kind: CollectiveReductionOp::Sum,
            ..InstructionAttrs::default()
        },
    };
    let ar_inplace_9 = TpuInstructionBundle {
        pc_offset: 8,
        opcode: TpuOpCode::AllReduceSumF32,
        operand_slots: vec![9],
        output_slot: 9,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![f32_2_sh.clone()],
            output_shape: Some(f32_2_sh.clone()),
            reduce_op_kind: CollectiveReductionOp::Sum,
            ..InstructionAttrs::default()
        },
    };
    let mut exec_memo = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(CompiledProgram {
            name: String::from("spmd_fused_stationary_memo"),
            opcode: TpuOpCode::AllReduceSumF32,
            parameter_shapes: vec![f32_4_sh.clone()],
            output_shapes: vec![f32_2_sh],
            output_slots: vec![9],
            instruction_bundles: vec![
                alias_self,
                alias_copy,
                alias_overwritten,
                stat_slice,
                overwrite_6,
                dot_heavy_2,
                ar_consume_6,
                ar_inplace_9,
            ],
            ..CompiledProgram::compile(
                "mlir",
                b"module { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
                b"",
            )?
        }),
        vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
        Arc::clone(&client.hal),
    );
    exec_memo.pure_small_spmd_eligible = false;
    let init_4 = [1.0_f32, 2.0, 3.0, 4.0].map(f32::to_le_bytes).concat();
    let m0 = client.buffer_from_host(DeviceId(0), f32_4_sh.clone(), &init_4)?;
    let m1 = client.buffer_from_host(DeviceId(1), f32_4_sh.clone(), &init_4)?;
    let m2 = client.buffer_from_host(DeviceId(2), f32_4_sh.clone(), &init_4)?;
    let m3 = client.buffer_from_host(DeviceId(3), f32_4_sh, &init_4)?;
    let memo_in: [&[&PjrtCoreBuffer]; 4] = [&[&m0], &[&m1], &[&m2], &[&m3]];
    let cold_memo = exec_memo.execute_all_devices(MemorySpaceId(0), &memo_in)?;
    let warm_memo = exec_memo.execute_all_devices(MemorySpaceId(0), &memo_in)?;
    assert_eq!(
        cold_memo
            .first()
            .and_then(|v| v.first())
            .map(PjrtCoreBuffer::to_host_bytes),
        warm_memo
            .first()
            .and_then(|v| v.first())
            .map(PjrtCoreBuffer::to_host_bytes),
    );

    // (j) `explicit_parameter_shardings.is_empty() && !explicit_output_shardings.is_empty()`
    let mut out_sharded_only = CompiledProgram::compile(
        "mlir",
        b"module { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
        b"",
    )?;
    out_sharded_only.num_partitions = 2;
    out_sharded_only.explicit_parameter_shardings.clear();
    out_sharded_only.explicit_output_shardings = vec![Some(String::from("{devices=[2]<=[2]}"))];
    out_sharded_only.pass_spmd_partitioning();
    let exec_out_sharded = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(out_sharded_only),
        vec![DeviceId(0), DeviceId(1)],
        Arc::clone(&client.hal),
    );
    assert_eq!(
        exec_out_sharded
            .execute_all_devices(MemorySpaceId(0), &[&[&m0], &[&m1]])?
            .len(),
        2
    );

    // (k) `needs_manual_spmd_reshard` branch matrix + heavy manual-SPMD single-launch DMA ring fusion
    let sh_f32_4 = Shape::new(ElementType::F32, vec![4], None, None)?;
    let sh_f32_2 = Shape::new(ElementType::F32, vec![2], None, None)?;
    let sh_f32_0 = Shape::new(ElementType::F32, vec![0], None, None)?;
    let sh_mat_64 = Shape::new(ElementType::F32, vec![8, 8], None, None)?;
    let sh_mat_64_128 = Shape::new(ElementType::F32, vec![8, 16], None, None)?;
    let mk_spmd_b =
        |target: &str, ops: &[usize], out_s: usize, osh: Option<Shape>| TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::CustomCall,
            operand_slots: ops.to_vec(),
            output_slot: out_s,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                custom_call_target: String::from(target),
                output_shape: osh,
                ..InstructionAttrs::default()
            },
        };
    let regs_init = vec![vec![0_u8; 16], Vec::new()];
    assert!(!PjrtCoreLoadedExecutable::needs_manual_spmd_reshard(
        &[
            mk_spmd_b("", &[], 99, None),
            mk_spmd_b("SPMDFullToShardShape", &[0], 0, Some(sh_f32_0)),
            mk_spmd_b("SPMDFullToShardShape", &[0], 0, Some(sh_f32_4.clone())),
            mk_spmd_b("SPMDShardToFullShape", &[1], 1, Some(sh_f32_4.clone())),
            mk_spmd_b("SPMDShardToFullShape", &[0], 0, Some(sh_f32_4)),
        ],
        &regs_init,
    ));
    assert!(PjrtCoreLoadedExecutable::needs_manual_spmd_reshard(
        &[mk_spmd_b("SPMDFullToShardShape", &[0], 0, Some(sh_f32_2))],
        &regs_init,
    ));
    assert!(PjrtCoreLoadedExecutable::needs_manual_spmd_reshard(
        &[mk_spmd_b(
            "SPMDShardToFullShape",
            &[0],
            0,
            Some(sh_mat_64.clone())
        )],
        &regs_init,
    ));

    let heavy_f2s = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::CustomCall,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            custom_call_target: String::from("SPMDFullToShardShape"),
            input_shapes: vec![sh_mat_64_128.clone()],
            output_shape: Some(sh_mat_64.clone()),
            ..InstructionAttrs::default()
        },
    };
    let heavy_dot = TpuInstructionBundle {
        pc_offset: 1,
        opcode: TpuOpCode::DotGeneralF32,
        operand_slots: vec![5, 6],
        output_slot: 7,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![
                Shape::new(ElementType::F32, vec![32, 2048], None, None)?,
                Shape::new(ElementType::F32, vec![2048, 32], None, None)?,
            ],
            output_shape: Some(Shape::new(ElementType::F32, vec![32, 32], None, None)?),
            dot_lhs_contracting_dims: vec![1],
            dot_rhs_contracting_dims: vec![0],
            ..InstructionAttrs::default()
        },
    };
    let heavy_ar = TpuInstructionBundle {
        pc_offset: 2,
        opcode: TpuOpCode::AllReduceSumF32,
        operand_slots: vec![1],
        output_slot: 3,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![sh_mat_64.clone()],
            output_shape: Some(sh_mat_64.clone()),
            reduce_op_kind: CollectiveReductionOp::Sum,
            ..InstructionAttrs::default()
        },
    };
    let heavy_s2f = TpuInstructionBundle {
        pc_offset: 3,
        opcode: TpuOpCode::CustomCall,
        operand_slots: vec![3],
        output_slot: 4,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            custom_call_target: String::from("SPMDShardToFullShape"),
            input_shapes: vec![sh_mat_64.clone()],
            output_shape: Some(sh_mat_64.clone()),
            ..InstructionAttrs::default()
        },
    };
    let base_heavy = CompiledProgram::compile(
        "mlir",
        b"module { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
        b"",
    )?;
    let exec_manual_fused = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(CompiledProgram {
            name: String::from("spmd_manual_shape_preserving_fused"),
            opcode: TpuOpCode::AllReduceSumF32,
            parameter_shapes: vec![sh_mat_64.clone()],
            output_shapes: vec![sh_mat_64.clone()],
            output_slots: vec![4],
            instruction_bundles: vec![
                heavy_f2s.clone(),
                heavy_dot.clone(),
                heavy_ar.clone(),
                heavy_s2f.clone(),
            ],
            ..base_heavy.clone()
        }),
        vec![DeviceId(0), DeviceId(1)],
        Arc::clone(&client.hal),
    );
    let mat64_bytes = vec![0_u8; 8 * 8 * 4];
    let hm0 = client.buffer_from_host(DeviceId(0), sh_mat_64.clone(), &mat64_bytes)?;
    let hm1 = client.buffer_from_host(DeviceId(1), sh_mat_64.clone(), &mat64_bytes)?;
    let hm_in: [&[&PjrtCoreBuffer]; 2] = [&[&hm0], &[&hm1]];
    assert_eq!(
        exec_manual_fused
            .execute_all_devices(MemorySpaceId(0), &hm_in)?
            .len(),
        2
    );
    assert_eq!(
        exec_manual_fused
            .execute_all_devices(MemorySpaceId(0), &hm_in)?
            .len(),
        2
    );

    let exec_manual_reshard = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(CompiledProgram {
            name: String::from("spmd_manual_reshard_heavy"),
            opcode: TpuOpCode::AllReduceSumF32,
            parameter_shapes: vec![sh_mat_64_128.clone()],
            output_shapes: vec![sh_mat_64.clone()],
            output_slots: vec![4],
            instruction_bundles: vec![
                heavy_f2s,
                heavy_dot.clone(),
                heavy_ar.clone(),
                heavy_s2f.clone(),
            ],
            ..base_heavy.clone()
        }),
        vec![DeviceId(0), DeviceId(1)],
        Arc::clone(&client.hal),
    );
    let mat64_128_bytes = vec![0_u8; 8 * 16 * 4];
    let hfull0 = client.buffer_from_host(DeviceId(0), sh_mat_64_128.clone(), &mat64_128_bytes)?;
    let hfull1 = client.buffer_from_host(DeviceId(1), sh_mat_64_128.clone(), &mat64_128_bytes)?;
    assert_eq!(
        exec_manual_reshard
            .execute_all_devices(MemorySpaceId(0), &[&[&hfull0], &[&hfull1]])?
            .len(),
        2
    );

    // 4-device stationary `@Sharding -> @SPMDFullToShardShape` pre-extraction + warm `shard_bid` hit,
    // plus non-stationary and `SPMDShardToFullShape` rejection branches:
    let client4 = PjrtCoreClient::with_simulated_hal(&TpuInitConfig {
        generation: TpuGeneration::V6e,
        chips_per_host_bounds: ChipCoordinates::new(2, 2, 1),
        ..TpuInitConfig::default()
    })?;
    let sh_mat_8x32 = Shape::new(ElementType::F32, vec![8, 32], None, None)?;
    let mat8x32_bytes = vec![0_u8; 8 * 32 * 4];
    let hf4_0 = client4.buffer_from_host(DeviceId(0), sh_mat_8x32.clone(), &mat8x32_bytes)?;
    let hf4_1 = client4.buffer_from_host(DeviceId(1), sh_mat_8x32.clone(), &mat8x32_bytes)?;
    let hf4_2 = client4.buffer_from_host(DeviceId(2), sh_mat_8x32.clone(), &mat8x32_bytes)?;
    let hf4_3 = client4.buffer_from_host(DeviceId(3), sh_mat_8x32.clone(), &mat8x32_bytes)?;
    let sh_alias_0_to_8 = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::CustomCall,
        operand_slots: vec![0],
        output_slot: 8,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            custom_call_target: String::from("Sharding"),
            output_shape: Some(sh_mat_8x32.clone()),
            ..InstructionAttrs::default()
        },
    };
    let f2s_with_in = TpuInstructionBundle {
        pc_offset: 1,
        opcode: TpuOpCode::CustomCall,
        operand_slots: vec![8],
        output_slot: 1,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            custom_call_target: String::from("SPMDFullToShardShape"),
            input_shapes: vec![sh_mat_8x32.clone()],
            output_shape: Some(sh_mat_64.clone()),
            ..InstructionAttrs::default()
        },
    };
    let f2s_no_in = TpuInstructionBundle {
        pc_offset: 2,
        opcode: TpuOpCode::CustomCall,
        operand_slots: vec![8],
        output_slot: 9,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            custom_call_target: String::from("SPMDFullToShardShape"),
            output_shape: Some(sh_mat_64.clone()),
            ..InstructionAttrs::default()
        },
    };
    let devs4 = vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)];
    let exec_4dev_pre = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(CompiledProgram {
            name: String::from("spmd_4dev_stationary_preextract"),
            opcode: TpuOpCode::AllReduceSumF32,
            parameter_shapes: vec![sh_mat_8x32.clone()],
            output_shapes: vec![sh_mat_64.clone()],
            output_slots: vec![4],
            instruction_bundles: vec![
                sh_alias_0_to_8,
                f2s_with_in.clone(),
                f2s_no_in,
                heavy_dot.clone(),
                heavy_ar.clone(),
                heavy_s2f.clone(),
            ],
            ..base_heavy.clone()
        }),
        devs4.clone(),
        Arc::clone(&client4.hal),
    );
    let in4: [&[&PjrtCoreBuffer]; 4] = [&[&hf4_0], &[&hf4_1], &[&hf4_2], &[&hf4_3]];
    for _ in 0..2 {
        assert_eq!(
            exec_4dev_pre
                .execute_all_devices(MemorySpaceId(0), &in4)?
                .len(),
            4
        );
    }
    let non_stat_neg = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::NegF32,
        operand_slots: vec![0],
        output_slot: 8,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![sh_mat_8x32.clone()],
            output_shape: Some(sh_mat_8x32.clone()),
            ..InstructionAttrs::default()
        },
    };
    let s2f_grow = TpuInstructionBundle {
        pc_offset: 3,
        opcode: TpuOpCode::CustomCall,
        operand_slots: vec![3],
        output_slot: 4,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            custom_call_target: String::from("SPMDShardToFullShape"),
            input_shapes: vec![sh_mat_64.clone()],
            output_shape: Some(sh_mat_8x32.clone()),
            ..InstructionAttrs::default()
        },
    };
    for (name_tag, bundles4, out_sh4) in [
        (
            "spmd_4dev_nonstationary_f2s",
            vec![
                non_stat_neg,
                f2s_with_in.clone(),
                heavy_dot.clone(),
                heavy_ar.clone(),
                heavy_s2f.clone(),
            ],
            sh_mat_64.clone(),
        ),
        (
            "spmd_4dev_s2f_grow",
            vec![f2s_with_in, heavy_dot, heavy_ar.clone(), s2f_grow],
            sh_mat_8x32.clone(),
        ),
    ] {
        let exec_4dev_fb = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(CompiledProgram {
                name: String::from(name_tag),
                opcode: TpuOpCode::AllReduceSumF32,
                parameter_shapes: vec![sh_mat_8x32.clone()],
                output_shapes: vec![out_sh4],
                output_slots: vec![4],
                instruction_bundles: bundles4,
                ..base_heavy.clone()
            }),
            devs4.clone(),
            Arc::clone(&client4.hal),
        );
        assert_eq!(
            exec_4dev_fb
                .execute_all_devices(MemorySpaceId(0), &in4)?
                .len(),
            4
        );
    }
    let sharding_alias_bundle = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::CustomCall,
        operand_slots: vec![0],
        output_slot: 0,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            custom_call_target: String::from("Sharding"),
            output_shape: Some(sh_mat_64_128),
            ..InstructionAttrs::default()
        },
    };
    assert!(!PjrtCoreLoadedExecutable::needs_manual_spmd_reshard(
        std::slice::from_ref(&sharding_alias_bundle),
        std::slice::from_ref(&mat64_bytes),
    ));
    assert!(!PjrtCoreLoadedExecutable::needs_manual_spmd_reshard(
        &[sharding_alias_bundle],
        &[],
    ));

    // (l) Sub-`262K` (`65_536 <= span_work < 262_144`) single-thread fused SPMD fast path:
    // exercises both trailing non-collective (`bundles.get(cur) == None` break) and
    // collective-terminated (`cur == bundles.len()` loop exit + `output_slots.is_empty()`) schedules.
    let med_dot = TpuInstructionBundle {
        pc_offset: 1,
        opcode: TpuOpCode::DotGeneralF32,
        operand_slots: vec![5, 6],
        output_slot: 7,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![
                Shape::new(ElementType::F32, vec![16, 512], None, None)?,
                Shape::new(ElementType::F32, vec![512, 16], None, None)?,
            ],
            output_shape: Some(Shape::new(ElementType::F32, vec![16, 16], None, None)?),
            dot_lhs_contracting_dims: vec![1],
            dot_rhs_contracting_dims: vec![0],
            ..InstructionAttrs::default()
        },
    };
    let exec_sub2m_trailing = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(CompiledProgram {
            name: String::from("spmd_sub2m_trailing_bundle"),
            opcode: TpuOpCode::AllReduceSumF32,
            parameter_shapes: vec![sh_mat_64.clone()],
            output_shapes: vec![sh_mat_64.clone()],
            output_slots: vec![4],
            instruction_bundles: vec![med_dot.clone(), heavy_ar.clone(), heavy_s2f],
            ..base_heavy.clone()
        }),
        vec![DeviceId(0), DeviceId(1)],
        Arc::clone(&client.hal),
    );
    assert_eq!(
        exec_sub2m_trailing
            .execute_all_devices(MemorySpaceId(0), &hm_in)?
            .len(),
        2
    );
    let exec_sub2m_end_ar = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(CompiledProgram {
            name: String::from("spmd_sub2m_end_collective"),
            opcode: TpuOpCode::AllReduceSumF32,
            parameter_shapes: vec![sh_mat_64.clone()],
            output_shapes: vec![sh_mat_64],
            output_slots: Vec::new(),
            instruction_bundles: vec![med_dot, heavy_ar],
            ..base_heavy.clone()
        }),
        vec![DeviceId(0), DeviceId(1)],
        Arc::clone(&client.hal),
    );
    assert_eq!(
        exec_sub2m_end_ar
            .execute_all_devices(MemorySpaceId(0), &hm_in)?
            .len(),
        2
    );
    fused_dma_ring_part2_tests::verify_deferred_staging_orbax_and_ftz_collectives(
        &client,
        &base_heavy,
    )
}
