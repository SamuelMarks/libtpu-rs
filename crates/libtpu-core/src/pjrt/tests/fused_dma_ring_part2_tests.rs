//! Unit tests for deferred small H2D staging, Orbax OCDBT P2P, and FTZ collectives.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::{CompileOptionsProtoExt as _, ProtoSchemaMessage as _};
use crate::types::CheckpointShardPlacementSpec;

use crate::compiler::{InstructionAttrs, TpuInstructionBundle, TpuOpCode};
use crate::types::{ChipCoordinates, CollectiveReductionOp, TpuGeneration};

/// Exercises deferred small H2D staging, Orbax OCDBT P2P, and FTZ collective branches.
///
/// # Arguments
///
/// * `client` - Active [`PjrtCoreClient`] under test.
/// * `base_heavy` - Baseline heavy [`CompiledProgram`] template.
#[allow(clippy::too_many_lines, clippy::similar_names)]
pub(super) fn verify_deferred_staging_orbax_and_ftz_collectives(
    client: &PjrtCoreClient,
    base_heavy: &CompiledProgram,
) -> LibTpuResult<()> {
    // (m) Deferred small host-to-device staging (`buffer_from_host_deferred_small_with_semantics`):
    // exercises `< 4 KiB` inline, `4 KiB..=64 KiB` content-hashed inline, empty/`> 64 KiB` fallback,
    // invalid `DeviceId` `Err`, and `checkout_ephemeral_small_hbm` OOM `Err`.
    let sem_imm = crate::types::HostBufferSemantics::ImmutableOnlyDuringCall;
    assert!(
        client
            .buffer_from_host_deferred_small_with_semantics(
                DeviceId(999),
                Shape::new(ElementType::F32, vec![4], None, None)?,
                &[0_u8; 16],
                sem_imm,
                false,
            )
            .is_err()
    );
    let def_empty = client.buffer_from_host_deferred_small_with_semantics(
        DeviceId(0),
        Shape::new(ElementType::F32, vec![4], None, None)?,
        &[],
        sem_imm,
        false,
    )?;
    def_empty.delete()?;
    let def_large_sh = Shape::new(ElementType::U8, vec![70_000], None, None)?;
    let def_large = client.buffer_from_host_deferred_small_with_semantics(
        DeviceId(0),
        def_large_sh,
        &vec![1_u8; 70_000],
        sem_imm,
        true,
    )?;
    def_large.delete()?;
    let def_tiny = client.buffer_from_host_deferred_small_with_semantics(
        DeviceId(0),
        Shape::new(ElementType::F32, vec![4], None, None)?,
        &[3_u8; 16],
        sem_imm,
        false,
    )?;
    assert_eq!(def_tiny.to_host_bytes()?.len(), 16);
    def_tiny.flush_dirty_hbm_if_needed()?;
    def_tiny.delete()?;
    let def_med = client.buffer_from_host_deferred_small_with_semantics(
        DeviceId(0),
        Shape::new(ElementType::U8, vec![4096], None, None)?,
        &[7_u8; 4096],
        sem_imm,
        false,
    )?;
    assert_ne!(
        def_med.content_lineage_id.load(Ordering::Acquire) & (1_u64 << 63),
        0
    );
    def_med.delete()?;
    let mut ghost_dev_client = PjrtCoreClient::from_simulated(&TpuInitConfig::default());
    if let Some(mut ghost_dev) = ghost_dev_client.devices.first().cloned() {
        ghost_dev.description.spec.device_id = DeviceId(77);
        ghost_dev_client.devices.push(ghost_dev);
    }
    assert!(
        ghost_dev_client
            .buffer_from_host_deferred_small_with_semantics(
                DeviceId(77),
                Shape::new(ElementType::U8, vec![4096], None, None)?,
                &[5_u8; 4096],
                sem_imm,
                false,
            )
            .is_err()
    );

    // Phase 2 §5.3 `load_orbax_ocdbt_sharded_p2p` & Phase 4 §7.2 parallel 4-way `AllGather`, `AllToAll`, `ReduceScatter`
    let orb_tmp =
        std::env::temp_dir().join(format!("libtpu_pjrt_orb_{}.ocdbt", std::process::id()));
    let mut orb_payload = Vec::new();
    for idx in 0_u16..16_u16 {
        orb_payload.extend_from_slice(&f32::from(idx).to_le_bytes());
    }
    let orb_img = crate::hal::encode_orbax_ocdbt_checkpoint_bytes(&[(
        "embed",
        "float32",
        &[4, 4],
        &orb_payload,
    )]);
    let _ = std::fs::write(&orb_tmp, &orb_img);
    assert!(
        client
            .load_orbax_ocdbt_sharded_p2p(
                &orb_tmp.with_file_name("missing_orb.ocdbt"),
                "embed",
                &[DeviceId(0)],
                CheckpointShardPlacementSpec::ReplicatedAllChips,
                false,
            )
            .is_err()
    );
    assert!(
        client
            .load_orbax_ocdbt_sharded_p2p(
                &orb_tmp,
                "missing_key",
                &[DeviceId(0)],
                CheckpointShardPlacementSpec::ReplicatedAllChips,
                false,
            )
            .is_err()
    );
    let orb_bufs = client.load_orbax_ocdbt_sharded_p2p(
        &orb_tmp,
        "embed",
        &[DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
        CheckpointShardPlacementSpec::RowShardedAxis0,
        false,
    )?;
    assert_eq!(orb_bufs.len(), 4);
    let _ = std::fs::remove_file(&orb_tmp);

    // Exercise `fast_byte_ag_a2a_4` (`AllGather`, `AllToAll`, + `concat_dim == 1` fallback)
    // and `fast_f32_rs4` (`ReduceScatter` + `output_slots.is_empty()`) with `span_work >= 786_432`!
    let sh_4_f32 = Shape::new(ElementType::F32, vec![4], None, None)?;
    let sh_16_f32 = Shape::new(ElementType::F32, vec![16], None, None)?;
    let sh_1_f32 = Shape::new(ElementType::F32, vec![1], None, None)?;
    let sh_big_mat = Shape::new(ElementType::F32, vec![128, 128], None, None)?;
    let b0 = client.buffer_from_host(
        DeviceId(0),
        sh_4_f32.clone(),
        &[1.0_f32, 2.0, 3.0, 4.0].map(f32::to_le_bytes).concat(),
    )?;
    let b1 = client.buffer_from_host(
        DeviceId(1),
        sh_4_f32.clone(),
        &[10.0_f32, 20.0, 30.0, 40.0].map(f32::to_le_bytes).concat(),
    )?;
    let b2 = client.buffer_from_host(
        DeviceId(2),
        sh_4_f32.clone(),
        &[100.0_f32, 200.0, 300.0, 400.0]
            .map(f32::to_le_bytes)
            .concat(),
    )?;
    let b3 = client.buffer_from_host(
        DeviceId(3),
        sh_4_f32.clone(),
        &[1000.0_f32, 2000.0, 3000.0, 4000.0]
            .map(f32::to_le_bytes)
            .concat(),
    )?;
    let heavy_bundle = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::DotGeneralF32,
        operand_slots: vec![9, 9],
        output_slot: 10,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![sh_big_mat.clone(), sh_big_mat.clone()],
            output_shape: Some(sh_big_mat),
            dot_lhs_contracting_dims: vec![1],
            dot_rhs_contracting_dims: vec![0],
            ..InstructionAttrs::default()
        },
    };
    for (op, out_sh, empty_slots, concat_dim) in [
        (TpuOpCode::AllGather, sh_16_f32.clone(), false, 0_usize),
        (TpuOpCode::AllGather, sh_16_f32, true, 0),
        (TpuOpCode::AllToAll, sh_4_f32.clone(), false, 0),
        (TpuOpCode::AllToAll, sh_4_f32.clone(), false, 1),
        (TpuOpCode::ReduceScatter, sh_1_f32.clone(), false, 0),
        (TpuOpCode::ReduceScatter, sh_1_f32.clone(), true, 0),
    ] {
        let mut base_p = CompiledProgram::compile(
            "mlir",
            br"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            b"",
        )?;
        base_p.parameter_shapes = vec![sh_4_f32.clone()];
        base_p.output_shapes = vec![out_sh.clone()];
        base_p.output_slots = if empty_slots { Vec::new() } else { vec![1] };
        base_p.instruction_bundles = vec![
            heavy_bundle.clone(),
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: op,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![sh_4_f32.clone()],
                    output_shape: Some(out_sh),
                    concat_dim,
                    reduce_op_kind: CollectiveReductionOp::Sum,
                    ..InstructionAttrs::default()
                },
            },
        ];
        let loaded = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(base_p),
            vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
            Arc::clone(&client.hal),
        );
        let outs =
            loaded.execute_all_devices(MemorySpaceId(0), &[&[&b0], &[&b1], &[&b2], &[&b3]])?;
        assert_eq!(outs.len(), 4);
    }

    // Zero-copy `shared_broadcast_out` multicast for `> 64 KiB` `AllReduceSumF32` & `AllGather`
    // and exhaustive `terminal_replicated_bcast_ok` branch verification:
    let mk_tail = |op: TpuOpCode, ops: &[usize], out: usize, tgt: &str| TpuInstructionBundle {
        pc_offset: 2,
        opcode: op,
        operand_slots: ops.to_vec(),
        output_slot: out,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            custom_call_target: String::from(tgt),
            ..InstructionAttrs::default()
        },
    };
    assert!(!PjrtCoreLoadedExecutable::terminal_replicated_bcast_ok(
        1,
        &[],
        &[],
        1
    ));
    assert!(!PjrtCoreLoadedExecutable::terminal_replicated_bcast_ok(
        1,
        &[],
        &[1],
        2
    ));
    assert!(!PjrtCoreLoadedExecutable::terminal_replicated_bcast_ok(
        1,
        &[mk_tail(TpuOpCode::Identity, &[0], 2, "")],
        &[2],
        1,
    ));
    assert!(!PjrtCoreLoadedExecutable::terminal_replicated_bcast_ok(
        1,
        &[mk_tail(TpuOpCode::NegF32, &[1], 2, "")],
        &[2],
        1,
    ));
    assert!(!PjrtCoreLoadedExecutable::terminal_replicated_bcast_ok(
        1,
        &[mk_tail(TpuOpCode::CustomCall, &[1], 2, "NonPassthrough")],
        &[2],
        1,
    ));
    let valid_tail = [
        mk_tail(TpuOpCode::Reshape, &[1], 2, ""),
        mk_tail(TpuOpCode::CustomCall, &[2], 3, "Sharding"),
        mk_tail(TpuOpCode::CustomCall, &[3], 4, "SPMDFullToShardShape"),
        mk_tail(TpuOpCode::Identity, &[4], 5, "SPMDShardToFullShape"),
    ];
    assert!(PjrtCoreLoadedExecutable::terminal_replicated_bcast_ok(
        1,
        &valid_tail,
        &[5],
        1,
    ));
    assert!(!PjrtCoreLoadedExecutable::terminal_replicated_bcast_ok(
        1,
        &valid_tail,
        &[4],
        1,
    ));

    let sh_8k_f32 = Shape::new(ElementType::F32, vec![8192], None, None)?;
    let sh_32k_f32 = Shape::new(ElementType::F32, vec![32_768], None, None)?;
    let raw_8k = vec![1.0_f32; 8192]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<u8>>();
    let raw_32k = vec![2.0_f32; 32_768]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<u8>>();
    let lb8 = [
        client.buffer_from_host(DeviceId(0), sh_8k_f32.clone(), &raw_8k)?,
        client.buffer_from_host(DeviceId(1), sh_8k_f32.clone(), &raw_8k)?,
        client.buffer_from_host(DeviceId(2), sh_8k_f32.clone(), &raw_8k)?,
        client.buffer_from_host(DeviceId(3), sh_8k_f32.clone(), &raw_8k)?,
    ];
    let lb32 = [
        client.buffer_from_host(DeviceId(0), sh_32k_f32.clone(), &raw_32k)?,
        client.buffer_from_host(DeviceId(1), sh_32k_f32.clone(), &raw_32k)?,
        client.buffer_from_host(DeviceId(2), sh_32k_f32.clone(), &raw_32k)?,
        client.buffer_from_host(DeviceId(3), sh_32k_f32.clone(), &raw_32k)?,
    ];
    for (op, in_32k, coll_out_sh, empty_out) in [
        (TpuOpCode::AllReduceSumF32, true, sh_32k_f32.clone(), false),
        (TpuOpCode::AllReduceSumF32, true, sh_32k_f32.clone(), true),
        (TpuOpCode::AllGather, false, sh_32k_f32.clone(), false),
        (TpuOpCode::AllGather, false, sh_8k_f32.clone(), false),
    ] {
        let mut bp = CompiledProgram::compile(
            "mlir",
            br"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            b"",
        )?;
        let in_sh = if in_32k {
            sh_32k_f32.clone()
        } else {
            sh_8k_f32.clone()
        };
        bp.parameter_shapes = vec![in_sh.clone()];
        bp.output_shapes = vec![sh_32k_f32.clone()];
        bp.output_slots = if empty_out { Vec::new() } else { vec![2] };
        bp.instruction_bundles = vec![
            heavy_bundle.clone(),
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: op,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![in_sh],
                    output_shape: Some(coll_out_sh),
                    concat_dim: 0,
                    reduce_op_kind: CollectiveReductionOp::Sum,
                    ..InstructionAttrs::default()
                },
            },
            mk_tail(TpuOpCode::Identity, &[1], 2, "SPMDShardToFullShape"),
        ];
        let loaded_bcast = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(bp),
            vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
            Arc::clone(&client.hal),
        );
        let [d0, d1, d2, d3] = if in_32k { &lb32 } else { &lb8 };
        let r0 = [d0];
        let r1 = [d1];
        let r2 = [d2];
        let r3 = [d3];
        let per_dev: [&[&PjrtCoreBuffer]; 4] = [&r0, &r1, &r2, &r3];
        let outs = loaded_bcast.execute_all_devices(MemorySpaceId(0), &per_dev)?;
        assert_eq!(outs.len(), 4);
        let first_len = outs
            .first()
            .and_then(|v| v.first())
            .map(PjrtCoreBuffer::to_host_bytes)
            .transpose()?
            .map_or(0, |b| b.len());
        assert_eq!(first_len, 32_768 * 4);
    }

    // (n) Parallel non-collective multi-device dispatch (`!has_collective && span_work >= 65_536`),
    // `Bf16` narrow `estimate_spmd_span_work`, `is_noop_dma_marker` true/false branches,
    // live-out stationary alias cloning + warm memoization, `slot_aliases.retain` eviction,
    // FTZ denormal `AllReduceSumF32` / `ReduceScatter`, `ReduceScatter` fallback guards,
    // and `global_output_shapes` shard clipping:
    let bf16_mat_sh = Shape::new(ElementType::Bf16, vec![64, 64], None, None)?;
    let bf16_heavy_dot = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::DotGeneralF32,
        operand_slots: vec![9, 9],
        output_slot: 10,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![bf16_mat_sh.clone(), bf16_mat_sh.clone()],
            output_shape: Some(bf16_mat_sh),
            dot_lhs_contracting_dims: vec![1],
            dot_rhs_contracting_dims: vec![0],
            ..InstructionAttrs::default()
        },
    };
    let non_coll_heavy = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(CompiledProgram {
            name: String::from("non_collective_heavy_4dev"),
            parameter_shapes: vec![sh_4_f32.clone()],
            output_shapes: vec![sh_4_f32.clone()],
            output_slots: vec![0],
            instruction_bundles: vec![bf16_heavy_dot.clone()],
            ..base_heavy.clone()
        }),
        vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
        Arc::clone(&client.hal),
    );
    assert_eq!(
        non_coll_heavy
            .execute_all_devices(MemorySpaceId(0), &[&[&b0], &[&b1], &[&b2], &[&b3]])?
            .len(),
        4
    );
    let mid_coll_heavy = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(CompiledProgram {
            name: String::from("mid_span_parallel_collective_4dev"),
            parameter_shapes: vec![sh_4_f32.clone()],
            output_shapes: vec![sh_4_f32.clone()],
            output_slots: vec![1],
            instruction_bundles: vec![
                bf16_heavy_dot,
                TpuInstructionBundle {
                    pc_offset: 1,
                    opcode: TpuOpCode::AllReduceSumF32,
                    operand_slots: vec![0],
                    output_slot: 1,
                    sync_flag_id: 0,
                    attrs: InstructionAttrs {
                        input_shapes: vec![sh_4_f32.clone()],
                        output_shape: Some(sh_4_f32.clone()),
                        reduce_op_kind: CollectiveReductionOp::Sum,
                        ..InstructionAttrs::default()
                    },
                },
            ],
            ..base_heavy.clone()
        }),
        vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
        Arc::clone(&client.hal),
    );
    assert_eq!(
        mid_coll_heavy
            .execute_all_devices(MemorySpaceId(0), &[&[&b0], &[&b1], &[&b2], &[&b3]])?
            .len(),
        4
    );

    let id_alias_bundle = |pc: u32, src: usize, dst: usize| TpuInstructionBundle {
        pc_offset: pc,
        opcode: TpuOpCode::Identity,
        operand_slots: vec![src],
        output_slot: dst,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![sh_4_f32.clone()],
            output_shape: Some(sh_4_f32.clone()),
            ..InstructionAttrs::default()
        },
    };
    let dma_and_alias_exec = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(CompiledProgram {
            name: String::from("spmd_dma_marker_and_liveout_alias"),
            parameter_shapes: vec![sh_4_f32.clone()],
            output_shapes: vec![sh_4_f32.clone(), sh_4_f32.clone()],
            output_slots: vec![1, 5],
            instruction_bundles: vec![
                TpuInstructionBundle {
                    pc_offset: 0,
                    opcode: TpuOpCode::OutboundDma,
                    operand_slots: vec![0],
                    output_slot: 0,
                    sync_flag_id: 0,
                    attrs: InstructionAttrs::default(),
                },
                TpuInstructionBundle {
                    pc_offset: 1,
                    opcode: TpuOpCode::OutboundDma,
                    operand_slots: vec![0],
                    output_slot: 8,
                    sync_flag_id: 0,
                    attrs: InstructionAttrs::default(),
                },
                TpuInstructionBundle {
                    pc_offset: 2,
                    opcode: TpuOpCode::WaitDma,
                    operand_slots: vec![0, 0],
                    output_slot: 8,
                    sync_flag_id: 0,
                    attrs: InstructionAttrs::default(),
                },
                id_alias_bundle(3, 0, 2),
                id_alias_bundle(4, 0, 3),
                id_alias_bundle(5, 0, 5),
                TpuInstructionBundle {
                    pc_offset: 6,
                    opcode: TpuOpCode::NegF32,
                    operand_slots: vec![2],
                    output_slot: 2,
                    sync_flag_id: 0,
                    attrs: InstructionAttrs {
                        input_shapes: vec![sh_4_f32.clone()],
                        output_shape: Some(sh_4_f32.clone()),
                        ..InstructionAttrs::default()
                    },
                },
                TpuInstructionBundle {
                    pc_offset: 7,
                    opcode: TpuOpCode::NegF32,
                    operand_slots: vec![2],
                    output_slot: 7,
                    sync_flag_id: 0,
                    attrs: InstructionAttrs {
                        input_shapes: vec![sh_4_f32.clone()],
                        output_shape: Some(sh_4_f32.clone()),
                        ..InstructionAttrs::default()
                    },
                },
                heavy_bundle.clone(),
                TpuInstructionBundle {
                    pc_offset: 9,
                    opcode: TpuOpCode::AllReduceSumF32,
                    operand_slots: vec![2],
                    output_slot: 1,
                    sync_flag_id: 0,
                    attrs: InstructionAttrs {
                        input_shapes: vec![sh_4_f32.clone()],
                        output_shape: Some(sh_4_f32.clone()),
                        reduce_op_kind: CollectiveReductionOp::Sum,
                        ..InstructionAttrs::default()
                    },
                },
            ],
            ..base_heavy.clone()
        }),
        vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
        Arc::clone(&client.hal),
    );
    {
        let _ftz_guard = crate::hal::vpu_eup_rom::ScopedVpuDenormalFlushMode::enter(
            crate::types::VpuDenormalFlushMode::FlushSignPreservingZero,
        );
        for _ in 0..2 {
            assert_eq!(
                dma_and_alias_exec
                    .execute_all_devices(MemorySpaceId(0), &[&[&b0], &[&b1], &[&b2], &[&b3]])?
                    .len(),
                4
            );
        }
    }

    // Also cover `output_slots.is_empty()` with stationary alias (`!prog.output_slots.is_empty()` false branch)
    // and `slot_aliases.retain` `to_s == out_s` (`slot 3 -> slot 6` where `slot 6` is overwritten later? No: `stationary_src` requires `!overwritten_later` on `b.output_slot` (`3`), NOT on `src_s` (`0`)! Overwriting `slot 0` (`to_s == 0`) hits `to_s == out_s`!):
    let mut empty_out_alias_exec = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(CompiledProgram {
            name: String::from("spmd_empty_out_slots_and_to_s_evict"),
            parameter_shapes: vec![sh_4_f32.clone()],
            output_shapes: vec![sh_4_f32.clone()],
            output_slots: Vec::new(),
            instruction_bundles: vec![
                id_alias_bundle(0, 0, 3),
                heavy_bundle.clone(),
                TpuInstructionBundle {
                    pc_offset: 2,
                    opcode: TpuOpCode::AllReduceSumF32,
                    operand_slots: vec![3],
                    output_slot: 1,
                    sync_flag_id: 0,
                    attrs: InstructionAttrs {
                        input_shapes: vec![sh_4_f32.clone()],
                        output_shape: Some(sh_4_f32.clone()),
                        reduce_op_kind: CollectiveReductionOp::Sum,
                        ..InstructionAttrs::default()
                    },
                },
            ],
            ..base_heavy.clone()
        }),
        vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
        Arc::clone(&client.hal),
    );
    empty_out_alias_exec.pure_small_spmd_eligible = false;
    for _ in 0..2 {
        assert_eq!(
            empty_out_alias_exec
                .execute_all_devices(MemorySpaceId(0), &[&[&b0], &[&b1], &[&b2], &[&b3]])?
                .len(),
            4
        );
    }
    let evict_to_s_exec = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(CompiledProgram {
            name: String::from("spmd_evict_alias_target_slot"),
            parameter_shapes: vec![sh_4_f32.clone()],
            output_shapes: vec![sh_4_f32.clone()],
            output_slots: vec![1],
            instruction_bundles: vec![
                id_alias_bundle(0, 0, 3),
                TpuInstructionBundle {
                    pc_offset: 1,
                    opcode: TpuOpCode::NegF32,
                    operand_slots: vec![0],
                    output_slot: 0,
                    sync_flag_id: 0,
                    attrs: InstructionAttrs {
                        input_shapes: vec![sh_4_f32.clone()],
                        output_shape: Some(sh_4_f32.clone()),
                        ..InstructionAttrs::default()
                    },
                },
                heavy_bundle.clone(),
                TpuInstructionBundle {
                    pc_offset: 3,
                    opcode: TpuOpCode::AllReduceSumF32,
                    operand_slots: vec![0],
                    output_slot: 1,
                    sync_flag_id: 0,
                    attrs: InstructionAttrs {
                        input_shapes: vec![sh_4_f32.clone()],
                        output_shape: Some(sh_4_f32.clone()),
                        reduce_op_kind: CollectiveReductionOp::Sum,
                        ..InstructionAttrs::default()
                    },
                },
            ],
            ..base_heavy.clone()
        }),
        vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
        Arc::clone(&client.hal),
    );
    assert_eq!(
        evict_to_s_exec
            .execute_all_devices(MemorySpaceId(0), &[&[&b0], &[&b1], &[&b2], &[&b3]])?
            .len(),
        4
    );

    // Exercise `ReduceScatter` FTZ mode, subgroup `replica_groups`, `concat_dim == 1`, `Bf16`, `Max`,
    // plus `global_output_shapes` clipping (`gs.unpadded_byte_size().0 == raw_bytes.len()`):
    let sh_4_bf16 = Shape::new(ElementType::Bf16, vec![4], None, None)?;
    let sh_1_bf16 = Shape::new(ElementType::Bf16, vec![1], None, None)?;
    for (rg, cdim, elem_sh, out_s, red_op, ftz, glob_clip) in [
        (
            Vec::new(),
            0_usize,
            sh_4_f32.clone(),
            sh_1_f32.clone(),
            CollectiveReductionOp::Sum,
            crate::types::VpuDenormalFlushMode::FlushSignPreservingZero,
            false,
        ),
        (
            vec![vec![0_usize, 1_usize]],
            0,
            sh_4_f32.clone(),
            sh_4_f32.clone(),
            CollectiveReductionOp::Sum,
            crate::types::VpuDenormalFlushMode::PreserveIeeeSubnormals,
            false,
        ),
        (
            Vec::new(),
            1,
            sh_4_f32.clone(),
            sh_1_f32.clone(),
            CollectiveReductionOp::Sum,
            crate::types::VpuDenormalFlushMode::PreserveIeeeSubnormals,
            false,
        ),
        (
            Vec::new(),
            0,
            sh_4_bf16,
            sh_1_bf16,
            CollectiveReductionOp::Sum,
            crate::types::VpuDenormalFlushMode::PreserveIeeeSubnormals,
            false,
        ),
        (
            Vec::new(),
            0,
            sh_4_f32.clone(),
            sh_1_f32,
            CollectiveReductionOp::Max,
            crate::types::VpuDenormalFlushMode::PreserveIeeeSubnormals,
            true,
        ),
    ] {
        let mut rs_prog = base_heavy.clone();
        rs_prog.parameter_shapes = vec![sh_4_f32.clone()];
        rs_prog.output_shapes = vec![out_s.clone()];
        rs_prog.global_output_shapes = if glob_clip {
            vec![sh_4_f32.clone()]
        } else {
            Vec::new()
        };
        rs_prog.output_slots = if glob_clip { vec![0] } else { vec![1] };
        rs_prog.instruction_bundles = vec![
            heavy_bundle.clone(),
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::ReduceScatter,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![elem_sh],
                    output_shape: Some(out_s),
                    replica_groups: rg,
                    concat_dim: cdim,
                    reduce_op_kind: red_op,
                    ..InstructionAttrs::default()
                },
            },
        ];
        let rs_exec = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(rs_prog),
            vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
            Arc::clone(&client.hal),
        );
        let _ftz_guard = crate::hal::vpu_eup_rom::ScopedVpuDenormalFlushMode::enter(ftz);
        assert_eq!(
            rs_exec
                .execute_all_devices(MemorySpaceId(0), &[&[&b0], &[&b1], &[&b2], &[&b3]])?
                .len(),
            4
        );
    }

    // Exercise `try_execute_zero_copy_large_single_collective` + `DeferredSegmentedGather` across
    // `AllToAll`, `AllGather`, `AllReduceSumF32`, and `ReduceScatter` (`>= 1 MiB` and `> 16 MiB` cached host slabs).
    let elems_1m = 262_144_usize; // 1 MiB = 262,144 f32s
    let elems_1m_i64 = i64::try_from(elems_1m).unwrap_or(0);
    let sh_1m = Shape::new(ElementType::F32, vec![elems_1m_i64], None, None)?;
    let sh_4m = Shape::new(ElementType::F32, vec![elems_1m_i64 * 4], None, None)?;
    let sh_256k = Shape::new(ElementType::F32, vec![elems_1m_i64 / 4], None, None)?;
    let mut shard_bufs = Vec::with_capacity(4);
    for rank in 0..4_usize {
        let rank_f = f32::from(u8::try_from(rank).unwrap_or(0));
        let vals: Vec<f32> = (0..elems_1m)
            .map(|i| rank_f.mul_add(10.0, f32::from(u8::try_from(i % 16).unwrap_or(0))))
            .collect();
        shard_bufs.push(client.buffer_from_host(
            DeviceId(u32::try_from(rank).unwrap_or(0)),
            sh_1m.clone(),
            bytemuck::cast_slice(&vals),
        )?);
    }
    let s0_ref = [&shard_bufs[0]];
    let s1_ref = [&shard_bufs[1]];
    let s2_ref = [&shard_bufs[2]];
    let s3_ref = [&shard_bufs[3]];
    let per_dev_1m: [&[&PjrtCoreBuffer]; 4] = [&s0_ref, &s1_ref, &s2_ref, &s3_ref];

    // Also verify `> 16 MiB` `cache_inline_small_bytes` populates `deferred_hbm_bytes`
    let sh_17m = Shape::new(ElementType::U8, vec![17_000_000], None, None)?;
    let big_host = vec![0x2A_u8; 17_000_000];
    let big_buf = client.buffer_from_host(DeviceId(0), sh_17m, &big_host)?;
    assert!(big_buf.borrow_deferred_hbm_arc().is_some());
    let mut head_16 = [0_u8; 16];
    assert_eq!(big_buf.read_into_host_slice(&mut head_16)?, 16);
    assert_eq!(head_16, [0x2A_u8; 16]);
    big_buf.delete()?;

    for (op, out_sh) in [
        (TpuOpCode::AllToAll, sh_1m.clone()),
        (TpuOpCode::AllGather, sh_4m),
        (TpuOpCode::AllReduceSumF32, sh_1m.clone()),
        (TpuOpCode::ReduceScatter, sh_256k),
    ] {
        for ftz_mode in [
            crate::types::VpuDenormalFlushMode::PreserveIeeeSubnormals,
            crate::types::VpuDenormalFlushMode::FlushSignPreservingZero,
        ] {
            let _ftz = crate::hal::vpu_eup_rom::ScopedVpuDenormalFlushMode::enter(ftz_mode);
            let mut zc_prog = CompiledProgram::compile(
                "mlir",
                br"module @zc { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
                b"",
            )?;
            zc_prog.num_replicas = 4;
            zc_prog.parameter_shapes = vec![sh_1m.clone()];
            zc_prog.output_shapes = vec![out_sh.clone()];
            zc_prog.output_slots = vec![2];
            zc_prog.instruction_bundles = vec![
                TpuInstructionBundle {
                    pc_offset: 0,
                    opcode: TpuOpCode::OutboundDma,
                    operand_slots: vec![0],
                    output_slot: 0,
                    sync_flag_id: 0,
                    attrs: InstructionAttrs::default(),
                },
                TpuInstructionBundle {
                    pc_offset: 1,
                    opcode: TpuOpCode::CustomCall,
                    operand_slots: vec![0],
                    output_slot: 1,
                    sync_flag_id: 0,
                    attrs: InstructionAttrs {
                        custom_call_target: String::from("SPMDFullToShardShape"),
                        input_shapes: vec![Shape::new(
                            ElementType::F32,
                            vec![4 * 262_144],
                            None,
                            None,
                        )?],
                        output_shape: Some(sh_1m.clone()),
                        ..InstructionAttrs::default()
                    },
                },
                TpuInstructionBundle {
                    pc_offset: 2,
                    opcode: op,
                    operand_slots: vec![1],
                    output_slot: 2,
                    sync_flag_id: 0,
                    attrs: InstructionAttrs {
                        input_shapes: vec![sh_1m.clone()],
                        output_shape: Some(out_sh.clone()),
                        concat_dim: 0,
                        reduce_op_kind: CollectiveReductionOp::Sum,
                        ..InstructionAttrs::default()
                    },
                },
                TpuInstructionBundle {
                    pc_offset: 3,
                    opcode: TpuOpCode::CustomCall,
                    operand_slots: vec![2],
                    output_slot: 3,
                    sync_flag_id: 0,
                    attrs: InstructionAttrs {
                        custom_call_target: String::from("SPMDShardToFullShape"),
                        input_shapes: vec![out_sh.clone()],
                        output_shape: Some(out_sh.clone()),
                        ..InstructionAttrs::default()
                    },
                },
            ];
            zc_prog.output_slots = vec![3];
            let mut zc_exec = PjrtCoreLoadedExecutable::new(
                PjrtCoreExecutable::new(zc_prog),
                vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
                Arc::clone(&client.hal),
            );
            if ftz_mode == crate::types::VpuDenormalFlushMode::FlushSignPreservingZero {
                zc_exec.pure_small_spmd_eligible = false;
            }
            let outs = zc_exec.execute_all_devices(MemorySpaceId(0), &per_dev_1m)?;
            assert_eq!(outs.len(), 4);
            let mut probe_16 = [0_u8; 16];
            assert_eq!(outs[0][0].read_into_host_slice(&mut probe_16)?, 16);
            outs[1][0].flush_dirty_hbm_if_needed()?;
            let full_bytes = outs[0][0].to_host_bytes()?;
            assert_eq!(full_bytes.len(), out_sh.unpadded_byte_size().0);
            let _ = outs[2][0].take_deferred_hbm_vec_for_donation();
        }
    }
    for (bad_target, bad_op, bad_len) in [
        ("SPMDFullToShardShape", TpuOpCode::CustomCall, 3 * 262_144),
        ("", TpuOpCode::Reshape, 2 * 262_144),
    ] {
        let mut rej_prog = CompiledProgram::compile(
            "mlir",
            br"module @zcr { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            b"",
        )?;
        rej_prog.num_replicas = 4;
        rej_prog.parameter_shapes = vec![sh_1m.clone()];
        rej_prog.output_shapes = vec![sh_1m.clone()];
        rej_prog.output_slots = vec![2];
        rej_prog.instruction_bundles = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: bad_op,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    custom_call_target: String::from(bad_target),
                    input_shapes: vec![Shape::new(ElementType::F32, vec![bad_len], None, None)?],
                    output_shape: Some(sh_1m.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::AllToAll,
                operand_slots: vec![1],
                output_slot: 2,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![sh_1m.clone()],
                    output_shape: Some(sh_1m.clone()),
                    ..InstructionAttrs::default()
                },
            },
        ];
        let rej_exec = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(rej_prog),
            vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
            Arc::clone(&client.hal),
        );
        assert!(
            rej_exec
                .try_execute_zero_copy_large_single_collective(
                    MemorySpaceId(0),
                    &per_dev_1m,
                    &[
                        smallvec::smallvec![None],
                        smallvec::smallvec![None],
                        smallvec::smallvec![None],
                        smallvec::smallvec![None],
                    ],
                )?
                .is_none()
        );
    }
    Ok(())
}
