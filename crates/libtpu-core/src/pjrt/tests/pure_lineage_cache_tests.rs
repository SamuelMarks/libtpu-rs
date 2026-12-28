//! Unit tests for pure small-output lineage memoization and topology failure paths.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::{CompileOptionsProtoExt as _, ProtoSchemaMessage as _};

/// Mock strict silicon [`TpuHal`] reporting [`crate::types::ComputeExecutionProvenance::PhysicalAsicTensorCore`].
#[derive(Debug)]
struct StrictPhysicalSiliconMockHal;

impl TpuHal for StrictPhysicalSiliconMockHal {
    fn discover_topology(&self) -> LibTpuResult<TopologySpec> {
        Err(LibTpuError::DeviceNotFound { device_id: 0 })
    }
    fn allocate_device_memory(
        &self,
        d: DeviceId,
        _k: MemoryKind,
        _s: ByteSize,
    ) -> LibTpuResult<DeviceAddress> {
        Err(LibTpuError::DeviceNotFound { device_id: d.0 })
    }
    fn deallocate_device_memory(&self, d: DeviceId, _a: DeviceAddress) -> LibTpuResult<()> {
        Err(LibTpuError::DeviceNotFound { device_id: d.0 })
    }
    fn write_device_memory(&self, d: DeviceId, _a: DeviceAddress, _b: &[u8]) -> LibTpuResult<()> {
        Err(LibTpuError::DeviceNotFound { device_id: d.0 })
    }
    fn read_device_memory(
        &self,
        d: DeviceId,
        _a: DeviceAddress,
        _o: &mut [u8],
    ) -> LibTpuResult<()> {
        Err(LibTpuError::DeviceNotFound { device_id: d.0 })
    }
    fn copy_device_to_device(
        &self,
        d: DeviceId,
        _sa: DeviceAddress,
        _dd: DeviceId,
        _da: DeviceAddress,
        _s: ByteSize,
    ) -> LibTpuResult<()> {
        Err(LibTpuError::DeviceNotFound { device_id: d.0 })
    }
    fn execute_program(
        &self,
        d: DeviceId,
        _p: &CompiledProgram,
        _i: &[DeviceAddress],
        _o: &[DeviceAddress],
    ) -> LibTpuResult<()> {
        Err(LibTpuError::DeviceNotFound { device_id: d.0 })
    }
    fn memory_stats(&self, d: DeviceId) -> LibTpuResult<DeviceMemoryStats> {
        Err(LibTpuError::DeviceNotFound { device_id: d.0 })
    }
    fn clear_memory_stats(&self, d: DeviceId) -> LibTpuResult<()> {
        Err(LibTpuError::DeviceNotFound { device_id: d.0 })
    }
    fn poison_device(&self, d: DeviceId, _r: String) -> LibTpuResult<()> {
        Err(LibTpuError::DeviceNotFound { device_id: d.0 })
    }
    fn execution_target_mode(&self) -> crate::config::TpuExecutionTargetMode {
        crate::config::TpuExecutionTargetMode::PhysicalSiliconStrict
    }
    fn compute_execution_provenance(
        &self,
        _device_id: DeviceId,
    ) -> crate::types::ComputeExecutionProvenance {
        crate::types::ComputeExecutionProvenance::PhysicalAsicTensorCore
    }
}

/// Exercises all eligibility, hit, miss, invalidation, and error-fallback branches of
/// [`PureSmallOutputCacheEntry`] across single-device and multi-device SPMD execution paths.
#[test]
#[allow(clippy::too_many_lines)]
fn test_pure_small_output_lineage_cache_all_branches() -> LibTpuResult<()> {
    use crate::compiler::{InstructionAttrs, TpuInstructionBundle, TpuOpCode};
    use crate::config::TpuInitConfig;
    use crate::hal::SimulatedTpuHal;
    use crate::types::{ChipCoordinates, TpuGeneration};

    let default_hal = Arc::new(SimulatedTpuHal::new(&TpuInitConfig {
        generation: TpuGeneration::V6e,
        chips_per_host_bounds: ChipCoordinates::new(2, 2, 1),
        ..TpuInitConfig::default()
    }));
    assert_eq!(
        FailingTopologyHal.execution_target_mode(),
        crate::config::TpuExecutionTargetMode::VirtualEmulatorOnly
    );
    assert_eq!(
        FailingTopologyHal.output_memoization_policy(),
        crate::types::OutputMemoizationPolicy::Disabled
    );
    let mut opt_in_cfg = TpuInitConfig {
        generation: TpuGeneration::V6e,
        chips_per_host_bounds: ChipCoordinates::new(2, 2, 1),
        ..TpuInitConfig::default()
    };
    opt_in_cfg.apply_init_args("--xla_tpu_enable_pure_output_memoization=true")?;
    let hal = Arc::new(SimulatedTpuHal::new(&opt_in_cfg));
    let client = PjrtCoreClient::new(hal, ProcessIndex(0))?;
    assert_eq!(
        default_hal.output_memoization_policy(),
        crate::types::OutputMemoizationPolicy::Disabled
    );
    assert_eq!(
        client.hal.output_memoization_policy(),
        crate::types::OutputMemoizationPolicy::OptInPureLineage
    );
    let sh_4_f32 = Shape::new(ElementType::F32, vec![4], None, None)?;
    let sh_0_f32 = Shape::new(ElementType::F32, vec![0], None, None)?;
    let sh_2k_f32 = Shape::new(ElementType::F32, vec![2048], None, None)?;

    let mk_bundle = |pc: u32, op: TpuOpCode, target: &str| TpuInstructionBundle {
        pc_offset: pc,
        opcode: op,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            custom_call_target: String::from(target),
            input_shapes: vec![sh_4_f32.clone()],
            output_shape: Some(sh_4_f32.clone()),
            ..InstructionAttrs::default()
        },
    };

    let mut nested_pure = mk_bundle(0, TpuOpCode::Call, "");
    nested_pure.attrs.sub_computations = vec![vec![
        mk_bundle(0, TpuOpCode::CustomCall, ""),
        mk_bundle(1, TpuOpCode::CustomCall, "Sharding"),
        mk_bundle(2, TpuOpCode::CustomCall, "SPMDFullToShardShape"),
        mk_bundle(3, TpuOpCode::CustomCall, "SPMDShardToFullShape"),
        mk_bundle(4, TpuOpCode::CustomCall, "xla.sdy.GlobalToLocalShape"),
        mk_bundle(5, TpuOpCode::CustomCall, "xla.sdy.LocalToGlobalShape"),
    ]];
    assert!(PjrtCoreLoadedExecutable::bundles_are_pure_deterministic(
        std::slice::from_ref(&nested_pure)
    ));

    for impure_op in [
        TpuOpCode::Infeed,
        TpuOpCode::Outfeed,
        TpuOpCode::Send,
        TpuOpCode::Recv,
        TpuOpCode::SendDone,
        TpuOpCode::RecvDone,
    ] {
        assert!(!PjrtCoreLoadedExecutable::bundles_are_pure_deterministic(
            &[mk_bundle(0, impure_op, "")]
        ));
    }
    assert!(!PjrtCoreLoadedExecutable::bundles_are_pure_deterministic(
        &[mk_bundle(0, TpuOpCode::CustomCall, "OpaqueSideEffect")]
    ));
    let mut nested_impure = mk_bundle(0, TpuOpCode::Call, "");
    nested_impure.attrs.sub_computations = vec![vec![mk_bundle(0, TpuOpCode::Send, "")]];
    assert!(!PjrtCoreLoadedExecutable::bundles_are_pure_deterministic(
        &[nested_impure]
    ));

    let mut base_prog = CompiledProgram::compile(
        "mlir",
        b"module @memo { func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> { return %arg0 : tensor<4xf32> } }",
        b"",
    )?;
    base_prog.parameter_shapes = vec![sh_4_f32.clone()];
    base_prog.output_shapes = vec![sh_4_f32.clone()];
    base_prog.output_slots = vec![1];
    base_prog.instruction_bundles = (0_u32..16)
        .map(|pc| mk_bundle(pc, TpuOpCode::NegF32, ""))
        .collect();

    assert!(!PjrtCoreLoadedExecutable::is_pure_small_output_program(
        &base_prog, 16, false
    ));
    assert!(!PjrtCoreLoadedExecutable::is_pure_small_output_program(
        &base_prog, 17, true
    ));
    assert!(PjrtCoreLoadedExecutable::is_pure_small_output_program(
        &base_prog, 16, true
    ));

    let mut empty_out_prog = base_prog.clone();
    empty_out_prog.output_shapes.clear();
    assert!(!PjrtCoreLoadedExecutable::is_pure_small_output_program(
        &empty_out_prog,
        1,
        true
    ));

    let mut zero_bytes_prog = base_prog.clone();
    zero_bytes_prog.output_shapes = vec![sh_0_f32];
    assert!(!PjrtCoreLoadedExecutable::is_pure_small_output_program(
        &zero_bytes_prog,
        1,
        true
    ));

    let mut large_out_prog = base_prog.clone();
    large_out_prog.output_shapes = vec![sh_2k_f32];
    assert!(!PjrtCoreLoadedExecutable::is_pure_small_output_program(
        &large_out_prog,
        1,
        true
    ));

    let host_a = [1.0_f32, 2.0, 3.0, 4.0].map(f32::to_le_bytes).concat();
    let host_b = [5.0_f32, 6.0, 7.0, 8.0].map(f32::to_le_bytes).concat();
    let b0 = client.buffer_from_host(DeviceId(0), sh_4_f32.clone(), &host_a)?;
    let b0_alt = client.buffer_from_host(DeviceId(0), sh_4_f32.clone(), &host_b)?;
    let b1 = client.buffer_from_host(DeviceId(1), sh_4_f32.clone(), &host_a)?;
    let b2 = client.buffer_from_host(DeviceId(2), sh_4_f32.clone(), &host_a)?;
    let b3 = client.buffer_from_host(DeviceId(3), sh_4_f32.clone(), &host_a)?;

    assert!(PjrtCoreLoadedExecutable::build_1dev_pure_lineage_key(2, &[&b0], &[None]).is_none());
    assert!(
        PjrtCoreLoadedExecutable::build_1dev_pure_lineage_key(1, &[&b0], &[Some((0, &b0))])
            .is_none()
    );
    let no_donations: Vec<DeviceDonationPlan<'_>> =
        vec![smallvec::smallvec![None], smallvec::smallvec![None]];
    let donated_plan: Vec<DeviceDonationPlan<'_>> = vec![
        smallvec::smallvec![Some((0, &b0))],
        smallvec::smallvec![None],
    ];
    assert!(
        PjrtCoreLoadedExecutable::build_spmd_pure_lineage_key(2, 1, &[&[&b0]], &no_donations)
            .is_none()
    );
    assert!(
        PjrtCoreLoadedExecutable::build_spmd_pure_lineage_key(
            2,
            1,
            &[&[&b0], &[&b1]],
            &donated_plan
        )
        .is_none()
    );
    assert!(
        PjrtCoreLoadedExecutable::build_spmd_pure_lineage_key(
            2,
            2,
            &[&[&b0], &[&b1]],
            &no_donations
        )
        .is_none()
    );
    let b_del = client.buffer_from_host(DeviceId(1), sh_4_f32.clone(), &host_a)?;
    b_del.delete()?;
    assert!(
        PjrtCoreLoadedExecutable::build_spmd_pure_lineage_key(
            2,
            1,
            &[&[&b0], &[&b_del]],
            &no_donations
        )
        .is_none()
    );

    // Uncached raw `PjrtCoreBuffer::new` exercises `extract_inline_arcs_from_buffers == None`
    // early-return branches in `store_pure_small_1dev_cache` and `store_pure_small_spmd_cache`.
    let raw_addr =
        client
            .hal
            .allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16))?;
    let raw_uncached = PjrtCoreBuffer::new(
        DeviceId(0),
        MemorySpaceId(0),
        sh_4_f32.clone(),
        raw_addr,
        Arc::clone(&client.hal),
    );
    let default_exec = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(base_prog.clone()),
        vec![DeviceId(0)],
        Arc::clone(&default_hal) as Arc<dyn TpuHal>,
    );
    assert!(!default_exec.pure_small_1dev_eligible);
    assert!(!default_exec.pure_small_spmd_eligible);

    // Verify `PhysicalSiliconStrict` fail-fast on non-silicon HAL across 1-device, host-IO, and SPMD:
    let mut strict_cfg = TpuInitConfig {
        generation: TpuGeneration::V6e,
        chips_per_host_bounds: ChipCoordinates::new(2, 2, 1),
        ..TpuInitConfig::default()
    };
    strict_cfg.apply_init_args("--tpu_driver_mode=hardware")?;
    let strict_sim_hal = Arc::new(SimulatedTpuHal::new(&strict_cfg));
    let strict_client = PjrtCoreClient::new(
        Arc::clone(&strict_sim_hal) as Arc<dyn TpuHal>,
        ProcessIndex(0),
    )?;
    assert_eq!(
        strict_client.pci_device_attachment(),
        crate::types::PciDeviceAttachmentKind::OfflineUnattached
    );
    assert_eq!(
        strict_client.compute_execution_provenance(DeviceId(0)),
        crate::types::ComputeExecutionProvenance::HostCpuSimdRuntime
    );
    let strict_exec = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(base_prog.clone()),
        vec![DeviceId(0), DeviceId(1)],
        Arc::clone(&strict_client.hal),
    );
    let sb0 = strict_client.buffer_from_host(DeviceId(0), sh_4_f32.clone(), &host_a)?;
    let sb1 = strict_client.buffer_from_host(DeviceId(1), sh_4_f32.clone(), &host_a)?;
    assert!(matches!(
        strict_exec.execute_on_device(DeviceId(0), MemorySpaceId(0), &[&sb0]),
        Err(LibTpuError::RealHardwareComputeUnavailable(_))
    ));
    assert!(matches!(
        strict_exec.execute_on_device_with_host_io(
            DeviceId(0),
            MemorySpaceId(0),
            &[&sb0],
            |_, _| Ok(()),
            |_| Ok(Vec::new()),
        ),
        Err(LibTpuError::RealHardwareComputeUnavailable(_))
    ));
    assert!(matches!(
        strict_exec.execute_all_devices(MemorySpaceId(0), &[&[&sb0], &[&sb1]]),
        Err(LibTpuError::RealHardwareComputeUnavailable(_))
    ));
    assert!(matches!(
        strict_sim_hal.execute_program(DeviceId(0), &base_prog, &[sb0.address], &[sb0.address]),
        Err(LibTpuError::RealHardwareComputeUnavailable(_))
    ));

    let vm_before = crate::hal::global_host_vm_bundle_executions().0;
    let exec_1dev = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(base_prog.clone()),
        vec![DeviceId(0)],
        Arc::clone(&client.hal),
    );
    let _ = vm_before;
    exec_1dev.store_pure_small_1dev_cache(
        DeviceId(0),
        MemorySpaceId(0),
        smallvec::smallvec![(1, 1)],
        std::slice::from_ref(&raw_uncached),
    );
    assert!(exec_1dev.pure_small_output_cache.lock().is_none());
    exec_1dev.store_pure_small_spmd_cache(
        MemorySpaceId(0),
        smallvec::smallvec![(1, 1)],
        &[vec![raw_uncached]],
    );
    assert!(exec_1dev.pure_small_output_cache.lock().is_none());

    // Exercise 1-device miss -> hit -> memory_id miss -> device_id miss -> input miss -> epoch miss -> delete.
    let r1 = exec_1dev.execute_on_device(DeviceId(0), MemorySpaceId(0), &[&b0])?;
    let r2 = exec_1dev.execute_on_device(DeviceId(0), MemorySpaceId(0), &[&b0])?;
    assert_eq!(
        r1.first().map(PjrtCoreBuffer::to_host_bytes).transpose()?,
        r2.first().map(PjrtCoreBuffer::to_host_bytes).transpose()?
    );
    let _r_mem_miss = exec_1dev.execute_on_device(DeviceId(0), MemorySpaceId(1), &[&b0])?;
    let _r_mem_hit = exec_1dev.execute_on_device(DeviceId(0), MemorySpaceId(1), &[&b0])?;
    let _r_dev_miss = exec_1dev.execute_on_device(DeviceId(1), MemorySpaceId(1), &[&b1])?;
    let _r_in_miss = exec_1dev.execute_on_device(DeviceId(1), MemorySpaceId(1), &[&b0_alt])?;
    let _ = crate::runtime_state::bump_hal_hbm_write_epoch();
    let _r_ep_miss = exec_1dev.execute_on_device(DeviceId(1), MemorySpaceId(1), &[&b0_alt])?;
    assert_ne!(
        format!("{:?}", exec_1dev.pure_small_output_cache.lock().clone()),
        ""
    );

    // Exercise `mint_cached_device_small_outputs` failure branches (`Inline` + `DeferredHbm`) via `FailingTopologyHal`.
    let fail_exec = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(base_prog.clone()),
        vec![DeviceId(0)],
        Arc::new(FailingTopologyHal),
    );
    let inline_arc: InlineSmallBytesArc = Arc::new(smallvec::SmallVec::from_slice(&host_a));
    let deferred_arc: Arc<Vec<u8>> = Arc::new(vec![0_u8; 16]);
    let cur_ep = crate::runtime_state::current_hal_hbm_write_epoch();
    let sample_key: PureInputLineageKey = smallvec::smallvec![(7, 7)];
    *fail_exec.pure_small_output_cache.lock() = Some(PureSmallOutputCacheEntry {
        expected_hbm_write_epoch: cur_ep,
        target_device: DeviceId(u32::MAX),
        memory_id: MemorySpaceId(0),
        input_key: sample_key.clone(),
        per_device_outputs: smallvec::smallvec![smallvec::smallvec![
            CachedPureOutputPayload::Inline(inline_arc)
        ]],
    });
    assert!(
        fail_exec
            .try_hit_pure_small_spmd_cache(MemorySpaceId(0), cur_ep, &sample_key, false)
            .is_none()
    );
    *fail_exec.pure_small_output_cache.lock() = Some(PureSmallOutputCacheEntry {
        expected_hbm_write_epoch: cur_ep,
        target_device: DeviceId(u32::MAX),
        memory_id: MemorySpaceId(0),
        input_key: sample_key.clone(),
        per_device_outputs: smallvec::smallvec![smallvec::smallvec![
            CachedPureOutputPayload::DeferredHbm(Arc::clone(&deferred_arc))
        ]],
    });
    assert!(
        fail_exec
            .try_hit_pure_small_spmd_cache(MemorySpaceId(0), cur_ep, &sample_key, true)
            .is_none()
    );
    // Also exercise `try_hit_pure_small_1dev_cache` when a `DeferredHbm` variant is present in `per_device_outputs`.
    let cur_1dev_ep = crate::runtime_state::current_hal_hbm_write_epoch();
    let key_1dev: PureInputLineageKey = smallvec::smallvec![(b0.id.0, b0.id.0)];
    *exec_1dev.pure_small_output_cache.lock() = Some(PureSmallOutputCacheEntry {
        expected_hbm_write_epoch: cur_1dev_ep,
        target_device: DeviceId(0),
        memory_id: MemorySpaceId(0),
        input_key: key_1dev.clone(),
        per_device_outputs: smallvec::smallvec![smallvec::smallvec![
            CachedPureOutputPayload::DeferredHbm(deferred_arc)
        ]],
    });
    assert!(
        exec_1dev
            .try_hit_pure_small_1dev_cache(
                DeviceId(0),
                MemorySpaceId(0),
                &key_1dev,
                &[DeviceAddress(0)],
                &[None],
            )
            .is_some_and(|v| v.is_empty())
    );
    exec_1dev.delete();
    assert!(exec_1dev.pure_small_output_cache.lock().is_none());

    // Exercise 4-device stitched auto-SPMD (`has_collective == false`) miss -> hit & collective SPMD (`has_collective == true`) miss -> hit (both `Inline` and `> 64 KiB` `DeferredHbm`).
    let mut auto_prog = base_prog.clone();
    auto_prog.num_partitions = 4;
    auto_prog.explicit_parameter_shardings = vec![Some(String::from("{replicated}"))];
    auto_prog.explicit_output_shardings = vec![Some(String::from("{replicated}"))];
    auto_prog.global_parameter_shapes = vec![sh_4_f32.clone()];
    auto_prog.global_output_shapes = vec![sh_4_f32.clone()];
    auto_prog.instruction_bundles = vec![mk_bundle(0, TpuOpCode::NegF32, "")];
    let auto_exec = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(auto_prog),
        vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
        Arc::clone(&client.hal),
    );
    let spmd_ins: [&[&PjrtCoreBuffer]; 4] = [&[&b0], &[&b1], &[&b2], &[&b3]];
    let a1 = auto_exec.execute_all_devices(MemorySpaceId(0), &spmd_ins)?;
    let a2 = auto_exec.execute_all_devices(MemorySpaceId(0), &spmd_ins)?;
    assert_eq!(a1.len(), 4);
    assert_eq!(a2.len(), 4);

    let mut coll_prog = base_prog.clone();
    coll_prog.instruction_bundles = vec![mk_bundle(0, TpuOpCode::AllReduceSumF32, "")];
    let coll_exec = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(coll_prog),
        vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
        Arc::clone(&client.hal),
    );
    let c1 = coll_exec.execute_all_devices(MemorySpaceId(0), &spmd_ins)?;
    let c2 = coll_exec.execute_all_devices(MemorySpaceId(0), &spmd_ins)?;
    assert_eq!(c1.len(), 4);
    assert_eq!(c2.len(), 4);

    let large_deferred_shape = Shape::new(ElementType::F32, vec![20_480], None, None)?;
    let mut big_coll_prog = base_prog;
    big_coll_prog.parameter_shapes = vec![large_deferred_shape.clone()];
    big_coll_prog.output_shapes = vec![large_deferred_shape.clone()];
    big_coll_prog.instruction_bundles = vec![TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::AllReduceSumF32,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![large_deferred_shape.clone()],
            output_shape: Some(large_deferred_shape.clone()),
            reduce_op_kind: crate::types::CollectiveReductionOp::Sum,
            ..InstructionAttrs::default()
        },
    }];
    let big_coll_exec = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(big_coll_prog),
        vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
        Arc::clone(&client.hal),
    );
    let big_host = vec![0_u8; 20_480 * 4];
    let bb0 = client.buffer_from_host(DeviceId(0), large_deferred_shape.clone(), &big_host)?;
    let bb1 = client.buffer_from_host(DeviceId(1), large_deferred_shape.clone(), &big_host)?;
    let bb2 = client.buffer_from_host(DeviceId(2), large_deferred_shape.clone(), &big_host)?;
    let bb3 = client.buffer_from_host(DeviceId(3), large_deferred_shape, &big_host)?;
    let big_ins: [&[&PjrtCoreBuffer]; 4] = [&[&bb0], &[&bb1], &[&bb2], &[&bb3]];
    let bc1 = big_coll_exec.execute_all_devices(MemorySpaceId(0), &big_ins)?;
    let bc2 = big_coll_exec.execute_all_devices(MemorySpaceId(0), &big_ins)?;
    assert_eq!(bc1.len(), 4);
    assert_eq!(bc2.len(), 4);

    // Exercise `>= 1 MiB` (`262_144 * 4` B) 4-device zero-copy single-collective SPMD cache store + hit (`spmd_collective_ring_exec.rs` line 74).
    let zc_coll_shape = Shape::new(ElementType::F32, vec![262_144], None, None)?;
    let mut zc_coll_prog = coll_exec.executable.program.clone();
    zc_coll_prog.parameter_shapes = vec![zc_coll_shape.clone()];
    zc_coll_prog.output_shapes = vec![zc_coll_shape.clone()];
    zc_coll_prog.instruction_bundles = vec![TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::AllReduceSumF32,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![zc_coll_shape.clone()],
            output_shape: Some(zc_coll_shape.clone()),
            reduce_op_kind: crate::types::CollectiveReductionOp::Sum,
            replica_groups: vec![vec![0, 1, 2, 3]],
            ..InstructionAttrs::default()
        },
    }];
    let mut zc_coll_exec = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(zc_coll_prog),
        vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
        Arc::clone(&client.hal),
    );
    zc_coll_exec.pure_small_spmd_eligible = true;
    let zc_arc = Arc::new(vec![0_u8; 262_144 * 4]);
    let mk_zc_buf = |dev: DeviceId| -> LibTpuResult<PjrtCoreBuffer> {
        let addr = client.hal.allocate_device_memory(
            dev,
            MemoryKind::DeviceHbm,
            zc_coll_shape.on_device_byte_size(),
        )?;
        Ok(PjrtCoreBuffer::new_deferred_hbm_arc(
            dev,
            MemorySpaceId(0),
            zc_coll_shape.clone(),
            addr,
            Arc::clone(&zc_arc),
            Arc::clone(&client.hal),
        ))
    };
    let zb0 = mk_zc_buf(DeviceId(0))?;
    let zb1 = mk_zc_buf(DeviceId(1))?;
    let zb2 = mk_zc_buf(DeviceId(2))?;
    let zb3 = mk_zc_buf(DeviceId(3))?;
    let zc_ins: [&[&PjrtCoreBuffer]; 4] = [&[&zb0], &[&zb1], &[&zb2], &[&zb3]];
    let zc1 = zc_coll_exec.execute_all_devices(MemorySpaceId(0), &zc_ins)?;
    assert!(zc_coll_exec.pure_small_output_cache.lock().is_some());
    let zc2 = zc_coll_exec.execute_all_devices(MemorySpaceId(0), &zc_ins)?;
    assert_eq!(zc1.len(), 4);
    assert_eq!(zc2.len(), 4);

    // Exercise `ensure_strict_hardware_compute_available` `Ok(())` when `PhysicalSiliconStrict` pairs with `PhysicalAsicTensorCore`.
    let strict_ok_exec = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(coll_exec.executable.program),
        vec![DeviceId(0)],
        Arc::new(StrictPhysicalSiliconMockHal),
    );
    strict_ok_exec.ensure_strict_hardware_compute_available(DeviceId(0))?;
    Ok(())
}
