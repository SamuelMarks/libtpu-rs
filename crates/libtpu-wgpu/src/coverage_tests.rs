//! Exhaustive branch- and line-coverage tests for `libtpu-wgpu` (`coverage_tests.rs`).
//!
//! Exercises [`WgslPipelineCache`], [`DeterministicWgslSoftwareBackend`], [`WgpuTpuHal`] across all
//! [`WgslDispatchMode`] policies, [`RealWgpuBackend`] on live `wgpu` (`Metal`/`Vulkan`/`DX12`), and
//! [`OriginThreadCell`] thread-affinity invariants.

use std::sync::Arc;

use libtpu_core::compiler::CompiledProgram;
use libtpu_core::compiler::isa::{GenerationIsaCodec as _, GhostfishIsaCodec};
use libtpu_core::compiler::llo::LloBundle;
use libtpu_core::compiler::sparsecore::{
    SparseCoreOp, SparseCoreSubcoreKind, SparseCoreV2Codec, SparseCoreV2Instruction,
};
use libtpu_core::config::TpuInitConfig;
use libtpu_core::hal::wgsl::vliw_vm::eval_wgsl_sparsecore_tag8_twin;
use libtpu_core::hal::{SharedTpuRuntimeState, TpuHal as _};
use libtpu_proto::WgslComputeStageProto;
use libtpu_types::{
    ByteSize, ChipCoordinates, DeviceAddress, DeviceId, LibTpuError, MemoryKind, TpuGeneration,
    WgpuAdapterFeatureMask, WgpuBufferHandleId, WgpuPowerPreferenceKind, WgslDispatchMode,
    WgslPipelineDigest64,
};

use crate::hal_adapter::WgpuTpuHal;
use crate::pipeline_cache::WgslPipelineCache;
use crate::real_wgpu_backend::{
    OriginThreadCell, RealWgpuBackend, decode_map_async_completion, negotiate_wgpu_features,
};
use crate::runtime_port::{
    WgpuBatchWorkloadKind, WgpuCommandBatchSpec, WgpuCompiledPipelineId, WgpuDispatchPassSpec,
    WgpuRuntimePort,
};
use crate::software_wgsl_backend::{DeterministicWgslSoftwareBackend, WgpuSimulatedFault};

/// Compiles a 2-stage `StableHLO` test module (`add` + `exponential`) used across `libtpu-wgpu` tests.
fn compile_two_stage_program() -> Option<Arc<CompiledProgram>> {
    let mlir = br"
module @two_stage {
  func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.add %x, %y : tensor<4xf32>
    %1 = stablehlo.exponential %0 : tensor<4xf32>
    return %1 : tensor<4xf32>
  }
}
";
    CompiledProgram::compile("mlir", mlir, &[])
        .ok()
        .map(Arc::new)
}

/// Verifies [`WgslPipelineCache`] occupancy transitions and all [`DeterministicWgslSoftwareBackend`] validation/fault branches.
#[test]
#[allow(clippy::too_many_lines)]
fn pipeline_cache_and_software_backend_exhaustive_branches() {
    let default_backend = DeterministicWgslSoftwareBackend::default();
    let cache = WgslPipelineCache::new();
    assert!(cache.is_empty());

    let valid_stage = WgslComputeStageProto {
        stage_index: 0,
        entry_point: String::from("main_ep"),
        wgsl_source: String::from(
            "@group(0) @binding(0) var<storage, read_write> b: array<u32>;\n\
             @compute @workgroup_size(4, 1, 1)\n\
             fn main_ep(@builtin(global_invocation_id) gid: vec3<u32>) { b[gid.x] = b[gid.x] + 1u; }",
        ),
        workgroup_x: 4,
        workgroup_y: 1,
        workgroup_z: 1,
        dispatch_x: 1,
        dispatch_y: 1,
        dispatch_z: 1,
        uses_shader_f16: false,
        is_ici_collective_barrier: false,
        pipeline_blake3_tag64: 0xABCD_1234,
        input_buffer_slots: vec![0],
        output_buffer_slots: vec![0],
    };
    assert!(cache.get_or_compile(&default_backend, &valid_stage).is_ok());
    assert!(!cache.is_empty());
    cache.clear();
    assert!(cache.is_empty());

    // `try_new_with_fault` non-unavailable arms (`TimestampQueryUnsupported` and `None`)
    let no_ts = DeterministicWgslSoftwareBackend::try_new_with_fault(
        WgpuSimulatedFault::TimestampQueryUnsupported,
        512,
    );
    assert!(no_ts.is_ok_and(|b| {
        !b.adapter_features()
            .contains(WgpuAdapterFeatureMask::TIMESTAMP_QUERY)
    }));
    let ok_fault =
        DeterministicWgslSoftwareBackend::try_new_with_fault(WgpuSimulatedFault::None, 1024);
    assert!(ok_fault.is_ok());
    let Ok(sw) = ok_fault else {
        return;
    };

    // Storage buffer limit, unknown handle, OOB read/write/copy, and pipeline compile failures
    assert!(sw.create_storage_buffer(4096, "exceeds-max").is_err());
    let Ok(b0) = sw.create_storage_buffer(16, "b0") else {
        return;
    };
    let Ok(b1) = sw.create_storage_buffer(16, "b1") else {
        return;
    };
    let bogus_buf = WgpuBufferHandleId(999_999);
    assert!(sw.destroy_storage_buffer(bogus_buf).is_err());
    assert!(sw.write_buffer(bogus_buf, 0, &[1, 2, 3, 4]).is_err());
    assert!(sw.write_buffer(b0, 32, &[1, 2, 3, 4]).is_err());
    assert!(sw.copy_buffer_to_buffer(bogus_buf, 0, b1, 0, 4).is_err());
    assert!(sw.copy_buffer_to_buffer(b0, 32, b1, 0, 4).is_err());
    assert!(sw.copy_buffer_to_buffer(b0, 0, bogus_buf, 0, 4).is_err());
    assert!(sw.read_buffer_blocking(bogus_buf, 0, 4).is_err());
    assert!(sw.read_buffer_blocking(b0, 32, 4).is_err());

    sw.set_simulated_fault(WgpuSimulatedFault::PipelineCompileFailure);
    assert!(sw.compile_compute_pipeline(&valid_stage).is_err());
    sw.set_simulated_fault(WgpuSimulatedFault::None);

    for bad_src in [
        "fn main_ep() {}",
        "@compute fn main_ep() {}",
        "@compute @workgroup_size(1) fn other_ep() {}",
        "@compute @workgroup_size(1) fn main_ep()",
        "@compute @workgroup_size(1) fn main_ep() {{}",
    ] {
        let mut bad_stage = valid_stage.clone();
        bad_stage.wgsl_source = String::from(bad_src);
        assert!(sw.compile_compute_pipeline(&bad_stage).is_err());
    }

    let Some(prog) = compile_two_stage_program() else {
        return;
    };
    let Ok(pid) = sw.compile_compute_pipeline(&valid_stage) else {
        return;
    };

    // Unknown pipeline in `submit_command_batch`
    let bad_pipe_batch = WgpuCommandBatchSpec {
        label: String::from("bad-pipe"),
        passes: vec![WgpuDispatchPassSpec {
            pipeline_id: WgpuCompiledPipelineId(999_999),
            pipeline_digest: WgslPipelineDigest64(1),
            stage: valid_stage.clone(),
            bound_buffers: vec![b0],
        }],
        workload: WgpuBatchWorkloadKind::StructuredProgram {
            generation: TpuGeneration::V6e,
            program: Arc::clone(&prog),
            input_buffers: vec![b0, b1],
            output_buffers: vec![b1],
        },
        capture_timestamps: true,
    };
    assert!(sw.submit_command_batch(&bad_pipe_batch).is_err());

    // Unknown input & output buffer handles + structured execution failure (`input_buffers = []`)
    for (ins, outs) in [
        (vec![bogus_buf, b1], vec![b1]),
        (vec![b0, b1], vec![bogus_buf]),
        (Vec::new(), vec![b1]),
    ] {
        let batch = WgpuCommandBatchSpec {
            label: String::from("bad-structured-io"),
            passes: vec![WgpuDispatchPassSpec {
                pipeline_id: pid,
                pipeline_digest: WgslPipelineDigest64(2),
                stage: valid_stage.clone(),
                bound_buffers: vec![b0],
            }],
            workload: WgpuBatchWorkloadKind::StructuredProgram {
                generation: TpuGeneration::V6e,
                program: Arc::clone(&prog),
                input_buffers: ins,
                output_buffers: outs,
            },
            capture_timestamps: true,
        };
        assert!(sw.submit_command_batch(&batch).is_err());
    }

    // Raw VLIW VM truncated buffer (`imem_raw.len() < imem_byte_len`) & truncated `sc_raw` + corrupt `cmem_rodata`
    let Ok(status_buf) = sw.create_storage_buffer(48, "vm-st") else {
        return;
    };
    let valid_gfc = GhostfishIsaCodec::encode_bundle(&LloBundle::default());
    let Ok(imem_buf) = sw.create_storage_buffer(64, "imem") else {
        return;
    };
    assert!(sw.write_buffer(imem_buf, 0, &valid_gfc).is_ok());
    let valid_sc2 = SparseCoreV2Codec::encode(&SparseCoreV2Instruction {
        subcore: SparseCoreSubcoreKind::Scs,
        op: SparseCoreOp::SpmemGatherDma,
        optimizer_id: 0,
        spmem_offset: 0,
        hbm_page_offset: 0,
        transfer_bytes: 16,
        sync_flag_id: 1,
    });
    let Ok(sc_buf) = sw.create_storage_buffer(16, "sc") else {
        return;
    };
    assert!(sw.write_buffer(sc_buf, 0, &valid_sc2).is_ok());

    let trunc_imem_batch = WgpuCommandBatchSpec {
        label: String::from("trunc-imem"),
        passes: Vec::new(),
        workload: WgpuBatchWorkloadKind::RawVliwBitstreamVm {
            generation: TpuGeneration::V6e,
            imem_buffer: imem_buf,
            imem_byte_len: 128,
            sc_imem_buffer: sc_buf,
            sc_imem_byte_len: 0,
            cmem_attr_buffer: b0,
            cmem_rodata_bytes: Vec::new(),
            hbm_buffer: b0,
            vreg_arena_buffer: b1,
            vmem_arena_buffer: b1,
            trace_ring_buffer: b1,
            vm_status_buffer: status_buf,
            input_slices: Vec::new(),
            output_slices: Vec::new(),
            profiler_active: false,
        },
        capture_timestamps: false,
    };
    assert!(sw.submit_command_batch(&trunc_imem_batch).is_ok());

    let trunc_sc_batch = WgpuCommandBatchSpec {
        label: String::from("trunc-sc"),
        passes: Vec::new(),
        workload: WgpuBatchWorkloadKind::RawVliwBitstreamVm {
            generation: TpuGeneration::V6e,
            imem_buffer: imem_buf,
            imem_byte_len: 64,
            sc_imem_buffer: sc_buf,
            sc_imem_byte_len: 32,
            cmem_attr_buffer: b0,
            cmem_rodata_bytes: Vec::new(),
            hbm_buffer: b0,
            vreg_arena_buffer: b1,
            vmem_arena_buffer: b1,
            trace_ring_buffer: b1,
            vm_status_buffer: status_buf,
            input_slices: Vec::new(),
            output_slices: Vec::new(),
            profiler_active: false,
        },
        capture_timestamps: false,
    };
    assert!(sw.submit_command_batch(&trunc_sc_batch).is_ok());
}

/// Verifies [`WgpuTpuHal`] across all [`WgslDispatchMode`] policies, HBM quotas, buffer recycling, and VLIW/SparseCore traps.
#[test]
#[allow(clippy::too_many_lines)]
fn wgpu_tpu_hal_all_modes_traps_quotas_and_recycling() {
    let Some(prog) = compile_two_stage_program() else {
        return;
    };
    let dev0 = DeviceId(0);
    let dev1 = DeviceId(1);
    let bad_dev = DeviceId(99);
    let bad_addr = DeviceAddress(0xDEAD_BEEF);

    // 1. `WasmSimd128CpuFallback` mode across all sync & async `WgpuTpuHal` entrypoints
    let mut fb_cfg = TpuInitConfig {
        generation: TpuGeneration::V6e,
        ..TpuInitConfig::default()
    };
    fb_cfg.set_wgsl_dispatch_mode(WgslDispatchMode::WasmSimd128CpuFallback);
    let fb_hal = WgpuTpuHal::new(
        &fb_cfg,
        Arc::new(DeterministicWgslSoftwareBackend::new()) as Arc<dyn WgpuRuntimePort>,
    );
    let Ok(fa) = fb_hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(16)) else {
        return;
    };
    let Ok(fb) = fb_hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(16)) else {
        return;
    };
    let Ok(fc) = fb_hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(16)) else {
        return;
    };
    assert!(fb_hal.write_device_memory(dev0, fa, &[0_u8; 16]).is_ok());
    assert!(
        fb_hal
            .copy_device_to_device(dev0, fa, dev0, fb, ByteSize(16))
            .is_ok()
    );
    assert!(
        fb_hal
            .execute_program(dev0, &prog, &[fa, fb], &[fc])
            .is_ok()
    );
    assert!(
        pollster::block_on(fb_hal.execute_program_async(dev0, Arc::clone(&prog), &[fa, fb], &[fc]))
            .is_ok()
    );
    let mut fb_out = [0_u8; 16];
    assert!(fb_hal.read_device_memory(dev0, fc, &mut fb_out).is_ok());
    assert!(
        pollster::block_on(fb_hal.read_device_memory_async(dev0, fc, 16))
            .is_ok_and(|v| v.len() == 16)
    );
    assert!(fb_hal.memory_stats(dev0).is_ok());
    assert!(fb_hal.clear_memory_stats(dev0).is_ok());
    assert!(fb_hal.deallocate_device_memory(dev0, fa).is_ok());
    assert!(
        fb_hal
            .poison_device(dev0, String::from("fb-poison"))
            .is_ok()
    );

    // 2. Multi-device (`2x1x1`) `RawVliwBitstreamVm` mode + quota override + profiler on/off + idle XSpace
    let rt_state = Arc::new(SharedTpuRuntimeState::new());
    let sw_port = Arc::new(DeterministicWgslSoftwareBackend::new());
    let mut vm_cfg = TpuInitConfig {
        generation: TpuGeneration::V6e,
        chips_per_host_bounds: ChipCoordinates::new(2, 1, 1),
        ..TpuInitConfig::default()
    };
    vm_cfg.set_wgsl_dispatch_mode(WgslDispatchMode::RawVliwBitstreamVm);
    vm_cfg.extra_flags.insert(
        String::from("xla_tpu_emulated_hbm_limit_mib"),
        String::from("1"),
    );
    let vm_hal = WgpuTpuHal::with_runtime_state(
        &vm_cfg,
        Arc::clone(&sw_port) as Arc<dyn WgpuRuntimePort>,
        Arc::clone(&rt_state),
    );

    // Idle `collect_xspace_async` before any execution
    assert_ne!(
        pollster::block_on(vm_hal.collect_xspace_async()),
        [] as [u8; 0]
    );

    // `OutOfMemory`, `DeviceNotFound`, invalid `DeviceAddress`, >64KiB alloc/dealloc, >16 recycling bucket
    assert!(matches!(
        vm_hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(2_097_152)),
        Err(LibTpuError::OutOfMemory { .. })
    ));
    assert!(
        vm_hal
            .allocate_device_memory(bad_dev, MemoryKind::DeviceHbm, ByteSize(16))
            .is_err()
    );
    assert!(vm_hal.deallocate_device_memory(bad_dev, bad_addr).is_err());
    assert!(vm_hal.deallocate_device_memory(dev0, bad_addr).is_err());
    assert!(vm_hal.memory_stats(bad_dev).is_err());
    assert!(vm_hal.clear_memory_stats(bad_dev).is_err());
    assert!(vm_hal.poison_device(bad_dev, String::from("x")).is_err());
    assert!(vm_hal.write_device_memory(bad_dev, bad_addr, &[1]).is_err());
    assert!(vm_hal.write_device_memory(dev0, bad_addr, &[1]).is_err());
    assert!(vm_hal.execute_program(bad_dev, &prog, &[], &[]).is_err());

    let Ok(big_buf) = vm_hal.allocate_device_memory(dev1, MemoryKind::DeviceHbm, ByteSize(131_072))
    else {
        return;
    };
    assert!(vm_hal.deallocate_device_memory(dev1, big_buf).is_ok());

    let mut small_addrs = Vec::new();
    for _ in 0..17 {
        if let Ok(a) = vm_hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(16)) {
            small_addrs.push(a);
        }
    }
    for a in small_addrs {
        assert!(vm_hal.deallocate_device_memory(dev0, a).is_ok());
    }

    // OOB H2D, D2H, D2H async, and D2D (both src OOB and dst OOB)
    let Ok(s16) = vm_hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(16)) else {
        return;
    };
    let Ok(s32) = vm_hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(32)) else {
        return;
    };
    let Ok(s0) = vm_hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(0)) else {
        return;
    };
    assert!(vm_hal.write_device_memory(dev0, s16, &[0_u8; 32]).is_err());
    let mut big_dst = [0_u8; 32];
    assert!(vm_hal.read_device_memory(dev0, s16, &mut big_dst).is_err());
    assert!(pollster::block_on(vm_hal.read_device_memory_async(dev0, s16, 32)).is_err());
    assert!(pollster::block_on(vm_hal.read_device_memory_async(dev0, s16, 16)).is_ok());
    assert!(
        vm_hal
            .copy_device_to_device(dev0, s16, dev0, s32, ByteSize(24))
            .is_err()
    );
    assert!(
        vm_hal
            .copy_device_to_device(dev0, s32, dev0, s16, ByteSize(24))
            .is_err()
    );

    // `execute_program` & `execute_program_async` in `RawVliwBitstreamVm` mode (with profiler off AND on, plus 0-byte input)
    assert!(
        vm_hal
            .execute_program(dev0, &prog, &[s16, s0], &[s16])
            .is_ok()
    );
    assert!(
        pollster::block_on(vm_hal.execute_program_async(
            dev0,
            Arc::clone(&prog),
            &[s16, s16],
            &[s16]
        ))
        .is_ok()
    );
    rt_state.begin_profiler_session();
    assert!(
        vm_hal
            .execute_program(dev0, &prog, &[s16, s16], &[s16])
            .is_ok()
    );
    assert!(
        pollster::block_on(vm_hal.execute_program_async(
            dev0,
            Arc::clone(&prog),
            &[s16, s16],
            &[s16]
        ))
        .is_ok()
    );
    rt_state.end_profiler_session();

    // `execute_program_with_cached_outputs` (`max_cached_bytes == 0` and `max_cached_bytes < logical_bytes`)
    assert!(
        vm_hal
            .execute_program_with_cached_outputs(dev0, &prog, &[s16, s16], &[s16], 0)
            .is_ok_and(|o| o.is_none())
    );
    assert!(
        vm_hal
            .execute_program_with_cached_outputs(dev0, &prog, &[s16, s16], &[s16], 4)
            .is_ok_and(|o| o.is_none())
    );

    // Multi-chip ICI collective raw IMEM + empty input/output payloads + all SparseCore & TensorCore traps + submit/map faults
    let mut ici_b = LloBundle::default();
    ici_b.dma_slot.dma_opcode = 14;
    ici_b.dma_slot.collective_op = 14;
    ici_b.dma_slot.sync_flag_id = 2;
    let ici_gfc = GhostfishIsaCodec::encode_bundle(&ici_b);
    assert!(
        vm_hal
            .execute_raw_vliw_imem_blocking(
                TpuGeneration::V6e,
                &ici_gfc,
                &[],
                &[Vec::new()],
                &[],
                false,
            )
            .is_ok()
    );

    // TensorCore traps: empty IMEM, misaligned IMEM, wrong magic (`0x77` on `V6e`)
    assert!(matches!(
        vm_hal.execute_raw_vliw_imem_blocking(TpuGeneration::V6e, &[], &[], &[], &[], false),
        Err(LibTpuError::WgslVliwBitstreamTrap(_))
    ));
    assert!(matches!(
        vm_hal.execute_raw_vliw_imem_blocking(
            TpuGeneration::V6e,
            &[0x66; 10],
            &[],
            &[],
            &[],
            false
        ),
        Err(LibTpuError::WgslVliwBitstreamTrap(_))
    ));
    let mut bad_tc_magic = ici_gfc;
    if let Some(first_b) = bad_tc_magic.first_mut() {
        *first_b = 0x77;
    }
    assert!(matches!(
        vm_hal.execute_raw_vliw_imem_blocking(
            TpuGeneration::V6e,
            &bad_tc_magic,
            &[],
            &[],
            &[],
            false
        ),
        Err(LibTpuError::WgslVliwBitstreamTrap(_))
    ));

    // SparseCore traps: invalid magic (V6e & V5e), misaligned length, 2nd-inst magic mismatch, bad tag, bad opcode (> 6)
    let valid_gfc = GhostfishIsaCodec::encode_bundle(&LloBundle::default());
    assert!(matches!(
        vm_hal.execute_raw_vliw_imem_blocking(
            TpuGeneration::V6e,
            &valid_gfc,
            &[0x99; 24],
            &[],
            &[],
            false
        ),
        Err(LibTpuError::WgslVliwBitstreamTrap(_))
    ));
    let v5_imem =
        libtpu_core::compiler::isa::ViperfishIsaCodec::encode_bundle(&LloBundle::default());
    assert!(matches!(
        vm_hal.execute_raw_vliw_imem_blocking(
            TpuGeneration::V5e,
            &v5_imem,
            &[0x99; 16],
            &[],
            &[],
            false
        ),
        Err(LibTpuError::WgslVliwBitstreamTrap(_))
    ));
    assert!(matches!(
        vm_hal.execute_raw_vliw_imem_blocking(
            TpuGeneration::V6e,
            &valid_gfc,
            &[0x52; 10],
            &[],
            &[],
            false
        ),
        Err(LibTpuError::WgslVliwBitstreamTrap(_))
    ));
    let valid_sc2 = SparseCoreV2Codec::encode(&SparseCoreV2Instruction {
        subcore: SparseCoreSubcoreKind::Scs,
        op: SparseCoreOp::SpmemGatherDma,
        optimizer_id: 0,
        spmem_offset: 0,
        hbm_page_offset: 0,
        transfer_bytes: 16,
        sync_flag_id: 1,
    });
    let mut two_sc = Vec::from(valid_sc2);
    two_sc.extend_from_slice(&[0_u8; 16]);
    assert!(matches!(
        vm_hal.execute_raw_vliw_imem_blocking(
            TpuGeneration::V6e,
            &valid_gfc,
            &two_sc,
            &[],
            &[],
            false
        ),
        Err(LibTpuError::WgslVliwBitstreamTrap(_))
    ));
    let mut bad_sc_tag = valid_sc2;
    bad_sc_tag[3] ^= 0xFF;
    assert!(matches!(
        vm_hal.execute_raw_vliw_imem_blocking(
            TpuGeneration::V6e,
            &valid_gfc,
            &bad_sc_tag,
            &[],
            &[],
            false
        ),
        Err(LibTpuError::WgslVliwBitstreamTrap(_))
    ));
    let mut bad_sc_op = [0_u8; 16];
    bad_sc_op[0] = 0x52;
    bad_sc_op[1] = 7;
    bad_sc_op[3] = eval_wgsl_sparsecore_tag8_twin(&bad_sc_op);
    assert!(matches!(
        vm_hal.execute_raw_vliw_imem_blocking(
            TpuGeneration::V6e,
            &valid_gfc,
            &bad_sc_op,
            &[],
            &[],
            false
        ),
        Err(LibTpuError::WgslVliwBitstreamTrap(_))
    ));

    // Submit & map faults inside `execute_raw_vliw_imem_async`
    sw_port.set_simulated_fault(WgpuSimulatedFault::DeviceLostOnSubmit);
    assert!(
        vm_hal
            .execute_raw_vliw_imem_blocking(TpuGeneration::V6e, &valid_gfc, &[], &[], &[], false)
            .is_err()
    );
    sw_port.set_simulated_fault(WgpuSimulatedFault::AsyncMapRejected);
    assert!(
        vm_hal
            .execute_raw_vliw_imem_blocking(TpuGeneration::V6e, &valid_gfc, &[], &[], &[], false)
            .is_err()
    );
    sw_port.set_simulated_fault(WgpuSimulatedFault::None);

    // Poisoned `lookup_allocation` check + structured `execute_program_async` & empty-outputs slot table fallback
    let mut st_cfg = TpuInitConfig {
        generation: TpuGeneration::V6e,
        ..TpuInitConfig::default()
    };
    st_cfg.set_wgsl_dispatch_mode(WgslDispatchMode::FusedStructuredKernels);
    let st_hal = WgpuTpuHal::new(
        &st_cfg,
        Arc::new(DeterministicWgslSoftwareBackend::new()) as Arc<dyn WgpuRuntimePort>,
    );
    let Ok(sa) = st_hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(16)) else {
        return;
    };
    let Ok(sb) = st_hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(16)) else {
        return;
    };
    let Ok(sc) = st_hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(16)) else {
        return;
    };
    assert!(
        pollster::block_on(st_hal.execute_program_async(dev0, Arc::clone(&prog), &[sa, sb], &[sc]))
            .is_ok()
    );
    assert!(
        pollster::block_on(st_hal.execute_program_async(dev0, Arc::clone(&prog), &[sa, sb], &[]))
            .is_err()
    );
    assert!(
        st_hal
            .poison_device(dev0, String::from("lookup-poison"))
            .is_ok()
    );
    assert!(st_hal.write_device_memory(dev0, sa, &[1, 2, 3, 4]).is_err());
}

/// Verifies [`RealWgpuBackend`] feature negotiation, adapter/device failure handling, thread affinity, and live GPU execution.
#[test]
#[allow(clippy::too_many_lines)]
fn real_wgpu_backend_feature_negotiation_and_live_gpu_execution() {
    // 1. `OriginThreadCell` own-thread drop + `negotiate_wgpu_features` all 5 flags on/off + oneshot drop
    {
        let local_pinned = OriginThreadCell::new_thread_pinned(123_u64);
        assert_eq!(local_pinned.try_get(64).copied().ok(), Some(123_u64));
    }
    let (req_empty, mask_empty) = negotiate_wgpu_features(wgpu::Features::empty());
    assert!(req_empty.is_empty() && mask_empty.is_empty());
    let all_five = wgpu::Features::SHADER_F16
        | wgpu::Features::TIMESTAMP_QUERY
        | wgpu::Features::SUBGROUP
        | wgpu::Features::BGRA8UNORM_STORAGE
        | wgpu::Features::FLOAT32_FILTERABLE;
    let (req_all, mask_all) = negotiate_wgpu_features(all_five);
    assert!(req_all.contains(wgpu::Features::SHADER_F16 | wgpu::Features::TIMESTAMP_QUERY));
    assert!(mask_all.contains(
        WgpuAdapterFeatureMask::SHADER_F16
            | WgpuAdapterFeatureMask::TIMESTAMP_QUERY
            | WgpuAdapterFeatureMask::SUBGROUPS
            | WgpuAdapterFeatureMask::BGRA8UNORM_STORAGE
            | WgpuAdapterFeatureMask::FLOAT32_FILTERABLE
    ));
    assert!(
        decode_map_async_completion(Err(futures_channel::oneshot::Canceled), 16, 1024).is_err()
    );

    // 2. `Backends::empty()` -> `WebGpuAdapterUnavailable`
    let no_adapter = pollster::block_on(RealWgpuBackend::new_with_options_async(
        WgpuPowerPreferenceKind::HighPerformance,
        wgpu::Backends::empty(),
        None,
    ));
    assert!(matches!(
        no_adapter,
        Err(LibTpuError::WebGpuAdapterUnavailable(_))
    ));

    // 3. `LowPower` adapter + impossible `Limits` -> `request_device` error + live GPU compute & buffer paths
    let bad_limits = wgpu::Limits {
        max_bind_groups: u32::MAX,
        ..wgpu::Limits::default()
    };
    let dev_err = pollster::block_on(RealWgpuBackend::new_with_options_async(
        WgpuPowerPreferenceKind::LowPower,
        wgpu::Backends::all(),
        Some(bad_limits),
    ));
    assert!(matches!(
        dev_err,
        Err(LibTpuError::WebGpuDeviceExecutionError(_))
    ));

    let Ok(mut real) = RealWgpuBackend::new_blocking(WgpuPowerPreferenceKind::LowPower) else {
        return;
    };
    let _ = real.adapter_features();
    assert_ne!(real.adapter_telemetry(0, "auto").adapter_name, "");
    assert!(pollster::block_on(real.trigger_aborted_staging_map_for_test()).is_err());

    // Buffer creation, limit OOM, empty/aligned/unaligned write, OOB write, D2D copy, D2H readback, destroy
    assert!(
        real.create_storage_buffer(u64::MAX - 7, "too-large")
            .is_err()
    );
    let Ok(rb0) = real.create_storage_buffer(16, "rb0") else {
        return;
    };
    let Ok(rb1) = real.create_storage_buffer(16, "rb1") else {
        return;
    };
    let bogus = WgpuBufferHandleId(999_999);
    assert!(real.write_buffer(rb0, 0, &[]).is_ok());
    assert!(real.write_buffer(rb0, 0, &[1, 2, 3]).is_ok());
    let in_words: [u32; 4] = [1, 2, 3, 4];
    assert!(
        real.write_buffer(rb0, 0, bytemuck::cast_slice(&in_words))
            .is_ok()
    );
    assert!(real.write_buffer(bogus, 0, &[1, 2, 3, 4]).is_err());
    assert!(real.write_buffer(rb0, 64, &[1, 2, 3, 4]).is_err());

    assert!(real.copy_buffer_to_buffer(rb0, 0, rb1, 0, 0).is_ok());
    assert!(real.copy_buffer_to_buffer(bogus, 0, rb1, 0, 4).is_err());
    assert!(real.copy_buffer_to_buffer(rb0, 0, bogus, 0, 4).is_err());
    assert!(real.copy_buffer_to_buffer(rb0, 64, rb1, 0, 4).is_err());
    assert!(real.copy_buffer_to_buffer(rb0, 0, rb1, 64, 4).is_err());
    assert!(real.copy_buffer_to_buffer(rb0, 0, rb1, 0, 16).is_ok());

    assert!(
        real.read_buffer_blocking(rb1, 0, 0)
            .is_ok_and(|v| v.is_empty())
    );
    assert!(real.read_buffer_blocking(bogus, 0, 4).is_err());
    assert!(real.read_buffer_blocking(rb1, 64, 4).is_err());
    assert_eq!(
        real.read_buffer_blocking(rb1, 0, 16).ok().as_deref(),
        Some(bytemuck::cast_slice(&in_words))
    );

    // Compile & execute a live WGSL compute shader on GPU (`rb1[i] = rb0[i] + 10`)
    let stage = WgslComputeStageProto {
        stage_index: 0,
        entry_point: String::from("add_ten"),
        wgsl_source: String::from(
            "@group(0) @binding(0) var<storage, read> src: array<u32>;\n\
             @group(0) @binding(1) var<storage, read_write> dst: array<u32>;\n\
             @compute @workgroup_size(4, 1, 1)\n\
             fn add_ten(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
                 dst[gid.x] = src[gid.x] + 10u;\n\
             }",
        ),
        workgroup_x: 4,
        workgroup_y: 1,
        workgroup_z: 1,
        dispatch_x: 1,
        dispatch_y: 1,
        dispatch_z: 1,
        uses_shader_f16: false,
        is_ici_collective_barrier: false,
        pipeline_blake3_tag64: 77,
        input_buffer_slots: vec![0],
        output_buffer_slots: vec![1],
    };
    let Ok(pipe_id) = real.compile_compute_pipeline(&stage) else {
        return;
    };
    let Some(dummy_prog) = compile_two_stage_program() else {
        return;
    };

    let bad_pipe_batch = WgpuCommandBatchSpec {
        label: String::from("real-bad-pipe"),
        passes: vec![WgpuDispatchPassSpec {
            pipeline_id: WgpuCompiledPipelineId(999_999),
            pipeline_digest: WgslPipelineDigest64(77),
            stage: stage.clone(),
            bound_buffers: vec![rb0, rb1],
        }],
        workload: WgpuBatchWorkloadKind::StructuredProgram {
            generation: TpuGeneration::V6e,
            program: Arc::clone(&dummy_prog),
            input_buffers: vec![rb0],
            output_buffers: vec![rb1],
        },
        capture_timestamps: false,
    };
    assert!(real.submit_command_batch(&bad_pipe_batch).is_err());

    let bad_buf_batch = WgpuCommandBatchSpec {
        label: String::from("real-bad-buf"),
        passes: vec![WgpuDispatchPassSpec {
            pipeline_id: pipe_id,
            pipeline_digest: WgslPipelineDigest64(77),
            stage: stage.clone(),
            bound_buffers: vec![rb0, bogus],
        }],
        workload: WgpuBatchWorkloadKind::StructuredProgram {
            generation: TpuGeneration::V6e,
            program: Arc::clone(&dummy_prog),
            input_buffers: vec![rb0],
            output_buffers: vec![rb1],
        },
        capture_timestamps: false,
    };
    assert!(real.submit_command_batch(&bad_buf_batch).is_err());

    let good_batch = WgpuCommandBatchSpec {
        label: String::from("real-add-ten"),
        passes: vec![WgpuDispatchPassSpec {
            pipeline_id: pipe_id,
            pipeline_digest: WgslPipelineDigest64(77),
            stage: stage.clone(),
            bound_buffers: vec![rb0, rb1],
        }],
        workload: WgpuBatchWorkloadKind::StructuredProgram {
            generation: TpuGeneration::V6e,
            program: dummy_prog,
            input_buffers: vec![rb0],
            output_buffers: vec![rb1],
        },
        capture_timestamps: false,
    };
    assert!(pollster::block_on(real.submit_command_batch_async(&good_batch)).is_ok());
    let gpu_out = pollster::block_on(real.read_buffer_async(rb1, 0, 16));
    let expected: [u32; 4] = [11, 12, 13, 14];
    assert_eq!(
        gpu_out.ok().as_deref(),
        Some(bytemuck::cast_slice(&expected))
    );

    assert!(real.destroy_storage_buffer(bogus).is_err());
    assert!(real.destroy_storage_buffer(rb0).is_ok());

    // Cross-thread affinity rejection across every `WgpuRuntimePort` method
    real.enforce_origin_thread_for_test();
    let real_arc = Arc::new(real);
    let worker_arc = Arc::clone(&real_arc);
    let cross_ok = std::thread::spawn(move || {
        worker_arc.create_storage_buffer(16, "x").is_err()
            && worker_arc.destroy_storage_buffer(rb1).is_err()
            && worker_arc.write_buffer(rb1, 0, &[1, 2, 3, 4]).is_err()
            && worker_arc.copy_buffer_to_buffer(rb1, 0, rb1, 0, 4).is_err()
            && worker_arc.read_buffer_blocking(rb1, 0, 4).is_err()
            && worker_arc.compile_compute_pipeline(&stage).is_err()
            && worker_arc.submit_command_batch(&good_batch).is_err()
    })
    .join();
    assert_eq!(cross_ok.ok(), Some(true));
    assert!(real_arc.destroy_storage_buffer(rb1).is_ok());
}
