//! Cross-Platform `wgpu` & Browser `WebGPU` + `WGSL` Hardware Abstraction Crate (`libtpu-wgpu`).
//!
//! Provides [`WgpuTpuHal`] implementing [`libtpu_core::hal::TpuHal`] (Metal, Vulkan, DirectX 12) and
//! first-class `async` Browser `WebGPU` execution over [`WgpuRuntimePort`]:
//! - [`runtime_port`]: Dependency-injected [`WgpuRuntimePort`] trait and multi-pass command batch specs.
//! - [`real_wgpu_backend`]: Physical [`RealWgpuBackend`] (`navigator.gpu` & native `wgpu`).
//! - [`software_wgsl_backend`]: Pure-Rust [`DeterministicWgslSoftwareBackend`] with [`WgpuSimulatedFault`]
//!   injection for `100.00%` deterministic branch coverage without physical GPU hardware.
//! - [`pipeline_cache`]: `Blake3`-keyed [`WgslPipelineCache`].
//! - [`xspace_harvester`]: `TIMESTAMP_QUERY` & `32`-byte `HardwareTraceRingRecord` `XSpace` harvester.
//! - [`hal_adapter`]: [`WgpuTpuHal`] reporting [`libtpu_core::config::ExecutionBackendProvenance::WebGpuWgsl`].

#![recursion_limit = "256"]
#![cfg_attr(all(test, coverage_nightly), feature(coverage_attribute))]
#![cfg_attr(target_family = "wasm", allow(clippy::future_not_send))]

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod coverage_tests;
pub mod hal_adapter;
pub mod pipeline_cache;
pub mod real_wgpu_backend;
pub mod runtime_port;
pub mod software_wgsl_backend;
pub mod xspace_harvester;

pub use self::hal_adapter::WgpuTpuHal;
pub use self::pipeline_cache::{WgslPipelineCache, WgslPipelineCacheStats};
pub use self::real_wgpu_backend::RealWgpuBackend;
pub use self::runtime_port::{
    WgpuBatchExecutionMetrics, WgpuBatchWorkloadKind, WgpuCommandBatchSpec, WgpuCompiledPipelineId,
    WgpuDispatchPassSpec, WgpuPortFuture, WgpuRuntimePort,
};
pub use self::software_wgsl_backend::{DeterministicWgslSoftwareBackend, WgpuSimulatedFault};
pub use self::xspace_harvester::{
    decode_wgsl_trace_ring_records, encode_xspace_protobuf_bytes, harvest_wgpu_execution_to_xspace,
};

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Comprehensive unit tests covering [`WgpuTpuHal`], [`DeterministicWgslSoftwareBackend`],
    //! [`WgslPipelineCache`], [`WgpuSimulatedFault`] branches, and in-WGSL raw VLIW bitstream traps.
    use std::sync::Arc;

    use libtpu_core::compiler::CompiledProgram;
    use libtpu_core::compiler::isa::{GenerationIsaCodec as _, GhostfishIsaCodec};
    use libtpu_core::compiler::llo::LloBundle;
    use libtpu_core::compiler::sparsecore::{
        SparseCoreOp, SparseCoreSubcoreKind, SparseCoreV3Codec, SparseCoreV3Instruction,
    };
    use libtpu_core::config::{ExecutionBackendProvenance, TpuInitConfig};
    use libtpu_core::hal::TpuHal as _;
    use libtpu_types::{
        ByteSize, DeviceId, LibTpuError, MemoryKind, TpuGeneration, WgslDispatchMode,
    };

    use super::*;

    #[test]
    #[allow(clippy::too_many_lines)]
    fn executes_structured_and_raw_vliw_wgsl_modes_and_fault_branches() {
        // 1. Simulated adapter-unavailable fault branch
        let unavail = DeterministicWgslSoftwareBackend::try_new_with_fault(
            WgpuSimulatedFault::AdapterUnavailable,
            1024,
        );
        assert!(matches!(
            unavail,
            Err(LibTpuError::WebGpuAdapterUnavailable(_))
        ));

        // 2. Structured fused WGSL execution + Blake3 pipeline cache hit + buffer recycling + XSpace
        let backend = Arc::new(DeterministicWgslSoftwareBackend::new());
        let mut cfg = TpuInitConfig {
            generation: TpuGeneration::V6e,
            ..TpuInitConfig::default()
        };
        cfg.set_wgsl_dispatch_mode(WgslDispatchMode::FusedStructuredKernels);
        let hal = WgpuTpuHal::new(&cfg, Arc::clone(&backend) as Arc<dyn WgpuRuntimePort>);
        assert_eq!(
            hal.execution_backend_provenance(),
            ExecutionBackendProvenance::WebGpuWgsl
        );
        assert_eq!(
            hal.dispatch_mode(),
            WgslDispatchMode::FusedStructuredKernels
        );
        assert!(hal.discover_topology().is_ok_and(|t| !t.devices.is_empty()));

        let dev0 = DeviceId(0);
        let a_addr = hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(16));
        let b_addr = hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(16));
        let c_addr = hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(16));
        assert!(a_addr.is_ok() && b_addr.is_ok() && c_addr.is_ok());
        let (Ok(a), Ok(b), Ok(c)) = (a_addr, b_addr, c_addr) else {
            return;
        };

        let lhs: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
        let rhs: [f32; 4] = [10.0, 20.0, 30.0, 40.0];
        assert!(
            hal.write_device_memory(dev0, a, bytemuck::cast_slice(&lhs))
                .is_ok()
        );
        assert!(
            hal.write_device_memory(dev0, b, bytemuck::cast_slice(&rhs))
                .is_ok()
        );

        let mlir = br"
module @wgpu_add {
  func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.add %x, %y : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
";
        let prog_res = CompiledProgram::compile("mlir", mlir, &[]);
        assert!(prog_res.is_ok());
        let Ok(prog) = prog_res else {
            return;
        };

        assert!(hal.execute_program(dev0, &prog, &[a, b], &[c]).is_ok());
        // Second execution hits the Blake3 pipeline cache!
        let cached_out = hal.execute_program_with_cached_outputs(dev0, &prog, &[a, b], &[c], 64);
        assert!(cached_out.is_ok_and(|opt| opt.is_some()));
        assert!(hal.pipeline_cache_stats().cache_hits >= 1);
        assert_eq!(hal.adapter_telemetry().cached_pipelines, 1);

        let mut out_bytes = [0_u8; 16];
        assert!(hal.read_device_memory(dev0, c, &mut out_bytes).is_ok());
        let out_f32: &[f32] = bytemuck::cast_slice(&out_bytes);
        assert_eq!(out_f32, &[11.0, 22.0, 33.0, 44.0]);

        // D2D copy, memory stats, clear stats, bucketed recycling, poison & release
        assert!(
            hal.copy_device_to_device(dev0, c, dev0, a, ByteSize(16))
                .is_ok()
        );
        assert!(hal.memory_stats(dev0).is_ok_and(|s| s.bytes_in_use == 48));
        assert!(hal.clear_memory_stats(dev0).is_ok());
        assert!(hal.deallocate_device_memory(dev0, a).is_ok());
        let recycled_a = hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(16));
        assert!(recycled_a.is_ok());

        // 3. Raw VLIW + SparseCore V3 bitstream execution + HardwareTraceRingRecord + corrupt tag trap
        let mut bundle0 = LloBundle {
            stall_cycles: 2,
            ..LloBundle::default()
        };
        bundle0.vector_slots[0].opcode = 1;
        bundle0.dma_slot.sync_flag_id = 4;
        let raw_gfc = GhostfishIsaCodec::encode_bundle(&bundle0);
        let raw_sc3 = SparseCoreV3Codec::encode(&SparseCoreV3Instruction {
            subcore: SparseCoreSubcoreKind::Tec,
            op: SparseCoreOp::OptimizerUpdate,
            optimizer_id: 1,
            quant_mode: 0,
            vector_lanes: 16,
            spmem_offset: 0,
            hbm3e_byte_address: 0,
            sync_flag_id: 7,
        });

        let raw_exec = hal.execute_raw_vliw_imem_blocking(
            TpuGeneration::V6e,
            &raw_gfc,
            &raw_sc3,
            &[vec![0_u8; 16]],
            &[16],
            true,
        );
        assert!(raw_exec.is_ok_and(|(outs, sum, traces)| {
            outs.len() == 1
                && sum.tc_bundles_retired == 1
                && sum.sc_instructions_retired == 1
                && sum.cycles_elapsed == 8
                && traces.len() == 2
        }));

        // Corrupt HighwayHash64 tag byte 7 -> must trap with LibTpuError::WgslVliwBitstreamTrap
        let mut bad_gfc = raw_gfc;
        if let Some(tag_byte) = bad_gfc.get_mut(7) {
            *tag_byte ^= 0x55;
        }
        let trap_res = hal.execute_raw_vliw_imem_blocking(
            TpuGeneration::V6e,
            &bad_gfc,
            &[],
            &[],
            &[16],
            false,
        );
        assert!(matches!(
            trap_res,
            Err(LibTpuError::WgslVliwBitstreamTrap(_))
        ));

        let xspace_bytes = pollster::block_on(hal.collect_xspace_async());
        assert_ne!(xspace_bytes, [] as [u8; 0]);

        // Fault injection branches
        backend.set_simulated_fault(WgpuSimulatedFault::BufferAllocationOom);
        assert!(
            hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(131_072))
                .is_err()
        );
        backend.set_simulated_fault(WgpuSimulatedFault::AsyncMapRejected);
        assert!(hal.read_device_memory(dev0, c, &mut out_bytes).is_err());
        backend.set_simulated_fault(WgpuSimulatedFault::DeviceLostOnSubmit);
        assert!(hal.execute_program(dev0, &prog, &[b, b], &[c]).is_err());
        backend.set_simulated_fault(WgpuSimulatedFault::None);

        assert!(hal.poison_device(dev0, String::from("test poison")).is_ok());
        assert!(hal.execute_program(dev0, &prog, &[b, b], &[c]).is_err());
        hal.release_hardware_resources();

        // 4. Verify `OriginThreadCell` thread-affinity guard & cross-thread drop safety
        let pinned = real_wgpu_backend::OriginThreadCell::new_thread_pinned(42_u64);
        assert_eq!(pinned.try_get(1024).copied().ok(), Some(42_u64));
        assert_ne!(format!("{pinned:?}"), "");
        let cross_res = std::thread::spawn(move || {
            let res = pinned.try_get(1024).copied();
            drop(pinned);
            res
        })
        .join();
        assert!(
            cross_res.is_ok_and(|r| matches!(r, Err(LibTpuError::WebGpuDeviceExecutionError(_))))
        );

        let multi = real_wgpu_backend::OriginThreadCell::new_multi_thread(99_u64);
        let multi_res = std::thread::spawn(move || multi.try_get(1024).copied()).join();
        assert_eq!(multi_res.ok().and_then(Result::ok), Some(99_u64));
    }

    #[test]
    fn verifies_batch_matmul_transpose_lhs_rhs_across_fused_and_raw_vliw_wgsl() {
        let mlir = br"
module @batch_matmul_transpose_lhs_rhs {
  func.func @main(%a: tensor<2x4x6xf32>, %b: tensor<2x5x4xf32>) -> tensor<2x6x5xf32> {
    %0 = stablehlo.dot_general %a, %b, #stablehlo.dot<lhs_batching_dimensions = [0], rhs_batching_dimensions = [0], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [2]> : (tensor<2x4x6xf32>, tensor<2x5x4xf32>) -> tensor<2x6x5xf32>
    return %0 : tensor<2x6x5xf32>
  }
}
";
        let prog_res = CompiledProgram::compile("mlir", mlir, &[]);
        assert!(prog_res.is_ok());
        let Ok(prog) = prog_res else {
            return;
        };

        // Verify lowered WGSL shader carries exact transposed LHS/RHS row/col strides:
        let bundle_res = libtpu_core::hal::wgsl::lower_compiled_program_to_wgsl_bundle(
            &prog,
            TpuGeneration::V6e,
            WgslDispatchMode::FusedStructuredKernels,
            libtpu_types::WgpuAdapterFeatureMask::empty(),
            1,
            false,
        );
        assert!(bundle_res.is_ok());
        if let Ok(wgsl_bundle) = bundle_res
            && let Some(st0) = wgsl_bundle.stages.first()
        {
            assert!(st0.wgsl_source.contains("const LHS_ROW_STRIDE: u32 = 1u;"));
            assert!(st0.wgsl_source.contains("const LHS_COL_STRIDE: u32 = 6u;"));
            assert!(st0.wgsl_source.contains("const RHS_ROW_STRIDE: u32 = 1u;"));
            assert!(st0.wgsl_source.contains("const RHS_COL_STRIDE: u32 = 4u;"));
        }

        #[allow(clippy::cast_precision_loss)]
        let a_vals: Vec<f32> = (0..48).map(|i| (i as f32) * 0.1_f32).collect();
        #[allow(clippy::cast_precision_loss)]
        let b_vals: Vec<f32> = (0..40).map(|i| (i as f32) * 0.1_f32).collect();

        for mode in [
            WgslDispatchMode::FusedStructuredKernels,
            WgslDispatchMode::RawVliwBitstreamVm,
        ] {
            let backend = Arc::new(DeterministicWgslSoftwareBackend::new());
            let mut cfg = TpuInitConfig {
                generation: TpuGeneration::V6e,
                ..TpuInitConfig::default()
            };
            cfg.set_wgsl_dispatch_mode(mode);
            let hal = WgpuTpuHal::new(&cfg, backend as Arc<dyn WgpuRuntimePort>);
            let dev0 = DeviceId(0);
            let a_res = hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(48 * 4));
            let b_res = hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(40 * 4));
            let c_res = hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(60 * 4));
            assert!(a_res.is_ok() && b_res.is_ok() && c_res.is_ok());
            let (Ok(a_dev), Ok(b_dev), Ok(c_dev)) = (a_res, b_res, c_res) else {
                return;
            };
            assert!(
                hal.write_device_memory(dev0, a_dev, bytemuck::cast_slice(&a_vals))
                    .is_ok()
            );
            assert!(
                hal.write_device_memory(dev0, b_dev, bytemuck::cast_slice(&b_vals))
                    .is_ok()
            );
            assert!(
                hal.execute_program(dev0, &prog, &[a_dev, b_dev], &[c_dev])
                    .is_ok()
            );
            let mut out_raw = vec![0_u8; 60 * 4];
            assert!(hal.read_device_memory(dev0, c_dev, &mut out_raw).is_ok());
            let out_f32: Vec<f32> = out_raw
                .chunks_exact(4)
                .map(|c| {
                    let mut arr = [0_u8; 4];
                    arr.copy_from_slice(c);
                    f32::from_le_bytes(arr)
                })
                .collect();
            let sum_val: f64 = out_f32.iter().map(|&v| f64::from(v)).sum();
            assert!(
                (sum_val - 1405.8002).abs() < 0.3,
                "mode={mode:?} sum={sum_val} != 1405.8002"
            );
            assert_eq!(
                hal.pci_device_attachment(),
                libtpu_types::PciDeviceAttachmentKind::OfflineUnattached
            );
            assert_eq!(
                hal.compute_execution_provenance(dev0),
                libtpu_types::ComputeExecutionProvenance::WgpuComputeShader
            );
            assert_eq!(hal.execution_target_mode(), cfg.execution_target_mode());
            assert_eq!(
                hal.output_memoization_policy(),
                libtpu_types::OutputMemoizationPolicy::Disabled
            );
        }

        let mut cpu_fallback_cfg = TpuInitConfig::default();
        cpu_fallback_cfg.set_wgsl_dispatch_mode(WgslDispatchMode::WasmSimd128CpuFallback);
        let cpu_hal = WgpuTpuHal::new(
            &cpu_fallback_cfg,
            Arc::new(DeterministicWgslSoftwareBackend::new()) as Arc<dyn WgpuRuntimePort>,
        );
        assert_eq!(
            cpu_hal.compute_execution_provenance(DeviceId(0)),
            libtpu_types::ComputeExecutionProvenance::HostCpuSimdRuntime
        );
    }
}
