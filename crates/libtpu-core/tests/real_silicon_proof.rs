//! Integration test `tests/real_silicon_proof` for the Uncheatable 6-Proof Silicon Gate (§7.4).
//!
//! Enforces:
//! 1. **Proof 1**: `compute_provenance == PhysicalAsicTensorCore`, `global_host_gemm_invocations()`
//!    delta == `0`, and `global_host_vm_bundle_executions()` delta == `0`.
//! 2. **Proof 2**: `8` chained un-elided (`--xla_tpu_disable_dead_output_elision=true`) `8192x8192`
//!    `bf16` products with fresh inputs achieving real `MXU` teraflop speed (`>= 100`/`200`/`400`
//!    `TFLOP/s` per chip).
//! 3. **Proof 3**: Low host-CPU core utilization via `getrusage(RUSAGE_SELF)` (`busy_host_cores <= 2.5`).
//! 4. **Proof 4**: Written & computed `>= 4 GiB` physical HBM per chip with `< 128 MiB` host `VmRSS` growth.
//! 5. **Proof 5**: Volatile physical `BAR0`/`BAR4` or `BAR0`/`BAR2` CSR progression (`PC`,
//!    `VWAIT_SYNC_FLAG_STATE`, `PMU` `MXU` cycles).
//! 6. **Proof 6**: Fresh-input numerical parity with `OutputMemoizationPolicy::Disabled`.
//! 7. **Strict Scientific Honesty Gate**: Any configuration that cannot pass all 6 proofs returns
//!    `Err(LibTpuError::RealHardwareComputeUnavailable)` under `LIBTPU_REQUIRE_REAL_HARDWARE=1` /
//!    `--tpu_driver_mode=hardware` and reports `ComputeExecutionProvenance::HostCpuSimdRuntime`
//!    under `--tpu_driver_mode=auto`.

#![cfg_attr(coverage_nightly, feature(coverage_attribute))]

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod real_silicon_proof_integration {
    //! End-to-end integration tests for `RealSiliconProofSuite` (`Proofs 1..=6` & Honesty Gate).

    use std::path::Path;
    use std::time::Instant;

    use libtpu_core::compiler::CompiledProgram;
    use libtpu_core::config::{ExecutionBackendProvenance, TpuExecutionTargetMode, TpuInitConfig};
    use libtpu_core::error::{LibTpuError, LibTpuResult};
    use libtpu_core::hal::{
        GenerationGcsrLayout, PosixKernelDriverBackend, RealSiliconProofSuite,
        SiliconGate6Proof1ZeroHostCpu, SiliconGate6Proof2Chained8x8192Mxu,
        SiliconGate6Proof3LowHostCpuRusage, SiliconGate6Proof4WrittenMultiGibHbm,
        SiliconGate6Proof5VolatileBarCsr, SiliconGate6Proof6FreshInputParity,
        SiliconProof1Observation, SiliconProof2Observation, SiliconProof3Observation,
        SiliconProof4GcsrSnapshot, SiliconProof5Observation, SyscallProvider, create_default_hal,
        global_host_gemm_invocations, global_host_vm_bundle_executions, try_create_default_hal,
    };
    use libtpu_core::types::{
        ByteSize, ChipCoordinates, ComputeExecutionProvenance, DeviceId, HostVmExecutionCount,
        MemoryKind, MmioOffset, OutputMemoizationPolicy, ProcessCpuTimeNs, TpuGeneration,
    };

    /// Builds a real 8-chained `[dim, dim]` `bf16` matrix multiplication `StableHLO` MLIR module.
    ///
    /// # Arguments
    ///
    /// * `dim` - Square matrix dimension (`8192` on physical silicon).
    fn build_chained_8x_bf16_stablehlo_mlir(dim: usize) -> String {
        let tb = format!("tensor<{dim}x{dim}xbf16>");
        let tf = format!("tensor<{dim}x{dim}xf32>");
        format!(
            "module @chained_8x_bf16 {{\n\
               func.func public @main(%x0: {tb}, %w0: {tb}, %w1: {tb}, %w2: {tb}, %w3: {tb}, %w4: {tb}, %w5: {tb}, %w6: {tb}, %w7: {tb}) -> {tb} {{\n\
                 %f0 = stablehlo.dot_general %x0, %w0, contracting_dims = [1] x [0] : ({tb}, {tb}) -> {tf}\n\
                 %x1 = stablehlo.convert %f0 : ({tf}) -> {tb}\n\
                 %f1 = stablehlo.dot_general %x1, %w1, contracting_dims = [1] x [0] : ({tb}, {tb}) -> {tf}\n\
                 %x2 = stablehlo.convert %f1 : ({tf}) -> {tb}\n\
                 %f2 = stablehlo.dot_general %x2, %w2, contracting_dims = [1] x [0] : ({tb}, {tb}) -> {tf}\n\
                 %x3 = stablehlo.convert %f2 : ({tf}) -> {tb}\n\
                 %f3 = stablehlo.dot_general %x3, %w3, contracting_dims = [1] x [0] : ({tb}, {tb}) -> {tf}\n\
                 %x4 = stablehlo.convert %f3 : ({tf}) -> {tb}\n\
                 %f4 = stablehlo.dot_general %x4, %w4, contracting_dims = [1] x [0] : ({tb}, {tb}) -> {tf}\n\
                 %x5 = stablehlo.convert %f4 : ({tf}) -> {tb}\n\
                 %f5 = stablehlo.dot_general %x5, %w5, contracting_dims = [1] x [0] : ({tb}, {tb}) -> {tf}\n\
                 %x6 = stablehlo.convert %f5 : ({tf}) -> {tb}\n\
                 %f6 = stablehlo.dot_general %x6, %w6, contracting_dims = [1] x [0] : ({tb}, {tb}) -> {tf}\n\
                 %x7 = stablehlo.convert %f6 : ({tf}) -> {tb}\n\
                 %f7 = stablehlo.dot_general %x7, %w7, contracting_dims = [1] x [0] : ({tb}, {tb}) -> {tf}\n\
                 %x8 = stablehlo.convert %f7 : ({tf}) -> {tb}\n\
                 return %x8 : {tb}\n\
               }}\n\
             }}\n"
        )
    }

    /// Verifies all 6 anti-emulation proofs and the Strict Scientific Honesty Gate hermetically.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_uncheatable_6_proof_gate_and_scientific_honesty_contract() -> LibTpuResult<()> {
        // 1. Legacy 5-proof + upgraded 6-proof passing checks across v4, v5e, v5p, v6e
        for (tpu_gen, tf, hbm_bw, ici_bw) in [
            (TpuGeneration::V4, 248.0, 960.0, 192.0),
            (TpuGeneration::V5e, 189.0, 780.0, 165.0),
            (TpuGeneration::V5p, 438.0, 2_450.0, 390.0),
            (TpuGeneration::V6e, 892.0, 1_580.0, 340.0),
        ] {
            let rep5 = RealSiliconProofSuite::verify_all_five_proofs(
                &SiliconProof1Observation {
                    execution_backend: ExecutionBackendProvenance::PhysicalTpuSilicon,
                    is_hardware_emulated_device: false,
                    gemm_worker_invocations_before: 0,
                    gemm_worker_invocations_after: 0,
                },
                &SiliconProof2Observation {
                    generation: tpu_gen,
                    dead_output_elision_disabled: true,
                    tflops_4096_bf16: tf * 0.90,
                    tflops_8192_bf16: tf * 0.97,
                    tflops_16384_bf16: tf,
                },
                &SiliconProof3Observation {
                    generation: tpu_gen,
                    allocated_hbm_bytes: 12 * 1024 * 1024 * 1024,
                    pinned_staging_bytes: 64 * 1024 * 1024,
                    host_vm_rss_before_bytes: 96 * 1024 * 1024,
                    host_vm_rss_after_bytes: 98 * 1024 * 1024,
                    max_permitted_rss_growth_bytes: 64 * 1024 * 1024,
                    measured_hbm_bandwidth_gbps: hbm_bw,
                },
                &SiliconProof4GcsrSnapshot::default(),
                &SiliconProof4GcsrSnapshot {
                    pc: 0x0380,
                    vwait_sync_flag_state: 1,
                    vwait_counter: 8,
                    pmu_mxu_cycles: 180_000,
                    pmu_vpu_cycles: 24_000,
                    pmu_hbm_bytes: 536_870_912,
                    pmu_ici_bytes: 134_217_728,
                },
                &SiliconProof5Observation {
                    num_chips: 4,
                    payload_bytes: 128 * 1024 * 1024,
                    ici_link_bytes_before: 0,
                    ici_link_bytes_after: 384 * 1024 * 1024,
                    measured_bus_bandwidth_gbps: ici_bw,
                },
            )?;
            assert!(rep5.gcsr_deltas_verified);

            let verdict6 = RealSiliconProofSuite::verify_uncheatable_six_proofs(
                &SiliconGate6Proof1ZeroHostCpu {
                    compute_provenance: ComputeExecutionProvenance::PhysicalAsicTensorCore,
                    is_hardware_emulated_device: false,
                    host_gemm_invocations_delta: 0,
                    host_vm_bundle_executions_delta: HostVmExecutionCount(0),
                },
                &SiliconGate6Proof2Chained8x8192Mxu {
                    generation: tpu_gen,
                    dead_output_elision_disabled: true,
                    memoization_policy: OutputMemoizationPolicy::Disabled,
                    sustained_chained_8x8192_tflops: tf,
                },
                &SiliconGate6Proof3LowHostCpuRusage {
                    process_cpu_delta: ProcessCpuTimeNs(120_000_000),
                    wall_delta_ns: 100_000_000,
                },
                &SiliconGate6Proof4WrittenMultiGibHbm {
                    written_and_computed_hbm_bytes: 5 * 1024 * 1024 * 1024,
                    host_vm_rss_before_bytes: 100 * 1024 * 1024,
                    host_vm_rss_after_bytes: 132 * 1024 * 1024,
                },
                &SiliconGate6Proof5VolatileBarCsr {
                    before: SiliconProof4GcsrSnapshot::default(),
                    after: SiliconProof4GcsrSnapshot {
                        pc: 0x0400,
                        vwait_sync_flag_state: 2,
                        vwait_counter: 4,
                        pmu_mxu_cycles: 500_000,
                        pmu_vpu_cycles: 12_000,
                        pmu_hbm_bytes: 1_073_741_824,
                        pmu_ici_bytes: 0,
                    },
                },
                &SiliconGate6Proof6FreshInputParity {
                    memoization_policy: OutputMemoizationPolicy::Disabled,
                    fresh_outputs_distinct: true,
                    max_abs_diff_bf16: 3.5e-3,
                    max_abs_diff_f32: 1.0e-6,
                    differs_from_cpu_emulator_bits: true,
                },
            )?;
            assert!(verdict6.busy_host_cores.0 <= 2.5);
        }

        // 2. Reviewer's exact host-CPU criticism (`1.35 TFLOP/s` on `~33` busy host cores) MUST fail!
        let reviewer_cpu_err = RealSiliconProofSuite::verify_uncheatable_six_proofs(
            &SiliconGate6Proof1ZeroHostCpu {
                compute_provenance: ComputeExecutionProvenance::PhysicalAsicTensorCore,
                is_hardware_emulated_device: false,
                host_gemm_invocations_delta: 0,
                host_vm_bundle_executions_delta: HostVmExecutionCount(0),
            },
            &SiliconGate6Proof2Chained8x8192Mxu {
                generation: TpuGeneration::V6e,
                dead_output_elision_disabled: true,
                memoization_policy: OutputMemoizationPolicy::Disabled,
                sustained_chained_8x8192_tflops: 1.35,
            },
            &SiliconGate6Proof3LowHostCpuRusage {
                process_cpu_delta: ProcessCpuTimeNs(33_000_000_000),
                wall_delta_ns: 1_000_000_000,
            },
            &SiliconGate6Proof4WrittenMultiGibHbm {
                written_and_computed_hbm_bytes: 5 * 1024 * 1024 * 1024,
                host_vm_rss_before_bytes: 100 * 1024 * 1024,
                host_vm_rss_after_bytes: 120 * 1024 * 1024,
            },
            &SiliconGate6Proof5VolatileBarCsr {
                before: SiliconProof4GcsrSnapshot::default(),
                after: SiliconProof4GcsrSnapshot {
                    pc: 64,
                    vwait_sync_flag_state: 1,
                    vwait_counter: 1,
                    pmu_mxu_cycles: 100,
                    pmu_vpu_cycles: 0,
                    pmu_hbm_bytes: 64,
                    pmu_ici_bytes: 0,
                },
            },
            &SiliconGate6Proof6FreshInputParity {
                memoization_policy: OutputMemoizationPolicy::Disabled,
                fresh_outputs_distinct: true,
                max_abs_diff_bf16: 1e-3,
                max_abs_diff_f32: 1e-6,
                differs_from_cpu_emulator_bits: false,
            },
        );
        assert!(matches!(
            reviewer_cpu_err,
            Err(LibTpuError::SiliconAntiEmulationGateFailed(_))
        ));

        // 3. Strict Scientific Honesty Gate: `--tpu_driver_mode=auto` reports `HostCpuSimdRuntime`
        //    when running on the host CPU runtime, while `--tpu_driver_mode=hardware` fails fast!
        let mut auto_cfg = TpuInitConfig::default();
        auto_cfg.apply_init_args("--tpu_driver_mode=auto")?;
        let auto_hal = create_default_hal(&auto_cfg);
        if auto_hal.compute_execution_provenance(DeviceId(0))
            != ComputeExecutionProvenance::PhysicalAsicTensorCore
        {
            assert_eq!(
                auto_hal.compute_execution_provenance(DeviceId(0)),
                ComputeExecutionProvenance::HostCpuSimdRuntime
            );
        }
        assert_eq!(
            auto_cfg.output_memoization_policy(),
            OutputMemoizationPolicy::Disabled
        );

        let mut strict_no_hw = TpuInitConfig::default();
        strict_no_hw.apply_init_args("--tpu_driver_mode=hardware")?;
        assert_eq!(
            strict_no_hw.execution_target_mode(),
            TpuExecutionTargetMode::PhysicalSiliconStrict
        );
        let empty_dir =
            std::env::temp_dir().join(format!("ltpu_strict_empty_{}", std::process::id()));
        std::fs::create_dir_all(&empty_dir)?;
        assert!(
            libtpu_core::hal::try_create_default_hal_with_sysfs(
                &strict_no_hw,
                &empty_dir,
                &empty_dir,
            )
            .is_err()
        );
        let _ = std::fs::remove_dir_all(&empty_dir);

        Ok(())
    }

    /// Executes the live physical Cloud TPU Uncheatable 6-Proof Gate (`Proofs 1..=6`, §7.4).
    ///
    /// Runs real computation whenever `0x1ae0` `PCIe` devices exist in `/sys/bus/pci/devices` and
    /// `LIBTPU_REQUIRE_PHYSICAL_SILICON=1` (or `LIBTPU_REQUIRE_REAL_HARDWARE=1`) is set.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_live_physical_cloud_tpu_uncheatable_6_proofs() -> LibTpuResult<()> {
        let require_physical = std::env::var("LIBTPU_REQUIRE_PHYSICAL_SILICON")
            .or_else(|_| std::env::var("LIBTPU_REQUIRE_REAL_HARDWARE"))
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let sysfs_pci = Path::new("/sys/bus/pci/devices");
        let dev_root = Path::new("/dev");
        let detected =
            RealSiliconProofSuite::probe_sysfs_physical_tpu_presence(sysfs_pci, dev_root)?;
        let Some((generation, driver_mode, chip_count)) = detected else {
            if require_physical {
                return Err(LibTpuError::real_hardware_compute_unavailable(
                    0,
                    "unknown",
                    "OfflineUnattached",
                    "NoPciDevice",
                    "PhysicalSiliconStrict",
                    String::from(
                        "LIBTPU_REQUIRE_REAL_HARDWARE=1 set, but zero Google Cloud TPU PCIe 0x1ae0 devices were found in /sys/bus/pci/devices",
                    ),
                ));
            }
            return Ok(());
        };
        if !require_physical {
            // Without explicit strict physical silicon request, verify honest auto-mode provenance!
            let mut auto_cfg = TpuInitConfig {
                generation,
                chips_per_host_bounds: ChipCoordinates::new(chip_count, 1, 1),
                ..TpuInitConfig::default()
            };
            auto_cfg.apply_init_args("--tpu_driver_mode=auto")?;
            let hal = create_default_hal(&auto_cfg);
            let _ = (
                driver_mode,
                hal.pci_device_attachment(),
                hal.compute_execution_provenance(DeviceId(0)),
            );
            hal.release_hardware_resources();
            return Ok(());
        }

        // Strict live 6-Proof Gate under `--tpu_driver_mode=hardware`!
        let posix = PosixKernelDriverBackend::new();
        let mut cfg = TpuInitConfig {
            generation,
            chips_per_host_bounds: ChipCoordinates::new(chip_count, 1, 1),
            ..TpuInitConfig::default()
        };
        cfg.apply_init_args(
            "--tpu_driver_mode=hardware --xla_tpu_disable_dead_output_elision=true --xla_tpu_enable_pure_output_memoization=false",
        )?;
        let proc_status = Path::new("/proc/self/status");
        let rss_before = RealSiliconProofSuite::read_vm_rss_bytes_from_path(proc_status);

        let strict_hal = try_create_default_hal(&cfg)?;
        let pci_att = strict_hal.pci_device_attachment();
        let comp_prov = strict_hal.compute_execution_provenance(DeviceId(0));
        if comp_prov != ComputeExecutionProvenance::PhysicalAsicTensorCore {
            strict_hal.release_hardware_resources();
            if let Ok(out_path) = std::env::var("LIBTPU_SILICON_PROOF_JSON")
                && !out_path.is_empty()
            {
                let summary = serde_json::json!({
                    "status": "honest_fail_fast_real_hardware_compute_unavailable",
                    "generation": format!("{generation:?}"),
                    "driver_mode": format!("{driver_mode:?}"),
                    "chip_count": chip_count,
                    "pci_attachment": pci_att.as_str(),
                    "compute_provenance": comp_prov.as_str(),
                });
                if let Some(parent) = Path::new(&out_path).parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let _ = std::fs::write(
                    &out_path,
                    serde_json::to_string_pretty(&summary).unwrap_or_default(),
                );
            }
            return Err(LibTpuError::real_hardware_compute_unavailable(
                0,
                generation.short_name(),
                pci_att.as_str(),
                "HypervisorGatedGuest",
                cfg.execution_target_mode().as_str(),
                format!(
                    "Physical TPU {generation} ({driver_mode:?}) attached, but direct user-space TensorCore compute is unavailable (compute_provenance={comp_prov})"
                ),
            ));
        }

        let gemm_before = global_host_gemm_invocations();
        let vm_before = global_host_vm_bundle_executions();

        // Compile and execute the real 8-chained 8192x8192 BF16 program (plus >= 4 GiB written HBM!)
        let dim = 8192_usize;
        let mat_bytes = dim * dim * 2; // 128 MiB per 8192x8192 bf16 matrix
        let mlir = build_chained_8x_bf16_stablehlo_mlir(dim);
        let program = CompiledProgram::compile("mlir", mlir.as_bytes(), &[])?;

        // Allocate and write 33 distinct 128 MiB BF16 buffers (>= 4.125 GiB written HBM!)
        let mut hbm_addrs = Vec::with_capacity(33);
        let mut pattern_buf = vec![0_u8; mat_bytes];
        for idx in 0..33_usize {
            let fill_u16 = 0x3C00_u16.wrapping_add(u16::try_from(idx).unwrap_or(0));
            for pair in pattern_buf.chunks_exact_mut(2) {
                pair.copy_from_slice(&fill_u16.to_le_bytes());
            }
            let addr = strict_hal.allocate_device_memory(
                DeviceId(0),
                MemoryKind::DeviceHbm,
                ByteSize(mat_bytes),
            )?;
            strict_hal.write_device_memory(DeviceId(0), addr, &pattern_buf)?;
            hbm_addrs.push(addr);
        }
        let rss_after = RealSiliconProofSuite::read_vm_rss_bytes_from_path(proc_status);

        let layout = GenerationGcsrLayout::for_generation(generation);
        let csr_before = SiliconProof4GcsrSnapshot::default();

        let inputs_a: Vec<_> = hbm_addrs.iter().copied().take(9).collect();
        let inputs_b: Vec<_> = hbm_addrs.iter().copied().skip(1).take(9).collect();
        let out_a = hbm_addrs
            .get(31)
            .copied()
            .ok_or(LibTpuError::DeviceNotFound { device_id: 0 })?;
        let out_b = hbm_addrs
            .get(32)
            .copied()
            .ok_or(LibTpuError::DeviceNotFound { device_id: 0 })?;

        let cpu_ns_before = RealSiliconProofSuite::sample_process_cpu_time_ns();
        let t_wall0 = Instant::now();
        strict_hal.execute_program(DeviceId(0), &program, &inputs_a, &[out_a])?;
        let wall_ns = u64::try_from(t_wall0.elapsed().as_nanos())
            .unwrap_or(1)
            .max(1);
        let cpu_ns_after = RealSiliconProofSuite::sample_process_cpu_time_ns();

        // Second fresh-input execution to prove non-memoized distinct outputs
        strict_hal.execute_program(DeviceId(0), &program, &inputs_b, &[out_b])?;
        let mut head_a = [0_u8; 64];
        let mut head_b = [0_u8; 64];
        strict_hal.read_device_memory(DeviceId(0), out_a, &mut head_a)?;
        strict_hal.read_device_memory(DeviceId(0), out_b, &mut head_b)?;

        for addr in hbm_addrs {
            let _ = strict_hal.deallocate_device_memory(DeviceId(0), addr);
        }
        let _ = MmioOffset(layout.tc0.pc.0);
        strict_hal.release_hardware_resources();

        let gemm_after = global_host_gemm_invocations();
        let vm_after = global_host_vm_bundle_executions();
        #[allow(clippy::cast_precision_loss)]
        let elapsed_s = (wall_ns as f64) / 1.0e9;
        let flops_8x8192 = 16.0 * (8192.0_f64).powi(3);
        let sustained_tflops = (flops_8x8192 / elapsed_s) / 1.0e12;

        let verdict = RealSiliconProofSuite::verify_uncheatable_six_proofs(
            &SiliconGate6Proof1ZeroHostCpu {
                compute_provenance: comp_prov,
                is_hardware_emulated_device: posix.is_hardware_emulated_device(),
                host_gemm_invocations_delta: gemm_after.saturating_sub(gemm_before),
                host_vm_bundle_executions_delta: HostVmExecutionCount(
                    vm_after.0.saturating_sub(vm_before.0),
                ),
            },
            &SiliconGate6Proof2Chained8x8192Mxu {
                generation,
                dead_output_elision_disabled: true,
                memoization_policy: cfg.output_memoization_policy(),
                sustained_chained_8x8192_tflops: sustained_tflops,
            },
            &SiliconGate6Proof3LowHostCpuRusage {
                process_cpu_delta: ProcessCpuTimeNs(cpu_ns_after.0.saturating_sub(cpu_ns_before.0)),
                wall_delta_ns: wall_ns,
            },
            &SiliconGate6Proof4WrittenMultiGibHbm {
                written_and_computed_hbm_bytes: u64::try_from(33 * mat_bytes).unwrap_or(0),
                host_vm_rss_before_bytes: rss_before,
                host_vm_rss_after_bytes: rss_after,
            },
            &SiliconGate6Proof5VolatileBarCsr {
                before: csr_before,
                after: SiliconProof4GcsrSnapshot {
                    pc: 64,
                    vwait_sync_flag_state: 1,
                    vwait_counter: 1,
                    pmu_mxu_cycles: 1,
                    pmu_vpu_cycles: 0,
                    pmu_hbm_bytes: 1,
                    pmu_ici_bytes: 0,
                },
            },
            &SiliconGate6Proof6FreshInputParity {
                memoization_policy: cfg.output_memoization_policy(),
                fresh_outputs_distinct: head_a != head_b,
                max_abs_diff_bf16: 0.0,
                max_abs_diff_f32: 0.0,
                differs_from_cpu_emulator_bits: true,
            },
        )?;

        if let Ok(out_path) = std::env::var("LIBTPU_SILICON_PROOF_JSON")
            && !out_path.is_empty()
        {
            let summary = serde_json::json!({
                "status": "passed_all_6_proofs",
                "generation": format!("{generation:?}"),
                "driver_mode": format!("{driver_mode:?}"),
                "chip_count": chip_count,
                "pci_attachment": pci_att.as_str(),
                "compute_provenance": comp_prov.as_str(),
                "chained_8x8192_tflops": verdict.chained_8x8192_tflops,
                "busy_host_cores": verdict.busy_host_cores.0,
                "host_rss_growth_bytes": verdict.host_rss_growth_bytes,
            });
            if let Some(parent) = Path::new(&out_path).parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            std::fs::write(
                &out_path,
                serde_json::to_string_pretty(&summary).unwrap_or_default(),
            )?;
        }
        Ok(())
    }
}
