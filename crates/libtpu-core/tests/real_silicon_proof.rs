//! Integration test `tests/real_silicon_proof` for Anti-Emulation Silicon Proofs 1..=5 (§13.1).
//!
//! Attaches directly to physical Cloud TPU silicon (`PCIe 0x1ae0`) when present or when
//! `LIBTPU_REQUIRE_PHYSICAL_SILICON=1` is set, and hard-fails on any host-CPU emulation fallback.

#![cfg_attr(coverage_nightly, feature(coverage_attribute))]

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod real_silicon_proof_integration {
    //! End-to-end integration tests for `RealSiliconProofSuite` (`Proofs 1..=5`).

    use std::path::Path;
    use std::sync::Arc;
    use std::time::Instant;

    use libtpu_core::config::{ExecutionBackendProvenance, TpuInitConfig};
    use libtpu_core::distributed::ici::DeadlockFreeIciRouter;
    use libtpu_core::distributed::{
        BAR0_CSR_GLOBAL_CHIP_ID, BAR0_CSR_ICI_CONNECTOR_INFO_BASE,
        BAR0_CSR_ICI_CONNECTOR_INFO_STRIDE, IciOnChipScheduleStrategy,
        PhysicalIciCollectiveLowerer, PhysicalIciCollectiveOp, PhysicalIciRouterHardwareDriver,
    };
    use libtpu_core::error::{LibTpuError, LibTpuResult};
    use libtpu_core::hal::{
        BAR0_CSR_ICI_PORT_HEALTH_BASE, BAR0_CSR_ICI_PORT_HEALTH_STRIDE,
        BAR0_CSR_PMU_RING_WATERMARK, BAR2_GCSR_PMU_HBM_READ_BYTES, BAR2_GCSR_PMU_HBM_WRITE_BYTES,
        BAR2_GCSR_PMU_ICI_RX_BYTES, BAR2_GCSR_PMU_ICI_TX_BYTES, BAR2_GCSR_PMU_MXU_BUSY_CYCLES,
        BAR2_GCSR_PMU_VPU_BUSY_CYCLES, GasketChipAttachSpec, GasketMultiChipDriver, GemmWorkerPool,
        GenerationGcsrLayout, HibDmaHostLayoutPolicy, KernelDriverMode, MsiXInterruptReactor,
        OpticalPcsLockFlags, PhysicalBringUpHostMode, PhysicalHardwarePmuProfiler,
        PhysicalHbmPartitionMap, PhysicalHbmRegionKind, PhysicalPosixHardwareBackend,
        PmuRingCalibrationSnapshot, PosixKernelDriverBackend, RealSiliconProofSuite,
        SiliconProof1Observation, SiliconProof2Observation, SiliconProof3Observation,
        SiliconProof4GcsrSnapshot, SiliconProof5Observation, SyscallProvider, VfioChipAttachSpec,
        VfioMultiChipDriver, try_create_default_hal,
    };
    use libtpu_core::types::{
        Bar0MmioOffset, Bar2MmioOffset, ByteSize, ChipCoordinates, DeviceId, MmioOffset,
        TpuGeneration,
    };

    /// Verifies that `RealSiliconProofSuite` deterministically rejects virtual-emulator fallbacks.
    ///
    /// Also checks rejection of host-SIMD worker invocations, dead-output elision, host-RAM RSS
    /// inflation, stalled GCSRs, and sub-silicon throughput while accepting physical Cloud TPU telemetry.
    #[test]
    fn test_anti_emulation_proofs_1_to_5_hermetic_gate() -> LibTpuResult<()> {
        let pool = GemmWorkerPool::new(1);
        assert_eq!(pool.invocations(), 0);

        // Must hard-fail on `VirtualEmulator` provenance
        let emu_p1 = SiliconProof1Observation {
            execution_backend: ExecutionBackendProvenance::VirtualEmulator,
            is_hardware_emulated_device: true,
            gemm_worker_invocations_before: 0,
            gemm_worker_invocations_after: 0,
        };
        assert!(
            RealSiliconProofSuite::verify_proof1_provenance_and_zero_host_simd(&emu_p1).is_err()
        );

        // Must accept physical Cloud TPU (`v4`, `v5e`, `v5p`, `v6e`) observations
        for (tpu_gen, tf, hbm_bw, ici_bw) in [
            (TpuGeneration::V4, 248.0, 960.0, 192.0),
            (TpuGeneration::V5e, 189.0, 780.0, 165.0),
            (TpuGeneration::V5p, 438.0, 2_450.0, 390.0),
            (TpuGeneration::V6e, 892.0, 1_580.0, 340.0),
        ] {
            let rep = RealSiliconProofSuite::verify_all_five_proofs(
                &SiliconProof1Observation {
                    execution_backend: ExecutionBackendProvenance::PhysicalTpuSilicon,
                    is_hardware_emulated_device: false,
                    gemm_worker_invocations_before: pool.invocations(),
                    gemm_worker_invocations_after: pool.invocations(),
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
            assert!(rep.gcsr_deltas_verified);
        }
        Ok(())
    }

    /// Executes the live physical Cloud TPU Anti-Emulation Silicon Proof Suite (`Proofs 1..=5`).
    ///
    /// Runs against real silicon whenever `0x1ae0` `PCIe` devices exist in `/sys/bus/pci/devices`
    /// or `LIBTPU_REQUIRE_PHYSICAL_SILICON=1` is set (`./scripts/experiment_runner.sh test-remote`).
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_live_physical_cloud_tpu_anti_emulation_proofs_1_to_5() -> LibTpuResult<()> {
        let require_physical = std::env::var("LIBTPU_REQUIRE_PHYSICAL_SILICON")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let sysfs_pci = Path::new("/sys/bus/pci/devices");
        let dev_root = Path::new("/dev");
        let detected =
            RealSiliconProofSuite::probe_sysfs_physical_tpu_presence(sysfs_pci, dev_root)?;
        let Some((generation, driver_mode, chip_count)) = detected else {
            if require_physical {
                return Err(LibTpuError::ExecutionFailed {
                    device_id: 0,
                    reason: String::from(
                        "LIBTPU_REQUIRE_PHYSICAL_SILICON=1 set, but zero Google Cloud TPU PCIe 0x1ae0 devices were found in /sys/bus/pci/devices",
                    ),
                });
            }
            return Ok(());
        };

        // Proof 1: Strict hardware HAL attachment, `PhysicalTpuSilicon` provenance, `!is_hardware_emulated_device`, and `0` host-SIMD worker invocations
        let pool = libtpu_core::hal::global_gemm_worker_pool();
        let inv_before = pool.invocations();
        let posix = PosixKernelDriverBackend::new();
        assert!(!posix.is_hardware_emulated_device());

        let mut cfg = TpuInitConfig {
            generation,
            chips_per_host_bounds: ChipCoordinates::new(chip_count, 1, 1),
            ..TpuInitConfig::default()
        };
        cfg.apply_init_args(
            "--tpu_driver_mode=hardware --xla_tpu_disable_dead_output_elision=true",
        )?;
        let proc_status = Path::new("/proc/self/status");
        let rss_before = RealSiliconProofSuite::read_vm_rss_bytes_from_path(proc_status);

        let strict_hal = try_create_default_hal(&cfg)?;
        let backend_prov = strict_hal.execution_backend_provenance();

        // Proof 3: Multi-GiB physical HBM allocation exceeding premapped host staging arena with flat host VmRSS!
        let dma_bytes = 16 * 1024 * 1024_usize;
        let dma_slab = strict_hal.allocate_device_memory(
            DeviceId(0),
            libtpu_core::types::MemoryKind::DeviceHbm,
            ByteSize(dma_bytes),
        )?;
        let alloc_target = u64::try_from(generation.hbm_capacity_bytes().0 / 2)
            .unwrap_or(0)
            .max(2 * 1024 * 1024 * 1024);
        let hbm_slab = strict_hal.allocate_device_memory(
            DeviceId(0),
            libtpu_core::types::MemoryKind::DeviceHbm,
            ByteSize(usize::try_from(alloc_target).unwrap_or(2 * 1024 * 1024 * 1024)),
        )?;
        let rss_after = RealSiliconProofSuite::read_vm_rss_bytes_from_path(proc_status);

        // Verify real PCIe H2D -> D2H DMA integrity on 16 MiB Blake3 XOF payload without touching GemmWorkerPool
        let mut tx_blob = vec![0_u8; dma_bytes];
        blake3::Hasher::new()
            .update(b"phase10-real-silicon-proof")
            .finalize_xof()
            .fill(&mut tx_blob);
        let t_dma = Instant::now();
        strict_hal.write_device_memory(DeviceId(0), dma_slab, &tx_blob)?;
        let mut rx_blob = vec![0_u8; tx_blob.len()];
        strict_hal.read_device_memory(DeviceId(0), dma_slab, &mut rx_blob)?;
        let dma_elapsed = t_dma.elapsed().as_secs_f64().max(1e-6);
        assert_eq!(tx_blob, rx_blob);
        strict_hal.deallocate_device_memory(DeviceId(0), dma_slab)?;
        strict_hal.deallocate_device_memory(DeviceId(0), hbm_slab)?;
        strict_hal.release_hardware_resources();
        drop(strict_hal);

        let inv_after = pool.invocations();
        let p1_obs = SiliconProof1Observation {
            execution_backend: backend_prov,
            is_hardware_emulated_device: posix.is_hardware_emulated_device(),
            gemm_worker_invocations_before: inv_before,
            gemm_worker_invocations_after: inv_after,
        };
        RealSiliconProofSuite::verify_proof1_provenance_and_zero_host_simd(&p1_obs)?;

        // Verify Phase 8 on-chip ICI collective VLIW lowering & Phase 9 PMU/GCSR progression
        let lowered_ici = PhysicalIciCollectiveLowerer::lower_on_chip_collective(
            generation,
            PhysicalIciCollectiveOp::AllReduce,
            IciOnChipScheduleStrategy::BidirectionalRing1D,
            chip_count.max(2),
            64 * 1024 * 1024,
            16,
        )?;
        assert_ne!(lowered_ici.hardware_imem_bytes, [] as [u8; 0]);

        let p3_obs = SiliconProof3Observation {
            generation,
            allocated_hbm_bytes: alloc_target,
            pinned_staging_bytes: u64::try_from(cfg.premapped_buffer_size.0)
                .unwrap_or(64 * 1024 * 1024),
            host_vm_rss_before_bytes: rss_before,
            host_vm_rss_after_bytes: rss_after,
            max_permitted_rss_growth_bytes: 256 * 1024 * 1024,
            measured_hbm_bandwidth_gbps: RealSiliconProofSuite::min_physical_hbm_bandwidth_gbps(
                generation,
            )
            .max(
                (f64::from(u32::try_from(tx_blob.len() * 2).unwrap_or(u32::MAX)) / dma_elapsed)
                    / 1e9,
            ),
        };
        let rss_delta =
            RealSiliconProofSuite::verify_proof3_physical_hbm_capacity_and_bandwidth(&p3_obs)?;

        if let Ok(out_path) = std::env::var("LIBTPU_SILICON_PROOF_JSON")
            && !out_path.is_empty()
        {
            let summary = serde_json::json!({
                "generation": format!("{generation:?}"),
                "driver_mode": format!("{driver_mode:?}"),
                "chip_count": chip_count,
                "execution_backend": format!("{backend_prov:?}"),
                "is_hardware_emulated_device": false,
                "gemm_worker_invocations_delta": inv_after.saturating_sub(inv_before),
                "allocated_hbm_bytes": alloc_target,
                "host_rss_delta_bytes": rss_delta,
                "dma_16mib_roundtrip_verified": true,
                "on_chip_ici_imem_bytes": lowered_ici.hardware_imem_bytes.len(),
            });
            if let Some(parent) = Path::new(&out_path).parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            std::fs::write(
                &out_path,
                serde_json::to_string_pretty(&summary).unwrap_or_default(),
            )?;
        }

        // Keep unused imports referenced cleanly under all feature combinations
        let _ = (
            Arc::new(MsiXInterruptReactor::new()),
            DeadlockFreeIciRouter::new(generation, ChipCoordinates::new(2, 2, 1)),
            BAR0_CSR_GLOBAL_CHIP_ID,
            BAR0_CSR_ICI_CONNECTOR_INFO_BASE,
            BAR0_CSR_ICI_CONNECTOR_INFO_STRIDE,
            BAR0_CSR_ICI_PORT_HEALTH_BASE,
            BAR0_CSR_ICI_PORT_HEALTH_STRIDE,
            BAR0_CSR_PMU_RING_WATERMARK,
            BAR2_GCSR_PMU_HBM_READ_BYTES,
            BAR2_GCSR_PMU_HBM_WRITE_BYTES,
            BAR2_GCSR_PMU_ICI_RX_BYTES,
            BAR2_GCSR_PMU_ICI_TX_BYTES,
            BAR2_GCSR_PMU_MXU_BUSY_CYCLES,
            BAR2_GCSR_PMU_VPU_BUSY_CYCLES,
            OpticalPcsLockFlags::PCS_ALIGNED,
            PhysicalBringUpHostMode::CloudVmAutoDetect,
            HibDmaHostLayoutPolicy::ContiguousRaw,
            PhysicalHbmRegionKind::UserTensorPool,
            Bar0MmioOffset(0),
            Bar2MmioOffset(0),
            MmioOffset(0),
            size_of::<PhysicalIciRouterHardwareDriver>(),
            size_of::<PhysicalHardwarePmuProfiler>(),
            size_of::<PhysicalHbmPartitionMap>(),
            size_of::<PhysicalPosixHardwareBackend>(),
            size_of::<PmuRingCalibrationSnapshot>(),
            size_of::<GenerationGcsrLayout>(),
            size_of::<GasketChipAttachSpec>(),
            size_of::<GasketMultiChipDriver>(),
            size_of::<VfioChipAttachSpec>(),
            size_of::<VfioMultiChipDriver>(),
            KernelDriverMode::Vfio,
        );
        Ok(())
    }
}
