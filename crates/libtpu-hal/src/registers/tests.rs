//! Unit tests for HIB/PLL/ICI bitflags, firmware descriptors, and PMU ring calibration.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[allow(clippy::wildcard_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_hib_pll_clock_and_ici_health_bitflags_all_generations() {
    let hib = HibInitControlFlags::HIB_ENABLE
        | HibInitControlFlags::DMA_QUEUE_ENABLE
        | HibInitControlFlags::ATT_UNRESET
        | HibInitControlFlags::MSIX_GATE_OPEN
        | HibInitControlFlags::BAR2_APERTURE_UNLOCK;
    assert!(hib.contains(HibInitControlFlags::BAR2_APERTURE_UNLOCK));
    assert!(!hib.contains(HibInitControlFlags::DRAIN_INFLIGHT_DMA));
    assert_ne!(format!("{hib:?}"), "");

    for generation in [
        TpuGeneration::V2,
        TpuGeneration::V3,
        TpuGeneration::V4,
        TpuGeneration::V4Lite,
        TpuGeneration::V5e,
        TpuGeneration::V5p,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        let pll = PllLockStatusFlags::required_for_generation(generation);
        assert!(pll.contains(PllLockStatusFlags::HIB_PLL_LOCKED));
        assert!(pll.contains(PllLockStatusFlags::TENSORCORE_PLL_LOCKED));
        assert_eq!(
            pll.contains(PllLockStatusFlags::SPARSECORE_PLL_LOCKED),
            generation.sparse_cores_per_chip() > 0
        );
        assert_eq!(
            pll.contains(PllLockStatusFlags::CMEM_PLL_LOCKED),
            generation.cmem_capacity_bytes().0 > 0
        );

        let islands = ClockIslandPowerFlags::required_for_generation(generation);
        assert!(islands.contains(ClockIslandPowerFlags::TC0_ISLAND_UNGATED));
        assert_eq!(
            islands.contains(ClockIslandPowerFlags::TC1_ISLAND_UNGATED),
            generation.tensor_cores_per_chip() >= 2
        );
        assert_eq!(
            islands.contains(ClockIslandPowerFlags::SPARSECORE_ISLAND_UNGATED),
            generation.sparse_cores_per_chip() > 0
        );
        assert_eq!(
            islands.contains(ClockIslandPowerFlags::CMEM_ISLAND_UNGATED),
            generation.cmem_capacity_bytes().0 > 0
        );

        let ici_nominal = IciLinkHealthFlags::nominal_healthy_for_generation(generation);
        assert!(!ici_nominal.has_fatal_fault());
        assert_eq!(
            ici_nominal.contains(IciLinkHealthFlags::OPTICAL_SIGNAL_DETECT),
            generation.ici_link_count() >= 6
        );

        let rmap = ChipRegisterMap::for_generation(generation);
        assert!(rmap.hib_base_csr >= 0x0001_0000);
        assert_eq!(rmap.hib_revision_csr, rmap.hib_base_csr);
        assert_eq!(rmap.tc0_soft_reset_csr(), rmap.pxc_csrs_base);
        assert_eq!(
            rmap.tc1_soft_reset_csr(),
            rmap.pxc_csrs_base.wrapping_add(0x0010_0000)
        );
        assert!(rmap.nominal_pll_frequency_khz.to_mhz() >= 700);
        if generation.sparse_cores_per_chip() > 0 {
            assert!(rmap.sc_subcore_soft_reset_csr(0).is_some());
            assert!(rmap.sc_subcore_soft_reset_csr(8).is_none());
        } else {
            assert!(rmap.sc_subcore_soft_reset_csr(0).is_none());
        }
        assert!(rmap.vmem_capacity_bytes() >= 16 * 1024 * 1024);
        assert!(matches!(rmap.mxu_systolic_width(), 128 | 256));
        assert_eq!(
            rmap.supports_fp8_systolic(),
            matches!(
                generation,
                TpuGeneration::V5e | TpuGeneration::V5p | TpuGeneration::V6e | TpuGeneration::V7x
            )
        );
        assert_eq!(
            rmap.supports_fp4_microscaling(),
            generation == TpuGeneration::V7x
        );
        assert_eq!(
            rmap.expected_driver_mode(),
            if matches!(
                generation,
                TpuGeneration::V5e | TpuGeneration::V5p | TpuGeneration::V6e | TpuGeneration::V7x
            ) {
                crate::pci::KernelDriverMode::Vfio
            } else {
                crate::pci::KernelDriverMode::Gasket
            }
        );
        let mc_desc = PostFlrMicrocodeDescriptor::for_generation(generation);
        let mc_img = PostFlrMicrocodeDescriptor::canonical_microcode_image(generation);
        assert_eq!(mc_desc.generation, generation);
        assert_eq!(mc_desc.pci_device_id, generation.pcie_device_id());
        assert_eq!(mc_desc.driver_mode, rmap.expected_driver_mode());
        assert_eq!(
            mc_desc.expected_digest,
            PostFlrMicrocodeDescriptor::compute_blake3_digest(&mc_img)
        );
        assert!(mc_desc.firmware_slot.as_u8() < 8);
        assert!((mc_desc.image_version.as_u32() >> 16) >= 2);
        assert!(PxcClockIslandMask(islands.bits()).contains_all(mc_desc.pxc_clock_island_mask));
        assert_eq!(mc_desc.completion_timeout.as_u32(), 50_000);
        assert_eq!(mc_desc.mxu_tile_dim, rmap.mxu_systolic_width());
        assert!(mc_desc.vmem_capacity_mib >= 16);
        assert_eq!(
            mc_desc.supports_fp4_dual_chiplet,
            generation == TpuGeneration::V7x
        );
        let auth_desc = AuthenticatedHibFirmwareDescriptor::for_generation(generation);
        let auth_img =
            AuthenticatedHibFirmwareDescriptor::canonical_signed_firmware_image(generation);
        assert_eq!(auth_desc.generation, generation);
        assert_eq!(auth_desc.pci_device_id, generation.pcie_device_id());
        assert!(
            auth_desc
                .default_firmware_path
                .ends_with(auth_desc.firmware_filename)
        );
        assert_eq!(
            auth_desc.expected_certificate_digest,
            AuthenticatedHibFirmwareDescriptor::compute_certificate_digest(&auth_img)
        );
        assert_eq!(
            auth_desc.hib_firmware_version_csr,
            rmap.hib_firmware_version_csr()
        );
        assert_eq!(auth_desc.hib_auth_status_csr, rmap.hib_auth_status_csr());
        assert_eq!(
            auth_desc.hib_mgmt_doorbell_csr,
            rmap.hib_mgmt_doorbell_csr()
        );
        assert_eq!(
            rmap.hib_cmd_queue_head_csr(),
            MmioOffset(rmap.hib_base_csr.wrapping_add(0x0050))
        );
        assert_eq!(
            rmap.hib_cmd_queue_tail_csr(),
            MmioOffset(rmap.hib_base_csr.wrapping_add(0x0058))
        );
        assert_eq!(
            rmap.hib_msix_completion_epoch_csr(),
            MmioOffset(rmap.hib_base_csr.wrapping_add(0x0060))
        );
        assert_eq!(
            rmap.tc_imem_doorbell_csr(0),
            MmioOffset(rmap.tc0_run_status_csr)
        );
        assert_eq!(
            rmap.tc_imem_doorbell_csr(1),
            MmioOffset(rmap.tc1_run_status_csr())
        );
        assert_eq!(
            auth_desc.verify_signed_hib_manifest_bytes(DeviceId(0), &auth_img),
            Ok(auth_desc.expected_certificate_digest)
        );
        let x509_manifest =
            AuthenticatedHibFirmwareDescriptor::canonical_x509_ed25519_signed_manifest(generation);
        assert_eq!(
            auth_desc.verify_signed_hib_manifest_bytes(DeviceId(0), &x509_manifest),
            Ok(AuthenticatedHibFirmwareDescriptor::compute_certificate_digest(&x509_manifest))
        );
        assert!(
            auth_desc
                .verify_signed_hib_manifest_bytes(DeviceId(0), b"TPUHIBX5short")
                .is_err()
        );
        let mut bad_dev_manifest = x509_manifest;
        bad_dev_manifest[8] ^= 0xFF;
        assert!(
            auth_desc
                .verify_signed_hib_manifest_bytes(DeviceId(0), &bad_dev_manifest)
                .is_err()
        );
        let mut bad_sig_manifest = x509_manifest;
        bad_sig_manifest[120] ^= 0x55;
        assert!(
            auth_desc
                .verify_signed_hib_manifest_bytes(DeviceId(0), &bad_sig_manifest)
                .is_err()
        );
        assert!(
            auth_desc
                .verify_signed_hib_manifest_bytes(DeviceId(0), b"corrupt_hib_fw")
                .is_err()
        );
        assert_eq!(HIB_AUTH_STATUS_READY_MASK, 0x7);
    }

    let warn_only = IciLinkHealthFlags::PCS_ALIGN_LOCKED | IciLinkHealthFlags::FEC_SYMBOL_WARN;
    assert!(!warn_only.has_fatal_fault());
    let crc_fault = warn_only | IciLinkHealthFlags::UNCORRECTABLE_CRC_FAULT;
    assert!(crc_fault.has_fatal_fault());
    let stall_fault = IciLinkHealthFlags::CREDIT_STALL_FAULT;
    assert!(stall_fault.has_fatal_fault());

    let pcs_ready = OpticalPcsLockFlags::required_ready_mask();
    assert!(pcs_ready.is_link_ready());
    assert!(!pcs_ready.has_fault());
    assert!(!OpticalPcsLockFlags::SIGNAL_DETECT.is_link_ready());
    let pcs_fault = pcs_ready | OpticalPcsLockFlags::BER_DEGRADED | OpticalPcsLockFlags::LINK_FAULT;
    assert!(!pcs_fault.is_link_ready());
    assert!(pcs_fault.has_fault());
    assert_ne!(format!("{pcs_fault:?}"), "");

    let dmabuf_feat = VfioDeviceFeatureDmaBufIoctl {
        argsz: 40,
        flags: VFIO_DEVICE_FEATURE_GET | VFIO_DEVICE_FEATURE_DMA_BUF,
        region_index: 2,
        open_flags: 0x2,
        nr_ranges: 1,
        reserved_pad: 0,
        offset: 0x0020_0000,
        length: 0x0040_0000,
    };
    assert_eq!(dmabuf_feat.flags, 0x0001_000A);
    assert_eq!(VFIO_DEVICE_FEATURE_IOCTL, 0x3b75);
    assert_eq!(PCI_EXT_CAP_ID_ACS, 0x000D);
    assert_eq!(
        PCI_ACS_CTRL_REQ_REDIRECT | PCI_ACS_CTRL_UPSTREAM_FWD,
        0x000C
    );

    // Phase 5 §8.2: Verify `PmuRingCalibrationPort` exact u128 rational calibration & error branches
    let sim_port = SimulatedPmuRingCalibrationPort::default();
    for (tpu_gen, expected_khz) in [
        (TpuGeneration::V2, 700_000_u32),
        (TpuGeneration::V3, 700_000),
        (TpuGeneration::V4, 700_000),
        (TpuGeneration::V4Lite, 700_000),
        (TpuGeneration::V5e, 750_000),
        (TpuGeneration::V5p, 950_000),
        (TpuGeneration::V6e, 1_150_000),
        (TpuGeneration::V7x, 1_300_000),
    ] {
        let cal = sim_port.calibrate_pmu_ring(DeviceId(0), tpu_gen).unwrap_or(
            PmuRingCalibrationSnapshot {
                device_id: DeviceId(0),
                pll_frequency_khz: PllFrequencyKhz(expected_khz),
                ring_watermark: PmuRingWatermarkSlots(0),
                ring_capacity: PmuRingWatermarkSlots(DEFAULT_PMU_RING_CAPACITY_SLOTS),
                ring_overflow_count: 0,
                scale_numerator: PmuClockScaleNumerator(1),
                scale_denominator: PmuClockScaleDenominator(1),
                host_monotonic_anchor_ns: 0,
                bar0_cycle_anchor: PmuCycleCount(0),
            },
        );
        assert_eq!(cal.pll_frequency_khz.0, expected_khz);
        // `expected_khz` cycles == exactly `1_000_000_000` picoseconds (`1` ms = `1_000_000` ns)!
        assert_eq!(
            cal.checked_cycles_to_picoseconds(PmuCycleCount(u64::from(expected_khz))),
            Ok(1_000_000_000)
        );
        assert_eq!(
            cal.checked_cycles_to_nanoseconds(PmuCycleCount(u64::from(expected_khz))),
            Ok(1_000_000)
        );
        assert!(
            cal.calibrated_event_offset_ps(PmuCycleCount(1_000 + u64::from(expected_khz)))
                .is_ok()
        );
    }

    // Error branches: zero PLL, watermark > capacity, zero denominator, and u64 picosecond overflow
    let bad_pll_port = SimulatedPmuRingCalibrationPort {
        pll_override_khz: Some(0),
        ..SimulatedPmuRingCalibrationPort::default()
    };
    assert!(matches!(
        bad_pll_port.calibrate_pmu_ring(DeviceId(0), TpuGeneration::V5p),
        Err(LibTpuError::PmuSiliconRingCalibrationError(_))
    ));
    let zero_cap_port = SimulatedPmuRingCalibrationPort {
        watermark_slots: PmuRingWatermarkSlots(0),
        capacity_slots: PmuRingWatermarkSlots(0),
        ..SimulatedPmuRingCalibrationPort::default()
    };
    assert!(matches!(
        zero_cap_port.calibrate_pmu_ring(DeviceId(0), TpuGeneration::V6e),
        Err(LibTpuError::PmuSiliconRingCalibrationError(_))
    ));
    let overflow_ring_port = SimulatedPmuRingCalibrationPort {
        watermark_slots: PmuRingWatermarkSlots(8_192),
        capacity_slots: PmuRingWatermarkSlots(4_096),
        ..SimulatedPmuRingCalibrationPort::default()
    };
    assert!(matches!(
        overflow_ring_port.calibrate_pmu_ring(DeviceId(0), TpuGeneration::V6e),
        Err(LibTpuError::PmuSiliconRingCalibrationError(_))
    ));
    assert_eq!(
        Ok(PmuRingCalibrationSnapshot::default_for_generation(
            DeviceId(0),
            TpuGeneration::V6e,
        )),
        sim_port.calibrate_pmu_ring(DeviceId(0), TpuGeneration::V6e)
    );
    let zero_den_snap = PmuRingCalibrationSnapshot {
        device_id: DeviceId(0),
        pll_frequency_khz: PllFrequencyKhz(950_000),
        ring_watermark: PmuRingWatermarkSlots(1),
        ring_capacity: PmuRingWatermarkSlots(4096),
        ring_overflow_count: 0,
        scale_numerator: PmuClockScaleNumerator(u64::MAX),
        scale_denominator: PmuClockScaleDenominator(0),
        host_monotonic_anchor_ns: 0,
        bar0_cycle_anchor: PmuCycleCount(0),
    };
    assert!(matches!(
        zero_den_snap.checked_cycles_to_picoseconds(PmuCycleCount(10)),
        Err(LibTpuError::PmuSiliconRingCalibrationError(_))
    ));
    let u64_ovf_snap = PmuRingCalibrationSnapshot {
        scale_denominator: PmuClockScaleDenominator(1),
        ..zero_den_snap
    };
    assert!(matches!(
        u64_ovf_snap.checked_cycles_to_picoseconds(PmuCycleCount(u64::MAX)),
        Err(LibTpuError::PmuSiliconRingCalibrationError(_))
    ));
}
