//! Phase 3 physical chip bring-up readiness and live Cloud TPU Phase 2–4 hardware tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::proto::{ProgramRelocationProtoExt as _, ProtoSchemaMessage as _};

/// Verifies [`PhysicalPosixHardwareBackend::bring_up_all_chips`], [`LinuxDeviceHal::bring_up_chip_sequencer_over_transport`],
///
/// [`LinuxDeviceHal::bring_up_all_physical_chip_handles`], and unified `BAR0` readiness probing.
#[test]
#[allow(clippy::too_many_lines)]
fn test_phase3_physical_chip_bringup_wiring_and_unified_bar0_readiness() -> LibTpuResult<()> {
    use super::super::chip_config::GenerationGcsrLayout;
    use super::super::iommu::{VfioChipAttachSpec, VfioMultiChipDriver};
    use super::super::pcie::{PhysicalBringUpHostMode, PhysicalChipBringUpConfig};
    use super::super::syscall::GoldenTraceReplayMmioTransport;

    let mock = Arc::new(MockGasketAndVfioSyscalls::new());
    let dyn_mock: Arc<dyn SyscallProvider> = mock;

    // 1. `PhysicalPosixHardwareBackend::bring_up_all_chips` over VFIO (with non-empty & empty device_ids + error)
    let vfio_drv = VfioMultiChipDriver::attach_chips(
        &dyn_mock,
        &[
            VfioChipAttachSpec {
                chip_ordinal: 0,
                device_ids: vec![DeviceId(0)],
                iommu_group_id: 0,
                pci_bdf: String::from("0000:00:07.0"),
                requested_msix_vectors: 2,
            },
            VfioChipAttachSpec {
                chip_ordinal: 1,
                device_ids: Vec::new(),
                iommu_group_id: 1,
                pci_bdf: String::from("0000:00:08.0"),
                requested_msix_vectors: 2,
            },
        ],
    )?;
    let mut phys_vfio =
        PhysicalPosixHardwareBackend::from_vfio_driver(Arc::clone(&dyn_mock), vfio_drv);
    assert_eq!(phys_vfio.chip_count(), 2);
    let v6e_json = include_str!(
        "../../../../../../docs/reverse_engineering/golden_mmio_traces/v6e_golden_bringup.json"
    );
    phys_vfio.set_chip_mmio_transport(
        0,
        Arc::new(GoldenTraceReplayMmioTransport::from_golden_json_array(
            v6e_json,
        )?),
    );
    phys_vfio.set_chip_mmio_transport(
        1,
        Arc::new(GoldenTraceReplayMmioTransport::from_golden_json_array(
            v6e_json,
        )?),
    );
    let vfio_reps = phys_vfio.bring_up_all_chips(
        TpuGeneration::V6e,
        true,
        PhysicalBringUpHostMode::ColdResetBareMetal,
    )?;
    assert_eq!(vfio_reps.len(), 2);
    assert_eq!(vfio_reps.first().map(|r| r.device_id), Some(DeviceId(0)));
    assert_eq!(vfio_reps.get(1).map(|r| r.device_id), Some(DeviceId(1)));
    // Second call without resetting golden trace fails on chip 0 (`?` error branch)
    assert!(
        phys_vfio
            .bring_up_all_chips(
                TpuGeneration::V6e,
                true,
                PhysicalBringUpHostMode::ColdResetBareMetal,
            )
            .is_err()
    );

    // 2. `PhysicalPosixHardwareBackend::bring_up_all_chips` over Gasket (non-empty & empty device_ids)
    let gasket_drv = GasketMultiChipDriver::attach_chips(
        &dyn_mock,
        &[
            GasketChipAttachSpec {
                chip_ordinal: 0,
                device_ids: vec![DeviceId(0)],
                accel_path: String::from("/dev/accel0"),
                sysfs_accel_dir: None,
                requested_interrupt_vectors: 2,
                requested_simple_entries: None,
            },
            GasketChipAttachSpec {
                chip_ordinal: 1,
                device_ids: Vec::new(),
                accel_path: String::from("/dev/accel1"),
                sysfs_accel_dir: None,
                requested_interrupt_vectors: 2,
                requested_simple_entries: None,
            },
        ],
    )?;
    let mut phys_gasket =
        PhysicalPosixHardwareBackend::from_gasket_driver(Arc::clone(&dyn_mock), gasket_drv);
    assert_eq!(phys_gasket.chip_count(), 2);
    let v4_json = include_str!(
        "../../../../../../docs/reverse_engineering/golden_mmio_traces/v4_golden_bringup.json"
    );
    phys_gasket.set_chip_mmio_transport(
        0,
        Arc::new(GoldenTraceReplayMmioTransport::from_golden_json_array(
            v4_json,
        )?),
    );
    phys_gasket.set_chip_mmio_transport(
        1,
        Arc::new(GoldenTraceReplayMmioTransport::from_golden_json_array(
            v4_json,
        )?),
    );
    let gasket_reps = phys_gasket.bring_up_all_chips(
        TpuGeneration::V4,
        true,
        PhysicalBringUpHostMode::ColdResetBareMetal,
    )?;
    assert_eq!(gasket_reps.len(), 2);

    // Also exercise `PhysicalPosixHardwareBackend::attach_hib_dma_engines` across both `Vfio` and `Gasket`
    let dma_reactor = Arc::new(MsiXInterruptReactor::new());
    let mut small_dma_cfg = TpuInitConfig {
        generation: TpuGeneration::V6e,
        premapped_buffer_size: ByteSize(16 * 1024),
        ..TpuInitConfig::default()
    };
    let (vfio_pmap, vfio_engines) =
        phys_vfio.attach_hib_dma_engines(&small_dma_cfg, &[0], &dma_reactor, false)?;
    assert_eq!(vfio_pmap.generation, TpuGeneration::V6e);
    assert_eq!(vfio_engines.len(), 2);
    drop(vfio_engines);

    small_dma_cfg.generation = TpuGeneration::V4;
    let (gasket_pmap, gasket_engines) =
        phys_gasket.attach_hib_dma_engines(&small_dma_cfg, &[0], &dma_reactor, false)?;
    assert_eq!(gasket_pmap.generation, TpuGeneration::V4);
    assert_eq!(gasket_engines.len(), 2);
    drop(gasket_engines);

    // Exercise oversized `concurrent_program_hbm_stack_size` fallback in `build_buddy_allocators_for_config`
    let mut big_stack_cfg = TpuInitConfig::default();
    big_stack_cfg.extra_flags.insert(
        String::from("concurrent_program_hbm_stack_size"),
        String::from("2147483648"),
    );
    let fallback_hal = LinuxDeviceHal::with_raw_fd(
        KernelDriverMode::Gasket,
        MockKernelSyscalls::default(),
        78,
        &big_stack_cfg,
    );
    assert_eq!(fallback_hal.hbm_partition_map.partitions.len(), 0);
    assert!(
        phys_vfio
            .attach_hib_dma_engines(&big_stack_cfg, &[0], &dma_reactor, false)
            .is_err()
    );

    // 3. `LinuxDeviceHal::bring_up_chip_sequencer_over_transport` & `bring_up_all_physical_chip_handles`
    //    using `V2` (dual-core: DeviceId(0) & DeviceId(1) sharing fd=77, small BAR2 offsets `0x0042_2018`!)
    let v2_cfg = TpuInitConfig {
        generation: TpuGeneration::V2,
        chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
        ..TpuInitConfig::default()
    };
    let hal = LinuxDeviceHal::with_raw_fd(
        KernelDriverMode::Gasket,
        MockKernelSyscalls::default(),
        77,
        &v2_cfg,
    );
    // Error branch of `bring_up_chip_sequencer_over_transport`
    assert!(
        hal.bring_up_chip_sequencer_over_transport(
            PhysicalChipBringUpConfig::for_chip(
                DeviceId(0),
                TpuGeneration::V2,
                KernelDriverMode::Gasket,
            ),
            &GoldenTraceReplayMmioTransport::new(Vec::new()),
        )
        .is_err()
    );

    let v2_layout = GenerationGcsrLayout::for_generation(TpuGeneration::V2);
    let ap0 = PosixKernelDriverBackend::new()
        .mmap_bar_aperture(crate::types::FileDescriptor(-1), ByteSize(8 * 1024 * 1024))?;
    populate_chip_handle_map(
        &hal,
        vec![
            (
                vec![DeviceId(0), DeviceId(1)],
                PhysicalChipHandle {
                    device_id: DeviceId(0),
                    fd: crate::types::FileDescriptor(77),
                    mode: KernelDriverMode::Gasket,
                    bar0_aperture: Some(ap0),
                    bar2_aperture: None, // Exercises unified BAR0 fallback in `probe_physical_hardware_readiness`!
                    bar4_aperture: None,
                    bar0_phys_addr: 0,
                    bar2_phys_addr: 0,
                    bar4_phys_addr: 0,
                    numa_node: 0,
                    iommu_group: 0,
                    claimed_path: String::new(),
                },
            ),
            (
                vec![DeviceId(2)],
                PhysicalChipHandle {
                    device_id: DeviceId(2),
                    fd: crate::types::FileDescriptor(88),
                    mode: KernelDriverMode::Gasket,
                    bar0_aperture: None,
                    bar2_aperture: None,
                    bar4_aperture: None,
                    bar0_phys_addr: 0,
                    bar2_phys_addr: 0,
                    bar4_phys_addr: 0,
                    numa_node: 0,
                    iommu_group: 1,
                    claimed_path: String::new(),
                },
            ),
        ],
    );

    // First: `hib_rev == 0` under `CloudVmAutoDetect` on Gasket -> `sequencer_ready == false` for DeviceId(0) & sibling DeviceId(1)!
    let gated_reps =
        hal.bring_up_all_physical_chip_handles(PhysicalBringUpHostMode::CloudVmAutoDetect)?;
    assert_eq!(gated_reps.len(), 1);
    assert!(!hal.sequencer_ready_devices.lock().contains(&DeviceId(0)));
    assert!(!hal.sequencer_ready_devices.lock().contains(&DeviceId(1)));

    // Second: `hib_rev == 0` under `ColdResetBareMetal` -> `Err` propagation in `bring_up_all_physical_chip_handles`!
    assert!(
        hal.bring_up_all_physical_chip_handles(PhysicalBringUpHostMode::ColdResetBareMetal)
            .is_err()
    );

    // Third: populate live BAR0 HIB + PLL + Clock-Island + V2 `tc0.run_status` in `ap0`!
    for (byte_off, word_val) in [
        (v2_layout.bar0_hib_revision.0, 0x0027_0101_u64),
        (
            v2_layout.bar0_pll_lock_status.0,
            v2_layout.required_pll_lock_mask,
        ),
        (
            v2_layout.bar0_clock_island_status.0,
            v2_layout.required_clock_island_mask,
        ),
        (v2_layout.tc0.run_status.0, 1_u64),
    ] {
        ap0.write_csr_u64(MmioOffset(byte_off), word_val)?;
    }
    let ready_reps =
        hal.bring_up_all_physical_chip_handles(PhysicalBringUpHostMode::ColdResetBareMetal)?;
    assert_eq!(ready_reps.len(), 1);
    assert!(hal.sequencer_ready_devices.lock().contains(&DeviceId(0)));
    assert!(hal.sequencer_ready_devices.lock().contains(&DeviceId(1)));

    let hw_readiness = hal.probe_physical_hardware_readiness(DeviceId(0));
    assert!(hw_readiness.sequencer_ready);
    assert_eq!(hw_readiness.bar2_status, Bar2ApertureStatus::MappedWritable);

    // Also exercise `bar0_ap` smaller than `min_csr_span` (`bar2_ap == None`, `filter` returns `None`)
    let small_readiness = hal.probe_physical_hardware_readiness(DeviceId(1));
    assert_eq!(small_readiness.bar2_status, Bar2ApertureStatus::Unmapped);
    Ok(())
}

/// Live physical Cloud TPU (`v6e`, `v5e`, `v5p`, `v4`) Phase 2 & Phase 3 validation suite.
///
/// Executed on provisioned Cloud TPUs via:
/// `cargo test -p libtpu-core test_live_cloud_tpu_phase2_and_phase3_hardware_bringup_and_iommu -- --ignored --nocapture`
#[test]
#[ignore = "requires live Cloud TPU PCIe 0x1ae0 hardware"]
#[allow(clippy::too_many_lines)]
fn test_live_cloud_tpu_phase2_and_phase3_hardware_bringup_and_iommu() -> LibTpuResult<()> {
    use super::super::iommu::{VfioChipAttachSpec, VfioMultiChipDriver};
    use super::super::pcie::{PhysicalBringUpHostMode, SysfsPcieEnumerator};
    use crate::config::ExecutionBackendProvenance;
    use crate::types::HardwareIova;

    let sysfs_pci = std::path::Path::new("/sys/bus/pci/devices");
    let dev_root = std::path::Path::new("/dev");
    let functions = SysfsPcieEnumerator::enumerate_devices(sysfs_pci, dev_root)?;
    assert_ne!(
        functions.len(),
        0,
        "Expected >= 1 Google Cloud TPU PCIe 0x1ae0 function in /sys/bus/pci/devices"
    );
    let generation = functions
        .first()
        .map_or(TpuGeneration::V6e, |f| f.generation);
    let driver_mode = functions
        .first()
        .map_or(KernelDriverMode::Vfio, |f| f.driver_mode);
    let chip_count = u32::try_from(functions.len()).unwrap_or(1).max(1);

    // 1. Attach direct multi-chip VFIO or Gasket driver, test IOMMU 4 MiB map/unmap, and run Phase 3 bring-up!
    let posix: Arc<dyn SyscallProvider> = Arc::new(PosixKernelDriverBackend::new());
    let mut pinned_arena = PinnedDmaBuffer::allocate(4 * 1024 * 1024)?;
    for (idx, b) in pinned_arena.as_mut_slice().iter_mut().enumerate() {
        #[allow(clippy::cast_possible_truncation)]
        {
            *b = (idx & 0xFF) as u8;
        }
    }
    let test_iova = HardwareIova(0x2000_0000);
    let arena_vaddr = pinned_arena.host_vaddr();
    let arena_sz = ByteSize(pinned_arena.capacity());

    let phys_backend = if driver_mode == KernelDriverMode::Vfio {
        let specs: Vec<VfioChipAttachSpec> = functions
            .iter()
            .enumerate()
            .map(|(ord, func)| {
                let ord_u32 = u32::try_from(ord).unwrap_or(0);
                VfioChipAttachSpec {
                    chip_ordinal: ord_u32,
                    device_ids: vec![DeviceId(ord_u32)],
                    iommu_group_id: func.iommu_group.unwrap_or(ord_u32),
                    pci_bdf: func.bdf.to_string(),
                    requested_msix_vectors: 5,
                }
            })
            .collect();
        let vfio_drv = VfioMultiChipDriver::attach_chips(&posix, &specs)?;
        for chip in &vfio_drv.chips {
            chip.map_dma_arena(test_iova, arena_vaddr, arena_sz)?;
            assert_eq!(chip.active_dma_mapping_count(), 1);
            let unmapped = chip.unmap_dma_arena(test_iova)?;
            assert_eq!(unmapped, arena_sz);
            assert_eq!(chip.active_dma_mapping_count(), 0);
        }
        PhysicalPosixHardwareBackend::from_vfio_driver(Arc::clone(&posix), vfio_drv)
    } else {
        let specs: Vec<GasketChipAttachSpec> = functions
            .iter()
            .enumerate()
            .map(|(ord, func)| {
                let ord_u32 = u32::try_from(ord).unwrap_or(0);
                let sysfs_accel = std::path::PathBuf::from(format!("/sys/class/accel/accel{ord}"));
                GasketChipAttachSpec {
                    chip_ordinal: ord_u32,
                    device_ids: vec![DeviceId(ord_u32)],
                    accel_path: func.device_node_path.clone(),
                    sysfs_accel_dir: sysfs_accel.exists().then_some(sysfs_accel),
                    requested_interrupt_vectors: 4,
                    requested_simple_entries: None,
                }
            })
            .collect();
        let gasket_drv = GasketMultiChipDriver::attach_chips(&posix, &specs)?;
        for chip in &gasket_drv.chips {
            if let Some(ref sdir) = chip.sysfs_accel_dir {
                assert_eq!(
                    GasketChipSession::probe_is_device_owned(Some(sdir)),
                    Some(true)
                );
            }
            chip.map_dma_buffer(test_iova, arena_vaddr, arena_sz)?;
            let unmapped = chip.unmap_dma_buffer(test_iova)?;
            assert_eq!(unmapped, arena_sz);
        }
        PhysicalPosixHardwareBackend::from_gasket_driver(Arc::clone(&posix), gasket_drv)
    };

    assert!(!phys_backend.is_hardware_emulated_device());
    assert!(phys_backend.is_real_posix_kernel_driver());
    let bringup_reports = phys_backend.bring_up_all_chips(
        generation,
        true,
        PhysicalBringUpHostMode::CloudVmAutoDetect,
    )?;
    assert_eq!(bringup_reports.len(), functions.len());
    for rep in &bringup_reports {
        println!("LIVE_CHIP_BRINGUP_REPORT: {rep:?}");
        assert_eq!(rep.runtime_base_abi_version, 167);
        assert!(rep.chip_config_version > 0);
        if driver_mode == KernelDriverMode::Vfio {
            assert!(rep.sequencer_ready);
        }
    }
    let _ = phys_backend.close_device(phys_backend.primary_fd);
    drop(phys_backend);

    if driver_mode == KernelDriverMode::Gasket {
        for ord in 0..functions.len() {
            let sdir = std::path::PathBuf::from(format!("/sys/class/accel/accel{ord}"));
            if sdir.exists() {
                assert_eq!(
                    GasketChipSession::probe_is_device_owned(Some(&sdir)),
                    Some(false)
                );
            }
        }
    }

    // 2. Re-attach immediately via `try_create_default_hal` under `PhysicalSiliconStrict` to prove
    //    100% deterministic VFIO/Gasket release and `PhysicalTpuSilicon` provenance!
    let mut strict_cfg = TpuInitConfig {
        generation,
        chips_per_host_bounds: ChipCoordinates::new(chip_count, 1, 1),
        ..TpuInitConfig::default()
    };
    strict_cfg
        .extra_flags
        .insert(String::from("--tpu_driver_mode"), String::from("hardware"));
    let strict_hal = try_create_default_hal(&strict_cfg)?;
    assert_eq!(
        strict_hal.execution_backend_provenance(),
        ExecutionBackendProvenance::PhysicalTpuSilicon
    );
    strict_hal.release_hardware_resources();
    drop(strict_hal);
    Ok(())
}

/// Live physical Cloud TPU Phase 4 validation suite (`REAL_TODO_PLAN.md` §7.1 & §7.2):
///
/// allocates `4+ GiB` per chip in `PhysicalHbmPartitionMap::UserTensorPool` and executes bit-exact `Blake3` XOF `H2D -> D2H` round-trips (including `(8, 128)` & `(16, 256)` tiling, `D2D`, NUMA `MPOL_BIND` hugepage staging, dynamic zero-copy IOMMU pinning, and `PJRT_Event_OnReady`).
#[test]
#[ignore = "requires live Cloud TPU PCIe 0x1ae0 hardware"]
#[allow(clippy::too_many_lines)]
fn test_live_cloud_tpu_phase4_multi_gib_hbm_allocator_and_hib_dma_blake3_roundtrip()
-> LibTpuResult<()> {
    use super::super::chip_config::{PhysicalHbmPartitionMap, PhysicalHbmRegionKind};
    use super::super::iommu::{HibDmaHostLayoutPolicy, VfioChipAttachSpec, VfioMultiChipDriver};
    use super::super::pcie::SysfsPcieEnumerator;
    use crate::types::{ElementType, PhysicalHbmAddr, Shape};

    let sysfs_pci = std::path::Path::new("/sys/bus/pci/devices");
    let dev_root = std::path::Path::new("/dev");
    let functions = SysfsPcieEnumerator::enumerate_devices(sysfs_pci, dev_root)?;
    assert_ne!(
        functions.len(),
        0,
        "Expected >= 1 Cloud TPU PCIe 0x1ae0 chip"
    );
    let generation = functions
        .first()
        .map_or(TpuGeneration::V6e, |f| f.generation);
    let driver_mode = functions
        .first()
        .map_or(KernelDriverMode::Vfio, |f| f.driver_mode);
    let chip_count = u32::try_from(functions.len()).unwrap_or(1).max(1);
    let chip_numa_nodes: Vec<i32> = functions.iter().map(|f| f.numa_node).collect();

    let posix: Arc<dyn SyscallProvider> = Arc::new(PosixKernelDriverBackend::new());
    let phys_backend = if driver_mode == KernelDriverMode::Vfio {
        let specs: Vec<VfioChipAttachSpec> = functions
            .iter()
            .enumerate()
            .map(|(ord, func)| {
                let ord_u32 = u32::try_from(ord).unwrap_or(0);
                VfioChipAttachSpec {
                    chip_ordinal: ord_u32,
                    device_ids: vec![DeviceId(ord_u32)],
                    iommu_group_id: func.iommu_group.unwrap_or(ord_u32),
                    pci_bdf: func.bdf.to_string(),
                    requested_msix_vectors: 5,
                }
            })
            .collect();
        let vfio_drv = VfioMultiChipDriver::attach_chips(&posix, &specs)?;
        for chip in &vfio_drv.chips {
            assert!(
                chip.pci_command_reg.contains(
                    crate::types::PcieCommandRegFlags::MEMORY_SPACE
                        | crate::types::PcieCommandRegFlags::BUS_MASTER
                ),
                "VFIO chip {} missing MEMORY_SPACE | BUS_MASTER in PCI_COMMAND",
                chip.pci_bdf
            );
            assert_eq!(chip.bar0_aperture.size, ByteSize(4 * 1024 * 1024 * 1024));
            assert!(chip.bar2_aperture.is_none());
            assert_eq!(
                chip.bar4_aperture.map(|a| a.size),
                Some(ByteSize(16 * 1024 * 1024))
            );
            assert_ne!(chip.msix_eventfds.len(), 0);
            println!(
                "LIVE_VFIO_CHIP_{}_VERIFIED: bdf={} pci_cmd=0x{:04x} bar0={} bar4={} msix_vectors={}",
                chip.chip_ordinal,
                chip.pci_bdf,
                chip.pci_command_reg.bits(),
                chip.bar0_aperture.size.0,
                chip.bar4_aperture.map_or(0, |a| a.size.0),
                chip.msix_eventfds.len()
            );
        }
        PhysicalPosixHardwareBackend::from_vfio_driver(Arc::clone(&posix), vfio_drv)
    } else {
        let specs: Vec<GasketChipAttachSpec> = functions
            .iter()
            .enumerate()
            .map(|(ord, func)| {
                let ord_u32 = u32::try_from(ord).unwrap_or(0);
                let sysfs_accel = std::path::PathBuf::from(format!("/sys/class/accel/accel{ord}"));
                GasketChipAttachSpec {
                    chip_ordinal: ord_u32,
                    device_ids: vec![DeviceId(ord_u32)],
                    accel_path: func.device_node_path.clone(),
                    sysfs_accel_dir: sysfs_accel.exists().then_some(sysfs_accel),
                    requested_interrupt_vectors: 4,
                    requested_simple_entries: None,
                }
            })
            .collect();
        let gasket_drv = GasketMultiChipDriver::attach_chips(&posix, &specs)?;
        PhysicalPosixHardwareBackend::from_gasket_driver(Arc::clone(&posix), gasket_drv)
    };

    let mut init_cfg = TpuInitConfig {
        generation,
        chips_per_host_bounds: ChipCoordinates::new(chip_count, 1, 1),
        premapped_buffer_size: ByteSize(32 * 1024 * 1024),
        ..TpuInitConfig::default()
    };
    init_cfg.extra_flags.insert(
        String::from("TPU_PREMAPPED_BUFFER_PARTITION_COUNT"),
        String::from("4"),
    );
    init_cfg.extra_flags.insert(
        String::from("TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES"),
        String::from("16777216"),
    );

    let reactor = Arc::new(MsiXInterruptReactor::new());
    let (pmap, mut engines) =
        phys_backend.attach_hib_dma_engines(&init_cfg, &chip_numa_nodes, &reactor, false)?;
    let expected_hbm = PhysicalHbmPartitionMap::from_init_config(&init_cfg)?;
    assert_eq!(pmap.total_chip_hbm_bytes, expected_hbm.total_chip_hbm_bytes);
    assert_eq!(engines.len(), functions.len());

    // Allocate `4 GiB` + `64 MiB` (`> 4 GiB` per chip!) in `UserTensorPool` across every physical chip
    // and verify bit-exact Blake3 XOF `H2D -> D2H` round-trip, `(8, 128)` & `(16, 256)` tiling, `D2D`,
    // and `PJRT_Event_OnReady` callback resolution!
    let four_gib: usize = 4 * 1024 * 1024 * 1024;
    let stripe_bytes: usize = 64 * 1024 * 1024; // 64 x 64 MiB zero-copy IOMMU-pinned stripes = 4 GiB per chip
    let num_stripes = four_gib / stripe_bytes;
    let ready_callbacks = Arc::new(std::sync::atomic::AtomicUsize::new(0));

    for (chip_idx, engine) in engines.iter_mut().enumerate() {
        let (read_ev, write_ev) = PosixKernelDriverBackend::new().create_eventfd_pair()?;
        engine.config.completion_eventfd = Some(read_ev);
        engine.config.loopback_signal_eventfd = Some(write_ev);

        let mut buddy = engine.hbm_partition.build_user_buddy_allocator();
        let user_span = engine
            .hbm_partition
            .region(PhysicalHbmRegionKind::UserTensorPool);
        let four_gib_hbm = buddy.allocate(four_gib)?;
        let aux_hbm = buddy.allocate(16 * 1024 * 1024)?;
        assert!(
            user_span.contains_range(PhysicalHbmAddr(four_gib_hbm.0), four_gib as u64),
            "4 GiB allocation must reside strictly inside UserTensorPool"
        );

        let mut tx_hasher = blake3::Hasher::new();
        let mut rx_hasher = blake3::Hasher::new();
        let mut host_tx = vec![0_u8; stripe_bytes];
        let mut host_rx = vec![0_u8; stripe_bytes];

        for stripe_idx in 0..num_stripes {
            let mut seed_h = blake3::Hasher::new();
            seed_h.update(b"libtpu-rs-phase4-cloud-tpu-hbm-dma:");
            seed_h.update(&(chip_idx as u64).to_le_bytes());
            seed_h.update(&(stripe_idx as u64).to_le_bytes());
            seed_h.finalize_xof().fill(&mut host_tx);
            tx_hasher.update(&host_tx);

            let stripe_hbm = PhysicalHbmAddr(four_gib_hbm.0 + (stripe_idx * stripe_bytes) as u64);
            let h2d_rep =
                engine.submit_h2d(&host_tx, stripe_hbm, &HibDmaHostLayoutPolicy::ContiguousRaw)?;
            assert!(h2d_rep.used_zero_copy_dynamic_pin);
            let cb_ctr = Arc::clone(&ready_callbacks);
            h2d_rep.completion_event.on_ready(move |err| {
                if err.is_none() {
                    cb_ctr.fetch_add(1, Ordering::SeqCst);
                }
            });

            host_rx.fill(0);
            let d2h_rep = engine.submit_d2h(
                stripe_hbm,
                &mut host_rx,
                &HibDmaHostLayoutPolicy::ContiguousRaw,
            )?;
            assert!(d2h_rep.used_zero_copy_dynamic_pin);
            assert!(d2h_rep.completion_event.is_ready());
            rx_hasher.update(&host_rx);

            // Drop immediately-reclaimed loopback pages for already-verified stripes so 4 chips * 4 GiB
            // never bloats guest `/dev/shm` tmpfs while still exercising all 64 x 64 MiB real IOMMU map/unmap stripes!
            engine.clear_loopback_pages();
        }

        let tx_digest = tx_hasher.finalize();
        let rx_digest = rx_hasher.finalize();
        assert_eq!(
            tx_digest, rx_digest,
            "Chip {chip_idx} 4 GiB Blake3 H2D -> D2H digest mismatch!"
        );

        // Also verify `(8, 128)` BF16 tiled H2D -> D2D -> untiled D2H and `(16, 256)` Trillium tiled H2D -> D2H!
        let shape_bf16 = Shape::new(ElementType::Bf16, vec![32, 256], None, None)?;
        let mut bf16_tx = vec![0_u8; shape_bf16.unpadded_byte_size().0];
        let mut tile_seed = blake3::Hasher::new();
        tile_seed.update(b"bf16-8x128-tile");
        tile_seed.finalize_xof().fill(&mut bf16_tx);
        let policy_8x128 = HibDmaHostLayoutPolicy::RowMajorToTpuTiled8x128(shape_bf16.clone());
        let tiled_h2d = engine.submit_h2d(&bf16_tx, PhysicalHbmAddr(aux_hbm.0), &policy_8x128)?;
        assert!(!tiled_h2d.used_zero_copy_dynamic_pin);
        let d2d_dst = PhysicalHbmAddr(aux_hbm.0 + 4 * 1024 * 1024);
        let _ = engine.submit_d2d(
            PhysicalHbmAddr(aux_hbm.0),
            d2d_dst,
            shape_bf16.on_device_byte_size().0 as u64,
            None,
        )?;
        let mut bf16_rx = vec![0_u8; bf16_tx.len()];
        let _ = engine.submit_d2h(d2d_dst, &mut bf16_rx, &policy_8x128)?;
        assert_eq!(bf16_tx, bf16_rx);

        let policy_16x256 = HibDmaHostLayoutPolicy::RowMajorToTrilliumTiled16x256 {
            rows: 32,
            cols: 512,
            elem_bytes: 2,
        };
        let mut tril_tx = vec![0_u8; 32 * 512 * 2];
        tile_seed.finalize_xof().fill(&mut tril_tx);
        let tril_hbm = PhysicalHbmAddr(aux_hbm.0 + 8 * 1024 * 1024);
        let _ = engine.submit_h2d(&tril_tx, tril_hbm, &policy_16x256)?;
        let mut tril_rx = vec![0_u8; tril_tx.len()];
        let _ = engine.submit_d2h(tril_hbm, &mut tril_rx, &policy_16x256)?;
        assert_eq!(tril_tx, tril_rx);

        let _ = buddy.deallocate(aux_hbm)?;
        let _ = buddy.deallocate(four_gib_hbm)?;
        engine.teardown();
        let _ = PosixKernelDriverBackend::new().close_eventfd_pair(read_ev, write_ev);
        println!(
            "LIVE_PHASE4_CHIP_{chip_idx}_4GIB_BLAKE3_PASS: generation={generation} numa={} digest={}",
            engine.config.numa_node,
            tx_digest.to_hex()
        );
    }

    assert_eq!(
        ready_callbacks.load(Ordering::SeqCst),
        functions.len() * num_stripes
    );
    drop(engines);
    let _ = phys_backend.close_device(phys_backend.primary_fd);
    drop(phys_backend);
    Ok(())
}

/// Verifies `resolve_deepsea_gcsr_aperture` (`BAR0` `4 GiB` on `v6e` VFIO vs `BAR2` on `v4` Gasket)
/// and `resolve_hib_mgmt_aperture` (`BAR4` `16 MiB` on `v6e` VFIO vs `BAR0` on `v4` Gasket) (§7.1).
#[test]
fn test_resolve_deepsea_gcsr_and_hib_mgmt_bar0_bar2_bar4_apertures() {
    let mut cfg_v6e = TpuInitConfig {
        generation: TpuGeneration::V6e,
        ..TpuInitConfig::default()
    };
    let _ = cfg_v6e.apply_init_args("--tpu_driver_mode=pci_attached_cpu");
    let hal_vfio = LinuxDeviceHal::with_raw_fd(
        KernelDriverMode::Vfio,
        MockKernelSyscalls::new(65_536),
        7,
        &cfg_v6e,
    );
    assert!(
        hal_vfio
            .resolve_deepsea_gcsr_aperture(DeviceId(0))
            .is_none()
    );
    assert!(hal_vfio.resolve_hib_mgmt_aperture(DeviceId(0)).is_none());

    let fake_bar0_4gib = MappedBarAperture {
        base_vaddr: 0x1000_0000_0000,
        size: ByteSize(0x1_0000_0000),
        bar_index: 0,
        writable: true,
    };
    let fake_bar4_16mib = MappedBarAperture {
        base_vaddr: 0x2000_0000_0000,
        size: ByteSize(0x0100_0000),
        bar_index: 4,
        writable: true,
    };
    *hal_vfio.bar0_aperture.lock() = Some(fake_bar0_4gib);
    *hal_vfio.bar4_aperture.lock() = Some(fake_bar4_16mib);
    assert_eq!(
        hal_vfio.resolve_deepsea_gcsr_aperture(DeviceId(0)),
        Some(fake_bar0_4gib)
    );
    assert_eq!(
        hal_vfio.resolve_hib_mgmt_aperture(DeviceId(0)),
        Some(fake_bar4_16mib)
    );

    // With explicit per-chip handle entry (`BAR2 == None`, `BAR0 == 4 GiB`, `BAR4 == 16 MiB`)
    hal_vfio.chip_handles.lock().insert(
        DeviceId(0),
        PhysicalChipHandle {
            device_id: DeviceId(0),
            fd: crate::types::FileDescriptor(7),
            mode: KernelDriverMode::Vfio,
            bar0_aperture: Some(fake_bar0_4gib),
            bar2_aperture: None,
            bar4_aperture: Some(fake_bar4_16mib),
            bar0_phys_addr: 0x210_0000_0000,
            bar2_phys_addr: 0,
            bar4_phys_addr: 0x211_0000_0000,
            numa_node: 0,
            iommu_group: 0,
            claimed_path: String::new(),
        },
    );
    assert_eq!(
        hal_vfio.resolve_deepsea_gcsr_aperture(DeviceId(0)),
        Some(fake_bar0_4gib)
    );
    assert_eq!(
        hal_vfio.resolve_hib_mgmt_aperture(DeviceId(0)),
        Some(fake_bar4_16mib)
    );

    // Gasket `v4` (`BAR0 == 64 MiB`, `BAR2 == 2 GiB`, `BAR4 == None`)
    let fake_bar0_64mib = MappedBarAperture {
        base_vaddr: 0x3000_0000_0000,
        size: ByteSize(0x0400_0000),
        bar_index: 0,
        writable: true,
    };
    let fake_bar2_2gib = MappedBarAperture {
        base_vaddr: 0x4000_0000_0000,
        size: ByteSize(0x8000_0000),
        bar_index: 2,
        writable: true,
    };
    hal_vfio.chip_handles.lock().insert(
        DeviceId(0),
        PhysicalChipHandle {
            device_id: DeviceId(0),
            fd: crate::types::FileDescriptor(7),
            mode: KernelDriverMode::Gasket,
            bar0_aperture: Some(fake_bar0_64mib),
            bar2_aperture: Some(fake_bar2_2gib),
            bar4_aperture: None,
            bar0_phys_addr: 0,
            bar2_phys_addr: 0,
            bar4_phys_addr: 0,
            numa_node: 0,
            iommu_group: 0,
            claimed_path: String::new(),
        },
    );
    assert_eq!(
        hal_vfio.resolve_deepsea_gcsr_aperture(DeviceId(0)),
        Some(fake_bar2_2gib)
    );
    assert_eq!(
        hal_vfio.resolve_hib_mgmt_aperture(DeviceId(0)),
        Some(fake_bar0_64mib)
    );
    // prevent munmap on synthetic addresses during drop
    hal_vfio.chip_handles.lock().clear();
    *hal_vfio.bar0_aperture.lock() = None;
    *hal_vfio.bar4_aperture.lock() = None;
}
