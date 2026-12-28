//! Phase 8 exhaustive Linux HAL, `PCIe`, BAR memory, syscall, and VM tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines, unused_qualifications)]
fn test_phase8_hal_linux_pci_memory_syscall_vm_exhaustive() -> LibTpuResult<()> {
    // 1. TpuGeneration::short_name across all 8 generations
    for (g, expected) in [
        (TpuGeneration::V2, "v2"),
        (TpuGeneration::V3, "v3"),
        (TpuGeneration::V4, "v4"),
        (TpuGeneration::V4Lite, "v4lite"),
        (TpuGeneration::V5e, "v5e"),
        (TpuGeneration::V5p, "v5p"),
        (TpuGeneration::V6e, "v6e"),
        (TpuGeneration::V7x, "v7x"),
    ] {
        assert_eq!(g.short_name(), expected);
    }

    // 2. MappedBarAperture read-only write no-op & 32-bit OOB
    let mut backing = vec![0_u64; 4];
    let ro_ap = super::MappedBarAperture {
        bar_index: 0,
        base_vaddr: backing.as_mut_ptr() as usize,
        size: ByteSize(32),
        writable: false,
    };
    ro_ap.write_csr_u64(MmioOffset(0), 0xDEAD_BEEF)?;
    ro_ap.write_csr_u32(MmioOffset(0), 0x1234_5678)?;
    assert_eq!(ro_ap.read_csr_u64(MmioOffset(0))?, 0);
    assert!(ro_ap.read_csr_u32(MmioOffset(30)).is_err());
    assert!(ro_ap.write_csr_u32(MmioOffset(30), 1).is_err());

    // 3. PciDeviceEnumerator edge cases: inverted resource range, decimal bar_offsets, empty chip_model & write_open_count
    assert_eq!(
        super::PciDeviceEnumerator::parse_sysfs_resource_bar_size("0x200 0x100 0x0\n", 0),
        None
    );
    assert_eq!(
        super::PciDeviceEnumerator::parse_accel_bar_offsets("0: 0\n2: 268435456\n3: 99\n"),
        (0, 268_435_456)
    );
    let tmp_dir = std::env::temp_dir().join(format!(
        "libtpu_p8_pci_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let pci_root = tmp_dir.join("pci");
    let dev_root = tmp_dir.join("dev");
    let accel_root = tmp_dir.join("accel");
    let slot0 = pci_root.join(if cfg!(windows) {
        "0000-00-04.0"
    } else {
        "0000:00:04.0"
    });
    let accel0 = accel_root.join("accel0");
    std::fs::create_dir_all(&slot0).ok();
    std::fs::create_dir_all(&dev_root).ok();
    std::fs::create_dir_all(&accel0).ok();
    std::fs::write(slot0.join("vendor"), "0x1ae0\n").ok();
    std::fs::write(slot0.join("device"), "0x0073\n").ok();
    std::fs::write(dev_root.join("accel0"), b"node").ok();
    std::fs::write(accel0.join("chip_model"), "   \n").ok();
    std::fs::write(accel0.join("write_open_count"), "1\n").ok();
    let scanned =
        super::PciDeviceEnumerator::scan_sysfs_with_accel(&pci_root, &dev_root, &accel_root);
    assert_eq!(scanned.len(), 1);
    assert!(scanned.first().is_some_and(|d| d.is_device_owned));
    let sysfs_devs = super::discover_sysfs_tpu_pci_devices(&pci_root)?;
    assert_eq!(
        sysfs_devs.first().map(|d| d.generation),
        Some(TpuGeneration::V7x)
    );

    // 4. PosixKernelDriverBackend::resolve_bar_mmap_attempt, mmap_bar0_at_offset_with_perm err branches & is_real_posix_kernel_driver
    let posix_drv = super::PosixKernelDriverBackend::new();
    assert!(super::SyscallProvider::is_real_posix_kernel_driver(
        &posix_drv
    ));
    assert!(
        posix_drv
            .mmap_bar0_at_offset_with_perm(99_999, 4096, 0)
            .is_err()
    );
    assert!(posix_drv.mmap_bar0_at_offset_with_perm(-1, 0, 0).is_err());
    let _ = super::LinuxDeviceHal::open(
        super::KernelDriverMode::Gasket,
        super::VirtualTpuKernelDevice::new(65_536),
        &TpuInitConfig::default(),
    )?;
    let _ = super::LinuxDeviceHal::open_with_path(
        super::KernelDriverMode::Vfio,
        "/dev/vfio/0",
        super::VirtualTpuKernelDevice::new(65_536),
        &TpuInitConfig::default(),
    )?;
    assert_eq!(
        super::PosixKernelDriverBackend::resolve_bar_mmap_attempt(3, Ok(0x1000), None)?,
        (0x1000, true)
    );
    assert_eq!(
        super::PosixKernelDriverBackend::resolve_bar_mmap_attempt(
            3,
            Err((super::POSIX_ERRNO_EPERM, String::from("eperm"))),
            Some(0x2000),
        )?,
        (0x2000, false)
    );
    assert!(
        super::PosixKernelDriverBackend::resolve_bar_mmap_attempt(
            3,
            Err((super::POSIX_ERRNO_EACCES, String::from("eacces"))),
            None,
        )
        .is_err()
    );
    assert!(
        super::PosixKernelDriverBackend::resolve_bar_mmap_attempt(
            3,
            Err((super::POSIX_ERRNO_EINVAL, String::from("einval"))),
            Some(0x2000),
        )
        .is_err()
    );
    assert!(
        super::PosixKernelDriverBackend::resolve_bar_mmap_attempt(
            -1,
            Err((super::POSIX_ERRNO_EPERM, String::from("eperm"))),
            Some(0x2000),
        )
        .is_err()
    );

    // 5. TpuCoreVmState imem_attr_table execution in step_vliw_bundle & multi-output step_bundles_on_registers
    let mut vm = super::TpuCoreVmState::new();
    let add_bundle = crate::compiler::TpuInstructionBundle {
        pc_offset: 0,
        opcode: crate::compiler::TpuOpCode::AddF32,
        sync_flag_id: 0,
        operand_slots: vec![0, 1],
        output_slot: 2,
        attrs: crate::compiler::InstructionAttrs::default(),
    };
    vm.vreg_tiles.insert(
        0,
        crate::types::ElementType::F32.pack_from_f64_slice(&[2.0, 3.0]),
    );
    vm.vreg_tiles.insert(
        1,
        crate::types::ElementType::F32.pack_from_f64_slice(&[4.0, 5.0]),
    );
    vm.imem_attr_table.insert(
        0,
        super::ImemAttributeEntry {
            bundle: add_bundle,
            elem_type: crate::types::ElementType::F32,
        },
    );
    let mut raw_llo = crate::compiler::LloBundle {
        generation: TpuGeneration::V4,
        ..crate::compiler::LloBundle::default()
    };
    raw_llo.vector_slots[0] = crate::compiler::VectorAluSlot {
        opcode: u16::from(crate::compiler::TpuOpCode::AddF32 as u8),
        element_type: 0,
        lane_mask: 0xFF,
        dst_vreg: 2,
        src0_vreg: 0,
        src1_vreg: 1,
        src2_vreg: 0,
    };
    vm.step_vliw_bundle(&raw_llo);
    assert!(vm.vreg_tiles.contains_key(&2));

    let topk_bundle = crate::compiler::TpuInstructionBundle {
        pc_offset: 0,
        opcode: crate::compiler::TpuOpCode::TopK,
        sync_flag_id: 0,
        operand_slots: vec![0],
        output_slot: 1,
        attrs: crate::compiler::InstructionAttrs {
            extra_output_shapes: vec![crate::types::Shape::new(
                crate::types::ElementType::S32,
                vec![2],
                None,
                None,
            )?],
            ..crate::compiler::InstructionAttrs::default()
        },
    };
    let mut regs = vec![
        crate::types::ElementType::F32.pack_from_f64_slice(&[1.0, 9.0, 4.0]),
        Vec::new(),
    ];
    let mut last_res = Vec::new();
    vm.step_bundles_on_registers(
        std::slice::from_ref(&topk_bundle),
        crate::types::ElementType::F32,
        &mut regs,
        &mut last_res,
    );
    assert_eq!(regs.len(), 2);
    assert_ne!(regs.get(1).map_or(0, Vec::len), 0);

    // 6. ArchitecturalBitStreamEngine::execute_from_hbm with (0, 0) and (0x3000, 0) output addresses
    let prog = CompiledProgram::compile(
        "mlir",
        br"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
        b"",
    )?;
    let hbm = std::sync::Arc::new(parking_lot::Mutex::new(
        super::emulator::SparseHbmStore::new(),
    ));
    let imem_bytes = prog.relocate_generation_bitstream(TpuGeneration::V4, &[], &[]);
    let ser_prog = prog.serialize();
    hbm.lock()
        .write_bytes(super::emulator::HBM_IMEM_TENSORCORE_BASE, &imem_bytes);
    hbm.lock()
        .write_bytes(super::emulator::HBM_CMEM_RODATA_BASE, &ser_prog);
    let mut trace_cur = 0_u32;
    let _ = super::emulator::ArchitecturalBitStreamEngine::execute_from_hbm(
        TpuGeneration::V4,
        DeviceId(0),
        &hbm,
        None,
        super::emulator::HBM_IMEM_TENSORCORE_BASE,
        imem_bytes.len(),
        ser_prog.len(),
        0,
        &[(0x2000, 16)],
        &[(0, 0), (0x3000, 0)],
        0,
        &mut trace_cur,
    )?;

    // 7. LinuxDeviceHal with MockRealPosixDriver & HybridPosixHardwareBackend secondary/MAP/UNMAP/close paths
    let cfg = TpuInitConfig::default();
    assert!(
        super::LinuxDeviceHal::open_with_path_dyn(
            super::KernelDriverMode::Gasket,
            "/dev/accel0",
            std::sync::Arc::new(MockRealPosixDriver {
                fail_pt_size: true,
                fail_map: false,
            }),
            &cfg,
        )
        .is_err()
    );
    let real_mock_hal = super::LinuxDeviceHal::open_with_path_dyn(
        super::KernelDriverMode::Gasket,
        "/dev/accel0",
        std::sync::Arc::new(MockRealPosixDriver {
            fail_pt_size: false,
            fail_map: false,
        }),
        &cfg,
    )?;
    assert_eq!(
        real_mock_hal
            .harvest_hardware_xplane_traces(DeviceId(0))?
            .planes
            .len(),
        1
    );
    drop(real_mock_hal);

    let (p_fd, mut hybrid) = crate::hal::linux::HybridPosixHardwareBackend::open_with_syscalls(
        MockRealPosixDriver {
            fail_pt_size: false,
            fail_map: false,
        },
        "/dev/accel0",
        super::KernelDriverMode::Gasket,
        &cfg,
    )?;
    hybrid.register_primary_chip_devices(p_fd, &[DeviceId(0)]);
    let _ = hybrid.register_secondary_chip(
        "/dev/accel1",
        super::KernelDriverMode::Gasket,
        &[DeviceId(1)],
    )?;
    let mut map_p = super::GasketPageTableIoctl {
        page_table_index: 0,
        size: 4096,
        host_address: 0x1000_0000,
        device_address: super::emulator::encode_device_hbm_iova(DeviceId(1), 0x2000),
    };
    let dyn_hybrid: &dyn super::SyscallProvider = &hybrid;
    let _ = dyn_hybrid.ioctl_pod(p_fd, super::GASKET_IOCTL_MAP_BUFFER, &mut map_p)?;
    let mut map_p2 = super::GasketPageTableIoctl {
        device_address: super::emulator::encode_device_hbm_iova(DeviceId(3), 0x4000),
        ..map_p
    };
    let _ = dyn_hybrid.ioctl_pod(p_fd, super::GASKET_IOCTL_MAP_BUFFER, &mut map_p2)?;
    let _ = dyn_hybrid.ioctl_pod(p_fd, super::GASKET_IOCTL_UNMAP_BUFFER, &mut map_p)?;
    // Unmap an unmapped address + unaligned/zero/overflow MAP_BUFFER + CLEAR_EVENTFD + fail_map + empty path
    let _ = dyn_hybrid.ioctl_pod(p_fd, super::GASKET_IOCTL_UNMAP_BUFFER, &mut map_p)?;
    for bad_map in [
        super::GasketPageTableIoctl {
            host_address: 0,
            ..map_p
        },
        super::GasketPageTableIoctl {
            host_address: 0x1001,
            ..map_p
        },
        super::GasketPageTableIoctl {
            device_address: 0x2001,
            ..map_p
        },
        super::GasketPageTableIoctl {
            size: 4097,
            ..map_p
        },
        super::GasketPageTableIoctl {
            device_address: 0x2000,
            size: 0xFFFF_FFFF_FFFF_F000,
            ..map_p
        },
    ] {
        let mut req_bad = bad_map;
        let _ = dyn_hybrid.ioctl_pod(p_fd, super::GASKET_IOCTL_MAP_BUFFER, &mut req_bad)?;
    }
    let mut efd_payload = [0_u8; 16];
    let _ = dyn_hybrid.ioctl_bytes(p_fd, super::GASKET_IOCTL_SET_EVENTFD, &mut efd_payload)?;
    let _ = dyn_hybrid.ioctl_bytes(p_fd, super::GASKET_IOCTL_CLEAR_EVENTFD, &mut efd_payload)?;
    let _ = dyn_hybrid.ioctl_bytes(p_fd, super::GASKET_IOCTL_NUMBER_PAGE_TABLES, &mut [0_u8; 8])?;
    let (vf_m_fd, hybrid_vf_m) = crate::hal::linux::HybridPosixHardwareBackend::open_with_syscalls(
        MockRealPosixDriver {
            fail_pt_size: false,
            fail_map: false,
        },
        "/dev/vfio/0",
        super::KernelDriverMode::Vfio,
        &cfg,
    )?;
    let dyn_vf_m: &dyn super::SyscallProvider = &hybrid_vf_m;
    let _ = dyn_vf_m.ioctl_pod(vf_m_fd, super::GASKET_IOCTL_MAP_BUFFER, &mut map_p)?;
    dyn_vf_m.close_device(vf_m_fd)?;
    let (fm_fd, hybrid_fm) = crate::hal::linux::HybridPosixHardwareBackend::open_with_syscalls(
        MockRealPosixDriver {
            fail_pt_size: false,
            fail_map: true,
        },
        "/dev/accel0",
        super::KernelDriverMode::Gasket,
        &cfg,
    )?;
    let dyn_fm: &dyn super::SyscallProvider = &hybrid_fm;
    let _ = dyn_fm.ioctl_pod(fm_fd, super::GASKET_IOCTL_MAP_BUFFER, &mut map_p)?;
    dyn_fm.close_device(fm_fd)?;
    assert!(
        crate::hal::linux::HybridPosixHardwareBackend::open_with_syscalls(
            MockRealPosixDriver {
                fail_pt_size: false,
                fail_map: false,
            },
            "",
            super::KernelDriverMode::Vfio,
            &cfg,
        )
        .is_err()
    );
    assert!(dyn_hybrid.is_real_posix_kernel_driver());
    assert!(dyn_hybrid.is_hardware_emulated_device());
    dyn_hybrid.mmio_write_u64(0, MmioOffset(0), 0x42)?;
    assert_eq!(dyn_hybrid.mmio_read_u64(0, MmioOffset(0))?, 0x42);
    dyn_hybrid.close_device(p_fd)?;
    dyn_hybrid.close_device(p_fd)?;
    let _ = dyn_hybrid.ioctl_pod(p_fd, super::GASKET_IOCTL_MAP_BUFFER, &mut map_p)?;

    // 8. Multi-chip create_default_hal_with_sysfs (2 chips `/dev/accel0..1`, visible_devices=None & Some, + V5p SparseCoreV3)
    let slot1 = pci_root.join(if cfg!(windows) {
        "0000-00-05.0"
    } else {
        "0000:00:05.0"
    });
    std::fs::create_dir_all(&slot1).ok();
    std::fs::write(slot1.join("vendor"), "0x1ae0\n").ok();
    std::fs::write(slot1.join("device"), "0x005e\n").ok();
    assert_eq!(super::discover_sysfs_tpu_pci_devices(&pci_root)?.len(), 2);
    std::fs::write(dev_root.join("accel1"), vec![0_u8; 65_536]).ok();
    std::fs::write(dev_root.join("accel0"), vec![0_u8; 65_536]).ok();
    let cfg_mc = TpuInitConfig {
        generation: TpuGeneration::V5p,
        chips_per_host_bounds: crate::types::ChipCoordinates::new(1, 1, 1),
        ..TpuInitConfig::default()
    };
    let hal_mc = super::create_default_hal_with_sysfs(&cfg_mc, &pci_root, &dev_root);
    let g_prog = CompiledProgram::compile(
        "mlir",
        br#"module @sc { func.func @main(%x: tensor<4xf32>, %i: tensor<2x1xi32>) -> tensor<2xf32> { %0 = "stablehlo.gather"(%x, %i) {dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>} : (tensor<4xf32>, tensor<2x1xi32>) -> tensor<2xf32> return %0 : tensor<2xf32> } }"#,
        b"",
    );
    if let Ok(gp) = g_prog {
        let src_addr = hal_mc.allocate_device_memory(
            DeviceId(0),
            super::MemoryKind::DeviceHbm,
            ByteSize(64),
        )?;
        let indices_addr = hal_mc.allocate_device_memory(
            DeviceId(0),
            super::MemoryKind::DeviceHbm,
            ByteSize(64),
        )?;
        let dst_addr = hal_mc.allocate_device_memory(
            DeviceId(0),
            super::MemoryKind::DeviceHbm,
            ByteSize(64),
        )?;
        let _ = hal_mc.execute_program(DeviceId(0), &gp, &[src_addr, indices_addr], &[dst_addr]);
    }
    drop(hal_mc);

    let cfg_vis = TpuInitConfig {
        chips_per_host_bounds: crate::types::ChipCoordinates::new(2, 1, 1),
        visible_devices: Some(vec![DeviceId(0)]),
        ..TpuInitConfig::default()
    };
    let hal_vis = super::create_default_hal_with_sysfs(&cfg_vis, &pci_root, &dev_root);
    drop(hal_vis);

    let cfg_two = TpuInitConfig {
        chips_per_host_bounds: crate::types::ChipCoordinates::new(2, 1, 1),
        ..TpuInitConfig::default()
    };
    let hal_two = super::create_default_hal_with_sysfs(&cfg_two, &pci_root, &dev_root);
    drop(hal_two);

    // Character-device BAR mmap fallback (`/dev/null` with invalid fd), owned/unaddressable/0-byte sysfs nodes,
    // and PhysicalChipHandle + VFIO hardware readiness & submission branches
    let char_dev_desc = super::DiscoveredPciTpuDevice {
        bdf_slot: String::from("0000:00:04.0"),
        vendor_id: crate::types::PciVendorId(0x1ae0),
        device_id: crate::types::PciDeviceId(0x005e),
        generation: TpuGeneration::V4,
        driver_mode: super::KernelDriverMode::Gasket,
        device_node_path: String::from("/dev/null"),
        iommu_group_id: None,
        numa_node: 0,
        bar0_phys_addr: 0,
        bar0_size: 0x20_0000,
        bar0_mmap_offset: 0,
        bar2_phys_addr: 0,
        bar2_size: 0x100_0000,
        bar2_mmap_offset: 0x10_0000,
        bar4_phys_addr: 0,
        bar4_size: 0,
        bar4_mmap_offset: 0x4000_0000,
        driver_version: String::new(),
        chip_model: String::new(),
        is_device_owned: false,
    };
    let (null_b0, null_b2) = super::linux::map_chip_bar_apertures(
        super::PosixKernelDriverBackend::new(),
        crate::types::FileDescriptor(99_999),
        &char_dev_desc,
    );
    assert!(null_b0.is_none() && null_b2.is_none());

    let cfg_unaddr = TpuInitConfig {
        host_bounds: crate::types::ChipCoordinates::new(2, 1, 1),
        chips_per_host_bounds: crate::types::ChipCoordinates::new(2, 1, 1),
        visible_devices: Some(vec![DeviceId(99)]),
        ..TpuInitConfig::default()
    };
    let hal_unaddr = super::create_default_hal_with_sysfs(&cfg_unaddr, &pci_root, &dev_root);
    drop(hal_unaddr);
    let cfg_multihost = TpuInitConfig {
        host_bounds: crate::types::ChipCoordinates::new(2, 1, 1),
        chips_per_host_bounds: crate::types::ChipCoordinates::new(1, 1, 1),
        ..TpuInitConfig::default()
    };
    let multihost_hal = super::create_default_hal_with_sysfs(&cfg_multihost, &pci_root, &dev_root);
    drop(multihost_hal);

    // Pre-claim accel0 and mark accel1 owned + create a 0-byte node on a third slot
    let accel1_meta = slot1.join("accel").join("accel1");
    std::fs::create_dir_all(&accel1_meta).ok();
    std::fs::write(accel1_meta.join("is_device_owned"), "1\n").ok();
    let slot2 = pci_root.join("0000_00_06.0");
    let accel2_meta = slot2.join("accel").join("accel2");
    std::fs::create_dir_all(&accel2_meta).ok();
    std::fs::write(slot2.join("vendor"), "0x1ae0\n").ok();
    std::fs::write(slot2.join("device"), "0x005e\n").ok();
    std::fs::write(accel2_meta.join("is_device_owned"), "0\n").ok();
    std::fs::write(dev_root.join("accel2"), b"").ok();
    let accel0_path_str = dev_root.join("accel0").to_string_lossy().into_owned();
    assert!(super::linux::try_claim_posix_device_node(&accel0_path_str));
    let hal_zero_bar = super::create_default_hal_with_sysfs(&cfg_two, &pci_root, &dev_root);
    drop(hal_zero_bar);
    super::linux::release_claimed_posix_device_node(&accel0_path_str);

    // PhysicalChipHandle readiness (read-only BAR2, None BAR2, non-0x1 status) & VFIO submit_physical_asic_program
    let v2_cfg = TpuInitConfig {
        generation: TpuGeneration::V2,
        ..TpuInitConfig::default()
    };
    let vfio_hal = super::LinuxDeviceHal::open_with_path(
        super::KernelDriverMode::Vfio,
        "/dev/vfio/0",
        super::VirtualVfioGasketDevice::from_config(&v2_cfg),
        &v2_cfg,
    )?;
    let mut small_ro_ap = super::PosixKernelDriverBackend::new()
        .mmap_bar_aperture(crate::types::FileDescriptor(-1), ByteSize(4096))?;
    let full_rw_ap = super::PosixKernelDriverBackend::new()
        .mmap_bar_aperture(crate::types::FileDescriptor(-1), ByteSize(0x500_0000))?;
    let rmap_v4 = crate::hal::ChipRegisterMap::for_generation(vfio_hal.topology.generation);
    let _ = full_rw_ap.write_csr_u64(MmioOffset(rmap_v4.tc0_run_status_csr), 0x2);
    vfio_hal.chip_handles.lock().insert(
        DeviceId(0),
        super::PhysicalChipHandle {
            device_id: DeviceId(0),
            fd: crate::types::FileDescriptor(7),
            mode: super::KernelDriverMode::Vfio,
            bar0_aperture: None,
            bar2_aperture: Some(small_ro_ap),
            bar4_aperture: None,
            bar0_phys_addr: 0,
            bar2_phys_addr: 0,
            bar4_phys_addr: 0,
            numa_node: 0,
            iommu_group: 0,
            claimed_path: String::new(),
        },
    );
    let r_small_rw = vfio_hal.probe_physical_hardware_readiness(DeviceId(0));
    assert!(r_small_rw.has_chip_handle && !r_small_rw.sequencer_ready);
    assert_eq!(vfio_hal.active_bar_vmas_per_chip(DeviceId(0)), 1);
    let v2_empty_sc = crate::compiler::sparsecore::UnelidedSparseCoreDmaPlan {
        generation: TpuGeneration::V2,
        residency: crate::types::EmbeddingMutationResidency::PhysicalSparseCoreDma,
        active_subcore_mask: crate::types::SparseCoreSubcoreMask::empty(),
        subcore_descriptors: Vec::new(),
        forward_tc_sync_flag: crate::types::SyncFlagId(0),
        backward_sc_sync_flag: crate::types::SyncFlagId(0),
        next_step_prefetch_sync_flag: crate::types::SyncFlagId(0),
        cloned_table_bytes: 0,
    };
    assert!(
        vfio_hal
            .stage_unelided_sparsecore_coo_dma_plan(&v2_empty_sc)
            .is_err()
    );
    small_ro_ap.writable = false;
    if let Some(h) = vfio_hal.chip_handles.lock().get_mut(&DeviceId(0)) {
        h.bar2_aperture = Some(small_ro_ap);
    }
    let r_ro = vfio_hal.probe_physical_hardware_readiness(DeviceId(0));
    assert!(r_ro.has_chip_handle && !r_ro.sequencer_ready);
    let mut readonly_big_ap = super::PosixKernelDriverBackend::new()
        .mmap_bar_aperture(crate::types::FileDescriptor(-1), ByteSize(0x500_0000))?;
    let _ = readonly_big_ap.write_csr_u64(MmioOffset(rmap_v4.tc0_run_status_csr), 0x1);
    readonly_big_ap.writable = false;
    if let Some(h) = vfio_hal.chip_handles.lock().get_mut(&DeviceId(0)) {
        h.bar2_aperture = Some(readonly_big_ap);
    }
    assert!(
        !vfio_hal
            .probe_physical_hardware_readiness(DeviceId(0))
            .sequencer_ready
    );
    let _ = super::PosixKernelDriverBackend::new().munmap_bar_aperture(readonly_big_ap);
    if let Some(h) = vfio_hal.chip_handles.lock().get_mut(&DeviceId(0)) {
        h.bar2_aperture = Some(full_rw_ap);
    }
    let r_not_idle = vfio_hal.probe_physical_hardware_readiness(DeviceId(0));
    assert!(!r_not_idle.sequencer_ready);
    if let Some(h) = vfio_hal.chip_handles.lock().get_mut(&DeviceId(0)) {
        h.bar2_aperture = None;
    }
    let min_prog = CompiledProgram::compile(
        "mlir",
        br"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
        b"",
    )?;
    let va_in =
        vfio_hal.allocate_device_memory(DeviceId(0), super::MemoryKind::DeviceHbm, ByteSize(64))?;
    let va_out =
        vfio_hal.allocate_device_memory(DeviceId(0), super::MemoryKind::DeviceHbm, ByteSize(64))?;
    assert!(
        vfio_hal
            .submit_physical_asic_program(DeviceId(0), &min_prog, &[va_in], &[va_out], 1)
            .is_err()
    );
    let _ = super::PosixKernelDriverBackend::new().munmap_bar_aperture(small_ro_ap);
    let _ = super::PosixKernelDriverBackend::new().munmap_bar_aperture(full_rw_ap);

    // Real-POSIX write_bar0_csr, probe_physical_hardware_readiness, & non-emulated submit_physical_asic_program
    let mut posix_hal_ro = super::LinuxDeviceHal::with_raw_fd(
        super::KernelDriverMode::Vfio,
        super::PosixKernelDriverBackend::new(),
        -1,
        &TpuInitConfig::default(),
    );
    posix_hal_ro.write_bar0_csr(0x100, 42);
    let _ = posix_hal_ro.probe_physical_hardware_readiness(DeviceId(0));
    posix_hal_ro.hw_dispatch_enabled = true;
    posix_hal_ro.write_bar0_csr(0x100, 43);
    let empty_prog = CompiledProgram::compile(
        "mlir",
        br"module @m0 { func.func @main() -> () { return } }",
        b"",
    )?;
    assert!(
        posix_hal_ro
            .submit_physical_asic_program(DeviceId(0), &empty_prog, &[], &[], 1)
            .is_err()
    );
    super::TpuHal::release_hardware_resources(&vfio_hal);
    let sim_backend =
        super::HalBackend::Simulated(super::SimulatedTpuHal::new(&TpuInitConfig::default()));
    super::TpuHal::release_hardware_resources(&sim_backend);
    let linux_backend = super::HalBackend::from_config(&TpuInitConfig::default());
    super::TpuHal::release_hardware_resources(&linux_backend);
    super::TpuHal::release_hardware_resources(&posix_hal_ro);
    super::TpuHal::release_hardware_resources(&posix_hal_ro);

    // Dual-core V3 VFIO sysfs: multi-DeviceId per chip (`idx > 0`), secondary open failure, & `/dev/null` BAR-None
    let vfio_pci = tmp_dir.join("vfio_pci");
    let vfio_dev = tmp_dir.join("vfio_dev");
    std::fs::create_dir_all(vfio_dev.join("vfio")).ok();
    for bdf in ["0000-00-04.0", "0000-00-05.0", "0000-00-06.0"] {
        let p = vfio_pci.join(bdf);
        std::fs::create_dir_all(p.join("vfio")).ok();
        std::fs::write(p.join("vendor"), "0x1ae0\n").ok();
        std::fs::write(p.join("device"), "0x0027\n").ok();
        std::fs::write(p.join("subsystem_device"), "0x004f\n").ok();
    }
    #[cfg(unix)]
    std::os::unix::fs::symlink("/dev/null", vfio_dev.join("vfio").join("0")).ok();
    #[cfg(not(unix))]
    std::fs::write(vfio_dev.join("vfio").join("0"), b"").ok();
    // Leave vfio/1 missing so secondary_chip fails open_device (`else { release_claimed_posix_device_node }`)!
    let cfg_v3_two = TpuInitConfig {
        generation: TpuGeneration::V3,
        chips_per_host_bounds: crate::types::ChipCoordinates::new(2, 1, 1),
        ..TpuInitConfig::default()
    };
    let hal_v3_null = super::create_default_hal_with_sysfs(&cfg_v3_two, &vfio_pci, &vfio_dev);
    drop(hal_v3_null);
    // Now populate vfio/1 and vfio/2 and test 1-chip topology with 3 discovered VFIO nodes (`visible_devices.is_none()` break)
    std::fs::write(vfio_dev.join("vfio").join("1"), vec![0_u8; 65_536]).ok();
    std::fs::write(vfio_dev.join("vfio").join("2"), vec![0_u8; 65_536]).ok();
    let cfg_v3_one = TpuInitConfig {
        generation: TpuGeneration::V3,
        chips_per_host_bounds: crate::types::ChipCoordinates::new(1, 1, 1),
        ..TpuInitConfig::default()
    };
    let hal_v3_one = super::create_default_hal_with_sysfs(&cfg_v3_one, &vfio_pci, &vfio_dev);
    drop(hal_v3_one);

    // Oversized (>256 byte) BF16 64x64 DotGeneralF32 through LinuxDeviceHal::execute_program (`vm.rs` preview cap + `tiled_gemm`)
    let gemm64_prog = CompiledProgram::compile(
        "mlir",
        br#"module @mm64 {
          func.func @main(%a: tensor<64x64xbf16>, %b: tensor<64x64xbf16>) -> tensor<64x64xbf16> {
            %0 = "stablehlo.dot_general"(%a, %b) {dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>} : (tensor<64x64xbf16>, tensor<64x64xbf16>) -> tensor<64x64xbf16>
            return %0 : tensor<64x64xbf16>
          }
        }"#,
        b"",
    )?;
    let mm_hal = super::SimulatedTpuHal::new(&TpuInitConfig::default());
    let mm_bytes = vec![0_u8; 64 * 64 * 2];
    let mm_a =
        mm_hal.allocate_device_memory(DeviceId(0), super::MemoryKind::DeviceHbm, ByteSize(8192))?;
    let mm_b =
        mm_hal.allocate_device_memory(DeviceId(0), super::MemoryKind::DeviceHbm, ByteSize(8192))?;
    let mm_c =
        mm_hal.allocate_device_memory(DeviceId(0), super::MemoryKind::DeviceHbm, ByteSize(8192))?;
    mm_hal.write_device_memory(DeviceId(0), mm_a, &mm_bytes)?;
    mm_hal.write_device_memory(DeviceId(0), mm_b, &mm_bytes)?;
    let mut vm_preview = super::TpuCoreVmState::new();
    if let Some(first_b) = gemm64_prog.instruction_bundles.first() {
        let out_tile = vm_preview.step_bundle_with_attrs(
            first_b,
            crate::types::ElementType::Bf16,
            &[&mm_bytes, &mm_bytes],
        );
        assert_eq!(out_tile.len(), 8192);
    }
    mm_hal.execute_program(DeviceId(0), &gemm64_prog, &[mm_a, mm_b], &[mm_c])?;

    let _ = std::fs::remove_dir_all(&tmp_dir);
    Ok(())
}
