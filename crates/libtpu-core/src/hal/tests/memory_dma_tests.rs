//! `EmulatedKernelDriverBackend`, BAR0/BAR2 MMIO, Gasket, and VFIO `LinuxDeviceHal` tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
fn test_emulated_kernel_driver_backend_and_mmio() {
    let backend = EmulatedKernelDriverBackend::default();
    assert_ne!(format!("{backend:?}"), "");
    assert_eq!(backend.create_eventfd(), EventFdHandle(100));
    assert!(backend.open_device("/dev/accel0").is_ok());
    assert!(
        backend
            .ioctl_device(100, GASKET_IOCTL_MAP_BUFFER, 32)
            .is_ok()
    );
    assert!(
        backend
            .ioctl_device(-1, GASKET_IOCTL_MAP_BUFFER, 32)
            .is_err()
    );
    assert!(backend.close_device(100).is_ok());
    assert!(backend.close_device(-1).is_err());

    let dmabuf = GasketPageTableDmaBuf {
        page_table_index: 0,
        device_address: 0x1000,
        dma_buf_fd: 5,
        flags: 0,
    };
    let ioctl_p = IoctlPayload::GasketDmaBuf(&dmabuf);
    assert_ne!(format!("{dmabuf:?}{ioctl_p:?}"), "");
    assert!(backend.map_dmabuf(FileDescriptor(100), &dmabuf).is_ok());
    assert_eq!(backend.mapped_iova_count(), 1);
    assert!(backend.registered_interrupt_fd(0).is_none());
    assert!(backend.map_dmabuf(FileDescriptor(-1), &dmabuf).is_err());

    assert_eq!(
        backend
            .read_mmio_u64(0, MmioOffset(BAR0_CSR_TENSORCORE_SYNC_FLAG))
            .ok(),
        Some(1)
    );
    assert!(
        backend
            .write_mmio_u64(0, MmioOffset(BAR0_CSR_TENSORCORE_RUN_CONTROL), 1)
            .is_ok()
    );
    assert_eq!(
        backend
            .read_mmio_u64(0, MmioOffset(BAR0_CSR_TENSORCORE_SYNC_FLAG))
            .ok(),
        Some(2)
    );
    assert!(
        backend
            .write_mmio_u64(0, MmioOffset(BAR0_CSR_TENSORCORE_RUN_CONTROL), 0)
            .is_ok()
    );
    assert!(backend.write_mmio_u64(0, MmioOffset(0x2000), 42).is_ok());
    assert!(backend.write_mmio_u64(2, MmioOffset(0), 77).is_ok());
    assert_eq!(backend.read_mmio_u64(2, MmioOffset(0)).ok(), Some(77));
    assert!(backend.read_mmio_u64(1, MmioOffset(0)).is_err());
    assert!(backend.read_mmio_u64(0, MmioOffset(0x100_0000)).is_err());
    assert!(backend.write_mmio_u64(1, MmioOffset(0), 1).is_err());
    assert!(
        backend
            .write_mmio_u64(0, MmioOffset(0x100_0000), 1)
            .is_err()
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_linux_device_hal_gasket_and_vfio() {
    let cfg = TpuInitConfig::default();

    let g_ioctl = GasketPageTableIoctl {
        page_table_index: 0,
        size: 4096,
        host_address: 0,
        device_address: 0,
    };
    let g_efd = GasketInterruptEventFd {
        interrupt: 0,
        event_fd: 1,
    };
    let v_map = VfioDmaMapIoctl {
        argsz: 32,
        flags: 3,
        vaddr: 0,
        iova: 0,
        size: 4096,
    };
    let v_unmap = VfioDmaUnmapIoctl {
        argsz: 24,
        flags: 0,
        iova: 0,
        size: 4096,
    };
    let v_irq = VfioIrqSetIoctl {
        argsz: 24,
        flags: 0x24,
        index: 2,
        start: 0,
        count: 1,
        event_fd: 1,
    };
    assert_ne!(
        format!("{g_ioctl:?}{g_efd:?}{v_map:?}{v_unmap:?}{v_irq:?}"),
        ""
    );

    for mode in [KernelDriverMode::Gasket, KernelDriverMode::Vfio] {
        assert_ne!(format!("{mode:?}"), "");
        let hal_res = LinuxDeviceHal::open(
            mode,
            MockSyscalls {
                open_err: false,
                ioctl_err_cmd: None,
                close_err: false,
            },
            &cfg,
        );
        assert!(hal_res.is_ok());
        if let Ok(hal) = hal_res {
            assert_ne!(format!("{hal:?}"), "");
            assert!(hal.discover_topology().is_ok());
            assert_eq!(hal.read_telemetry_csrs(), (45_000, 175_000, 100));
            assert!(hal.register_interrupt_eventfd(-1).is_err());
            assert!(hal.register_interrupt_eventfd(7).is_ok());
            assert!(hal.unregister_interrupt_eventfd().is_ok());
            if mode == KernelDriverMode::Vfio {
                assert!(hal.initialize_vfio_container_and_group(0).is_ok());
            } else {
                assert!(hal.initialize_gasket_device(7).is_ok());
            }
            let host_cmd_env = crate::proto::HostCommandEnvelopeProto {
                opcode: 1,
                continuation_id: 42,
                core_id: 0,
                handler_id: 7,
                payload: b"cmd".to_vec(),
                ..crate::proto::HostCommandEnvelopeProto::default()
            };
            hal.enqueue_host_command_envelope(&host_cmd_env);
            for op in [1_i32, 2, 3, 4, 5, 6, 7, 8, 99] {
                let mut env_op = host_cmd_env.clone();
                env_op.opcode = op;
                assert!(hal.service_continuation_queue(&env_op.encode()).is_ok());
            }
            assert!(hal.service_continuation_queue(&[0xFF, 0xFF, 0xFF]).is_err());

            let addr = hal
                .allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(256))
                .unwrap_or(DeviceAddress(0));
            let addr2 = hal
                .allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(256))
                .unwrap_or(DeviceAddress(0));
            assert!(
                hal.write_device_memory(DeviceId(0), addr, &[9, 8, 7, 6])
                    .is_ok()
            );
            let mut out = [0_u8; 4];
            assert!(hal.read_device_memory(DeviceId(0), addr, &mut out).is_ok());
            assert_eq!(out, [9, 8, 7, 6]);
            assert!(
                hal.copy_device_to_device(DeviceId(0), addr, DeviceId(0), addr2, ByteSize(4))
                    .is_ok()
            );
            assert_eq!(hal.mmio.dma_ring_len(), 8);
            if let Ok(prog) = CompiledProgram::compile("mlir", b"return", b"") {
                assert!(
                    hal.execute_program(DeviceId(0), &prog, &[addr], &[addr2])
                        .is_ok()
                );
            }
            assert!(hal.memory_stats(DeviceId(0)).is_ok());
            assert!(hal.clear_memory_stats(DeviceId(0)).is_ok());
            assert!(
                hal.poison_device(DeviceId(0), String::from("fault"))
                    .is_ok()
            );
            assert!(hal.deallocate_device_memory(DeviceId(0), addr).is_ok());
            assert!(hal.deallocate_device_memory(DeviceId(0), addr2).is_ok());
            assert!(hal.close().is_ok());
        }
    }

    assert!(
        LinuxDeviceHal::open(
            KernelDriverMode::Gasket,
            MockSyscalls {
                open_err: true,
                ioctl_err_cmd: None,
                close_err: false,
            },
            &cfg
        )
        .is_err()
    );

    for cmd in [
        GASKET_IOCTL_NUMBER_PAGE_TABLES,
        GASKET_IOCTL_PARTITION_PAGE_TABLE,
    ] {
        assert!(
            LinuxDeviceHal::open(
                KernelDriverMode::Gasket,
                MockSyscalls {
                    open_err: false,
                    ioctl_err_cmd: Some(cmd),
                    close_err: false,
                },
                &cfg
            )
            .is_err()
        );
    }

    if let Ok(g_hal) = LinuxDeviceHal::open(
        KernelDriverMode::Gasket,
        MockSyscalls {
            open_err: false,
            ioctl_err_cmd: Some(GASKET_IOCTL_MAP_BUFFER),
            close_err: true,
        },
        &cfg,
    ) {
        assert!(
            g_hal
                .allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(256))
                .is_err()
        );
        assert!(
            g_hal
                .allocate_device_memory(DeviceId(99), MemoryKind::DeviceHbm, ByteSize(256))
                .is_err()
        );
        assert!(g_hal.close().is_err());
    }

    for (mode, cmd) in [
        (KernelDriverMode::Gasket, GASKET_IOCTL_SET_EVENTFD),
        (KernelDriverMode::Gasket, GASKET_IOCTL_CLEAR_EVENTFD),
        (KernelDriverMode::Gasket, GASKET_IOCTL_UNMAP_BUFFER),
        (KernelDriverMode::Vfio, VFIO_DEVICE_SET_IRQS_IOCTL),
        (KernelDriverMode::Vfio, VFIO_IOMMU_MAP_DMA_IOCTL),
        (KernelDriverMode::Vfio, VFIO_IOMMU_UNMAP_DMA_IOCTL),
    ] {
        if let Ok(hal) = LinuxDeviceHal::open(
            mode,
            MockSyscalls {
                open_err: false,
                ioctl_err_cmd: Some(cmd),
                close_err: false,
            },
            &cfg,
        ) {
            let _ = hal.register_interrupt_eventfd(1);
            let _ = hal.unregister_interrupt_eventfd();
            if let Ok(alloc_addr) =
                hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(256))
            {
                let _ = hal.deallocate_device_memory(DeviceId(0), alloc_addr);
            }
            let _ = hal.deallocate_device_memory(DeviceId(0), DeviceAddress(0x1000_0000));
        }
    }
    let default_hal = create_default_hal(&cfg);
    assert!(default_hal.discover_topology().is_ok());

    let mut sim_mode_cfg = TpuInitConfig::default();
    sim_mode_cfg
        .extra_flags
        .insert(String::from("--tpu_driver_mode"), String::from("simulated"));
    let mut other_mode_cfg = TpuInitConfig::default();
    other_mode_cfg
        .extra_flags
        .insert(String::from("--tpu_driver_mode"), String::from("linux"));
    for backend in [
        HalBackend::from_config(&sim_mode_cfg),
        HalBackend::from_config(&other_mode_cfg),
        HalBackend::from_config(&cfg),
    ] {
        assert_ne!(format!("{backend:?}"), "");
        assert!(backend.discover_topology().is_ok());
        let b_addr1 = backend
            .allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(256))
            .unwrap_or(DeviceAddress(0));
        let b_addr2 = backend
            .allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(256))
            .unwrap_or(DeviceAddress(0));
        assert!(
            backend
                .write_device_memory(DeviceId(0), b_addr1, &[1, 2, 3, 4])
                .is_ok()
        );
        let mut b_out = [0_u8; 4];
        assert!(
            backend
                .read_device_memory(DeviceId(0), b_addr1, &mut b_out)
                .is_ok()
        );
        assert_eq!(b_out, [1, 2, 3, 4]);
        assert!(
            backend
                .copy_device_to_device(DeviceId(0), b_addr1, DeviceId(0), b_addr2, ByteSize(4))
                .is_ok()
        );
        if let Ok(prog) = CompiledProgram::compile("mlir", b"return", b"") {
            assert!(
                backend
                    .execute_program(DeviceId(0), &prog, &[b_addr1], &[b_addr2])
                    .is_ok()
            );
        }
        assert!(backend.memory_stats(DeviceId(0)).is_ok());
        assert!(backend.clear_memory_stats(DeviceId(0)).is_ok());
        assert!(
            backend
                .poison_device(DeviceId(0), String::from("fault"))
                .is_ok()
        );
        assert!(
            backend
                .deallocate_device_memory(DeviceId(0), b_addr1)
                .is_ok()
        );
        assert!(
            backend
                .deallocate_device_memory(DeviceId(0), b_addr2)
                .is_ok()
        );
    }

    if let Ok(emu_hal) = LinuxDeviceHal::open(
        KernelDriverMode::Gasket,
        EmulatedKernelDriverBackend::default(),
        &cfg,
    ) {
        assert!(emu_hal.detach_bar0_mmap().is_ok());
        assert!(emu_hal.attach_bar0_mmap(ByteSize(0x0010_0000)).is_ok());
        emu_hal.write_bar0_csr(BAR0_CSR_SYNC_FLAG_BASE, 7);
        assert_eq!(emu_hal.read_bar0_csr(BAR0_CSR_SYNC_FLAG_BASE), 7);
        assert_eq!(emu_hal.read_bar0_csr(0x00FF_FFF8), 0);
        assert!(emu_hal.poll_interrupt_completion_counter(0) >= 1);
        let _ = emu_hal.read_telemetry_csrs();
        assert!(emu_hal.detach_bar0_mmap().is_ok());
        assert!(emu_hal.close().is_ok());
    }
    let bad_fd_hal = LinuxDeviceHal::with_raw_fd(
        KernelDriverMode::Gasket,
        SimulatedKernelDriverBackend::default(),
        -1,
        &cfg,
    );
    assert!(bad_fd_hal.close().is_err());

    let posix = PosixKernelDriverBackend::new();
    assert_eq!(posix, PosixKernelDriverBackend);
    assert_ne!(format!("{posix:?}"), "");
    assert!(posix.open_device("bad\0path").is_err());
    assert!(
        posix
            .open_device("/nonexistent_libtpu_device_node_xyz")
            .is_err()
    );
    assert!(posix.ioctl_device(-1, GASKET_IOCTL_MAP_BUFFER, 32).is_err());
    assert!(posix.close_device(-1).is_err());
    assert!(posix.mmap_bar0(0, 0).is_err());
    assert!(posix.munmap_bar0(0x1000, 0).is_err());

    if let Ok(fd) = posix.open_device("/dev/null") {
        let mut flag: i32 = 0;
        assert!(
            posix
                .ioctl_with_payload(fd, POSIX_FIOCLEX_IOCTL, &mut flag)
                .is_ok()
        );
        assert!(posix.ioctl_device(fd, POSIX_FIOCLEX_IOCTL, 0).is_ok());
        assert!(posix.close_device(fd).is_ok());
    }
    let mut dummy_flag: i32 = 0;
    assert!(
        posix
            .ioctl_with_payload(-1, POSIX_FIOCLEX_IOCTL, &mut dummy_flag)
            .is_err()
    );

    let tmp_bar_path = std::env::temp_dir().join(format!("libtpu_bar_mmap_{}", std::process::id()));
    let _ = std::fs::write(&tmp_bar_path, vec![0_u8; 4096]);
    if let Ok(bar_fd) = posix.open_device(&tmp_bar_path.to_string_lossy()) {
        if let Ok(file_ap) =
            posix.mmap_bar_aperture_at_offset(FileDescriptor(bar_fd), ByteSize(4096), 0)
        {
            assert!(file_ap.write_csr_u64(MmioOffset(0), 0x1122_3344).is_ok());
            assert_eq!(file_ap.read_csr_u64(MmioOffset(0)), Ok(0x1122_3344));
            assert!(posix.munmap_bar_aperture(file_ap).is_ok());
        }
        let _ = posix.close_device(bar_fd);
    }
    let _ = std::fs::remove_file(&tmp_bar_path);

    if let Ok(aperture) = posix.mmap_bar_aperture(FileDescriptor(-1), ByteSize(4096)) {
        assert!(
            aperture
                .write_csr_u64(MmioOffset(0), 0xCAFE_BABE_1234_5678)
                .is_ok()
        );
        assert_eq!(
            aperture.read_csr_u64(MmioOffset(0)).ok(),
            Some(0xCAFE_BABE_1234_5678)
        );
        assert!(aperture.write_csr_u32(MmioOffset(8), 0x1234_5678).is_ok());
        assert_eq!(aperture.read_csr_u32(MmioOffset(8)).ok(), Some(0x1234_5678));
        assert!(aperture.read_csr_u64(MmioOffset(3)).is_err());
        assert!(aperture.write_csr_u64(MmioOffset(3), 1).is_err());
        assert!(aperture.read_csr_u64(MmioOffset(4096)).is_err());
        assert!(aperture.write_csr_u64(MmioOffset(4096), 1).is_err());
        assert!(aperture.read_csr_u32(MmioOffset(3)).is_err());
        assert!(aperture.write_csr_u32(MmioOffset(3), 1).is_err());
        assert!(aperture.read_csr_u32(MmioOffset(4096)).is_err());
        assert!(aperture.write_csr_u32(MmioOffset(4096), 1).is_err());
        assert!(posix.munmap_bar_aperture(aperture).is_ok());
    }
    let null_aperture = MappedBarAperture {
        bar_index: 2,
        base_vaddr: 0,
        size: ByteSize(4096),
        writable: true,
    };
    assert_ne!(format!("{null_aperture:?}"), "");
    assert!(null_aperture.read_csr_u64(MmioOffset(0)).is_err());
    assert!(null_aperture.write_csr_u64(MmioOffset(0), 1).is_err());
    assert!(null_aperture.read_csr_u32(MmioOffset(0)).is_err());
    assert!(null_aperture.write_csr_u32(MmioOffset(0), 1).is_err());
    let unaligned_aperture = MappedBarAperture {
        bar_index: 0,
        base_vaddr: 1,
        size: ByteSize(4096),
        writable: true,
    };
    assert!(unaligned_aperture.read_csr_u64(MmioOffset(0)).is_err());
    assert!(unaligned_aperture.write_csr_u64(MmioOffset(0), 1).is_err());
    assert!(unaligned_aperture.read_csr_u32(MmioOffset(0)).is_err());
    assert!(unaligned_aperture.write_csr_u32(MmioOffset(0), 1).is_err());

    let efd = posix.create_eventfd();
    assert!(efd.0 >= 0);
    assert!(posix.close_device(efd.0).is_ok());
    if let Ok((r_fd, w_fd)) = posix.create_eventfd_pair() {
        assert!(posix.close_eventfd_pair(r_fd, w_fd).is_ok());
        assert!(posix.close_eventfd_pair(EventFdHandle(-1), w_fd).is_err());
    }

    assert!(posix.allocate_anon_bar0_mmap(ByteSize(0)).is_err());
    assert!(posix.allocate_anon_bar0_mmap(ByteSize(usize::MAX)).is_err());
    if let Ok(mut mmap_buf) = posix.allocate_anon_bar0_mmap(ByteSize(4096)) {
        assert_eq!(mmap_buf.len(), 4096);
        assert_eq!(mmap_buf.as_slice().len(), 4096);
        if let Some(first_byte) = mmap_buf.as_mut_slice().first_mut() {
            *first_byte = 0xAB;
        }
        if let Some(second_byte) = mmap_buf.get_mut(1) {
            *second_byte = 0xCD;
        }
        assert_eq!(mmap_buf.first().copied(), Some(0xAB));
        assert_eq!(mmap_buf.get(1).copied(), Some(0xCD));
        assert_ne!(format!("{mmap_buf:?}"), "");
    }

    assert!(posix.allocate_anon_bar0_heap_aligned(ByteSize(0)).is_err());
    assert!(
        posix
            .allocate_anon_bar0_heap_aligned(ByteSize(usize::MAX))
            .is_err()
    );
    if let Ok(mut heap_bar) = posix.allocate_anon_bar0_heap_aligned(ByteSize(4096)) {
        assert_eq!(heap_bar.len(), 4096);
        assert_eq!(heap_bar.as_slice().as_ptr() as usize % 4096, 0);
        if let Some(b0) = heap_bar.as_mut_slice().first_mut() {
            *b0 = 0x5A;
        }
        if let Some(b1) = heap_bar.get_mut(1) {
            *b1 = 0xA5;
        }
        assert_eq!(heap_bar.first().copied(), Some(0x5A));
        assert_eq!(heap_bar.get(1).copied(), Some(0xA5));
        assert_ne!(format!("{heap_bar:?}"), "");
    }
    assert_eq!(
        SparseHbmStore::default_quota_for_pointer_width(32),
        crate::types::EmulatedHbmQuotaBytes(512 * 1024 * 1024)
    );
    assert_eq!(
        SparseHbmStore::default_quota_for_pointer_width(64),
        crate::types::EmulatedHbmQuotaBytes::UNLIMITED
    );

    // Test bitflags, HbmDmaRingDescriptor, HbmRegionAllocator, and PciDeviceEnumerator
    let ctrl = TensorCoreControlFlags::START | TensorCoreControlFlags::CLEAR_FAULT;
    let status = TensorCoreStatusFlags::IDLE | TensorCoreStatusFlags::COMPLETED;
    let dma_f = VfioDmaMapFlags::READ | VfioDmaMapFlags::WRITE;
    let irq_f = VfioIrqSetFlags::DATA_EVENTFD | VfioIrqSetFlags::ACTION_TRIGGER;
    let ici_f = IciLinkStateFlags::ALL_PORTS_HEALTHY;
    assert!(ici_f.contains(IciLinkStateFlags::PORT_0_UP));
    let ring_desc = HbmDmaRingDescriptor {
        src_iova: 0x1000,
        dst_iova: 0x2000,
        length_bytes: 4096,
        direction_flags: 0,
        completion_sync_flag: 1,
    };
    assert_ne!(
        format!("{ctrl:?}{status:?}{dma_f:?}{irq_f:?}{ici_f:?}{ring_desc:?}"),
        ""
    );
    assert_eq!(bytemuck::bytes_of(&ring_desc).len(), 32);
    assert_eq!(bytemuck::bytes_of(&g_ioctl).len(), 32);
    assert_eq!(bytemuck::bytes_of(&g_efd).len(), 16);
    assert_eq!(bytemuck::bytes_of(&v_map).len(), 32);
    assert_eq!(bytemuck::bytes_of(&v_unmap).len(), 24);
    assert_eq!(bytemuck::bytes_of(&v_irq).len(), 24);

    let empty_alloc = HbmRegionAllocator::new(0x1000_0000, 0);
    assert_eq!(empty_alloc.largest_free_block_bytes(), 0);

    let mut region = HbmRegionAllocator::new(0x1000_0000, 16384);
    assert_ne!(format!("{region:?}"), "");
    assert_eq!(region.largest_free_block_bytes(), 16384);
    assert!(region.allocate(0).is_err());
    let b1 = region.allocate(4096).unwrap_or(DeviceAddress(0));
    let b2 = region.allocate(4096).unwrap_or(DeviceAddress(0));
    let b3 = region.allocate(4096).unwrap_or(DeviceAddress(0));
    let b4 = region.allocate(4096).unwrap_or(DeviceAddress(0));
    assert!(region.allocate(4096).is_err());
    assert!(region.deallocate(DeviceAddress(0xdead)).is_err());
    // Free b1 and b3 first, then b4 (which has free predecessor b1 not adjacent and b3 adjacent), then b2
    assert_eq!(region.deallocate(b1).ok(), Some(4096));
    assert_eq!(region.deallocate(b4).ok(), Some(4096));
    assert_eq!(region.deallocate(b3).ok(), Some(4096));
    assert_eq!(region.deallocate(b2).ok(), Some(4096));
    assert_eq!(region.largest_free_block_bytes(), 16384);
    let b_keep = region.allocate(4096).unwrap_or(DeviceAddress(0));
    let b_second = region.allocate(4096).unwrap_or(DeviceAddress(0));
    assert_eq!(region.allocated_block_size(b_second), Some(4096));
    region.set_capacity(32768);
    assert_eq!(region.largest_free_block_bytes(), 24576);
    assert_eq!(region.deallocate(b_keep).ok(), Some(4096));
    region.set_capacity(32768);
    assert_eq!(region.largest_free_block_bytes(), 24576);
    region.set_capacity(2048);
    assert_eq!(region.largest_free_block_bytes(), 2048);
    assert_eq!(region.deallocate(b_second).ok(), Some(4096));
    region.set_capacity(8192);
    assert_eq!(region.largest_free_block_bytes(), 8192);

    assert_eq!(
        PciDeviceEnumerator::generation_from_pci_device_id(PciDeviceId(0x0027)),
        Some(TpuGeneration::V3)
    );
    assert_eq!(
        PciDeviceEnumerator::generation_from_pci_ids(PciDeviceId(0x0027), Some(0x004e)),
        Some(TpuGeneration::V2)
    );
    assert_eq!(
        PciDeviceEnumerator::generation_from_pci_ids(PciDeviceId(0x0027), Some(0x004f)),
        Some(TpuGeneration::V3)
    );
    assert_eq!(
        PciDeviceEnumerator::generation_from_pci_device_id(PciDeviceId(0x0056)),
        Some(TpuGeneration::V4Lite)
    );
    assert_eq!(
        PciDeviceEnumerator::generation_from_pci_device_id(PciDeviceId(0x005e)),
        Some(TpuGeneration::V4)
    );
    assert_eq!(
        PciDeviceEnumerator::generation_from_pci_device_id(PciDeviceId(0x0062)),
        Some(TpuGeneration::V5p)
    );
    assert_eq!(
        PciDeviceEnumerator::generation_from_pci_device_id(PciDeviceId(0x0063)),
        Some(TpuGeneration::V5e)
    );
    assert_eq!(
        PciDeviceEnumerator::generation_from_pci_device_id(PciDeviceId(0x006f)),
        Some(TpuGeneration::V6e)
    );
    assert_eq!(
        PciDeviceEnumerator::generation_from_pci_device_id(PciDeviceId(0x0073)),
        Some(TpuGeneration::V7x)
    );
    assert_eq!(
        PciDeviceEnumerator::generation_from_pci_device_id(PciDeviceId(0x0076)),
        Some(TpuGeneration::V7x)
    );
    assert_eq!(
        PciDeviceEnumerator::generation_from_pci_device_id(PciDeviceId(0x007f)),
        Some(TpuGeneration::V7x)
    );
    assert_eq!(
        PciDeviceEnumerator::generation_from_pci_device_id(PciDeviceId(0xffff)),
        None
    );
    assert_eq!(
        PciDeviceEnumerator::parse_hex_u16(
            "0x1ae0
"
        ),
        Some(0x1ae0)
    );
    assert_eq!(PciDeviceEnumerator::parse_hex_u16("not_hex"), None);
    assert_eq!(
        PciDeviceEnumerator::scan_sysfs(
            std::path::Path::new("/nonexistent_sysfs_pci_dir"),
            std::path::Path::new("/dev")
        )
        .len(),
        0
    );

    let tmp_dir = std::env::temp_dir().join(format!("libtpu_sysfs_test_{}", std::process::id()));
    let sysfs_dir = tmp_dir.join("sysfs");
    let dev_dir = tmp_dir.join("dev");
    let accel_root = tmp_dir.join("accel");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let _ = std::fs::create_dir_all(sysfs_dir.join("0000-00-04.0"));
    let _ = std::fs::create_dir_all(sysfs_dir.join("0000-00-05.0/vfio"));
    let _ = std::fs::create_dir_all(sysfs_dir.join("0000-00-06.0"));
    let _ = std::fs::create_dir_all(sysfs_dir.join("0000-00-07.0"));
    let _ = std::fs::create_dir_all(sysfs_dir.join("0000-00-08.0"));
    let _ = std::fs::create_dir_all(sysfs_dir.join("0000-00-09.0"));
    let _ = std::fs::create_dir_all(sysfs_dir.join("0000-00-0a.0"));
    let _ = std::fs::create_dir_all(dev_dir.join("vfio"));
    let _ = std::fs::create_dir_all(accel_root.join("accel0"));
    // 04.0: Valid Gasket TPU v6e with iommu_group, numa_node, and accel0 telemetry
    let _ = std::fs::write(sysfs_dir.join("0000-00-04.0/vendor"), "0x1ae0\n");
    let _ = std::fs::write(sysfs_dir.join("0000-00-04.0/device"), "0x006f\n");
    let _ = std::fs::write(sysfs_dir.join("0000-00-04.0/iommu_group"), "7\n");
    let _ = std::fs::write(sysfs_dir.join("0000-00-04.0/numa_node"), "1\n");
    let _ = std::fs::write(accel_root.join("accel0/bar_size"), "2097152\n");
    let _ = std::fs::write(accel_root.join("accel0/driver_version"), "2.4.0\n");
    let _ = std::fs::write(accel_root.join("accel0/chip_model"), "trillium_v6e\n");
    let _ = std::fs::write(accel_root.join("accel0/is_device_owned"), "1\n");
    // 05.0: Valid VFIO TPU v5p
    let _ = std::fs::write(
        sysfs_dir.join("0000-00-05.0/vendor"),
        "0x1ae0
",
    );
    let _ = std::fs::write(
        sysfs_dir.join("0000-00-05.0/device"),
        "0x0062
",
    );
    // 06.0: Non-Google vendor
    let _ = std::fs::write(
        sysfs_dir.join("0000-00-06.0/vendor"),
        "0x8086
",
    );
    let _ = std::fs::write(
        sysfs_dir.join("0000-00-06.0/device"),
        "0x1234
",
    );
    // 07.0: Missing device file
    let _ = std::fs::write(
        sysfs_dir.join("0000-00-07.0/vendor"),
        "0x1ae0
",
    );
    // 08.0: Invalid vendor hex
    let _ = std::fs::write(
        sysfs_dir.join("0000-00-08.0/vendor"),
        "bad
",
    );
    let _ = std::fs::write(
        sysfs_dir.join("0000-00-08.0/device"),
        "0x006f
",
    );
    // 09.0: Invalid device hex
    let _ = std::fs::write(
        sysfs_dir.join("0000-00-09.0/vendor"),
        "0x1ae0
",
    );
    let _ = std::fs::write(
        sysfs_dir.join("0000-00-09.0/device"),
        "bad
",
    );
    // 0a.0: Unknown Google PCI device ID
    let _ = std::fs::write(
        sysfs_dir.join("0000-00-0a.0/vendor"),
        "0x1ae0
",
    );
    let _ = std::fs::write(
        sysfs_dir.join("0000-00-0a.0/device"),
        "0x9999
",
    );

    let scanned = PciDeviceEnumerator::scan_sysfs_with_accel(&sysfs_dir, &dev_dir, &accel_root);
    assert_eq!(scanned.len(), 2);
    let root_scanned = PciSysfsScanner::discover_from_sysfs_root(&sysfs_dir);
    assert_eq!(root_scanned.len(), 2);
    let _ = std::fs::create_dir_all(sysfs_dir.join("0000-00-0b.0"));
    let _ = std::fs::write(sysfs_dir.join("0000-00-0b.0/vendor"), "0x1ae0\n");
    let _ = std::fs::write(sysfs_dir.join("0000-00-0b.0/device"), "0x0027\n");
    let _ = std::fs::create_dir_all(sysfs_dir.join("0000-00-0c.0"));
    let _ = std::fs::write(sysfs_dir.join("0000-00-0c.0/vendor"), "0x1ae0\n");
    let _ = std::fs::write(sysfs_dir.join("0000-00-0c.0/device"), "0x0056\n");
    let _ = std::fs::create_dir_all(sysfs_dir.join("0000-00-0d.0"));
    let _ = std::fs::write(sysfs_dir.join("0000-00-0d.0/vendor"), "0x1ae0\n");
    let _ = std::fs::write(sysfs_dir.join("0000-00-0d.0/device"), "0x0062\n");
    let _ = std::fs::create_dir_all(sysfs_dir.join("0000-00-0e.0"));
    let _ = std::fs::write(sysfs_dir.join("0000-00-0e.0/vendor"), "0x1ae0\n");
    let _ = std::fs::write(sysfs_dir.join("0000-00-0e.0/device"), "0x0075\n");
    if let Ok(sysfs_devs) = discover_sysfs_tpu_pci_devices(&sysfs_dir) {
        assert_ne!(sysfs_devs, [] as [DiscoveredPciDevice; 0]);
        if let Some(first_dev) = sysfs_devs.first() {
            assert_eq!(first_dev.clone(), *first_dev);
            assert_ne!(format!("{first_dev:?}"), "");
        }
    }
    assert!(
        discover_sysfs_tpu_pci_devices(std::path::Path::new("/nonexistent_sysfs_dir")).is_err()
    );
    assert_ne!(format!("{PciDeviceEnumerator:?}{scanned:?}"), "");
    let _ = std::fs::remove_dir_all(&tmp_dir);

    for tpu_gen in [
        TpuGeneration::V2,
        TpuGeneration::V3,
        TpuGeneration::V4,
        TpuGeneration::V4Lite,
        TpuGeneration::V5e,
        TpuGeneration::V5p,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        let rmap = ChipRegisterMap::for_generation(tpu_gen);
        assert_eq!(rmap.generation, tpu_gen);
        assert_ne!(rmap.chip_codename, "");
        assert!(rmap.hardware_abi_version >= 65_537);
        assert_eq!(rmap.clone(), rmap);
        assert_ne!(format!("{rmap:?}"), "");
        let descs = rmap.csr_descriptors();
        assert!(descs.len() >= 6);
        assert!(ChipRegisterMap::lookup_csr_by_name(tpu_gen, "RUN_STATUS").is_some());
        assert!(ChipRegisterMap::lookup_csr_by_name(tpu_gen, "tc_0.tcs_core_state.PC").is_some());
        assert!(ChipRegisterMap::lookup_csr_by_name(tpu_gen, "NONEXISTENT_CSR").is_none());
        assert!(ChipRegisterMap::lookup_csr_by_offset(tpu_gen, rmap.tc0_run_status_csr).is_some());
        assert!(ChipRegisterMap::lookup_csr_by_offset(tpu_gen, 0xDEAD_BEEF).is_none());
        if let Some(d0) = descs.first() {
            assert_eq!(d0.access, CsrAccessPermission::WriteOnly);
            assert_eq!(d0.clone(), *d0);
            assert_eq!(d0.apply_write_value(0, 99), 99);
            let bf0 = d0.bitfields.first().copied();
            assert_eq!(bf0.clone(), bf0);
            if let Some(bf) = bf0 {
                assert_eq!(bf.unpack(bf.pack(0, 42)), 42);
            }
            assert_eq!(
                d0.unpack_bitfield(d0.pack_bitfield(0, "VALUE", 55).unwrap_or(0), "VALUE"),
                Some(55)
            );
            assert!(d0.unpack_bitfield(0, "MISSING_BF").is_none());
            assert!(d0.pack_bitfield(0, "MISSING_BF", 1).is_none());
            assert_ne!(
                format!("{d0:?}{bf0:?}{:?}", CsrAccessPermission::WriteOnly),
                ""
            );
        }
        if let Some(run_desc) = rmap.lookup_by_name("RUN_STATUS") {
            assert_eq!(run_desc.apply_write_value(7, 99), 7);
            let packed_state = run_desc.pack_bitfield(0, "STATE", 3).unwrap_or(0);
            assert_eq!(run_desc.unpack_bitfield(packed_state, "STATE"), Some(3));
        }
        if let Some(w1c_desc) = rmap.lookup_by_name("VMEM_FAULT_ADDR") {
            assert_eq!(w1c_desc.apply_write_value(0b1111, 0b0101), 0b1010);
        }
    }
    let emu_mmio = EmulatedKernelDriverBackend::default();
    emu_mmio.reset_csrs_for_generation(TpuGeneration::V5e);
    let v5e_map = ChipRegisterMap::for_generation(TpuGeneration::V5e);
    assert_eq!(
        emu_mmio.write_csr_checked(TpuGeneration::V5e, v5e_map.tc0_run_status_csr, 99),
        1
    );
    assert_eq!(
        emu_mmio.write_csr_checked(TpuGeneration::V5e, v5e_map.tc0_pc_csr, 128),
        128
    );
    assert_eq!(
        emu_mmio.write_csr_checked(TpuGeneration::V5e, 0xDEAD_BEEF, 77),
        77
    );

    if let Ok((r_fd, w_fd)) = PosixKernelDriverBackend.create_eventfd_pair() {
        assert!(PosixKernelDriverBackend.signal_eventfd(w_fd, 7).is_ok());
        assert_eq!(
            PosixKernelDriverBackend.wait_for_interrupt_eventfd(r_fd, 50),
            Ok(7)
        );
        assert!(
            PosixKernelDriverBackend
                .wait_for_interrupt_eventfd(r_fd, 0)
                .is_err()
        );
        let _ = PosixKernelDriverBackend.close_eventfd_pair(r_fd, w_fd);
    }
    assert!(
        PosixKernelDriverBackend
            .signal_eventfd(EventFdHandle(-1), 1)
            .is_err()
    );
    if let Ok((r_short, w_short)) = PosixKernelDriverBackend.create_eventfd_pair() {
        let _ = PosixKernelDriverBackend.close_device(w_short.0);
        assert!(
            PosixKernelDriverBackend
                .wait_for_interrupt_eventfd(r_short, 10)
                .is_err()
        );
        let _ = PosixKernelDriverBackend.close_device(r_short.0);
    }

    let mut vm = TpuCoreVmState::default();
    let tile_f32 = ElementType::F32.pack_from_f64_slice(&[2.0, 4.0, 6.0, 8.0]);
    vm.vreg_tiles.insert(0, tile_f32.clone());
    vm.vreg_tiles.insert(1, tile_f32.clone());
    vm.vmem_allocations.insert(32, tile_f32);
    assert!(
        PosixKernelDriverBackend
            .mmap_bar_aperture(FileDescriptor(-1), ByteSize(0))
            .is_err()
    );
    assert_eq!(vm.cycles_executed, 0);
    assert!(vm.wait_sync_flag(0, 1, 1).is_err());
    if let Ok(prog) = CompiledProgram::compile("mlir", b"dot_general", b"") {
        let mut m_bundles = prog.encode_vliw_program();
        if let Some(b0) = m_bundles.first_mut() {
            b0.matrix_slots[0].lhs_vreg = 0;
            b0.matrix_slots[0].rhs_vreg = 1;
            b0.matrix_slots[0].acc_vreg = 2;
            b0.dma_slot.dma_opcode = 1;
            b0.dma_slot.src_space = 1;
        }
        vm.execute_vliw_stream(&m_bundles);
        vm.mxu_weights = vec![1.0, 1.0, 1.0, 1.0];
        vm.execute_vliw_stream(&m_bundles);
        if let Some(ds_exec) = prog.to_tpu_executable_proto().ds_executable {
            vm.execute_deepsea_proto(&ds_exec);
        }
        vm.execute_deepsea_proto(&crate::proto::DeepseaExecutableProto::default());
        vm.execute_deepsea_proto(&crate::proto::DeepseaExecutableProto {
            core_program: Some(crate::proto::TpuCoreProgramProto {
                memory_segments: vec![crate::proto::TpuMemorySegmentSetProto::default()],
                ..crate::proto::TpuCoreProgramProto::default()
            }),
            ..crate::proto::DeepseaExecutableProto::default()
        });
    }
    if let Ok(prog_exp) = CompiledProgram::compile("mlir", b"exp_f32", b"") {
        let mut bundles = prog_exp.encode_vliw_program();
        vm.preg[0] = true;
        for (idx, sc_op) in [2_u8, 3, 4, 5, 6].into_iter().enumerate() {
            if let Some(b0) = bundles.first().copied() {
                let mut b_mod = b0;
                b_mod.scalar_slots[0].opcode = sc_op;
                b_mod.scalar_slots[0].src0_sreg = 0;
                b_mod.scalar_slots[0].dst_sreg = u8::try_from(idx + 1).unwrap_or(1);
                b_mod.scalar_slots[0].imm32 = 1;
                bundles.push(b_mod);
            }
        }
        if let Some(b0) = bundles.first().copied() {
            let mut b_br_false = b0;
            b_br_false.scalar_slots[0].opcode = 6;
            b_br_false.scalar_slots[0].src0_sreg = 10;
            b_br_false.scalar_slots[0].dst_sreg = 10;
            b_br_false.scalar_slots[0].imm32 = 0;
            bundles.push(b_br_false);
        }
        for v_op in [
            TpuOpCode::AddF32 as u16,
            TpuOpCode::SubF32 as u16,
            TpuOpCode::MulF32 as u16,
            TpuOpCode::DivF32 as u16,
            TpuOpCode::MaxF32 as u16,
            TpuOpCode::MinF32 as u16,
            TpuOpCode::NegF32 as u16,
            TpuOpCode::Abs as u16,
            TpuOpCode::Identity as u16,
            TpuOpCode::Select as u16,
            TpuOpCode::Clamp as u16,
            TpuOpCode::CompareEq as u16,
            TpuOpCode::CompareLt as u16,
            TpuOpCode::CompareGt as u16,
            TpuOpCode::And as u16,
            TpuOpCode::Or as u16,
            TpuOpCode::XorBytes as u16,
            TpuOpCode::Not as u16,
            TpuOpCode::ShiftLeft as u16,
            TpuOpCode::ShiftRightLogical as u16,
            TpuOpCode::ShiftRightArithmetic as u16,
            TpuOpCode::PopulationCount as u16,
            TpuOpCode::CountLeadingZeros as u16,
            TpuOpCode::UniformQuantize as u16,
            TpuOpCode::UniformDequantize as u16,
            TpuOpCode::BitcastConvert as u16,
            999_u16,
        ] {
            if let Some(b0) = bundles.first().copied() {
                let mut b_mod = b0;
                b_mod.vector_slots[0].opcode = v_op;
                b_mod.vector_slots[0].lane_mask = 0b0101_0101;
                bundles.push(b_mod);
            }
        }
        vm.vreg_words[0] = 2.0_f32.to_bits();
        vm.vreg_words[1] = 4.0_f32.to_bits();
        if let Some(b0) = bundles.first().copied() {
            let mut b_div_nonzero = b0;
            b_div_nonzero.vector_slots[0].opcode = TpuOpCode::DivF32 as u16;
            b_div_nonzero.vector_slots[0].src0_vreg = 0;
            b_div_nonzero.vector_slots[0].src1_vreg = 1;
            bundles.push(b_div_nonzero);
        }
        for (x_op, p_mode, imm) in [
            (TpuOpCode::ExpF32 as u8, 0_u8, 0_u16),
            (TpuOpCode::TanhF32 as u8, 0, 0),
            (TpuOpCode::Log as u8, 0, 0),
            (TpuOpCode::Sqrt as u8, 0, 0),
            (TpuOpCode::Rsqrt as u8, 0, 0),
            (TpuOpCode::Sine as u8, 0, 0),
            (TpuOpCode::Cosine as u8, 0, 0),
            (TpuOpCode::Transpose as u8, 2, 0),
            (TpuOpCode::Transpose as u8, 0, 0),
            (TpuOpCode::Reverse as u8, 0, 0),
            (TpuOpCode::Iota as u8, 0, 4),
            (TpuOpCode::DynamicSlice as u8, 0, 1),
            (TpuOpCode::BroadcastInDim as u8, 0, 8),
            (TpuOpCode::Slice as u8, 1, 3),
            (TpuOpCode::Slice as u8, 0, 0),
            (TpuOpCode::Pad as u8, 1, 1),
            (TpuOpCode::Concatenate as u8, 0, 1),
            (TpuOpCode::Gather as u8, 0, 1),
            (TpuOpCode::Scatter as u8, 0, 1),
            (250_u8, 0, 0),
        ] {
            if let Some(b0) = bundles.first().copied() {
                let mut b_mod = b0;
                b_mod.xlu_slots[0].opcode = x_op;
                b_mod.xlu_slots[0].perm_mode = p_mode;
                b_mod.xlu_slots[0].imm16 = imm;
                b_mod.xlu_slots[0].src_vreg = 0;
                b_mod.xlu_slots[0].dst_vreg = 2;
                bundles.push(b_mod);
            }
        }
        // Test rectangular & batched [2, 2, 2] x [2, 2, 4] -> [2, 2, 4] MXU across BF16, F32, INT8, FP8, S4
        let rect_lhs = ElementType::F32.pack_from_f64_slice(&[1.5_f64; 4]);
        let rect_rhs = ElementType::F32.pack_from_f64_slice(&[2.0_f64; 2 * 2 * 4]);
        vm.vreg_tiles.insert(10, rect_lhs);
        vm.vreg_tiles.insert(11, rect_rhs);
        vm.mxu_weights.clear();
        for p_mode in 0..=4_u8 {
            if let Some(b0) = bundles.first().copied() {
                let mut b_mxu = b0;
                b_mxu.matrix_slots[0].opcode = 1;
                b_mxu.matrix_slots[0].precision_mode = p_mode;
                b_mxu.matrix_slots[0].lhs_vreg = 10;
                b_mxu.matrix_slots[0].rhs_vreg = 11;
                b_mxu.matrix_slots[0].acc_vreg = 12;
                b_mxu.matrix_slots[0].flags = (2 << 8) | 4;
                b_mxu.matrix_slots[0].k_tiles = (2 << 8) | 2;
                vm.step_vliw_bundle(&b_mxu);
                let out_tile = vm.vreg_tiles.get(&12).cloned().unwrap_or_default();
                let unpacked = ElementType::F32.unpack_to_f64_vec(&out_tile);
                assert_eq!(unpacked.len(), 2 * 2 * 4);
            }
        }
        vm.execute_vliw_stream(&bundles);
    }
    assert!(vm.wait_sync_flag(0, 1, 1).is_ok());
    assert!(vm.cycles_executed >= 1);
    assert!(vm.mxu_accum.iter().any(|&v| v >= 1.0));
    assert_ne!(format!("{vm:?}"), "");
    let vm_cloned = vm.clone();
    assert_eq!(vm_cloned.cycles_executed, vm.cycles_executed);

    let hcmd = crate::proto::HostCommandEnvelopeProto {
        opcode: 1,
        continuation_id: 77,
        core_id: 0,
        handler_id: 1,
        payload: Vec::new(),
        ..crate::proto::HostCommandEnvelopeProto::default()
    };
    vm.dispatch_host_command(&hcmd);
    assert_eq!(vm.sreg[0], 77);
    let hcmd2 = crate::proto::HostCommandEnvelopeProto {
        opcode: 2,
        continuation_id: 78,
        core_id: 0,
        handler_id: 1,
        payload: vec![1, 2, 3, 4],
        ..crate::proto::HostCommandEnvelopeProto::default()
    };
    vm.dispatch_host_command(&hcmd2);
    assert_eq!(vm.sreg[0], 78);

    if let Ok(mut prog) =
        CompiledProgram::compile("mlir", b"module @vm_exec { stablehlo.add }", b"")
    {
        let in_bytes = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
        let imem_bin = prog.encode_architectural_imem();
        assert!(
            vm.execute_imem_binary(&imem_bin, vec![in_bytes.clone(), in_bytes.clone()], 1)
                .is_ok()
        );
        assert!(vm.execute_imem_binary(&[], vec![], 1).is_err());
        assert!(vm.execute_imem_binary(&[0_u8; 17], vec![], 1).is_err());
        let mut bad_imem = imem_bin;
        if let Some(b) = bad_imem.get_mut(16) {
            *b = 250;
        }
        assert!(vm.execute_imem_binary(&bad_imem, vec![], 1).is_err());
        let exec_res = vm.execute(&prog, vec![in_bytes.clone(), in_bytes.clone()]);
        assert!(exec_res.is_ok());
        prog.output_slots = vec![99];
        assert!(vm.execute(&prog, vec![in_bytes.clone()]).is_err());
        prog.output_slots.clear();
        assert!(vm.execute(&prog, vec![in_bytes]).is_err());
    }

    // Test SparseCoreVmState gather and SGD / Adagrad / Adam / Ftrl / RmsProp / Momentum / Lion scatter updates
    let mut sc_vm = SparseCoreVmState::new(0, 4, 2, 1.0);
    let gathered = sc_vm.sparse_gather(&[1, 3]);
    assert_eq!(gathered, vec![1.0, 1.0, 1.0, 1.0]);
    for opt in [
        SparseCoreOptimizer::Sgd { learning_rate: 0.1 },
        SparseCoreOptimizer::Adagrad {
            learning_rate: 0.1,
            epsilon: 1e-6,
        },
        SparseCoreOptimizer::Adam {
            learning_rate: 0.01,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
        },
        SparseCoreOptimizer::Ftrl {
            learning_rate: 0.1,
            learning_rate_power: -0.5,
            l1_regularization: 10.0,
            l2_regularization: 0.01,
        },
        SparseCoreOptimizer::Ftrl {
            learning_rate: 0.1,
            learning_rate_power: -0.5,
            l1_regularization: 0.0,
            l2_regularization: 0.01,
        },
        SparseCoreOptimizer::RmsProp {
            learning_rate: 0.01,
            decay: 0.9,
            momentum: 0.9,
            epsilon: 1e-6,
        },
        SparseCoreOptimizer::Momentum {
            learning_rate: 0.05,
            momentum: 0.9,
        },
        SparseCoreOptimizer::Lion {
            learning_rate: 0.01,
            beta1: 0.9,
            beta2: 0.99,
            weight_decay: 0.01,
        },
    ] {
        sc_vm.sparse_scatter_update(&[1], &[0.5, -0.5], opt);
    }
    assert!(sc_vm.steps_executed >= 8);
    assert_eq!(sc_vm.clone(), sc_vm);
    assert_ne!(
        format!(
            "{sc_vm:?}{:?}",
            SparseCoreOptimizer::Sgd { learning_rate: 0.1 }.clone()
        ),
        ""
    );

    // Test 3x3 Cholesky and TriangularSolve
    let chol_3x3 = SimulatedTpuHal::eval_cholesky(&[4.0, 2.0, 0.0, 2.0, 5.0, 0.0, 0.0, 0.0, 9.0]);
    assert_eq!(chol_3x3.len(), 9);
    assert!((chol_3x3.first().copied().unwrap_or(0.0) - 2.0).abs() < 1e-6);
    assert!((chol_3x3.get(8).copied().unwrap_or(0.0) - 3.0).abs() < 1e-6);
    let tri_3x3 = SimulatedTpuHal::eval_triangular_solve(
        &[2.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 3.0],
        &[2.0, 0.0, 0.0, 3.0, 0.0, 0.0, 9.0, 0.0, 0.0],
    );
    assert_eq!(tri_3x3.len(), 9);
    assert!((tri_3x3.first().copied().unwrap_or(0.0) - 1.0).abs() < 1e-6);
    assert!((tri_3x3.get(3).copied().unwrap_or(0.0) - 1.0).abs() < 1e-6);
    assert!((tri_3x3.get(6).copied().unwrap_or(0.0) - 3.0).abs() < 1e-6);
}
