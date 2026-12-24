//! Phase 7 100% branch closure and multi-chip gated ASIC dispatch tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn phase7_100_percent_branch_and_line_closure() -> LibTpuResult<()> {
    // 1. simulated.rs & syscall.rs default trait methods
    let sim = SimulatedTpuHal::new(&TpuInitConfig::default());
    assert_eq!(sim.allocated_block_size(DeviceId(0), DeviceAddress(0)), 256);
    assert_eq!(ZeroDevFdSyscalls.mmio_read_u64(0, MmioOffset(0))?, 0);
    ZeroDevFdSyscalls.mmio_write_u64(0, MmioOffset(0), 1)?;
    assert_eq!(
        ZeroDevFdSyscalls.try_fast_dma_h2d(DeviceId(0), 0, &[], 0),
        None
    );
    let mut zero_dma_out = [];
    assert_eq!(
        ZeroDevFdSyscalls.try_fast_dma_d2h(DeviceId(0), 0, &mut zero_dma_out, 0),
        None
    );
    assert_eq!(
        ZeroDevFdSyscalls.try_fast_dma_d2d(DeviceId(0), 0, DeviceId(0), 0, 0, 0),
        None
    );

    // 2. pcie.rs remaining branches (`start == 0 && end != 0`, `"0X..."`, plain `iommu_group`, `vfio_candidate`, `link_up = false`)
    assert!(
        SysfsPcieEnumerator::parse_bar_resource(
            "0x0000000000000000 0x0000000000000fff 0x0000000000000200\n",
            0,
        )
        .is_mmio_populated()
    );
    let _ = HardwareCsrProber::pack_ici_port_status_csr(false, 0, 0, 0);

    let tmp_pcie =
        std::env::temp_dir().join(format!("libtpu_phase7_pcie_extra_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_pcie);
    let sys_p = tmp_pcie.join("sys");
    let dev_p = tmp_pcie.join("dev");
    std::fs::create_dir_all(dev_p.join("vfio"))?;
    std::fs::write(dev_p.join("vfio").join("8"), b"")?;
    std::fs::write(dev_p.join("vfio").join("9"), b"")?;
    std::fs::write(dev_p.join("accel9"), b"")?;

    let fn_vfio_only = sys_p.join("0000-00-08.0");
    std::fs::create_dir_all(&fn_vfio_only)?;
    std::fs::write(fn_vfio_only.join("vendor"), "0X1AE0\n")?;
    std::fs::write(fn_vfio_only.join("device"), "0X0063\n")?;
    std::fs::write(fn_vfio_only.join("iommu_group"), "8\n")?;

    let fn_both = sys_p.join("0000-00-09.0");
    std::fs::create_dir_all(fn_both.join("accel").join("accel9"))?;
    std::fs::write(fn_both.join("vendor"), "0x1ae0\n")?;
    std::fs::write(fn_both.join("device"), "0x0063\n")?;
    std::fs::write(fn_both.join("iommu_group"), "9\n")?;

    let extra_enum = SysfsPcieEnumerator::enumerate_devices(&sys_p, &dev_p)?;
    assert_eq!(extra_enum.len(), 2);
    let _ = std::fs::remove_dir_all(&tmp_pcie);

    // 3. iommu.rs remaining branches (`max_order == 30`, non-pow2 `within_cap == false`, slab/buddy OOM, `MAP_FAILED`, step-faulting ioctls)
    let _huge_cap_buddy = BuddySlabHbmAllocator::new(0x1000_0000, 8_u64 << 40);
    let mut three_page = BuddySlabHbmAllocator::new(0x1000_0000, 12 * 1024);
    let p0 = three_page.allocate(4096)?;
    let p1 = three_page.allocate(4096)?;
    let p2 = three_page.allocate(4096)?;
    let _ = three_page.deallocate(p2)?;
    let _ = three_page.deallocate(p1)?;
    let _ = three_page.deallocate(p0)?;

    let mut one_page = BuddySlabHbmAllocator::new(0x1000_0000, 4096);
    let only_pg = one_page.allocate(4096)?;
    assert!(one_page.allocate(128).is_err());
    assert!(one_page.allocate(4096).is_err());
    let _ = one_page.deallocate(only_pg)?;

    let mut q_alloc = BuddySlabHbmAllocator::new(0x4000_0000, 12 * 1024);
    q_alloc.set_order0_quarantine_depth(2);
    let qa = q_alloc.allocate(4096)?;
    let qb = q_alloc.allocate(4096)?;
    let qc = q_alloc.allocate(4096)?;
    let _ = q_alloc.deallocate(qa)?;
    assert!(q_alloc.resolve_range(qa, 16).is_none());
    let _ = q_alloc.deallocate(qb)?;
    let _ = q_alloc.deallocate(qc)?;
    let q_coalesced = q_alloc.allocate(8192)?;
    let _ = q_alloc.deallocate(q_coalesced)?;
    let mut q_tiny = BuddySlabHbmAllocator::new(0x5000_0000, 4096);
    q_tiny.set_order0_quarantine_depth(2);
    let qt = q_tiny.allocate(4096)?;
    let _ = q_tiny.deallocate(qt)?;
    assert!(q_tiny.allocate(8192).is_err());

    assert!(PinnedDmaBuffer::allocate(isize::MAX as usize).is_err());

    for fail_step in 1..=12 {
        let fault = StepFaultSyscalls::new(fail_step);
        let _ = VfioIommuSession::open_and_initialize(&fault, 0, "0000:00:04.0");
        let fault_g = StepFaultSyscalls::new(fail_step);
        let _ = GasketIommuSession::open_and_initialize(&fault_g, "/dev/accel0");
    }
    let ok_vfio =
        VfioIommuSession::open_and_initialize(&StepFaultSyscalls::new(0), 0, "0000:00:04.0")?;
    assert!(
        ok_vfio
            .map_dma(&StepFaultSyscalls::new(1), 0x1000, 0x2000, 4096)
            .is_err()
    );
    assert!(
        ok_vfio
            .unmap_dma(&StepFaultSyscalls::new(1), 0x2000, 4096)
            .is_err()
    );
    assert!(
        ok_vfio
            .mmap_bar_region(&StepFaultSyscalls::new(1), 0, ByteSize(4096))
            .is_err()
    );
    assert!(
        ok_vfio
            .bind_msix_eventfd(&StepFaultSyscalls::new(1), 0, 1)
            .is_err()
    );
    assert!(ok_vfio.hot_reset(&StepFaultSyscalls::new(1)).is_err());

    let ok_gasket =
        GasketIommuSession::open_and_initialize(&StepFaultSyscalls::new(0), "/dev/accel0")?;
    assert!(
        ok_gasket
            .map_buffer(&StepFaultSyscalls::new(1), 0x1000, 0x2000, 4096)
            .is_err()
    );
    assert!(
        ok_gasket
            .unmap_buffer(&StepFaultSyscalls::new(1), 0x2000, 4096)
            .is_err()
    );
    assert!(
        ok_gasket
            .map_dmabuf(&StepFaultSyscalls::new(1), 5, 0x2000, 3)
            .is_err()
    );
    assert!(
        ok_gasket
            .set_eventfd(&StepFaultSyscalls::new(1), 0, 5)
            .is_err()
    );
    assert!(
        ok_gasket
            .clear_eventfd(&StepFaultSyscalls::new(1), 0)
            .is_err()
    );

    // 4. core_engine.rs remaining branches (`imem_byte_len == 0`, bad `cmem_blob`, `x0.opcode != 0`, scalar-only, `collective_op` without tile/fabric, SparseCoreV3 non-gather & empty slices, empty vreg output fallback)
    let hbm = Arc::new(Mutex::new(SparseHbmStore::new()));
    let fabric = VirtualIciTorusFabric::new();
    let mut cur = 0_u32;
    assert!(
        ArchitecturalBitStreamEngine::execute_from_hbm(
            TpuGeneration::V5e,
            DeviceId(0),
            &hbm,
            None,
            HBM_IMEM_TENSORCORE_BASE,
            0,
            0,
            0,
            &[],
            &[],
            0,
            &mut cur,
        )
        .is_err()
    );

    let mut xlu_bundle = LloBundle {
        generation: TpuGeneration::V6e,
        ..LloBundle::default()
    };
    xlu_bundle.xlu_slots[0].opcode = 1;
    xlu_bundle.xlu_slots[0].dst_vreg = 3;
    xlu_bundle.dma_slot.collective_op = 14;
    let mut scalar_bundle = LloBundle {
        generation: TpuGeneration::V6e,
        stall_cycles: 2,
        ..LloBundle::default()
    };
    scalar_bundle.dma_slot.collective_op = 14;
    let mut two_bundles = encode_bundle_for_generation(TpuGeneration::V6e, &xlu_bundle);
    two_bundles.extend_from_slice(&encode_bundle_for_generation(
        TpuGeneration::V6e,
        &scalar_bundle,
    ));
    hbm.lock()
        .write_bytes(HBM_IMEM_TENSORCORE_BASE, &two_bundles);
    hbm.lock().write_bytes(HBM_CMEM_RODATA_BASE, b"bad_cmem");

    let sc_non_gather = SparseCoreV3Codec::encode(&SparseCoreV3Instruction {
        subcore: SparseCoreSubcoreKind::Tac,
        op: SparseCoreOp::SyncBarrier,
        optimizer_id: 0,
        quant_mode: 0,
        vector_lanes: 8,
        spmem_offset: 0,
        hbm3e_byte_address: 0,
        sync_flag_id: 1,
    });
    let sc_gather = SparseCoreV3Codec::encode(&SparseCoreV3Instruction {
        subcore: SparseCoreSubcoreKind::Tec,
        op: SparseCoreOp::SpmemGatherDma,
        optimizer_id: 0,
        quant_mode: 0,
        vector_lanes: 8,
        spmem_offset: 0,
        hbm3e_byte_address: 0,
        sync_flag_id: 1,
    });
    let mut sc_both = Vec::new();
    sc_both.extend_from_slice(&sc_non_gather);
    sc_both.extend_from_slice(&sc_gather);
    hbm.lock().write_bytes(HBM_IMEM_SPARSECORE_BASE, &sc_both);

    // Run once with `fabric = None` and empty inputs, then with `fabric = Some(&fabric)` and 2-byte (< 4B) inputs
    let _ = ArchitecturalBitStreamEngine::execute_from_hbm(
        TpuGeneration::V6e,
        DeviceId(0),
        &hbm,
        None,
        HBM_IMEM_TENSORCORE_BASE,
        two_bundles.len(),
        8,
        sc_both.len(),
        &[(0, 16), (0x1000, 0)],
        &[(0, 16), (0x2000, 0), (0x3000, 16)],
        0,
        &mut cur,
    )?;
    let _ = ArchitecturalBitStreamEngine::execute_from_hbm(
        TpuGeneration::V6e,
        DeviceId(0),
        &hbm,
        Some(&fabric),
        HBM_IMEM_TENSORCORE_BASE,
        two_bundles.len(),
        0,
        sc_both.len(),
        &[(0x1000, 2), (0x1100, 2)],
        &[(0x3000, 16)],
        0,
        &mut cur,
    )?;
    let _ = ArchitecturalBitStreamEngine::execute_from_hbm(
        TpuGeneration::V6e,
        DeviceId(0),
        &hbm,
        Some(&fabric),
        HBM_IMEM_TENSORCORE_BASE,
        two_bundles.len(),
        0,
        sc_both.len(),
        &[(0x1000, 8), (0x1100, 2)],
        &[(0x3000, 16)],
        0,
        &mut cur,
    )?;

    // 5. device.rs remaining branches (`read_chip_csr_u64`, `mmio_read_u64(2)`, `iommu_by_iova` resolution, zero-length H2D/D2H, `imem_phys == 0` fault, `opcode = 0` & `99`, `flags = 0`, zero host_vaddr ioctls)
    let vdev = VirtualVfioGasketDevice::default();
    let _ = vdev.read_chip_csr_u64(MmioOffset(0))?;
    assert_eq!(vdev.mmio_read_u64(2, MmioOffset(0))?, 0);
    let dev_fd = vdev.open_device("/dev/accel0")?;
    let host_buf = PinnedDmaBuffer::allocate(4096)?;

    // Map with `host_address == 0` and with distinct `device_address = 0x7000_0000` -> `host_buf.host_vaddr()`
    let mut zero_gasket = GasketPageTableIoctl {
        page_table_index: 0,
        size: 4096,
        host_address: 0,
        device_address: 0x8000_0000,
    };
    let _ = vdev.ioctl_typed(dev_fd, GASKET_IOCTL_MAP_BUFFER, &mut zero_gasket)?;
    let mut iova_gasket = GasketPageTableIoctl {
        page_table_index: 0,
        size: 4096,
        host_address: host_buf.host_vaddr(),
        device_address: 0x7000_0000,
    };
    let _ = vdev.ioctl_typed(dev_fd, GASKET_IOCTL_MAP_BUFFER, &mut iova_gasket)?;
    let mut unmapped_gasket = GasketPageTableIoctl {
        page_table_index: 0,
        size: 4096,
        host_address: 0,
        device_address: 0x9999_0000,
    };
    let _ = vdev.ioctl_typed(dev_fd, GASKET_IOCTL_UNMAP_BUFFER, &mut unmapped_gasket)?;

    let mut zero_vfio = VfioDmaMapIoctl {
        argsz: 32,
        flags: 3,
        vaddr: 0,
        iova: 0x8100_0000,
        size: 4096,
    };
    let _ = vdev.ioctl_typed(dev_fd, VFIO_IOMMU_MAP_DMA_IOCTL, &mut zero_vfio)?;
    let mut unmapped_vfio = VfioDmaUnmapIoctl {
        argsz: 24,
        flags: 0,
        iova: 0x9999_0000,
        size: 4096,
    };
    let _ = vdev.ioctl_typed(dev_fd, VFIO_IOMMU_UNMAP_DMA_IOCTL, &mut unmapped_vfio)?;
    let mut neg_efd = GasketInterruptEventFd {
        interrupt: 3,
        event_fd: u64::MAX,
    };
    let _ = vdev.ioctl_typed(dev_fd, GASKET_IOCTL_SET_EVENTFD, &mut neg_efd)?;

    // Helper closure to submit a single ring descriptor at current tail
    let submit_one = |mut pkt: HardwareDmaCommandDescriptor, ring_slot: u64| -> LibTpuResult<()> {
        pkt.crc32c = pkt.compute_checksum();
        for (idx, ch) in pkt.to_bytes().chunks_exact(8).enumerate() {
            let mut arr = [0_u8; 8];
            arr.copy_from_slice(ch);
            vdev.mmio_write_u64(
                2,
                MmioOffset(BAR2_DMA_RING_OFFSET + (ring_slot % 64) * 64 + (idx as u64) * 8),
                u64::from_le_bytes(arr),
            )?;
        }
        vdev.mmio_write_u64(0, MmioOffset(BAR0_CSR_HBM_DMA_RING_TAIL), ring_slot + 1)
    };

    // slot 0: opcode=1 zero-len (`byte_len == 0`) with `flags = 0`
    let mut d0 = HardwareDmaCommandDescriptor::new(1, 9, 1, 0, 0x1000_0000, 0, 0, 0, 1);
    d0.flags = 0;
    submit_one(d0, 0)?;
    // slot 1: opcode=1 via `iommu_by_iova` (`src_iova = 0x7000_0000`) on unbound queue 9
    submit_one(
        HardwareDmaCommandDescriptor::new(1, 9, 2, 0x7000_0000, 0x1000_0000, 64, 0, 0, 2),
        1,
    )?;
    // slot 2: opcode=2 zero-len (`byte_len == 0`)
    submit_one(
        HardwareDmaCommandDescriptor::new(2, 9, 3, 0x1000_0000, 0, 0, 0, 0, 3),
        2,
    )?;
    // slot 3: opcode=0 (NOP) & slot 4: opcode=99 (unknown no-op)
    submit_one(
        HardwareDmaCommandDescriptor::new(0, 9, 4, 0, 0, 0, 0, 0, 4),
        3,
    )?;
    submit_one(
        HardwareDmaCommandDescriptor::new(99, 9, 5, 0, 0, 0, 0, 0, 5),
        4,
    )?;
    // Negative interrupt_fd (`-5`) in `signal_queue_os_eventfd` doesn't insert, already covered;
    // Now test failing descriptors (`off + len > cap`, `host_vaddr == 0`, D2H unmapped, ExecuteImem `imem_phys == 0` invalid len)
    assert!(
        submit_one(
            HardwareDmaCommandDescriptor::new(
                1,
                0,
                6,
                host_buf.host_vaddr(),
                0x1000_0000,
                8192,
                0,
                0,
                6,
            ),
            5,
        )
        .is_err()
    );
    assert!(
        submit_one(
            HardwareDmaCommandDescriptor::new(1, 0, 7, 0x8000_0000, 0x1000_0000, 64, 0, 0, 7),
            5,
        )
        .is_err()
    );
    assert!(
        submit_one(
            HardwareDmaCommandDescriptor::new(2, 0, 8, 0x1000_0000, 0xDEAD_0000, 64, 0, 0, 8),
            5,
        )
        .is_err()
    );
    assert!(
        submit_one(
            HardwareDmaCommandDescriptor::new(3, 0, 9, 0, 0, 7, 0, 1, 9),
            5,
        )
        .is_err()
    );
    //Also resolve_host_dma_ptr len == 0 directly via a 0-byte map or check
    assert!(
        submit_one(
            HardwareDmaCommandDescriptor::new(1, 0, 10, 0x7000_0000, 0x1000_0000, 8192, 0, 0, 10),
            5,
        )
        .is_err()
    );

    // 6. linux.rs remaining branches
    let vis_cfg = TpuInitConfig {
        chips_per_host_bounds: ChipCoordinates::new(2, 1, 1),
        visible_devices: Some(vec![DeviceId(0)]),
        ..TpuInitConfig::default()
    };
    let non_emu =
        LinuxDeviceHal::with_raw_fd(KernelDriverMode::Gasket, ZeroDevFdSyscalls, 42, &vis_cfg);
    assert_eq!(non_emu.topology.devices.len(), 1);
    assert_eq!(non_emu.read_chip_csr_u64(MmioOffset(0))?, 0);
    let empty_xs = non_emu.harvest_hardware_xplane_traces(DeviceId(0))?;
    assert_eq!(empty_xs.planes.len(), 1);

    let emu_hal = LinuxDeviceHal::open(
        KernelDriverMode::Gasket,
        VirtualVfioGasketDevice::default(),
        &TpuInitConfig::default(),
    )?;
    // Harvest before any execution (`cursor == 0`) & with ICI RDMA (`unit_tag = 4`)
    let _ = emu_hal.harvest_hardware_xplane_traces(DeviceId(0))?;
    emu_hal.unregister_interrupt_eventfd()?;
    emu_hal.initialize_gasket_device(12)?;
    emu_hal.upload_bytes_to_device_hbm(DeviceId(0), 0x0100_0000, &[])?;

    let add_mlir = br"
module @hw_add2 {
  func.func public @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
";
    let prog = CompiledProgram::compile("mlir", add_mlir, &[])?;
    let a = emu_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16))?;
    let b = emu_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16))?;
    let _ = emu_hal.execute_hardware_direct_mode(DeviceId(0), &prog, &[a, b], &[])?;
    assert!(
        emu_hal
            .execute_hardware_direct_mode(DeviceId(99), &prog, &[a, b], &[])
            .is_err()
    );

    // Clear `scratch_staging` to hit `None` / `dst_vaddr == 0` branches in `upload_bytes_to_device_hbm` & `harvest_hardware_xplane_traces`
    *emu_hal.scratch_staging.lock() = None;
    emu_hal.upload_bytes_to_device_hbm(DeviceId(0), 0x0100_0000, &[1, 2, 3, 4])?;
    let _ = emu_hal.harvest_hardware_xplane_traces(DeviceId(0))?;
    emu_hal.initialize_gasket_device(12)?;

    // DeviceNotFound & D2D out-of-bounds error branches on `LinuxDeviceHal`
    assert!(
        emu_hal
            .allocate_device_memory(DeviceId(99), MemoryKind::DeviceHbm, ByteSize(16))
            .is_err()
    );
    assert!(emu_hal.deallocate_device_memory(DeviceId(99), a).is_err());
    assert!(emu_hal.write_device_memory(DeviceId(99), a, &[1]).is_err());
    let mut rbuf = [0_u8; 4];
    assert!(
        emu_hal
            .read_device_memory(DeviceId(99), a, &mut rbuf)
            .is_err()
    );
    assert!(
        emu_hal
            .copy_device_to_device(DeviceId(99), a, DeviceId(0), b, ByteSize(4))
            .is_err()
    );
    assert!(
        emu_hal
            .copy_device_to_device(DeviceId(0), a, DeviceId(99), b, ByteSize(4))
            .is_err()
    );
    assert!(
        emu_hal
            .copy_device_to_device(
                DeviceId(0),
                a,
                DeviceId(0),
                DeviceAddress(0xDEAD_0000),
                ByteSize(4),
            )
            .is_err()
    );
    assert!(
        emu_hal
            .execute_program(DeviceId(99), &prog, &[a, b], &[b])
            .is_err()
    );

    // Step-faulting `StepFaultSyscalls` across `LinuxDeviceHal::open` (Gasket & VFIO) & `execute_program` & `harvest_hardware_xplane_traces`
    for step in 1..=25 {
        if let Ok(fhal) = LinuxDeviceHal::open(
            KernelDriverMode::Gasket,
            StepFaultSyscalls::new(step),
            &TpuInitConfig::default(),
        ) {
            if let (Ok(fa), Ok(fb), Ok(fo)) = (
                fhal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16)),
                fhal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16)),
                fhal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16)),
            ) {
                let _ = fhal.write_device_memory(DeviceId(0), fa, &[0_u8; 16]);
                let _ = fhal.execute_program(DeviceId(0), &prog, &[fa, fb], &[fo]);
                let _ = fhal.harvest_hardware_xplane_traces(DeviceId(0));
            }
        }
        let _ = LinuxDeviceHal::open(
            KernelDriverMode::Vfio,
            StepFaultSyscalls::new(step),
            &TpuInitConfig::default(),
        );
    }
    for step in 26..=65 {
        if let Ok(fhal) = LinuxDeviceHal::open(
            KernelDriverMode::Gasket,
            StepFaultSyscalls::new(step),
            &TpuInitConfig::default(),
        ) && let (Ok(fa), Ok(fb), Ok(fo)) = (
            fhal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16)),
            fhal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16)),
            fhal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16)),
        ) {
            let _ = fhal.execute_program(DeviceId(0), &prog, &[fa, fb], &[fo]);
            let _ = fhal.harvest_hardware_xplane_traces(DeviceId(0));
        }
    }
    let direct_fallback_hal = LinuxDeviceHal::open(
        KernelDriverMode::Gasket,
        StepFaultSyscalls::new(0),
        &TpuInitConfig::default(),
    )?;
    let dfa = direct_fallback_hal.allocate_device_memory(
        DeviceId(0),
        MemoryKind::DeviceHbm,
        ByteSize(16),
    )?;
    let dfb = direct_fallback_hal.allocate_device_memory(
        DeviceId(0),
        MemoryKind::DeviceHbm,
        ByteSize(16),
    )?;
    direct_fallback_hal.write_device_memory(DeviceId(0), dfa, &[7_u8; 16])?;
    direct_fallback_hal.copy_device_to_device(DeviceId(0), dfa, DeviceId(0), dfb, ByteSize(16))?;
    let mut df_out = [0_u8; 16];
    direct_fallback_hal.read_device_memory(DeviceId(0), dfb, &mut df_out)?;
    assert_eq!(df_out, [7_u8; 16]);

    // 7. Remaining branch arms across `core_engine.rs`, `device.rs`, `pcie.rs`, and `linux.rs`
    let nop_coll_hbm = Arc::new(Mutex::new(SparseHbmStore::new()));
    let nop_fabric = VirtualIciTorusFabric::new();
    let mut nop_coll = LloBundle {
        generation: TpuGeneration::V6e,
        ..LloBundle::default()
    };
    nop_coll.dma_slot.dma_opcode = 14;
    nop_coll.dma_slot.collective_op = 14;
    nop_coll.dma_slot.sync_flag_id = 3;
    let nop_v6e_bytes = encode_bundle_for_generation(TpuGeneration::V6e, &nop_coll);
    nop_coll_hbm
        .lock()
        .write_bytes(HBM_IMEM_TENSORCORE_BASE, &nop_v6e_bytes);
    let sc_v3_gather = SparseCoreV3Codec::encode(&SparseCoreV3Instruction {
        subcore: SparseCoreSubcoreKind::Tec,
        op: SparseCoreOp::SpmemGatherDma,
        optimizer_id: 0,
        quant_mode: 0,
        vector_lanes: 8,
        spmem_offset: 0,
        hbm3e_byte_address: 0x1000_0000,
        sync_flag_id: 4,
    });
    nop_coll_hbm
        .lock()
        .write_bytes(HBM_IMEM_SPARSECORE_BASE, &sc_v3_gather);
    let mut c7 = 0_u32;
    // `fabric = None` on `collective_op >= 14`
    let _ = ArchitecturalBitStreamEngine::execute_from_hbm(
        TpuGeneration::V6e,
        DeviceId(0),
        &nop_coll_hbm,
        None,
        HBM_IMEM_TENSORCORE_BASE,
        nop_v6e_bytes.len(),
        0,
        sc_v3_gather.len(),
        &[],
        &[(0x1000_4000, 16)],
        0,
        &mut c7,
    )?;
    // `fabric = Some(&nop_fabric)` with empty `inputs` (`vreg_tiles` empty -> `None` & `unwrap_or_else`)
    let _ = ArchitecturalBitStreamEngine::execute_from_hbm(
        TpuGeneration::V6e,
        DeviceId(0),
        &nop_coll_hbm,
        Some(&nop_fabric),
        HBM_IMEM_TENSORCORE_BASE,
        nop_v6e_bytes.len(),
        0,
        sc_v3_gather.len(),
        &[],
        &[(0x1000_4000, 16)],
        0,
        &mut c7,
    )?;
    // `V6e` with 16-byte `SparseCoreV2Codec` stream (`sc_imem_byte_len % 24 != 0`)
    let sc_v2_raw = SparseCoreV2Codec::encode(&SparseCoreV2Instruction {
        subcore: SparseCoreSubcoreKind::Tec,
        op: SparseCoreOp::SpmemGatherDma,
        optimizer_id: 0,
        spmem_offset: 0,
        hbm_page_offset: 0,
        transfer_bytes: 64,
        sync_flag_id: 5,
    });
    nop_coll_hbm
        .lock()
        .write_bytes(HBM_IMEM_SPARSECORE_BASE, &sc_v2_raw);
    let _ = ArchitecturalBitStreamEngine::execute_from_hbm(
        TpuGeneration::V6e,
        DeviceId(0),
        &nop_coll_hbm,
        None,
        HBM_IMEM_TENSORCORE_BASE,
        nop_v6e_bytes.len(),
        0,
        sc_v2_raw.len(),
        &[],
        &[],
        0,
        &mut c7,
    )?;

    // `device.rs`: negative `event_fd` (`-1`) on MSI-X queue 2 + doorbell on queue 2
    let neg_efd_dev = VirtualVfioGasketDevice::default();
    let vfio_unbind_fd = neg_efd_dev.open_device("/dev/vfio/vfio")?;
    let mut unbind_irq = VfioIrqSetIoctl {
        argsz: 24,
        flags: 0x24,
        index: 2,
        start: 2,
        count: 1,
        event_fd: -1,
    };
    let _ = neg_efd_dev.ioctl_typed(vfio_unbind_fd, VFIO_DEVICE_SET_IRQS_IOCTL, &mut unbind_irq)?;
    let neg_hal = LinuxDeviceHal::with_raw_fd(
        KernelDriverMode::Vfio,
        neg_efd_dev,
        vfio_unbind_fd,
        &TpuInitConfig::default(),
    );
    // `os_eventfd_pair` is `None` (`queue_id = 0`, `flags = 1`), `flags = 0`, and `queue_id = 1`
    let _ = neg_hal.dispatch_hardware_ring_packet(&HardwareDmaCommandDescriptor::new(
        0, 0, 1, 0, 0, 0, 0, 0, 101,
    ))?;
    let mut no_irq_pkt = HardwareDmaCommandDescriptor::new(0, 0, 1, 0, 0, 0, 0, 0, 102);
    no_irq_pkt.flags = 0;
    no_irq_pkt.crc32c = no_irq_pkt.compute_checksum();
    let _ = emu_hal.dispatch_hardware_ring_packet(&no_irq_pkt)?;
    let _ = neg_hal.dispatch_hardware_ring_packet(&HardwareDmaCommandDescriptor::new(
        0, 1, 2, 0, 0, 0, 0, 0, 103,
    ))?;
    emu_hal.write_bar0_csr(BAR0_CSR_HBM_DMA_RING_TAIL, 0);

    // `pcie.rs`: `iommu_group_id` fallback file and `vfio_candidate.exists()` with/without `accel`
    let tmp_pcie = std::env::temp_dir().join(format!("libtpu_pcie_cov_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_pcie);
    let sys_pci = tmp_pcie.join("pci");
    let dev_dir = tmp_pcie.join("dev");
    let bdf5 = sys_pci.join("0000-00-05.0");
    std::fs::create_dir_all(&bdf5)?;
    std::fs::create_dir_all(dev_dir.join("vfio"))?;
    std::fs::write(bdf5.join("vendor"), "0x1ae0\n")?;
    std::fs::write(bdf5.join("device"), "0x006f\n")?;
    std::fs::write(bdf5.join("iommu_group_id"), "7\n")?;
    std::fs::write(dev_dir.join("vfio").join("7"), "")?;
    let scanned_vfio = SysfsPcieEnumerator::enumerate_devices(&sys_pci, &dev_dir)?;
    assert_eq!(
        scanned_vfio.first().map(|f| f.driver_mode),
        Some(KernelDriverMode::Vfio)
    );
    std::fs::write(dev_dir.join("accel0"), "")?;
    let scanned_gasket = SysfsPcieEnumerator::enumerate_devices(&sys_pci, &dev_dir)?;
    assert_eq!(
        scanned_gasket.first().map(|f| f.driver_mode),
        Some(KernelDriverMode::Gasket)
    );

    // Non-TPU (`0x8086`), unparseable device ID, unknown `0x1ae0` device ID, and `vfio-dev` + `iommu_group` symlink
    let bdf0_host = sys_pci.join("0000-00-00.0");
    std::fs::create_dir_all(&bdf0_host)?;
    std::fs::write(bdf0_host.join("vendor"), "0x8086\n")?;
    std::fs::write(bdf0_host.join("device"), "0x29c0\n")?;

    let bdf1_bad_dev = sys_pci.join("0000-00-01.0");
    std::fs::create_dir_all(&bdf1_bad_dev)?;
    std::fs::write(bdf1_bad_dev.join("vendor"), "0x1ae0\n")?;
    std::fs::write(bdf1_bad_dev.join("device"), "not_hex\n")?;

    let bdf2_unknown_google = sys_pci.join("0000-00-02.0");
    std::fs::create_dir_all(&bdf2_unknown_google)?;
    std::fs::write(bdf2_unknown_google.join("vendor"), "0x1ae0\n")?;
    std::fs::write(bdf2_unknown_google.join("device"), "0x0042\n")?;

    let bdf6_vfio_dev = sys_pci.join("0000-00-06.0");
    std::fs::create_dir_all(bdf6_vfio_dev.join("vfio-dev"))?;
    std::fs::write(bdf6_vfio_dev.join("vendor"), "0x1ae0\n")?;
    std::fs::write(bdf6_vfio_dev.join("device"), "0x006f\n")?;

    let bdf7_vfio_dir = sys_pci.join("0000-00-07.0");
    std::fs::create_dir_all(bdf7_vfio_dir.join("vfio"))?;
    std::fs::write(bdf7_vfio_dir.join("vendor"), "0x1ae0\n")?;
    std::fs::write(bdf7_vfio_dir.join("device"), "0x006f\n")?;

    let bdf8_drv_link = sys_pci.join("0000-00-08.0");
    std::fs::create_dir_all(&bdf8_drv_link)?;
    std::fs::write(bdf8_drv_link.join("vendor"), "0x1ae0\n")?;
    std::fs::write(bdf8_drv_link.join("device"), "0x006f\n")?;
    #[cfg(unix)]
    {
        let iommu_target = tmp_pcie.join("iommu_groups").join("12");
        std::fs::create_dir_all(&iommu_target)?;
        std::os::unix::fs::symlink(&iommu_target, bdf6_vfio_dev.join("iommu_group"))?;
        let drv_target = tmp_pcie.join("drivers").join("vfio-pci");
        std::fs::create_dir_all(&drv_target)?;
        std::os::unix::fs::symlink(&drv_target, bdf8_drv_link.join("driver"))?;
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir_all(bdf8_drv_link.join("vfio"))?;
    }

    let legacy_enumerated = PciDeviceEnumerator::scan_sysfs(&sys_pci, &dev_dir);
    assert_eq!(legacy_enumerated.len(), 4);
    assert_eq!(
        legacy_enumerated
            .first()
            .map(|d| d.device_node_path.as_str()),
        Some(dev_dir.join("accel0").to_string_lossy().as_ref())
    );
    assert_eq!(
        legacy_enumerated.get(1).map(|d| d.driver_mode),
        Some(KernelDriverMode::Vfio)
    );
    assert_eq!(
        legacy_enumerated.get(3).map(|d| d.driver_mode),
        Some(KernelDriverMode::Vfio)
    );
    let modern_enumerated = SysfsPcieEnumerator::enumerate_devices(&sys_pci, &dev_dir)?;
    assert_eq!(modern_enumerated.len(), 4);
    let _ = std::fs::remove_dir_all(&tmp_pcie);

    // 10. HybridPosixHardwareBackend + create_default_hal_with_sysfs + release_hardware_resources
    let cfg = TpuInitConfig::default();
    let v_backing = VirtualVfioGasketDevice::from_config(&cfg);
    let (h_fd, hybrid_gasket) = linux::HybridPosixHardwareBackend::open_with_syscalls(
        v_backing,
        "/dev/accel0",
        KernelDriverMode::Gasket,
        &cfg,
    )?;
    assert!(hybrid_gasket.is_hardware_emulated_device());
    assert!(hybrid_gasket.is_real_posix_kernel_driver());
    let extra_fd = hybrid_gasket.open_device("/dev/accel0")?;
    assert!(extra_fd >= 0);
    assert_eq!(hybrid_gasket.ioctl_device(h_fd, GASKET_IOCTL_RESET, 0)?, 0);
    hybrid_gasket.mmio_write_u64(0, MmioOffset(0), 0)?;
    let _ = hybrid_gasket.mmio_read_u64(0, MmioOffset(0))?;

    let mut ev_req = GasketInterruptEventFd {
        interrupt: 0,
        event_fd: 1,
    };
    let hybrid_dyn: &dyn SyscallProvider = &hybrid_gasket;
    let _ = hybrid_dyn.ioctl_pod(h_fd, GASKET_IOCTL_SET_EVENTFD, &mut ev_req)?;
    let mut map_req = GasketPageTableIoctl {
        page_table_index: 0,
        size: 4096,
        host_address: 0x2000_0000,
        device_address: 0x0001_0000,
    };
    let _ = hybrid_dyn.ioctl_pod(h_fd, GASKET_IOCTL_MAP_BUFFER, &mut map_req)?;
    let mut map_keep = GasketPageTableIoctl {
        page_table_index: 0,
        size: 4096,
        host_address: 0x2000_1000,
        device_address: 0x0001_1000,
    };
    let _ = hybrid_dyn.ioctl_pod(h_fd, GASKET_IOCTL_MAP_BUFFER, &mut map_keep)?;
    let _ = hybrid_dyn.ioctl_pod(h_fd, GASKET_IOCTL_UNMAP_BUFFER, &mut map_req)?;

    let mut hybrid_hal =
        LinuxDeviceHal::with_raw_fd(KernelDriverMode::Gasket, hybrid_gasket, h_fd, &cfg);
    assert!(linux::try_claim_posix_device_node(
        "/dev/synthetic_accel_claim_0"
    ));
    assert!(!linux::try_claim_posix_device_node(
        "/dev/synthetic_accel_claim_0"
    ));
    hybrid_hal.claimed_posix_path = Some(String::from("/dev/synthetic_accel_claim_0"));
    hybrid_hal.attach_emulated_hardware_resources()?;
    let h_buf_a =
        hybrid_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16))?;
    let h_buf_b =
        hybrid_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16))?;
    hybrid_hal.write_device_memory(DeviceId(0), h_buf_a, &[9_u8; 16])?;
    hybrid_hal.copy_device_to_device(DeviceId(0), h_buf_a, DeviceId(0), h_buf_b, ByteSize(16))?;
    let mut h_read_out = [0_u8; 16];
    hybrid_hal.read_device_memory(DeviceId(0), h_buf_b, &mut h_read_out)?;
    assert_eq!(h_read_out, [9_u8; 16]);
    hybrid_hal.deallocate_device_memory(DeviceId(0), h_buf_a)?;
    hybrid_hal.deallocate_device_memory(DeviceId(0), h_buf_b)?;
    hybrid_hal.release_hardware_resources();
    // Second release is idempotent (`close_device` early-return branch) and node can be reclaimed.
    hybrid_hal.release_hardware_resources();
    assert!(linux::try_claim_posix_device_node(
        "/dev/synthetic_accel_claim_0"
    ));
    linux::release_claimed_posix_device_node("/dev/synthetic_accel_claim_0");

    let (vfio_fd, hybrid_vfio) = linux::HybridPosixHardwareBackend::open_with_syscalls(
        VirtualVfioGasketDevice::from_config(&cfg),
        "/dev/vfio/0",
        KernelDriverMode::Vfio,
        &cfg,
    )?;
    hybrid_vfio.close_device(vfio_fd)?;
    hybrid_vfio.close_device(vfio_fd)?;
    assert!(
        linux::HybridPosixHardwareBackend::open_with_syscalls(
            StepFaultSyscalls::new(1),
            "/dev/accel0",
            KernelDriverMode::Gasket,
            &cfg,
        )
        .is_err()
    );
    assert!(
        linux::HybridPosixHardwareBackend::open_with_syscalls(
            StepFaultSyscalls::new(2),
            "/dev/accel0",
            KernelDriverMode::Gasket,
            &cfg,
        )
        .is_err()
    );

    let mut sim_cfg = TpuInitConfig::default();
    let _ = sim_cfg
        .extra_flags
        .insert(String::from("--tpu_driver_mode"), String::from("simulated"));
    let sim_default = create_default_hal_with_sysfs(
        &sim_cfg,
        std::path::Path::new("/nonexistent"),
        std::path::Path::new("/nonexistent"),
    );
    sim_default.release_hardware_resources();

    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase6_multichip_hal_and_gated_asic_dispatch() -> LibTpuResult<()> {
    // 1. BAR range & accel bar_offsets parsing + Gasket v1.1.1 interrupt mapping struct layout
    assert_eq!(size_of::<GasketInterruptMappingIoctl>(), 32);
    assert_eq!(GASKET_IOCTL_REGISTER_INTERRUPT, 0x4020_dc0b);
    assert_eq!(GASKET_IOCTL_UNREGISTER_INTERRUPT, 0x4008_dc0c);
    let intr_map = GasketInterruptMappingIoctl {
        interrupt: 3,
        event_fd: 17,
        bar_index: 2,
        reg_offset: 0x0403_a018,
        reserved: 0,
    };
    assert_eq!(intr_map.interrupt, 3);

    let res_txt = "0x0000006800000000 0x0000006803ffffff 0x000000000014220c\n\
                   0x0000000000000000 0x0000000000000000 0x0000000000000000\n\
                   0x0000006600000000 0x000000667fffffff 0x000000000014220c\n";
    assert_eq!(
        PciDeviceEnumerator::parse_sysfs_resource_bar_range(res_txt, 0),
        Some((0x68_0000_0000, 0x0400_0000))
    );
    assert_eq!(
        PciDeviceEnumerator::parse_sysfs_resource_bar_range(res_txt, 1),
        None
    );
    assert_eq!(
        PciDeviceEnumerator::parse_sysfs_resource_bar_range(res_txt, 2),
        Some((0x66_0000_0000, 0x8000_0000))
    );
    assert_eq!(
        PciDeviceEnumerator::parse_accel_bar_offsets(
            "invalid_line\nnot_num: 0x10\n0: 0x2000\n2: 0x20000000\n4: 0x9000\n0: bad_hex\n"
        ),
        (0x2000, 0x2000_0000)
    );
    assert_eq!(
        PciDeviceEnumerator::parse_accel_bar_offsets("0: 4096\n2: 8192\n"),
        (4096, 8192)
    );

    // 2. Multi-chip HybridPosixHardwareBackend secondary chip routing & error branches
    let mut cfg4 = TpuInitConfig {
        generation: TpuGeneration::V3,
        chips_per_host_bounds: ChipCoordinates::new(2, 1, 1),
        ..TpuInitConfig::default()
    };
    let (fd0, mut hybrid_multi) = linux::HybridPosixHardwareBackend::open_with_syscalls(
        VirtualVfioGasketDevice::from_config(&cfg4),
        "/dev/accel0",
        KernelDriverMode::Gasket,
        &cfg4,
    )?;
    hybrid_multi.register_primary_chip_devices(fd0, &[DeviceId(0), DeviceId(1)]);
    let fd1 = hybrid_multi.register_secondary_chip(
        "/dev/accel1",
        KernelDriverMode::Gasket,
        &[DeviceId(2), DeviceId(3)],
    )?;
    assert_ne!(fd0, fd1);
    let mut map_dev3 = GasketPageTableIoctl {
        page_table_index: 0,
        size: 4096,
        host_address: 0x3000_0000,
        device_address: encode_device_hbm_iova(DeviceId(3), 0x0010_0000),
    };
    let hm_dyn: &dyn SyscallProvider = &hybrid_multi;
    let _ = hm_dyn.ioctl_pod(fd1, GASKET_IOCTL_MAP_BUFFER, &mut map_dev3)?;
    let _ = hm_dyn.ioctl_pod(fd1, GASKET_IOCTL_UNMAP_BUFFER, &mut map_dev3)?;
    hybrid_multi.close_device(fd0)?;

    let (_, mut hybrid_sec_pt_err) = linux::HybridPosixHardwareBackend::open_with_syscalls(
        StepFaultSyscalls::new(5),
        "/dev/accel0",
        KernelDriverMode::Gasket,
        &cfg4,
    )?;
    assert!(
        hybrid_sec_pt_err
            .register_secondary_chip("/dev/accel1", KernelDriverMode::Gasket, &[DeviceId(2)])
            .is_err()
    );
    let _ = hybrid_sec_pt_err.close_device(10);
    let (_, mut hybrid_open_err2) = linux::HybridPosixHardwareBackend::open_with_syscalls(
        StepFaultSyscalls::new(2),
        "/dev/vfio/0",
        KernelDriverMode::Vfio,
        &cfg4,
    )?;
    assert!(
        hybrid_open_err2
            .register_secondary_chip("/dev/vfio/1", KernelDriverMode::Vfio, &[DeviceId(2)])
            .is_err()
    );
    let _ = hybrid_open_err2.close_device(10);

    // 3. Multi-chip create_default_hal_with_sysfs (2 dual-core V3 VFIO chips -> 4 DeviceIds + visible_devices filter)
    let tmp_mc = std::env::temp_dir().join(format!("libtpu_mc_sysfs_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_mc);
    let sys_pci = tmp_mc.join("sys_pci");
    let dev_dir = tmp_mc.join("dev");
    std::fs::create_dir_all(dev_dir.join("vfio"))?;
    for (idx, bdf) in ["0000-00-04.0", "0000-00-05.0", "0000-00-06.0"]
        .iter()
        .enumerate()
    {
        let p = sys_pci.join(bdf);
        std::fs::create_dir_all(p.join("vfio"))?;
        std::fs::write(p.join("vendor"), "0x1ae0\n")?;
        std::fs::write(p.join("device"), "0x0027\n")?;
        std::fs::write(p.join("subsystem_device"), "0x004f\n")?;
        std::fs::write(p.join("resource"), res_txt)?;
        std::fs::write(
            dev_dir.join("vfio").join(idx.to_string()),
            vec![0_u8; 65_536],
        )?;
    }
    let hal_mc = create_default_hal_with_sysfs(&cfg4, &sys_pci, &dev_dir);
    let topo_mc = hal_mc.discover_topology()?;
    assert_eq!(topo_mc.devices.len(), 4);
    let b0 = hal_mc.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;
    let b3 = hal_mc.allocate_device_memory(DeviceId(3), MemoryKind::DeviceHbm, ByteSize(4096))?;
    hal_mc.deallocate_device_memory(DeviceId(0), b0)?;
    hal_mc.deallocate_device_memory(DeviceId(3), b3)?;
    drop(hal_mc);

    // Also test visible_devices subset (`Some([DeviceId(2)])` skipping chip 0 and chip 2)
    cfg4.chips_per_host_bounds = ChipCoordinates::new(3, 1, 1);
    cfg4.visible_devices = Some(vec![DeviceId(2)]);
    let hal_vis = create_default_hal_with_sysfs(&cfg4, &sys_pci, &dev_dir);
    assert_eq!(hal_vis.discover_topology()?.devices.len(), 1);
    hal_vis.release_hardware_resources();
    drop(hal_vis);
    let _ = std::fs::remove_dir_all(&tmp_mc);

    // 4. Gated physical ASIC dispatch (`--xla_tpu_hw_dispatch=true`, `probe_physical_hardware_readiness`, `submit_physical_asic_program`)
    let mut hw_cfg = TpuInitConfig {
        generation: TpuGeneration::V2,
        ..TpuInitConfig::default()
    };
    hw_cfg.apply_init_args("--xla_tpu_hw_dispatch=true --xla_tpu_hw_dispatch_timeout_ms=2")?;
    let vdev_hw = VirtualVfioGasketDevice::from_config(&hw_cfg);
    let hal_hw = LinuxDeviceHal::open(KernelDriverMode::Gasket, vdev_hw, &hw_cfg)?;
    let add_mlir = br"
module @hw_dispatch_add {
  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
";
    let prog = CompiledProgram::compile("mlir", add_mlir, &[])?;
    let in_buf = hal_hw.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(64))?;
    let out_buf =
        hal_hw.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(64))?;

    // Missing device / unallocated input / unallocated output error paths
    assert!(
        hal_hw
            .submit_physical_asic_program(DeviceId(99), &prog, &[in_buf], &[out_buf], 2)
            .is_err()
    );
    assert!(
        hal_hw
            .submit_physical_asic_program(
                DeviceId(0),
                &prog,
                &[DeviceAddress(0xDEAD_0000)],
                &[out_buf],
                2
            )
            .is_err()
    );
    assert!(
        hal_hw
            .submit_physical_asic_program(
                DeviceId(0),
                &prog,
                &[in_buf],
                &[DeviceAddress(0xDEAD_0000)],
                2
            )
            .is_err()
    );

    // Without BAR2 aperture -> HardwareTimeout (`!sequencer_ready`) via `execute_program`
    let unbooted_err = hal_hw.execute_program(DeviceId(0), &prog, &[in_buf], &[out_buf]);
    assert!(matches!(
        unbooted_err,
        Err(LibTpuError::HardwareTimeout { .. })
    ));

    // Attach synthetic writable BAR2 aperture covering V2 JXC_CSRS (`0x0042_3210`)
    let rmap_v2 = ChipRegisterMap::for_generation(TpuGeneration::V2);
    let bar2_len = usize::try_from(rmap_v2.tc0_vwait_sync_flag_state_csr + 4096).unwrap_or(0);
    let mut fake_bar2 = PinnedDmaBuffer::allocate(bar2_len)?;
    let ap2 = MappedBarAperture {
        bar_index: 2,
        base_vaddr: fake_bar2.as_mut_slice().as_mut_ptr() as usize,
        size: ByteSize(fake_bar2.capacity()),
        writable: true,
    };
    *hal_hw.bar2_aperture.lock() = Some(ap2);

    // `RUN_STATUS = 1`, `VWAIT_SYNC = 0 < target_sync` -> polls and returns `HardwareTimeout`
    ap2.write_csr_u64(MmioOffset(rmap_v2.tc0_run_status_csr), 1)?;
    ap2.write_csr_u64(MmioOffset(rmap_v2.tc0_vwait_sync_flag_state_csr), 0)?;
    let stalled_err = hal_hw.execute_program(DeviceId(0), &prog, &[in_buf], &[out_buf]);
    assert!(matches!(
        stalled_err,
        Err(LibTpuError::HardwareTimeout { .. })
    ));

    // `RUN_STATUS = 1`, `VWAIT_SYNC >= target_sync` -> completes `Ok(())`
    let target_sync = u64::try_from(prog.instruction_bundles.len())
        .unwrap_or(1)
        .max(1);
    ap2.write_csr_u64(MmioOffset(rmap_v2.tc0_run_status_csr), 1)?;
    ap2.write_csr_u64(
        MmioOffset(rmap_v2.tc0_vwait_sync_flag_state_csr),
        target_sync,
    )?;
    hal_hw.execute_program(DeviceId(0), &prog, &[in_buf], &[out_buf])?;

    // Poisoned device check inside `submit_physical_asic_program`
    hal_hw.poison_device(DeviceId(0), String::from("test fault"))?;
    assert!(
        hal_hw
            .submit_physical_asic_program(DeviceId(0), &prog, &[in_buf], &[out_buf], 2)
            .is_err()
    );
    *hal_hw.bar2_aperture.lock() = None;
    drop(fake_bar2);
    hal_hw.close()?;

    Ok(())
}
