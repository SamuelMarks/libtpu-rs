//! Phase 7 `sysfs` `PCIe` enumerator, BAR0 CSR prober, IOMMU, and bitstream emulator tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn phase7_sysfs_pcie_enumerator_and_hardware_csr_prober_cover_all_branches() -> LibTpuResult<()> {
    let bar_populated = PcieBarResource {
        bar_index: 2,
        phys_start: 0x2000_0000,
        phys_end: 0x23ff_ffff,
        flags: 0x0014_220c,
        size_bytes: 0x0400_0000,
    };
    assert!(bar_populated.is_mmio_populated());
    assert!(bar_populated.is_prefetchable());

    let bar_empty = PcieBarResource {
        bar_index: 1,
        phys_start: 0,
        phys_end: 0,
        flags: 0,
        size_bytes: 0,
    };
    assert!(!bar_empty.is_mmio_populated());
    assert!(!bar_empty.is_prefetchable());

    let id_cases = [
        (0x0027, 0, 0, Some(TpuGeneration::V2)),
        (0x0027, 1, 0, Some(TpuGeneration::V3)),
        (0x0027, 0, 0x004e, Some(TpuGeneration::V2)),
        (0x0027, 0, 0x004f, Some(TpuGeneration::V3)),
        (0x0056, 0, 0, Some(TpuGeneration::V4Lite)),
        (0x005e, 0, 0, Some(TpuGeneration::V4)),
        (0x005e, 0, 0x0051, Some(TpuGeneration::V4)),
        (0x0063, 0, 0, Some(TpuGeneration::V5e)),
        (0x0062, 0, 0, Some(TpuGeneration::V5p)),
        (0x006f, 0, 0, Some(TpuGeneration::V6e)),
        (0x0073, 0, 0, Some(TpuGeneration::V7x)),
        (0x0076, 0, 0, Some(TpuGeneration::V7x)),
        (0x007f, 0, 0, Some(TpuGeneration::V7x)),
        (0x9999, 0, 0, None),
    ];
    for (dev_id, rev, subsys, expected) in id_cases {
        assert_eq!(
            SysfsPcieEnumerator::classify_pci_ids(dev_id, rev, subsys),
            expected
        );
    }

    let resource_text = concat!(
        "0x00000000a0000000 0x00000000a00fffff 0x0000000000140204\n",
        "0x0000000000000000 0x0000000000000000 0x0000000000000000\n",
        "0x0000001000000000 0x0000001003ffffff 0x000000000014220c\n",
        "0x0000000000000200 0x0000000000000100 0x0000000000000200\n",
        "0x00000000a0200000 0x00000000a020ffff 0x0000000000040200\n",
        "malformed line\n",
    );
    assert!(SysfsPcieEnumerator::parse_bar_resource(resource_text, 0).is_mmio_populated());
    assert!(!SysfsPcieEnumerator::parse_bar_resource(resource_text, 1).is_mmio_populated());
    assert!(SysfsPcieEnumerator::parse_bar_resource(resource_text, 2).is_prefetchable());
    assert!(!SysfsPcieEnumerator::parse_bar_resource(resource_text, 3).is_mmio_populated());
    assert!(SysfsPcieEnumerator::parse_bar_resource(resource_text, 4).is_mmio_populated());
    assert!(!SysfsPcieEnumerator::parse_bar_resource(resource_text, 5).is_mmio_populated());
    assert!(!SysfsPcieEnumerator::parse_bar_resource(resource_text, 99).is_mmio_populated());

    let missing_dir = std::path::Path::new("/nonexistent_sysfs_phase7_test_dir_xyz");
    assert!(SysfsPcieEnumerator::enumerate_devices(missing_dir, missing_dir).is_err());

    let tmp_base = std::env::temp_dir().join(format!("libtpu_phase7_sysfs_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_base);
    let sysfs_pci = tmp_base.join("sys_pci");
    let dev_root = tmp_base.join("dev");
    std::fs::create_dir_all(dev_root.join("vfio"))?;
    std::fs::write(dev_root.join("vfio").join("7"), b"")?;
    std::fs::write(dev_root.join("accel0"), b"")?;

    std::fs::create_dir_all(sysfs_pci.join("not_a_bdf"))?;
    let non_google = sysfs_pci.join("0000-00-01.0");
    std::fs::create_dir_all(&non_google)?;
    std::fs::write(
        non_google.join("vendor"),
        "0x8086
",
    )?;

    let unknown_dev = sysfs_pci.join("0000-00-02.0");
    std::fs::create_dir_all(&unknown_dev)?;
    std::fs::write(
        unknown_dev.join("vendor"),
        "0x1ae0
",
    )?;
    std::fs::write(
        unknown_dev.join("device"),
        "0x9999
",
    )?;

    let no_dev_file = sysfs_pci.join("0000-00-03.0");
    std::fs::create_dir_all(&no_dev_file)?;
    std::fs::write(
        no_dev_file.join("vendor"),
        "0x1ae0
",
    )?;

    let vfio_fn = sysfs_pci.join("0000-00-04.0");
    std::fs::create_dir_all(&vfio_fn)?;
    std::fs::write(
        vfio_fn.join("vendor"),
        "0x1ae0
",
    )?;
    std::fs::write(
        vfio_fn.join("device"),
        "0x007f
",
    )?;
    std::fs::write(
        vfio_fn.join("numa_node"),
        "1
",
    )?;
    std::fs::write(
        vfio_fn.join("local_cpulist"),
        "0-3
",
    )?;
    std::fs::write(
        vfio_fn.join("current_link_speed"),
        "32.0 GT/s PCIe
",
    )?;
    std::fs::write(
        vfio_fn.join("current_link_width"),
        "16
",
    )?;
    std::fs::write(vfio_fn.join("resource"), resource_text)?;
    let drv_target = tmp_base.join("drivers").join("vfio-pci");
    let grp_target = tmp_base.join("iommu_groups").join("7");
    std::fs::create_dir_all(&drv_target)?;
    std::fs::create_dir_all(&grp_target)?;
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&drv_target, vfio_fn.join("driver"))?;
        std::os::unix::fs::symlink(&grp_target, vfio_fn.join("iommu_group"))?;
    }
    #[cfg(not(unix))]
    {
        std::fs::write(vfio_fn.join("vfio"), b"")?;
        std::fs::write(vfio_fn.join("iommu_group_id"), b"7\n")?;
    }

    let gasket_fn = sysfs_pci.join("0000-00-05.0");
    std::fs::create_dir_all(gasket_fn.join("accel").join("accel0"))?;
    std::fs::write(
        gasket_fn.join("vendor"),
        "0x1ae0
",
    )?;
    std::fs::write(
        gasket_fn.join("device"),
        "0x0063
",
    )?;
    std::fs::write(
        gasket_fn.join("numa_node"),
        "-1
",
    )?;

    let gasket_fallback_fn = sysfs_pci.join("0000-00-06.0");
    std::fs::create_dir_all(&gasket_fallback_fn)?;
    std::fs::write(
        gasket_fallback_fn.join("vendor"),
        "0x1ae0
",
    )?;
    std::fs::write(
        gasket_fallback_fn.join("device"),
        "0x0056
",
    )?;

    let enumerated = SysfsPcieEnumerator::enumerate_devices(&sysfs_pci, &dev_root)?;
    assert_eq!(enumerated.len(), 3);
    if let Some(first) = enumerated.first() {
        assert_eq!(first.generation, TpuGeneration::V7x);
        assert_eq!(first.driver_mode, KernelDriverMode::Vfio);
        assert_eq!(first.iommu_group, Some(7));
        assert_eq!(first.numa_node, 1);
        assert!(first.bar0.size_bytes > 0);
        assert!(first.bar2.size_bytes > 0);
        assert!(first.bar4.size_bytes > 0);
    }
    if let Some(second) = enumerated.get(1) {
        assert_eq!(second.generation, TpuGeneration::V5e);
        assert_eq!(second.numa_node, -1);
    }
    let _ = std::fs::remove_dir_all(&tmp_base);

    let posix = PosixKernelDriverBackend::new();
    let bar0_mmap = posix.mmap_bar_aperture(FileDescriptor(-1), ByteSize(4096))?;
    let rmap_v5e = ChipRegisterMap::for_generation(TpuGeneration::V5e);
    let packed_id =
        HardwareCsrProber::pack_global_chip_id_csr(11, ChipCoordinates::new(2, 3, 1), 4, 0x0063);
    bar0_mmap.write_csr_u64(MmioOffset(0x100), packed_id)?;
    assert_eq!(bar0_mmap.read_chip_csr_u64(MmioOffset(0x100))?, packed_id);
    posix.munmap_bar_aperture(bar0_mmap)?;

    let mut id_reader = TestCsrReader {
        csrs: BTreeMap::new(),
        fail_on_offset: None,
    };
    id_reader
        .csrs
        .insert(rmap_v5e.global_chip_id_csr, packed_id);
    let probed_mmap = HardwareCsrProber::probe_chip_identity(TpuGeneration::V5e, &id_reader)?;
    assert_eq!(probed_mmap.global_chip_id, 11);
    assert_eq!(probed_mmap.coordinates, ChipCoordinates::new(2, 3, 1));
    assert_eq!(probed_mmap.tray_slot_index, 4);
    assert_eq!(probed_mmap.sku_code, 0x0063);

    for chip_gen in [
        TpuGeneration::V2,
        TpuGeneration::V3,
        TpuGeneration::V4,
        TpuGeneration::V4Lite,
        TpuGeneration::V5e,
        TpuGeneration::V5p,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        let mut reader = TestCsrReader {
            csrs: BTreeMap::new(),
            fail_on_offset: None,
        };
        let port0 = HardwareCsrProber::ici_port_status_csr_offset(chip_gen, 0);
        reader.csrs.insert(
            port0.0,
            HardwareCsrProber::pack_ici_port_status_csr(true, 400, 9, 3),
        );
        let ident = HardwareCsrProber::probe_chip_identity(chip_gen, &reader)?;
        assert_eq!(ident.sku_code, chip_gen.pcie_device_id());
        assert!(
            ident
                .ici_ports
                .first()
                .is_some_and(|p| p.link_up && p.fec_corrected_errors == 3)
        );

        reader.fail_on_offset = Some(port0.0);
        assert!(HardwareCsrProber::probe_chip_identity(chip_gen, &reader).is_err());
    }
    Ok(())
}

#[test]
fn phase7_iommu_buddy_slab_hugepage_dmabuf_vfio_and_gasket_sessions() -> LibTpuResult<()> {
    let mut alloc = BuddySlabHbmAllocator::new(0x1000_0000, 64 * 1024);
    assert!(alloc.allocate(0).is_err());
    assert!(alloc.allocate(1024 * 1024).is_err());

    let s256 = alloc.allocate(128)?;
    let s512 = alloc.allocate(400)?;
    let s1024 = alloc.allocate(900)?;
    let s2048 = alloc.allocate(1800)?;
    assert_eq!(alloc.allocated_block_bytes(s256), Some(256));
    assert!(
        alloc
            .resolve_range(DeviceAddress(s256.0 + 64), 64)
            .is_some()
    );
    assert!(
        alloc
            .resolve_range(DeviceAddress(s256.0 + 200), 128)
            .is_none()
    );
    assert!(
        alloc
            .resolve_range(DeviceAddress(0x0000_1000), 16)
            .is_none()
    );

    let _ = alloc.deallocate(s256)?;
    let s256_reused = alloc.allocate(200)?;
    assert_eq!(s256_reused, s256);

    let b4k = alloc.allocate(4096)?;
    let b8k = alloc.allocate(8192)?;
    assert!(alloc.stats().bytes_in_use > 0);
    alloc.clear_peak_stats();
    let _ = alloc.deallocate(b4k)?;
    let _ = alloc.deallocate(b8k)?;
    let _ = alloc.deallocate(s256_reused)?;
    let _ = alloc.deallocate(s512)?;
    let _ = alloc.deallocate(s1024)?;
    let _ = alloc.deallocate(s2048)?;
    assert!(alloc.deallocate(DeviceAddress(0xDEAD_0000)).is_err());

    let mut tiny_alloc = BuddySlabHbmAllocator::new(0x2000_0000, 8192);
    let slab_a = tiny_alloc.allocate(256)?;
    let page_rest = tiny_alloc.allocate(4096)?;
    let _ = tiny_alloc.deallocate(slab_a)?;
    assert_eq!(tiny_alloc.largest_free_block_bytes(), 256);
    let mut exact_alloc = BuddySlabHbmAllocator::new(0x3000_0000, 4096);
    let full = exact_alloc.allocate(4096)?;
    assert_eq!(exact_alloc.largest_free_block_bytes(), 0);
    let _ = exact_alloc.deallocate(full)?;
    let _ = tiny_alloc.deallocate(page_rest)?;

    let large_pinned = PinnedDmaBuffer::allocate(2_097_152)?;
    assert!(large_pinned.capacity() >= 2_097_152);
    drop(large_pinned);

    let mut pool = HugepageStagingPool::new();
    let base_a = DeviceAddress(0x1000_0000);
    assert!(pool.write_staging(DeviceId(0), base_a, 0, &[1, 2]).is_err());
    assert!(pool.d2h_target_vaddr(DeviceId(0), base_a, 0, 4).is_err());
    let mut tmp_read = [0_u8; 4];
    assert!(
        pool.read_staging(DeviceId(0), base_a, 0, &mut tmp_read)
            .is_err()
    );

    let (_vaddr, cap) = pool.register_buffer(DeviceId(0), base_a, 4096)?;
    assert!(
        pool.write_staging(DeviceId(0), base_a, cap, &[1, 2])
            .is_err()
    );
    assert!(pool.d2h_target_vaddr(DeviceId(0), base_a, cap, 8).is_err());
    assert!(
        pool.read_staging(DeviceId(0), base_a, cap, &mut tmp_read)
            .is_err()
    );
    let _ = pool.write_staging(DeviceId(0), base_a, 16, &[10, 20, 30, 40])?;
    pool.read_staging(DeviceId(0), base_a, 16, &mut tmp_read)?;
    assert_eq!(tmp_read, [10, 20, 30, 40]);
    assert!(pool.snapshot_buffer(DeviceId(0), base_a).is_some());
    assert!(pool.unregister_buffer(DeviceId(0), base_a).is_some());
    Ok(())
}

#[test]
fn phase7_pinned_dma_hugetlb_and_eventfd_fallback_branches() -> LibTpuResult<()> {
    /// Stub returning a valid non-negative eventfd.
    fn stub_eventfd_ok() -> i32 {
        77
    }
    /// Stub returning `-1` to exercise the POSIX pipe fallback.
    fn stub_eventfd_err() -> i32 {
        -1
    }

    let granted_huge = PinnedDmaBuffer::allocate_with_mapper(2_097_152, true, &mut |sz, _huge| {
        iommu::os_mmap_anonymous(sz, false)
    })?;
    assert!(granted_huge.is_hugetlb);
    assert_eq!(granted_huge.capacity(), 2_097_152);
    drop(granted_huge);

    let fallback_4k = PinnedDmaBuffer::allocate_with_mapper(2_097_152, true, &mut |sz, huge| {
        if huge {
            let probe = iommu::os_mmap_anonymous(4096, true);
            if probe != iommu::DMA_MAP_FAILED {
                // SAFETY: `probe` is a valid 4096-byte mapping returned by `os_mmap_anonymous`.
                unsafe { iommu::os_munmap_anonymous(probe, 4096) };
            }
            iommu::DMA_MAP_FAILED
        } else {
            iommu::os_mmap_anonymous(sz, false)
        }
    })?;
    assert!(!fallback_4k.is_hugetlb);
    drop(fallback_4k);

    let small_with_hugetlb = PinnedDmaBuffer::allocate_with_mapper(4096, true, &mut |sz, huge| {
        assert!(!huge);
        iommu::os_mmap_anonymous(sz, false)
    })?;
    assert!(!small_with_hugetlb.is_hugetlb);
    drop(small_with_hugetlb);

    assert!(
        PinnedDmaBuffer::allocate_with_mapper(4096, false, &mut |_sz, _huge| {
            iommu::DMA_MAP_FAILED
        })
        .is_err()
    );

    let direct_ev =
        syscall::select_eventfd_or_pipe(stub_eventfd_ok, syscall::create_posix_pipe_read_fd);
    assert_eq!(direct_ev.0, 77);
    let fallback_ev =
        syscall::select_eventfd_or_pipe(stub_eventfd_err, syscall::create_posix_pipe_read_fd);
    assert!(fallback_ev.0 >= 0);
    let _ = PosixKernelDriverBackend.close_device(fallback_ev.0);
    Ok(())
}

#[test]
fn phase7_iommu_dmabuf_vfio_and_gasket_sessions() -> LibTpuResult<()> {
    let base_a = DeviceAddress(0x1000_0000);
    let mut reg = DmaBufPeerRegistry::new();
    assert!(reg.is_empty());
    reg.insert(DmaBufPeerRecord {
        dmabuf_fd: 77,
        device_id: DeviceId(0),
        device_iova: base_a,
        size_bytes: 4096,
        is_exported: true,
    });
    assert!(!reg.is_empty());
    assert_eq!(reg.len(), 1);
    assert!(reg.get(77).is_some());

    let vdev = VirtualVfioGasketDevice::default();
    let vfio = VfioIommuSession::open_and_initialize(&vdev, 0, "0000:00:04.0")?;
    let pinned = PinnedDmaBuffer::allocate(4096)?;
    vfio.map_dma(&vdev, pinned.host_vaddr(), 0x5000_0000, 4096)?;
    assert_eq!(vdev.active_iommu_mapping_count(), 1);
    let _ = vfio.unmap_dma(&vdev, 0x5000_0000, 4096)?;
    assert_eq!(vdev.active_iommu_mapping_count(), 0);
    let bar0 = vfio.mmap_bar_region(&vdev, 0, ByteSize(4096))?;
    let bar2 = vfio.mmap_bar_region(&vdev, 2, ByteSize(4096))?;
    let bar4 = vfio.mmap_bar_region(&vdev, 4, ByteSize(4096))?;
    let posix = PosixKernelDriverBackend::new();
    posix.munmap_bar_aperture(bar0)?;
    posix.munmap_bar_aperture(bar2)?;
    posix.munmap_bar_aperture(bar4)?;
    assert!(vfio.bind_msix_eventfd(&vdev, 0, -1).is_err());
    vfio.bind_msix_eventfd(&vdev, 0, 12)?;
    vfio.hot_reset(&vdev)?;
    vfio.close_all(&vdev)?;

    let vfio_zero = VfioIommuSession::open_and_initialize(&ZeroDevFdSyscalls, 0, "0000:00:04.0")?;
    let bar_z = vfio_zero.mmap_bar_region(&ZeroDevFdSyscalls, 0, ByteSize(4096))?;
    posix.munmap_bar_aperture(bar_z)?;
    vfio_zero.close_all(&ZeroDevFdSyscalls)?;

    let gasket = GasketIommuSession::open_and_initialize(&vdev, "/dev/accel0")?;
    gasket.map_buffer(&vdev, pinned.host_vaddr(), 0x6000_0000, 4096)?;
    gasket.unmap_buffer(&vdev, 0x6000_0000, 4096)?;
    assert!(gasket.map_dmabuf(&vdev, -1, 0x6000_0000, 3).is_err());
    gasket.map_dmabuf(&vdev, 9, 0x6000_0000, 3)?;
    assert!(gasket.set_eventfd(&vdev, 0, -1).is_err());
    gasket.set_eventfd(&vdev, 0, 15)?;
    gasket.clear_eventfd(&vdev, 0)?;
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase7_emulator_bitstream_engine_and_virtual_device_faults() -> LibTpuResult<()> {
    let mut store = SparseHbmStore::new();
    let cross_page = vec![0xAB_u8; 9000];
    let ironwood_high_addr = 120_u64 * 1024 * 1024 * 1024 + 4000;
    store.write_bytes(ironwood_high_addr, &cross_page);
    assert_eq!(store.read_bytes(ironwood_high_addr, 9000), cross_page);
    assert_eq!(store.read_bytes(0x0020_0000, 32), vec![0_u8; 32]);

    assert!(HardwareTraceRingRecord::from_le_bytes(&[0_u8; 16]).is_none());
    let rec = HardwareTraceRingRecord {
        start_cycle: 10,
        duration_cycles: 4,
        pc_offset: 64,
        flops_retired: 2048,
        hbm_bytes_transferred: 512,
        unit_tag: 1,
    };
    assert_eq!(
        HardwareTraceRingRecord::from_le_bytes(&rec.to_le_bytes()),
        Some(rec)
    );

    let fabric = VirtualIciTorusFabric::new();
    let hbm0 = Arc::new(Mutex::new(SparseHbmStore::new()));
    let hbm1 = Arc::new(Mutex::new(SparseHbmStore::new()));
    assert!(
        fabric
            .rdma_copy(DeviceId(0), 0, DeviceId(1), 0, 16)
            .is_err()
    );
    fabric.register_chip(DeviceId(0), Arc::clone(&hbm0));
    assert!(
        fabric
            .rdma_copy(DeviceId(0), 0, DeviceId(1), 0, 16)
            .is_err()
    );
    fabric.register_chip(DeviceId(1), Arc::clone(&hbm1));
    hbm0.lock().write_bytes(0x1000, &[1, 2, 3, 4]);
    fabric.rdma_copy(DeviceId(0), 0x1000, DeviceId(1), 0x2000, 4)?;
    assert_eq!(hbm1.lock().read_bytes(0x2000, 4), vec![1, 2, 3, 4]);

    let a_bytes = ElementType::F32.pack_from_f64_slice(&[2.0, 8.0]);
    let b_bytes = ElementType::F32.pack_from_f64_slice(&[5.0, 3.0]);
    let _ = fabric.post_and_reduce_collective(10, DeviceId(0), 14, ElementType::F32, &a_bytes);
    let sum_out =
        fabric.post_and_reduce_collective(10, DeviceId(1), 14, ElementType::F32, &b_bytes);
    assert_eq!(
        ElementType::F32.unpack_to_f64_vec(&sum_out),
        vec![7.0, 11.0]
    );
    let _ = fabric.post_and_reduce_collective(11, DeviceId(0), 16, ElementType::F32, &a_bytes);
    let max_out =
        fabric.post_and_reduce_collective(11, DeviceId(1), 16, ElementType::F32, &b_bytes);
    assert_eq!(ElementType::F32.unpack_to_f64_vec(&max_out), vec![5.0, 8.0]);
    let _ = fabric.post_and_reduce_collective(12, DeviceId(0), 17, ElementType::F32, &a_bytes);
    let min_out =
        fabric.post_and_reduce_collective(12, DeviceId(1), 17, ElementType::F32, &b_bytes);
    assert_eq!(ElementType::F32.unpack_to_f64_vec(&min_out), vec![2.0, 3.0]);

    let mut cursor = 0_u32;
    assert!(
        ArchitecturalBitStreamEngine::execute_from_hbm(
            TpuGeneration::V7x,
            DeviceId(0),
            &hbm0,
            Some(&fabric),
            HBM_IMEM_TENSORCORE_BASE,
            7,
            0,
            0,
            &[],
            &[],
            0,
            &mut cursor,
        )
        .is_err()
    );

    let mut raw_bundle = LloBundle {
        generation: TpuGeneration::V7x,
        ..LloBundle::default()
    };
    raw_bundle.vector_slots[0].opcode = 1;
    raw_bundle.vector_slots[0].dst_vreg = 2;
    raw_bundle.vector_slots[0].src0_vreg = 0;
    raw_bundle.vector_slots[0].src1_vreg = 1;
    raw_bundle.vector_slots[0].element_type = 11;
    raw_bundle.dma_slot.dma_opcode = 14;
    raw_bundle.dma_slot.sync_flag_id = 5;
    raw_bundle.dma_slot.collective_op = 14;
    let encoded_v7x = encode_bundle_for_generation(TpuGeneration::V7x, &raw_bundle);
    hbm0.lock()
        .write_bytes(HBM_IMEM_TENSORCORE_BASE, &encoded_v7x);
    hbm0.lock().write_bytes(
        0x1000_0000,
        &ElementType::F32.pack_from_f64_slice(&[10.0, 20.0, 30.0, 40.0]),
    );
    hbm0.lock()
        .write_bytes(0x1000_1000, &ElementType::S32.pack_from_i64_slice(&[1, 0]));
    let sc_v3_raw = SparseCoreV3Codec::encode(&SparseCoreV3Instruction {
        subcore: SparseCoreSubcoreKind::Tec,
        op: SparseCoreOp::SpmemGatherDma,
        optimizer_id: 0,
        quant_mode: 0,
        vector_lanes: 16,
        spmem_offset: 0,
        hbm3e_byte_address: 0x1000_0000,
        sync_flag_id: 6,
    });
    hbm0.lock()
        .write_bytes(HBM_IMEM_SPARSECORE_BASE, &sc_v3_raw);

    let summary = ArchitecturalBitStreamEngine::execute_from_hbm(
        TpuGeneration::V7x,
        DeviceId(0),
        &hbm0,
        Some(&fabric),
        HBM_IMEM_TENSORCORE_BASE,
        encoded_v7x.len(),
        0,
        sc_v3_raw.len(),
        &[(0x1000_0000, 16), (0x1000_1000, 8)],
        &[(0x1000_2000, 16)],
        0,
        &mut cursor,
    )?;
    assert_eq!(summary.tc_bundles_retired, 1);
    assert_eq!(summary.sc_instructions_retired, 1);
    let gathered_f = ElementType::F32.unpack_to_f64_vec(&hbm0.lock().read_bytes(0x1000_2000, 16));
    assert_eq!(gathered_f, vec![30.0, 40.0, 10.0, 20.0]);

    let sc_v2_raw = SparseCoreV2Codec::encode(&SparseCoreV2Instruction {
        subcore: SparseCoreSubcoreKind::Tec,
        op: SparseCoreOp::SpmemGatherDma,
        optimizer_id: 0,
        spmem_offset: 0,
        hbm_page_offset: 0,
        transfer_bytes: 64,
        sync_flag_id: 3,
    });
    hbm0.lock()
        .write_bytes(HBM_IMEM_SPARSECORE_BASE, &sc_v2_raw);
    let mut mxu_bundle = LloBundle {
        generation: TpuGeneration::V5e,
        ..LloBundle::default()
    };
    mxu_bundle.matrix_slots[0].opcode = 1;
    mxu_bundle.matrix_slots[0].acc_vreg = 2;
    let enc_v5e = encode_bundle_for_generation(TpuGeneration::V5e, &mxu_bundle);
    hbm0.lock().write_bytes(HBM_IMEM_TENSORCORE_BASE, &enc_v5e);
    let summary_v2 = ArchitecturalBitStreamEngine::execute_from_hbm(
        TpuGeneration::V5e,
        DeviceId(0),
        &hbm0,
        None,
        HBM_IMEM_TENSORCORE_BASE,
        enc_v5e.len(),
        0,
        sc_v2_raw.len(),
        &[],
        &[(0, 0)],
        10,
        &mut cursor,
    )?;
    assert_eq!(summary_v2.sc_instructions_retired, 1);

    assert!(
        ArchitecturalBitStreamEngine::execute_from_hbm(
            TpuGeneration::V5e,
            DeviceId(0),
            &hbm0,
            None,
            HBM_IMEM_TENSORCORE_BASE,
            enc_v5e.len(),
            0,
            13,
            &[],
            &[],
            0,
            &mut cursor,
        )
        .is_err()
    );

    let mut corrupted = enc_v5e;
    if let Some(first) = corrupted.first_mut() {
        *first ^= 0xFF;
    }
    hbm0.lock()
        .write_bytes(HBM_IMEM_TENSORCORE_BASE, &corrupted);
    assert!(
        ArchitecturalBitStreamEngine::execute_from_hbm(
            TpuGeneration::V5e,
            DeviceId(0),
            &hbm0,
            None,
            HBM_IMEM_TENSORCORE_BASE,
            corrupted.len(),
            0,
            0,
            &[],
            &[],
            0,
            &mut cursor,
        )
        .is_err()
    );

    let encoded_iova = encode_device_hbm_iova(DeviceId(5), 0x1234_5678);
    assert_eq!(
        unpack_device_hbm_iova(encoded_iova),
        (DeviceId(5), 0x1234_5678)
    );

    let vdev = VirtualVfioGasketDevice::default();
    assert!(vdev.open_device("").is_err());
    assert!(vdev.open_device("bad\0path").is_err());
    let fd = vdev.open_device("/dev/accel0")?;
    assert!(
        vdev.ioctl_bytes(-1, GASKET_IOCTL_PAGE_TABLE_SIZE, &mut [0; 8])
            .is_err()
    );
    assert!(
        vdev.ioctl_device(fd, GASKET_IOCTL_PAGE_TABLE_SIZE, 8)
            .is_ok()
    );
    assert!(
        vdev.ioctl_device(fd, GASKET_IOCTL_CLEAR_INTERRUPT_COUNTS, 8)
            .is_ok()
    );
    assert!(
        vdev.ioctl_bytes(fd, GASKET_IOCTL_CLEAR_EVENTFD, &mut [0; 4])
            .is_ok()
    );
    let mut unbind_irq = VfioIrqSetIoctl {
        argsz: 24,
        flags: 0x24,
        index: 2,
        start: 0,
        count: 1,
        event_fd: -1,
    };
    let _ = vdev.ioctl_typed(fd, VFIO_DEVICE_SET_IRQS_IOCTL, &mut unbind_irq)?;
    assert!(vdev.ioctl_device(fd, 0xFFFF_FFFF, 8).is_err());
    assert!(vdev.close_device(-1).is_err());
    vdev.close_device(fd)?;
    assert_eq!(vdev.mmio_read_u64(4, MmioOffset(0))?, 0);
    vdev.mmio_write_u64(4, MmioOffset(0), 1)?;
    assert!(vdev.mmio_read_u64(9, MmioOffset(0)).is_err());
    assert!(vdev.mmio_write_u64(9, MmioOffset(0), 1).is_err());
    let _ = vdev.chip_hbm(DeviceId(0));
    let _ = vdev.ici_fabric();
    let _ = vdev.cycle_counter();

    let bad_h2d = HardwareDmaCommandDescriptor::new(1, 0, 1, 0xDEAD_0000, 0x1000_0000, 64, 0, 0, 1);
    for (i, ch) in bad_h2d.to_bytes().chunks_exact(8).enumerate() {
        let mut arr = [0_u8; 8];
        arr.copy_from_slice(ch);
        vdev.mmio_write_u64(
            2,
            MmioOffset(BAR2_DMA_RING_OFFSET + (i as u64) * 8),
            u64::from_le_bytes(arr),
        )?;
    }
    assert!(
        vdev.mmio_write_u64(0, MmioOffset(BAR0_CSR_HBM_DMA_RING_TAIL), 1)
            .is_err()
    );

    let mut bad_crc = bad_h2d;
    bad_crc.crc32c ^= 1;
    for (i, ch) in bad_crc.to_bytes().chunks_exact(8).enumerate() {
        let mut arr = [0_u8; 8];
        arr.copy_from_slice(ch);
        vdev.mmio_write_u64(
            2,
            MmioOffset(BAR2_DMA_RING_OFFSET + (i as u64) * 8),
            u64::from_le_bytes(arr),
        )?;
    }
    assert!(
        vdev.mmio_write_u64(0, MmioOffset(BAR0_CSR_HBM_DMA_RING_TAIL), 1)
            .is_err()
    );
    assert_ne!(
        vdev.mmio_read_u64(0, MmioOffset(BAR0_CSR_TENSORCORE_STATUS))?
            & TensorCoreStatusFlags::POISONED.bits(),
        0
    );
    assert!(
        vdev.mmio_write_u64(0, MmioOffset(BAR0_CSR_HBM_DMA_RING_TAIL), 2)
            .is_err()
    );
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase7_non_simulated_linux_device_hal_full_hardware_execution_across_generations()
-> LibTpuResult<()> {
    for (chip_gen, mode) in [
        (TpuGeneration::V2, KernelDriverMode::Gasket),
        (TpuGeneration::V4, KernelDriverMode::Vfio),
        (TpuGeneration::V5e, KernelDriverMode::Gasket),
        (TpuGeneration::V6e, KernelDriverMode::Vfio),
        (TpuGeneration::V7x, KernelDriverMode::Gasket),
    ] {
        let cfg = TpuInitConfig {
            generation: chip_gen,
            ..TpuInitConfig::default()
        };
        let vdev = VirtualVfioGasketDevice::from_config(&cfg);
        let hal = Arc::new(LinuxDeviceHal::open(mode, vdev.clone(), &cfg)?);
        let ident = hal.probe_hardware_chip_identity()?;
        assert_eq!(ident.generation, chip_gen);

        let a = hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16))?;
        let b = hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16))?;
        let out = hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16))?;
        let d2d_dst =
            hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16))?;

        let lhs = ElementType::F32.pack_from_f64_slice(&[1.5, 2.5, 3.5, 4.5]);
        let rhs = ElementType::F32.pack_from_f64_slice(&[10.0, 20.0, 30.0, 40.0]);
        hal.write_device_memory(DeviceId(0), a, &lhs)?;
        hal.write_device_memory(DeviceId(0), b, &rhs)?;

        let add_mlir = br"
module @hw_add {
  func.func public @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
";
        let prog = CompiledProgram::compile("mlir", add_mlir, &[])?;
        let fired = Arc::new(AtomicBool::new(false));
        let fired_clone = Arc::clone(&fired);
        let ev = hal.submit_pipelined_stream_execution(0, DeviceId(0), &prog, &[a, b], &[out])?;
        ev.on_ready(move |err| {
            if err.is_none() {
                fired_clone.store(true, Ordering::SeqCst);
            }
        });
        assert!(fired.load(Ordering::SeqCst));

        let mut host_out = [0_u8; 16];
        hal.read_device_memory(DeviceId(0), out, &mut host_out)?;
        assert_eq!(
            ElementType::F32.unpack_to_f64_vec(&host_out),
            vec![11.5, 22.5, 33.5, 44.5]
        );

        hal.copy_device_to_device(DeviceId(0), out, DeviceId(0), d2d_dst, ByteSize(16))?;
        let mut d2d_out = [0_u8; 16];
        hal.read_device_memory(DeviceId(0), d2d_dst, &mut d2d_out)?;
        assert_eq!(d2d_out, host_out);

        let mut sc_prog = prog.clone();
        sc_prog.mosaic_metadata.core_type = String::from("sparse_core");
        hal.execute_program(DeviceId(0), &sc_prog, &[a, b], &[out])?;
        let _ = hal.execute_hardware_direct_mode(DeviceId(0), &sc_prog, &[a, b], &[out])?;

        let big_payload = vec![0x5A_u8; 600 * 1024];
        hal.upload_bytes_to_device_hbm(DeviceId(0), 0x0200_0000, &big_payload)?;
        assert_eq!(
            vdev.chip_hbm(DeviceId(0))
                .lock()
                .read_bytes(0x0200_0000, 16),
            vec![0x5A_u8; 16]
        );

        let xspace = hal.harvest_hardware_xplane_traces(DeviceId(0))?;
        assert_eq!(xspace.planes.len(), 1);
        assert!(
            xspace
                .planes
                .first()
                .is_some_and(|p| p.lines.iter().any(|l| !l.events.is_empty()))
        );

        let env1 = HostCommandEnvelopeProto {
            continuation_id: 3,
            opcode: 1,
            handler_id: 0,
            payload: vec![1, 2, 3, 4],
            ..HostCommandEnvelopeProto::default()
        };
        let env2 = HostCommandEnvelopeProto {
            continuation_id: 4,
            opcode: 7,
            handler_id: 1,
            payload: vec![9, 9],
            ..HostCommandEnvelopeProto::default()
        };
        let acks = LinuxDeviceHal::run_host_continuation_service_thread(
            Arc::clone(&hal),
            vec![env1.encode(), env2.encode()],
        )?;
        assert_eq!(acks.len(), 2);

        hal.execute_program(DeviceId(0), &prog, &[a, b], &[out])?;
        assert!(
            hal.execute_program(DeviceId(0), &prog, &[a, b], &[])
                .is_err()
        );
        assert!(
            hal.execute_program(DeviceId(0), &prog, &[a], &[out])
                .is_err()
        );
        assert!(
            hal.execute_program(DeviceId(0), &prog, &[DeviceAddress(0xBAD0), b], &[out])
                .is_err()
        );
        assert!(
            hal.execute_program(DeviceId(0), &prog, &[a, b], &[DeviceAddress(0xBAD0)])
                .is_err()
        );
        assert!(
            hal.submit_pipelined_stream_execution(1, DeviceId(0), &prog, &[a], &[out])
                .is_err()
        );

        let st = hal.memory_stats(DeviceId(0))?;
        assert!(st.bytes_in_use > 0);
        hal.clear_memory_stats(DeviceId(0))?;
        assert!(hal.memory_stats(DeviceId(99)).is_err());
        assert!(hal.clear_memory_stats(DeviceId(99)).is_err());
        assert!(
            hal.poison_device(DeviceId(99), String::from("bad"))
                .is_err()
        );

        hal.poison_device(DeviceId(0), String::from("ECC double-bit fault"))?;
        assert!(
            hal.execute_program(DeviceId(0), &prog, &[a, b], &[out])
                .is_err()
        );

        hal.deallocate_device_memory(DeviceId(0), a)?;
        hal.deallocate_device_memory(DeviceId(0), b)?;
        hal.deallocate_device_memory(DeviceId(0), out)?;
        hal.deallocate_device_memory(DeviceId(0), d2d_dst)?;

        // Exercise `VirtualVfioGasketDevice` BAR2 `ExecuteImem` (`opcode = 3`) input/output table & SparseCore CSR branch
        let vdev_sc =
            VirtualVfioGasketDevice::new(TpuGeneration::V5p, 1, VirtualIciTorusFabric::new());
        let nop_bundle = LloBundle {
            generation: TpuGeneration::V5p,
            ..LloBundle::default()
        };
        let tc_bytes = encode_bundle_for_generation(TpuGeneration::V5p, &nop_bundle);
        let sc_bytes = SparseCoreV2Codec::encode(&SparseCoreV2Instruction {
            subcore: SparseCoreSubcoreKind::Tec,
            op: SparseCoreOp::SpmemGatherDma,
            optimizer_id: 0,
            spmem_offset: 0,
            hbm_page_offset: 0,
            transfer_bytes: 16,
            sync_flag_id: 1,
        });
        {
            let hbm0 = vdev_sc.chip_hbm(DeviceId(0));
            let mut g = hbm0.lock();
            g.write_bytes(HBM_IMEM_TENSORCORE_BASE, &tc_bytes);
            g.write_bytes(HBM_IMEM_SPARSECORE_BASE, &sc_bytes);
        }
        vdev_sc.mmio_write_u64(2, MmioOffset(BAR2_INPUT_COUNT_CSR_OFFSET), 1)?;
        vdev_sc.mmio_write_u64(2, MmioOffset(BAR2_INPUT_ADDR_TABLE_OFFSET), 0x10_0000)?;
        vdev_sc.mmio_write_u64(2, MmioOffset(BAR2_INPUT_LEN_TABLE_OFFSET), 16)?;
        vdev_sc.mmio_write_u64(2, MmioOffset(BAR2_OUTPUT_COUNT_CSR_OFFSET), 1)?;
        vdev_sc.mmio_write_u64(2, MmioOffset(BAR2_OUTPUT_ADDR_TABLE_OFFSET), 0x20_0000)?;
        vdev_sc.mmio_write_u64(2, MmioOffset(BAR2_OUTPUT_LEN_TABLE_OFFSET), 16)?;
        vdev_sc.mmio_write_u64(
            2,
            MmioOffset(BAR2_SC_IMEM_LEN_CSR_OFFSET),
            u64::try_from(sc_bytes.len()).unwrap_or(0),
        )?;
        let exec_desc = HardwareDmaCommandDescriptor::new(
            3,
            0,
            1,
            0,
            0,
            u64::try_from(tc_bytes.len()).unwrap_or(0),
            0,
            1,
            1,
        );
        for (w_idx, chunk) in exec_desc.to_bytes().chunks_exact(8).enumerate() {
            let mut b8 = [0_u8; 8];
            b8.copy_from_slice(chunk);
            vdev_sc.mmio_write_u64(
                2,
                MmioOffset(
                    BAR2_DMA_RING_OFFSET + u64::try_from(w_idx).unwrap_or(0).saturating_mul(8),
                ),
                u64::from_le_bytes(b8),
            )?;
        }
        vdev_sc.mmio_write_u64(0, MmioOffset(BAR0_CSR_HBM_DMA_RING_TAIL), 1)?;
        let _ = HBM_XPLANE_TRACE_RING_BASE;
    }

    let default_backend = HalBackend::from_config(&TpuInitConfig::default());
    assert_eq!(default_backend.topology_spec().platform_name, "tpu");
    let mut sim_cfg = TpuInitConfig::default();
    sim_cfg
        .extra_flags
        .insert(String::from("--tpu_driver_mode"), String::from("simulated"));
    let sim_backend = HalBackend::from_config(&sim_cfg);
    assert_eq!(sim_backend.topology_spec().platform_name, "tpu");
    Ok(())
}
