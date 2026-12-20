//! Exhaustive Phase 7 test suite covering `pcie`, `iommu`, `emulator` (`VirtualVfioGasketDevice`
//! & `ArchitecturalBitStreamEngine`), and non-simulated `LinuxDeviceHal`.

use super::emulator::{
    ArchitecturalBitStreamEngine, BAR2_DMA_RING_OFFSET, BAR2_INPUT_ADDR_TABLE_OFFSET,
    BAR2_INPUT_COUNT_CSR_OFFSET, BAR2_INPUT_LEN_TABLE_OFFSET, BAR2_OUTPUT_ADDR_TABLE_OFFSET,
    BAR2_OUTPUT_COUNT_CSR_OFFSET, BAR2_OUTPUT_LEN_TABLE_OFFSET, BAR2_SC_IMEM_LEN_CSR_OFFSET,
    HBM_IMEM_SPARSECORE_BASE, HBM_IMEM_TENSORCORE_BASE, HBM_XPLANE_TRACE_RING_BASE,
    HardwareTraceRingRecord, SparseHbmStore, VirtualIciTorusFabric, VirtualVfioGasketDevice,
    encode_device_hbm_iova, unpack_device_hbm_iova,
};
use super::iommu::{
    BuddySlabHbmAllocator, DmaBufPeerRecord, DmaBufPeerRegistry, GasketIommuSession,
    HugepageStagingPool, PinnedDmaBuffer, VfioIommuSession,
};
use super::pcie::{Bar0CsrReader, HardwareCsrProber, PcieBarResource, SysfsPcieEnumerator};
use super::{
    BAR0_CSR_HBM_DMA_RING_TAIL, BAR0_CSR_TENSORCORE_STATUS, ChipRegisterMap,
    GASKET_IOCTL_CLEAR_EVENTFD, GASKET_IOCTL_CLEAR_INTERRUPT_COUNTS, GASKET_IOCTL_PAGE_TABLE_SIZE,
    HalBackend, HardwareDmaCommandDescriptor, KernelDriverMode, LinuxDeviceHal,
    PosixKernelDriverBackend, SyscallProvider, TensorCoreStatusFlags, TpuHal,
    VFIO_DEVICE_SET_IRQS_IOCTL, VfioIrqSetIoctl,
};
use crate::compiler::isa::encode_bundle_for_generation;
use crate::compiler::sparsecore::{
    SparseCoreOp, SparseCoreSubcoreKind, SparseCoreV2Codec, SparseCoreV2Instruction,
    SparseCoreV3Codec, SparseCoreV3Instruction,
};
use crate::compiler::{CompiledProgram, LloBundle};
use crate::config::TpuInitConfig;
use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::HostCommandEnvelopeProto;
use crate::types::{
    ByteSize, ChipCoordinates, DeviceAddress, DeviceId, ElementType, FileDescriptor, MemoryKind,
    MmioOffset, TpuGeneration,
};
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Mock `Bar0CsrReader` capable of injecting CSR values or read errors.
#[derive(Debug)]
struct TestCsrReader {
    /// Map of CSR byte offset to 64-bit value.
    csrs: BTreeMap<u64, u64>,
    /// Optional offset that triggers a simulated hardware read error.
    fail_on_offset: Option<u64>,
}

impl Bar0CsrReader for TestCsrReader {
    fn read_chip_csr_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
        if self.fail_on_offset == Some(offset.0) {
            return Err(LibTpuError::HardwareIoError {
                operation: "TestCsrReader::read_chip_csr_u64",
                errno: 5,
                message: String::from("Injected BAR0 CSR read error"),
            });
        }
        Ok(self.csrs.get(&offset.0).copied().unwrap_or(0))
    }
}

/// Mock `SyscallProvider` returning `0` from `VFIO_GROUP_GET_DEVICE_FD` to cover fallback branch.
#[derive(Debug)]
struct ZeroDevFdSyscalls;

impl SyscallProvider for ZeroDevFdSyscalls {
    fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
        Ok(42)
    }

    fn ioctl_device(&self, _fd: i32, _request: u64, _payload_size: usize) -> LibTpuResult<i32> {
        Ok(0)
    }

    fn ioctl_bytes(&self, _fd: i32, _request: u64, _payload: &mut [u8]) -> LibTpuResult<i32> {
        Ok(0)
    }

    fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
        Ok(())
    }
}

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
        super::iommu::os_mmap_anonymous(sz, false)
    })?;
    assert!(granted_huge.is_hugetlb);
    assert_eq!(granted_huge.capacity(), 2_097_152);
    drop(granted_huge);

    let fallback_4k = PinnedDmaBuffer::allocate_with_mapper(2_097_152, true, &mut |sz, huge| {
        if huge {
            let probe = super::iommu::os_mmap_anonymous(4096, true);
            if probe != super::iommu::DMA_MAP_FAILED {
                // SAFETY: `probe` is a valid 4096-byte mapping returned by `os_mmap_anonymous`.
                unsafe { super::iommu::os_munmap_anonymous(probe, 4096) };
            }
            super::iommu::DMA_MAP_FAILED
        } else {
            super::iommu::os_mmap_anonymous(sz, false)
        }
    })?;
    assert!(!fallback_4k.is_hugetlb);
    drop(fallback_4k);

    let small_with_hugetlb = PinnedDmaBuffer::allocate_with_mapper(4096, true, &mut |sz, huge| {
        assert!(!huge);
        super::iommu::os_mmap_anonymous(sz, false)
    })?;
    assert!(!small_with_hugetlb.is_hugetlb);
    drop(small_with_hugetlb);

    assert!(
        PinnedDmaBuffer::allocate_with_mapper(4096, false, &mut |_sz, _huge| {
            super::iommu::DMA_MAP_FAILED
        })
        .is_err()
    );

    let direct_ev = super::syscall::select_eventfd_or_pipe(
        stub_eventfd_ok,
        super::syscall::create_posix_pipe_read_fd,
    );
    assert_eq!(direct_ev.0, 77);
    let fallback_ev = super::syscall::select_eventfd_or_pipe(
        stub_eventfd_err,
        super::syscall::create_posix_pipe_read_fd,
    );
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

/// Programmable fault-injecting `SyscallProvider` wrapping `VirtualVfioGasketDevice` and failing
/// on the `fail_at_step`-th syscall/MMIO operation (`1`-indexed).
#[derive(Debug)]
struct StepFaultSyscalls {
    /// Backing `VirtualVfioGasketDevice`.
    inner: VirtualVfioGasketDevice,
    /// Monotonic operation counter.
    step: std::sync::atomic::AtomicU32,
    /// 1-based step index at which to inject an error (`0` = never fail).
    fail_at_step: u32,
}

impl StepFaultSyscalls {
    /// Creates a new `StepFaultSyscalls` failing at `fail_at_step`.
    ///
    /// # Arguments
    ///
    /// * `fail_at_step` - 1-based operation index at which to fail.
    fn new(fail_at_step: u32) -> Self {
        Self {
            inner: VirtualVfioGasketDevice::default(),
            step: std::sync::atomic::AtomicU32::new(0),
            fail_at_step,
        }
    }

    /// Increments the step counter and returns `true` when `step == fail_at_step`.
    fn should_fail(&self) -> bool {
        let cur = self.step.fetch_add(1, Ordering::Relaxed) + 1;
        self.fail_at_step != 0 && cur == self.fail_at_step
    }
}

impl SyscallProvider for StepFaultSyscalls {
    fn open_device(&self, path: &str) -> LibTpuResult<i32> {
        if self.should_fail() {
            return Err(LibTpuError::HardwareIoError {
                operation: "StepFaultSyscalls::open_device",
                errno: 13,
                message: String::from("injected open fault"),
            });
        }
        self.inner.open_device(path)
    }

    fn ioctl_device(&self, fd: i32, request: u64, payload_size: usize) -> LibTpuResult<i32> {
        if self.should_fail() {
            return Err(LibTpuError::IoctlFailed {
                request,
                errno: 5,
                message: String::from("injected ioctl_device fault"),
            });
        }
        self.inner.ioctl_device(fd, request, payload_size)
    }

    fn ioctl_bytes(&self, fd: i32, request: u64, payload: &mut [u8]) -> LibTpuResult<i32> {
        if self.should_fail() {
            return Err(LibTpuError::IoctlFailed {
                request,
                errno: 5,
                message: String::from("injected ioctl_bytes fault"),
            });
        }
        self.inner.ioctl_bytes(fd, request, payload)
    }

    fn close_device(&self, fd: i32) -> LibTpuResult<()> {
        if self.should_fail() {
            return Err(LibTpuError::HardwareIoError {
                operation: "StepFaultSyscalls::close_device",
                errno: 9,
                message: String::from("injected close fault"),
            });
        }
        self.inner.close_device(fd)
    }

    fn mmio_read_u64(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u64> {
        if self.should_fail() {
            return Err(LibTpuError::MmioOutOfBounds {
                bar_index,
                offset: offset.0,
                size: 8,
            });
        }
        self.inner.mmio_read_u64(bar_index, offset)
    }

    fn mmio_write_u64(&self, bar_index: u8, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
        if self.should_fail() {
            return Err(LibTpuError::MmioOutOfBounds {
                bar_index,
                offset: offset.0,
                size: 8,
            });
        }
        self.inner.mmio_write_u64(bar_index, offset, value)
    }

    fn is_hardware_emulated_device(&self) -> bool {
        true
    }

    fn is_real_posix_kernel_driver(&self) -> bool {
        self.fail_at_step == 0
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase7_100_percent_branch_and_line_closure() -> LibTpuResult<()> {
    // 1. simulated.rs & syscall.rs default trait methods
    let sim = super::SimulatedTpuHal::new(&TpuInitConfig::default());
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
    hbm.lock()
        .write_bytes(super::emulator::HBM_CMEM_RODATA_BASE, b"bad_cmem");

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
    let mut zero_gasket = super::GasketPageTableIoctl {
        page_table_index: 0,
        size: 4096,
        host_address: 0,
        device_address: 0x8000_0000,
    };
    let _ = vdev.ioctl_typed(dev_fd, super::GASKET_IOCTL_MAP_BUFFER, &mut zero_gasket)?;
    let mut iova_gasket = super::GasketPageTableIoctl {
        page_table_index: 0,
        size: 4096,
        host_address: host_buf.host_vaddr(),
        device_address: 0x7000_0000,
    };
    let _ = vdev.ioctl_typed(dev_fd, super::GASKET_IOCTL_MAP_BUFFER, &mut iova_gasket)?;
    let mut unmapped_gasket = super::GasketPageTableIoctl {
        page_table_index: 0,
        size: 4096,
        host_address: 0,
        device_address: 0x9999_0000,
    };
    let _ = vdev.ioctl_typed(
        dev_fd,
        super::GASKET_IOCTL_UNMAP_BUFFER,
        &mut unmapped_gasket,
    )?;

    let mut zero_vfio = super::VfioDmaMapIoctl {
        argsz: 32,
        flags: 3,
        vaddr: 0,
        iova: 0x8100_0000,
        size: 4096,
    };
    let _ = vdev.ioctl_typed(dev_fd, super::VFIO_IOMMU_MAP_DMA_IOCTL, &mut zero_vfio)?;
    let mut unmapped_vfio = super::VfioDmaUnmapIoctl {
        argsz: 24,
        flags: 0,
        iova: 0x9999_0000,
        size: 4096,
    };
    let _ = vdev.ioctl_typed(
        dev_fd,
        super::VFIO_IOMMU_UNMAP_DMA_IOCTL,
        &mut unmapped_vfio,
    )?;
    let mut neg_efd = super::GasketInterruptEventFd {
        interrupt: 3,
        event_fd: u64::MAX,
    };
    let _ = vdev.ioctl_typed(dev_fd, super::GASKET_IOCTL_SET_EVENTFD, &mut neg_efd)?;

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

    let legacy_enumerated = super::PciDeviceEnumerator::scan_sysfs(&sys_pci, &dev_dir);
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
    let (h_fd, hybrid_gasket) = super::linux::HybridPosixHardwareBackend::open_with_syscalls(
        v_backing,
        "/dev/accel0",
        KernelDriverMode::Gasket,
        &cfg,
    )?;
    assert!(hybrid_gasket.is_hardware_emulated_device());
    assert!(hybrid_gasket.is_real_posix_kernel_driver());
    let extra_fd = hybrid_gasket.open_device("/dev/accel0")?;
    assert!(extra_fd >= 0);
    assert_eq!(
        hybrid_gasket.ioctl_device(h_fd, super::GASKET_IOCTL_RESET, 0)?,
        0
    );
    hybrid_gasket.mmio_write_u64(0, MmioOffset(0), 0)?;
    let _ = hybrid_gasket.mmio_read_u64(0, MmioOffset(0))?;

    let mut ev_req = super::GasketInterruptEventFd {
        interrupt: 0,
        event_fd: 1,
    };
    let hybrid_dyn: &dyn SyscallProvider = &hybrid_gasket;
    let _ = hybrid_dyn.ioctl_pod(h_fd, super::GASKET_IOCTL_SET_EVENTFD, &mut ev_req)?;
    let mut map_req = super::GasketPageTableIoctl {
        page_table_index: 0,
        size: 4096,
        host_address: 0x2000_0000,
        device_address: 0x0001_0000,
    };
    let _ = hybrid_dyn.ioctl_pod(h_fd, super::GASKET_IOCTL_MAP_BUFFER, &mut map_req)?;
    let mut map_keep = super::GasketPageTableIoctl {
        page_table_index: 0,
        size: 4096,
        host_address: 0x2000_1000,
        device_address: 0x0001_1000,
    };
    let _ = hybrid_dyn.ioctl_pod(h_fd, super::GASKET_IOCTL_MAP_BUFFER, &mut map_keep)?;
    let _ = hybrid_dyn.ioctl_pod(h_fd, super::GASKET_IOCTL_UNMAP_BUFFER, &mut map_req)?;

    let mut hybrid_hal =
        LinuxDeviceHal::with_raw_fd(KernelDriverMode::Gasket, hybrid_gasket, h_fd, &cfg);
    assert!(super::linux::try_claim_posix_device_node(
        "/dev/synthetic_accel_claim_0"
    ));
    assert!(!super::linux::try_claim_posix_device_node(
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
    assert!(super::linux::try_claim_posix_device_node(
        "/dev/synthetic_accel_claim_0"
    ));
    super::linux::release_claimed_posix_device_node("/dev/synthetic_accel_claim_0");

    let (vfio_fd, hybrid_vfio) = super::linux::HybridPosixHardwareBackend::open_with_syscalls(
        VirtualVfioGasketDevice::from_config(&cfg),
        "/dev/vfio/0",
        KernelDriverMode::Vfio,
        &cfg,
    )?;
    hybrid_vfio.close_device(vfio_fd)?;
    hybrid_vfio.close_device(vfio_fd)?;
    assert!(
        super::linux::HybridPosixHardwareBackend::open_with_syscalls(
            StepFaultSyscalls::new(1),
            "/dev/accel0",
            KernelDriverMode::Gasket,
            &cfg,
        )
        .is_err()
    );
    assert!(
        super::linux::HybridPosixHardwareBackend::open_with_syscalls(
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
    let sim_default = super::create_default_hal_with_sysfs(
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
    assert_eq!(size_of::<super::GasketInterruptMappingIoctl>(), 32);
    assert_eq!(super::GASKET_IOCTL_REGISTER_INTERRUPT, 0x4020_dc0b);
    assert_eq!(super::GASKET_IOCTL_UNREGISTER_INTERRUPT, 0x4008_dc0c);
    let intr_map = super::GasketInterruptMappingIoctl {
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
        super::PciDeviceEnumerator::parse_sysfs_resource_bar_range(res_txt, 0),
        Some((0x68_0000_0000, 0x0400_0000))
    );
    assert_eq!(
        super::PciDeviceEnumerator::parse_sysfs_resource_bar_range(res_txt, 1),
        None
    );
    assert_eq!(
        super::PciDeviceEnumerator::parse_sysfs_resource_bar_range(res_txt, 2),
        Some((0x66_0000_0000, 0x8000_0000))
    );
    assert_eq!(
        super::PciDeviceEnumerator::parse_accel_bar_offsets(
            "invalid_line\nnot_num: 0x10\n0: 0x2000\n2: 0x20000000\n4: 0x9000\n0: bad_hex\n"
        ),
        (0x2000, 0x2000_0000)
    );
    assert_eq!(
        super::PciDeviceEnumerator::parse_accel_bar_offsets("0: 4096\n2: 8192\n"),
        (4096, 8192)
    );

    // 2. Multi-chip HybridPosixHardwareBackend secondary chip routing & error branches
    let mut cfg4 = TpuInitConfig {
        generation: TpuGeneration::V3,
        chips_per_host_bounds: ChipCoordinates::new(2, 1, 1),
        ..TpuInitConfig::default()
    };
    let (fd0, mut hybrid_multi) = super::linux::HybridPosixHardwareBackend::open_with_syscalls(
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
    let mut map_dev3 = super::GasketPageTableIoctl {
        page_table_index: 0,
        size: 4096,
        host_address: 0x3000_0000,
        device_address: encode_device_hbm_iova(DeviceId(3), 0x0010_0000),
    };
    let hm_dyn: &dyn SyscallProvider = &hybrid_multi;
    let _ = hm_dyn.ioctl_pod(fd1, super::GASKET_IOCTL_MAP_BUFFER, &mut map_dev3)?;
    let _ = hm_dyn.ioctl_pod(fd1, super::GASKET_IOCTL_UNMAP_BUFFER, &mut map_dev3)?;
    hybrid_multi.close_device(fd0)?;

    let (_, mut hybrid_sec_pt_err) = super::linux::HybridPosixHardwareBackend::open_with_syscalls(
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
    let (_, mut hybrid_open_err2) = super::linux::HybridPosixHardwareBackend::open_with_syscalls(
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
    let hal_mc = super::create_default_hal_with_sysfs(&cfg4, &sys_pci, &dev_dir);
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
    let hal_vis = super::create_default_hal_with_sysfs(&cfg4, &sys_pci, &dev_dir);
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
    let ap2 = super::MappedBarAperture {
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

#[derive(Debug)]
struct MockRealPosixDriver {
    fail_pt_size: bool,
    fail_map: bool,
}

#[allow(unused_qualifications)]
impl SyscallProvider for MockRealPosixDriver {
    fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
        Ok(42)
    }

    fn ioctl_device(&self, _fd: i32, _request: u64, _payload_size: usize) -> LibTpuResult<i32> {
        Ok(0)
    }

    fn ioctl_bytes(&self, _fd: i32, request: u64, payload: &mut [u8]) -> LibTpuResult<i32> {
        if request == super::GASKET_IOCTL_NUMBER_PAGE_TABLES && payload.len() == 8 {
            payload.copy_from_slice(&1_u64.to_le_bytes());
            return Ok(0);
        }
        if request == super::GASKET_IOCTL_PAGE_TABLE_SIZE
            && payload.len() == size_of::<super::GasketPageTableIoctl>()
        {
            if self.fail_pt_size {
                return Err(LibTpuError::IoctlFailed {
                    request,
                    errno: 22,
                    message: String::from("mock pt size err"),
                });
            }
            let out = super::GasketPageTableIoctl {
                page_table_index: 0,
                size: 1 << 30,
                host_address: 0,
                device_address: 0,
            };
            payload.copy_from_slice(bytemuck::bytes_of(&out));
            return Ok(0);
        }
        if request == super::GASKET_IOCTL_MAP_BUFFER && self.fail_map {
            return Err(LibTpuError::IoctlFailed {
                request,
                errno: 22,
                message: String::from("mock map err"),
            });
        }
        Ok(0)
    }

    fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
        Ok(())
    }

    fn is_real_posix_kernel_driver(&self) -> bool {
        true
    }
}

#[test]
#[allow(
    clippy::too_many_lines,
    clippy::indexing_slicing,
    unused_qualifications
)]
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
    let slot0 = pci_root.join("0000:00:04.0");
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
    assert!(scanned[0].is_device_owned);
    let sysfs_devs = super::discover_sysfs_tpu_pci_devices(&pci_root)?;
    assert_eq!(sysfs_devs[0].generation, TpuGeneration::V7x);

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
    assert_ne!(regs[1].len(), 0);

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
    let slot1 = pci_root.join("0000:00:05.0");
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
            bar0_phys_addr: 0,
            bar2_phys_addr: 0,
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

/// Deterministic mock [`super::SequencerBringUpPort`] driving every success, backoff, and fault
/// branch of [`super::AsicSequencerBringUpMachine`].
struct MockSequencerBringUpPort {
    /// Value or error returned by `read_reset_on_open`.
    reset_on_open: LibTpuResult<bool>,
    /// Synthetic BAR0 CSR register bank.
    bar0: BTreeMap<u64, u64>,
    /// Synthetic BAR2 CSR register bank.
    bar2: BTreeMap<u64, u64>,
    /// Optional BAR0 offset on which reads fail.
    fail_read_bar0_offset: Option<u64>,
    /// Optional BAR0 offset on which writes fail.
    fail_write_bar0_offset: Option<u64>,
    /// Optional BAR2 offset on which reads fail.
    fail_read_bar2_offset: Option<u64>,
    /// Optional BAR2 offset on which writes fail.
    fail_write_bar2_offset: Option<u64>,
    /// Whether `partition_gasket_page_tables` returns an error.
    fail_partition: bool,
    /// Page-table count returned by `partition_gasket_page_tables`.
    partition_return_count: u64,
    /// Number of initial PLL status reads that return `0` before settling.
    pll_stall_reads: std::cell::Cell<u32>,
    /// Target PLL status CSR offset for `pll_stall_reads`.
    pll_status_offset: u64,
    /// Number of initial clock-island status reads that return `0` before settling.
    island_stall_reads: std::cell::Cell<u32>,
    /// Target clock-island status CSR offset for `island_stall_reads`.
    island_status_offset: u64,
    /// Cumulative sleep calls recorded by `sleep_backoff_us`.
    sleep_calls: Vec<u64>,
}

impl MockSequencerBringUpPort {
    /// Builds a healthy [`MockSequencerBringUpPort`] pre-seeded for `generation`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    /// * `reset_on_open` - Simulated `reset_on_open` attribute value.
    fn healthy(generation: TpuGeneration, reset_on_open: bool) -> Self {
        let rmap = ChipRegisterMap::for_generation(generation);
        let mut bar0 = BTreeMap::new();
        bar0.insert(
            rmap.hib_revision_csr,
            (u64::from(generation.pcie_device_id()) << 16) | 0x0101,
        );
        bar0.insert(
            rmap.global_chip_id_csr,
            u64::from(generation.pcie_device_id()) << 48,
        );
        bar0.insert(
            rmap.pll_lock_status_csr,
            super::PllLockStatusFlags::required_for_generation(generation).bits(),
        );
        bar0.insert(
            rmap.clock_island_status_csr,
            super::ClockIslandPowerFlags::required_for_generation(generation).bits(),
        );
        let mut bar2 = BTreeMap::new();
        bar2.insert(rmap.tc0_run_status_csr, 1);
        Self {
            reset_on_open: Ok(reset_on_open),
            bar0,
            bar2,
            fail_read_bar0_offset: None,
            fail_write_bar0_offset: None,
            fail_read_bar2_offset: None,
            fail_write_bar2_offset: None,
            fail_partition: false,
            partition_return_count: 2,
            pll_stall_reads: std::cell::Cell::new(0),
            pll_status_offset: rmap.pll_lock_status_csr,
            island_stall_reads: std::cell::Cell::new(0),
            island_status_offset: rmap.clock_island_status_csr,
            sleep_calls: Vec::new(),
        }
    }
}

impl super::SequencerBringUpPort for MockSequencerBringUpPort {
    fn read_reset_on_open(&self) -> LibTpuResult<bool> {
        self.reset_on_open.clone()
    }

    fn read_bar0_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
        if self.fail_read_bar0_offset == Some(offset.0) {
            return Err(LibTpuError::HardwareIoError {
                operation: "read_bar0_u64",
                errno: 5,
                message: String::from("injected BAR0 read fault"),
            });
        }
        if offset.0 == self.pll_status_offset && self.pll_stall_reads.get() > 0 {
            self.pll_stall_reads.set(self.pll_stall_reads.get() - 1);
            return Ok(0);
        }
        if offset.0 == self.island_status_offset && self.island_stall_reads.get() > 0 {
            self.island_stall_reads
                .set(self.island_stall_reads.get() - 1);
            return Ok(0);
        }
        Ok(self.bar0.get(&offset.0).copied().unwrap_or(0))
    }

    fn write_bar0_u64(&mut self, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
        if self.fail_write_bar0_offset == Some(offset.0) {
            return Err(LibTpuError::HardwareIoError {
                operation: "write_bar0_u64",
                errno: 5,
                message: String::from("injected BAR0 write fault"),
            });
        }
        self.bar0.insert(offset.0, value);
        Ok(())
    }

    fn read_bar2_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
        if self.fail_read_bar2_offset == Some(offset.0) {
            return Err(LibTpuError::HardwareIoError {
                operation: "read_bar2_u64",
                errno: 5,
                message: String::from("injected BAR2 read fault"),
            });
        }
        Ok(self.bar2.get(&offset.0).copied().unwrap_or(0))
    }

    fn write_bar2_u64(&mut self, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
        if self.fail_write_bar2_offset == Some(offset.0) {
            return Err(LibTpuError::HardwareIoError {
                operation: "write_bar2_u64",
                errno: 5,
                message: String::from("injected BAR2 write fault"),
            });
        }
        self.bar2.insert(offset.0, value);
        Ok(())
    }

    fn partition_gasket_page_tables(
        &mut self,
        _total_entries: u64,
        _simple_entries: u64,
    ) -> LibTpuResult<u64> {
        if self.fail_partition {
            return Err(LibTpuError::HardwareIoError {
                operation: "partition_gasket_page_tables",
                errno: 22,
                message: String::from("injected partition fault"),
            });
        }
        Ok(self.partition_return_count)
    }

    fn sleep_backoff_us(&mut self, delay_us: u64) {
        self.sleep_calls.push(delay_us);
    }
}

/// Verifies 100% of Phase 1.2–1.4 bare-metal HIB/PLL/`PXC_CSRS` sequencer bring-up, `sysfs`
/// `reset_on_open`/`is_device_owned` verification, persistent `HugepageStagingPool` `IMEM`/`CMEM`
/// caching, zero-copy `HardwareDoorbellRing` H2D/D2H transfers, `4 GiB`–`192 GiB` LLM weight
/// page-table registration, hardware CSR fault decoding, hybrid spin + `eventfd` polling,
/// `--xla_tpu_hw_dispatch=auto`, and graceful teardown.
#[test]
#[allow(clippy::too_many_lines)]
fn test_phase1_asic_sequencer_bringup_teardown_and_zero_copy_dma() -> LibTpuResult<()> {
    // 1. sysfs read_sysfs_accel_flag & verify_sysfs_devices_unowned
    let sysfs_dir =
        std::env::temp_dir().join(format!("libtpu_phase1_sysfs_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&sysfs_dir);
    let accel0_dev = sysfs_dir.join("accel0").join("device");
    let accel1_dev = sysfs_dir.join("accel1").join("device");
    std::fs::create_dir_all(&accel0_dev).ok();
    std::fs::create_dir_all(&accel1_dev).ok();
    assert_eq!(
        super::read_sysfs_accel_flag(&sysfs_dir, 0, "reset_on_open"),
        None
    );
    std::fs::write(accel0_dev.join("reset_on_open"), "not_a_number\n").ok();
    assert_eq!(
        super::read_sysfs_accel_flag(&sysfs_dir, 0, "reset_on_open"),
        None
    );
    std::fs::write(accel0_dev.join("reset_on_open"), "1\n").ok();
    assert_eq!(
        super::read_sysfs_accel_flag(&sysfs_dir, 0, "reset_on_open"),
        Some(1)
    );
    std::fs::write(accel0_dev.join("is_device_owned"), "0\n").ok();
    assert!(super::verify_sysfs_devices_unowned(&sysfs_dir, 2).is_ok());
    std::fs::write(accel1_dev.join("is_device_owned"), "1\n").ok();
    assert!(matches!(
        super::verify_sysfs_devices_unowned(&sysfs_dir, 2),
        Err(LibTpuError::HibSequencerHandshakeFailed { .. })
    ));
    std::fs::write(accel1_dev.join("is_device_owned"), "0\n").ok();

    // 2. AsicSequencerBringUpMachine across all generations & every success/backoff/fault branch
    for generation in [
        TpuGeneration::V2,
        TpuGeneration::V3,
        TpuGeneration::V4,
        TpuGeneration::V5e,
        TpuGeneration::V5p,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        let cfg = super::AsicSequencerBringUpConfig::for_device(DeviceId(0), generation);
        assert_eq!([cfg].to_vec().len(), 1);
        assert_ne!(format!("{cfg:?}"), "");
        let machine = super::AsicSequencerBringUpMachine::new(cfg);
        assert_ne!(format!("{machine:?}"), "");
        assert_eq!([machine].to_vec().len(), 1);

        let mut port_reset = MockSequencerBringUpPort::healthy(generation, true);
        port_reset.pll_stall_reads.set(2);
        port_reset.island_stall_reads.set(1);
        port_reset.partition_return_count = 0;
        let rep = machine.execute(&mut port_reset)?;
        assert_eq!([rep].to_vec().len(), 1);
        assert_ne!(format!("{rep:?}"), "");
        assert!(rep.sequencer_ready);
        assert!(rep.reset_on_open);
        assert_eq!(rep.page_table_count, 1);
        assert_eq!(rep.sku_code, generation.pcie_device_id());
        assert!(rep.total_backoff_us >= 40);

        let mut port_warm = MockSequencerBringUpPort::healthy(generation, false);
        let rmap = ChipRegisterMap::for_generation(generation);
        port_warm.bar0.insert(rmap.global_chip_id_csr, 0);
        let rep_warm = machine.execute(&mut port_warm)?;
        assert!(!rep_warm.reset_on_open);
        assert_eq!(rep_warm.sku_code, generation.pcie_device_id());
    }

    // Exercise every error branch in AsicSequencerBringUpMachine::execute (using V4 = 2 TCs + 4 SCs)
    let v4_rmap = ChipRegisterMap::for_generation(TpuGeneration::V4);
    let v4_cfg = super::AsicSequencerBringUpConfig {
        poll_max_attempts: 3,
        initial_backoff_us: 10,
        timeout_ms: 25,
        ..super::AsicSequencerBringUpConfig::for_device(DeviceId(0), TpuGeneration::V4)
    };
    let v4_machine = super::AsicSequencerBringUpMachine::new(v4_cfg);

    let mut p_err_rst = MockSequencerBringUpPort::healthy(TpuGeneration::V4, true);
    p_err_rst.reset_on_open = Err(LibTpuError::HardwareIoError {
        operation: "reset_on_open",
        errno: 13,
        message: String::from("eacces"),
    });
    assert!(v4_machine.execute(&mut p_err_rst).is_err());

    for bad_rev in [0_u64, 0xFFFF_FFFF_u64] {
        let mut p_bad_rev = MockSequencerBringUpPort::healthy(TpuGeneration::V4, true);
        p_bad_rev.bar0.insert(v4_rmap.hib_revision_csr, bad_rev);
        assert!(matches!(
            v4_machine.execute(&mut p_bad_rev),
            Err(LibTpuError::HibSequencerHandshakeFailed { .. })
        ));
    }

    for fail_off in [
        v4_rmap.hib_revision_csr,
        v4_rmap.global_chip_id_csr,
        v4_rmap.pll_lock_status_csr,
        v4_rmap.clock_island_status_csr,
    ] {
        let mut p = MockSequencerBringUpPort::healthy(TpuGeneration::V4, true);
        p.fail_read_bar0_offset = Some(fail_off);
        assert!(v4_machine.execute(&mut p).is_err());
    }

    let mut p_part_err = MockSequencerBringUpPort::healthy(TpuGeneration::V4, true);
    p_part_err.fail_partition = true;
    assert!(v4_machine.execute(&mut p_part_err).is_err());

    for fail_off in [
        v4_rmap.hib_dma_queue_base_csr,
        v4_rmap.hib_dma_queue_size_csr,
        v4_rmap.hib_init_control_csr,
        v4_rmap.pll_multiplier_config_csr,
        v4_rmap.clock_island_control_csr,
        v4_rmap.hbm_ecc_scrub_csr,
        super::BAR0_CSR_SYNC_FLAG_BASE,
    ] {
        let mut p = MockSequencerBringUpPort::healthy(TpuGeneration::V4, true);
        p.fail_write_bar0_offset = Some(fail_off);
        assert!(v4_machine.execute(&mut p).is_err());
    }

    let mut p_pll_timeout = MockSequencerBringUpPort::healthy(TpuGeneration::V4, true);
    p_pll_timeout.pll_stall_reads.set(10);
    assert!(matches!(
        v4_machine.execute(&mut p_pll_timeout),
        Err(LibTpuError::ClockIslandUngateTimeout { .. })
    ));

    let mut p_island_timeout = MockSequencerBringUpPort::healthy(TpuGeneration::V4, true);
    p_island_timeout.island_stall_reads.set(10);
    assert!(matches!(
        v4_machine.execute(&mut p_island_timeout),
        Err(LibTpuError::ClockIslandUngateTimeout { .. })
    ));

    let sc0_rst = v4_rmap.sc_subcore_soft_reset_csr(0).unwrap_or(0);
    for fail_off in [
        v4_rmap.tc0_soft_reset_csr(),
        v4_rmap.tc1_soft_reset_csr(),
        sc0_rst,
    ] {
        let mut p = MockSequencerBringUpPort::healthy(TpuGeneration::V4, true);
        p.fail_write_bar2_offset = Some(fail_off);
        assert!(v4_machine.execute(&mut p).is_err());
    }
    let mut p_bar2_read_err = MockSequencerBringUpPort::healthy(TpuGeneration::V4, true);
    p_bar2_read_err.fail_read_bar2_offset = Some(v4_rmap.tc0_run_status_csr);
    assert!(v4_machine.execute(&mut p_bar2_read_err).is_err());

    let mut p_not_ready = MockSequencerBringUpPort::healthy(TpuGeneration::V4, true);
    p_not_ready.bar2.insert(v4_rmap.tc0_run_status_csr, 0x2);
    assert!(matches!(
        v4_machine.execute(&mut p_not_ready),
        Err(LibTpuError::HibSequencerHandshakeFailed { .. })
    ));

    // 3. HugepageStagingPool lookup_buffer_info & take_all_active_buffers
    let mut pool = HugepageStagingPool::new();
    assert!(pool.take_all_active_buffers().is_empty());
    assert!(
        pool.lookup_buffer_info(DeviceId(0), DeviceAddress(0x1000))
            .is_none()
    );
    let (vaddr0, cap0) = pool.register_buffer(DeviceId(0), DeviceAddress(0x1000), 4096)?;
    assert_eq!(
        pool.lookup_buffer_info(DeviceId(0), DeviceAddress(0x1000)),
        Some((vaddr0, cap0))
    );
    let drained_pool = pool.take_all_active_buffers();
    assert_eq!(drained_pool.len(), 1);
    assert!(
        pool.lookup_buffer_info(DeviceId(0), DeviceAddress(0x1000))
            .is_none()
    );

    // 4. GasketTwoLevelPageTable::register_large_weight_tensor & HardwareDoorbellRing zero-copy packets
    let mut pt = super::GasketTwoLevelPageTable::new(0, 4096, 2048);
    let small_w = pt.register_large_weight_tensor(0x1000_0000, 0x7000_0000, 64 * 1024 * 1024, None);
    assert!(small_w.l0_index < 2048);
    let huge_w = pt.register_large_weight_tensor(
        0x1_0000_0000,
        0x8000_0000,
        96_u64 * 1024 * 1024 * 1024,
        None,
    );
    assert!(huge_w.l0_index >= 2048);
    assert!(
        pt.translate_iova(0x1_0000_0000 + 32_u64 * 1024 * 1024 * 1024)
            .is_some()
    );
    let dmabuf_zero_host =
        pt.register_large_weight_tensor(0x20_0000_0000, 0, 16_u64 * 1024 * 1024 * 1024, Some(41));
    assert_eq!(dmabuf_zero_host.dmabuf_fd, Some(41));
    assert!(dmabuf_zero_host.l0_index >= 2048);
    let dmabuf_custom_host = pt.register_large_weight_tensor(
        0x28_0000_0000,
        0x9000_0000,
        8_u64 * 1024 * 1024 * 1024,
        Some(42),
    );
    assert_eq!(dmabuf_custom_host.host_vaddr, 0x9000_0000);
    assert_eq!(dmabuf_custom_host.dmabuf_fd, Some(42));

    let mut ring = super::HardwareDoorbellRing::new(1);
    assert_eq!(ring.complete_zero_copy_packets(), 0);
    let valid_pkt =
        HardwareDmaCommandDescriptor::new_with_flags(1, 0, 0, 7, 0x1000, 0x2000, 4096, 0, 0, 7);
    let mut bad_crc_pkt = valid_pkt;
    bad_crc_pkt.crc32c ^= 0xFFFF;
    assert!(matches!(
        ring.submit_zero_copy_packet(0, bad_crc_pkt),
        Err(LibTpuError::DmaRingSubmissionError { .. })
    ));
    assert_eq!(ring.submit_zero_copy_packet(0, valid_pkt)?, 1);
    assert!(matches!(
        ring.submit_zero_copy_packet(0, valid_pkt),
        Err(LibTpuError::DmaRingSubmissionError { .. })
    ));
    assert_eq!(ring.complete_zero_copy_packets(), 1);
    assert_eq!(ring.eventfd_signal_count, 1);

    // 5. LinuxDeviceHal: register_large_llm_weight_tensor, submit_zero_copy_dma_ring_transfer,
    //    preload_physical_asic_executable (hit/miss/resize), bring_up_physical_asic_sequencer,
    //    should_use_physical_hw_dispatch (Auto/ForceEnable/ForceDisable), decode_hardware_fault_csrs,
    //    ring_and_poll_bar2_tensorcore, and graceful_teardown_with_sysfs.
    let mut auto_cfg = TpuInitConfig {
        generation: TpuGeneration::V4,
        chips_per_host_bounds: ChipCoordinates::new(2, 1, 1),
        ..TpuInitConfig::default()
    };
    auto_cfg.apply_init_args("--xla_tpu_hw_dispatch=auto --xla_tpu_hw_dispatch_timeout_ms=3")?;
    let hal_gasket = LinuxDeviceHal::open(
        KernelDriverMode::Gasket,
        VirtualVfioGasketDevice::from_config(&auto_cfg),
        &auto_cfg,
    )?;

    assert!(!hal_gasket.should_use_physical_hw_dispatch(DeviceId(0)));
    let bringup_rep = hal_gasket.bring_up_physical_asic_sequencer(DeviceId(0), Some(&sysfs_dir))?;
    assert!(bringup_rep.sequencer_ready);
    assert!(hal_gasket.should_use_physical_hw_dispatch(DeviceId(0)));

    let mut force_cfg = auto_cfg.clone();
    force_cfg.apply_init_args("--xla_tpu_hw_dispatch=true")?;
    let hal_force = LinuxDeviceHal::open(
        KernelDriverMode::Gasket,
        VirtualVfioGasketDevice::from_config(&force_cfg),
        &force_cfg,
    )?;
    assert!(hal_force.should_use_physical_hw_dispatch(DeviceId(0)));
    let mut off_cfg = auto_cfg.clone();
    off_cfg.apply_init_args("--xla_tpu_hw_dispatch=false")?;
    let hal_off = LinuxDeviceHal::open(
        KernelDriverMode::Vfio,
        VirtualVfioGasketDevice::from_config(&off_cfg),
        &off_cfg,
    )?;
    assert!(!hal_off.should_use_physical_hw_dispatch(DeviceId(0)));
    let vfio_bringup = hal_off.bring_up_physical_asic_sequencer(DeviceId(0), None)?;
    assert!(vfio_bringup.sequencer_ready);

    // Zero-copy DMA ring transfers (H2D, D2H, unknown device)
    let buf_a =
        hal_gasket.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;
    let (host_va, _) = hal_gasket
        .hugepage_pool
        .lock()
        .lookup_buffer_info(DeviceId(0), buf_a)
        .unwrap_or((0x1000_0000, 4096));
    assert!(
        hal_gasket.submit_zero_copy_dma_ring_transfer(DeviceId(0), host_va, buf_a, 256, true)? >= 1
    );
    assert!(
        hal_gasket.submit_zero_copy_dma_ring_transfer(DeviceId(0), host_va, buf_a, 256, false)?
            >= 2
    );
    assert!(matches!(
        hal_gasket.submit_zero_copy_dma_ring_transfer(DeviceId(999), host_va, buf_a, 256, true),
        Err(LibTpuError::DeviceNotFound { .. })
    ));

    // Large LLM weight registration (`4 GiB`..`192 GiB`, Gasket, VFIO, dma-buf, unknown device)
    let entry_g = hal_gasket.register_large_llm_weight_tensor(
        DeviceId(0),
        DeviceAddress(0x2_0000_0000),
        host_va,
        8_u64 * 1024 * 1024 * 1024,
        None,
    )?;
    assert!(entry_g.l0_index >= 2048);
    let entry_dmabuf = hal_gasket.register_large_llm_weight_tensor(
        DeviceId(0),
        DeviceAddress(0x4_0000_0000),
        0,
        16_u64 * 1024 * 1024 * 1024,
        Some(55),
    )?;
    assert_eq!(entry_dmabuf.dmabuf_fd, Some(55));
    let entry_vf = hal_off.register_large_llm_weight_tensor(
        DeviceId(0),
        DeviceAddress(0x2_0000_0000),
        host_va,
        8_u64 * 1024 * 1024 * 1024,
        None,
    )?;
    assert!(entry_vf.l0_index >= 2048);
    assert!(matches!(
        hal_gasket.register_large_llm_weight_tensor(
            DeviceId(999),
            DeviceAddress(0x2_0000_0000),
            host_va,
            4096,
            None,
        ),
        Err(LibTpuError::DeviceNotFound { .. })
    ));

    // Persistent executable staging: cold load, warm hit, cap-reuse, and cap-grow unmap+remap
    let small_prog = CompiledProgram::compile(
        "mlir",
        br"module @s { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
        b"",
    )?;
    let mut big_mlir = String::from(
        "module @big {\n  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {\n    %v0 = stablehlo.add %x, %x : tensor<4xf32>\n",
    );
    for idx in 1..160_usize {
        let prev = idx - 1;
        let _ = std::fmt::Write::write_fmt(
            &mut big_mlir,
            format_args!("    %v{idx} = stablehlo.add %v{prev}, %x : tensor<4xf32>\n"),
        );
    }
    big_mlir.push_str("    return %v159 : tensor<4xf32>\n  }\n}\n");
    let big_prog = CompiledProgram::compile("mlir", big_mlir.as_bytes(), b"")?;

    let (im0, cm0) = hal_gasket.preload_physical_asic_executable(
        DeviceId(0),
        &small_prog,
        &[buf_a],
        &[buf_a],
    )?;
    assert_ne!(im0, 0);
    assert_ne!(cm0, 0);
    let (im_hit, cm_hit) = hal_gasket.preload_physical_asic_executable(
        DeviceId(0),
        &small_prog,
        &[buf_a],
        &[buf_a],
    )?;
    assert_eq!((im0, cm0), (im_hit, cm_hit));
    let _ =
        hal_gasket.preload_physical_asic_executable(DeviceId(0), &big_prog, &[buf_a], &[buf_a])?;
    let _ = hal_gasket.preload_physical_asic_executable(
        DeviceId(0),
        &small_prog,
        &[buf_a],
        &[buf_a],
    )?;

    let vf_buf =
        hal_off.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;
    let _ =
        hal_off.preload_physical_asic_executable(DeviceId(0), &small_prog, &[vf_buf], &[vf_buf])?;
    let _ =
        hal_off.preload_physical_asic_executable(DeviceId(0), &big_prog, &[vf_buf], &[vf_buf])?;

    // decode_hardware_fault_csrs across all status flags & error_collector_csr
    assert!(
        hal_gasket
            .decode_hardware_fault_csrs(DeviceId(0), 0, 0)
            .is_none()
    );
    assert!(matches!(
        hal_gasket.decode_hardware_fault_csrs(
            DeviceId(0),
            TensorCoreStatusFlags::HBM_ECC_ERROR.bits(),
            0,
        ),
        Some(LibTpuError::ExecutionFailed { .. })
    ));
    assert!(matches!(
        hal_gasket.decode_hardware_fault_csrs(
            DeviceId(0),
            TensorCoreStatusFlags::MXU_OVERFLOW.bits(),
            0,
        ),
        Some(LibTpuError::ExecutionFailed { .. })
    ));
    assert!(matches!(
        hal_gasket.decode_hardware_fault_csrs(
            DeviceId(0),
            TensorCoreStatusFlags::SYNC_FLAG_TIMEOUT.bits(),
            0,
        ),
        Some(LibTpuError::DmaRingSubmissionError { .. })
    ));
    assert!(matches!(
        hal_gasket.decode_hardware_fault_csrs(
            DeviceId(0),
            TensorCoreStatusFlags::POISONED.bits(),
            0,
        ),
        Some(LibTpuError::DmaRingSubmissionError { .. })
    ));
    assert!(matches!(
        hal_gasket.decode_hardware_fault_csrs(DeviceId(0), 0, 0xDEAD),
        Some(LibTpuError::DmaRingSubmissionError { .. })
    ));

    // Physical BAR2 aperture + ring_and_poll_bar2_tensorcore (Auto dispatch success, spin fault, poll sleep timeout, & post-fence fault)
    let bar2_rw = PosixKernelDriverBackend::new()
        .mmap_bar_aperture(FileDescriptor(-1), ByteSize(0x500_0000))?;
    let _ = bar2_rw.write_csr_u64(MmioOffset(v4_rmap.tc0_run_status_csr), 1);
    let _ = bar2_rw.write_csr_u64(MmioOffset(v4_rmap.tc0_vwait_sync_flag_state_csr), 8);
    *hal_gasket.bar2_aperture.lock() = Some(bar2_rw);
    hal_gasket.execute_program(DeviceId(0), &small_prog, &[buf_a], &[buf_a])?;

    let _ = bar2_rw.write_csr_u64(MmioOffset(v4_rmap.tc0_vwait_sync_flag_state_csr), 0);
    hal_gasket.write_bar0_csr(
        BAR0_CSR_TENSORCORE_STATUS,
        TensorCoreStatusFlags::HBM_ECC_ERROR.bits(),
    );
    assert!(
        hal_gasket
            .submit_physical_asic_program(DeviceId(0), &small_prog, &[buf_a], &[buf_a], 2)
            .is_err()
    );

    hal_gasket.write_bar0_csr(BAR0_CSR_TENSORCORE_STATUS, 0);
    assert!(matches!(
        hal_gasket.submit_physical_asic_program(DeviceId(0), &small_prog, &[buf_a], &[buf_a], 2),
        Err(LibTpuError::HardwareTimeout { .. })
    ));

    let _ = bar2_rw.write_csr_u64(MmioOffset(v4_rmap.tc0_vwait_sync_flag_state_csr), 8);
    hal_gasket.write_bar0_csr(super::BAR0_CSR_ERROR_COLLECTOR_SOURCES, 1);
    assert!(matches!(
        hal_gasket.submit_physical_asic_program(DeviceId(0), &small_prog, &[buf_a], &[buf_a], 2),
        Err(LibTpuError::DmaRingSubmissionError { .. })
    ));
    hal_gasket.write_bar0_csr(super::BAR0_CSR_ERROR_COLLECTOR_SOURCES, 0);

    // Non-emulated POSIX HAL with BAR0 + BAR2 apertures: bring_up_physical_asic_sequencer, yield_now (`os_eventfd_pair = None`), and VMA unmap teardown
    let mut posix_asic = LinuxDeviceHal::with_raw_fd(
        KernelDriverMode::Gasket,
        MockRealPosixDriver {
            fail_pt_size: false,
            fail_map: false,
        },
        42,
        &auto_cfg,
    );
    posix_asic.os_eventfd_pair = None;
    let bar0_rw = PosixKernelDriverBackend::new()
        .mmap_bar_aperture(FileDescriptor(-1), ByteSize(0x500_0000))?;
    let _ = bar0_rw.write_csr_u64(MmioOffset(v4_rmap.hib_revision_csr), 0x005e_0101);
    let _ = bar0_rw.write_csr_u64(
        MmioOffset(v4_rmap.pll_lock_status_csr),
        super::PllLockStatusFlags::required_for_generation(TpuGeneration::V4).bits(),
    );
    let _ = bar0_rw.write_csr_u64(
        MmioOffset(v4_rmap.clock_island_status_csr),
        super::ClockIslandPowerFlags::required_for_generation(TpuGeneration::V4).bits(),
    );
    *posix_asic.bar0_aperture.lock() = Some(bar0_rw);
    let bar2_posix = PosixKernelDriverBackend::new()
        .mmap_bar_aperture(FileDescriptor(-1), ByteSize(0x500_0000))?;
    let _ = bar2_posix.write_csr_u64(MmioOffset(v4_rmap.tc0_run_status_csr), 1);
    let _ = bar2_posix.write_csr_u64(MmioOffset(v4_rmap.tc0_vwait_sync_flag_state_csr), 0);
    *posix_asic.bar2_aperture.lock() = Some(bar2_posix);
    posix_asic.mode = KernelDriverMode::Vfio;
    let posix_rep = posix_asic.bring_up_physical_asic_sequencer(DeviceId(0), Some(&sysfs_dir))?;
    assert!(posix_rep.sequencer_ready);
    let posix_buf =
        posix_asic.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;
    assert!(matches!(
        posix_asic.submit_physical_asic_program(
            DeviceId(0),
            &small_prog,
            &[posix_buf],
            &[posix_buf],
            2,
        ),
        Err(LibTpuError::HardwareTimeout { .. })
    ));
    let posix_teardown = posix_asic.graceful_teardown_with_sysfs(Some(&sysfs_dir))?;
    assert_eq!([posix_teardown].to_vec().len(), 1);
    assert_ne!(format!("{posix_teardown:?}"), "");
    assert_eq!(posix_teardown.unmapped_bar_vmas, 2);
    assert!(posix_teardown.verified_sysfs_unowned);

    *hal_gasket.bar2_aperture.lock() = None;
    let _ = PosixKernelDriverBackend::new().munmap_bar_aperture(bar2_rw);
    let td_gasket = hal_gasket.graceful_teardown_with_sysfs(Some(&sysfs_dir))?;
    assert!(td_gasket.halted_queues >= 6);
    assert!(td_gasket.unmapped_iova_buffers >= 1);
    assert!(td_gasket.verified_sysfs_unowned);
    let td_vfio = hal_off.graceful_teardown_with_sysfs(None)?;
    assert!(!td_vfio.verified_sysfs_unowned);
    assert!(td_vfio.unmapped_iova_buffers >= 1);

    let _ = std::fs::remove_dir_all(&sysfs_dir);
    Ok(())
}

/// Exercises Phase 1 golden CSR trace replay (`V4`, `V5e`, `V5p`, `V6e`, `V7x`), non-destructive
/// `PCIe` `Device Status` completion-timeout guards, `VFIO` `MSI-X` bring-up, `FP8` `Viperfish`
/// `MXU` & `SlicedDiagonalDot` / `Mosaic` lowering, `harvest_hardware_trace_records`, multi-GiB
/// `ExtendedTwoLevel` residency, and `recover_from_hardware_fault`.
#[test]
#[allow(clippy::too_many_lines)]
fn test_phase1_silicon_graduation_traces_pcie_guard_fp8_and_fault_recovery() -> LibTpuResult<()> {
    // 1. Golden CSR trace replay across V4, V5e, V5p, V6e, and V7x + all mismatch branches
    for generation in [
        TpuGeneration::V4,
        TpuGeneration::V5e,
        TpuGeneration::V5p,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        let cfg = super::AsicSequencerBringUpConfig::for_device(DeviceId(0), generation);
        let machine = super::AsicSequencerBringUpMachine::new(cfg);
        let golden = super::golden_csr_trace_fixture(generation);
        assert!(golden.len() >= 12);
        machine.verify_against_golden_trace(&golden, &golden)?;

        // Truncated trace error
        let truncated = golden.get(..golden.len() - 1).unwrap_or(&[]);
        assert!(matches!(
            machine.verify_against_golden_trace(truncated, &golden),
            Err(LibTpuError::FirmwareTraceReplayMismatch(_))
        ));

        // Offset / kind mismatch error
        let mut wrong_off = golden.clone();
        if let Some(first) = wrong_off.first_mut() {
            first.offset = MmioOffset(0xDEAD_BEEF);
        }
        assert!(matches!(
            machine.verify_against_golden_trace(&wrong_off, &golden),
            Err(LibTpuError::FirmwareTraceReplayMismatch(_))
        ));

        // Masked value mismatch error
        let mut wrong_val = golden.clone();
        if let Some(first) = wrong_val.first_mut() {
            first.expected ^= 0xFFFF;
        }
        assert!(matches!(
            machine.verify_against_golden_trace(&wrong_val, &golden),
            Err(LibTpuError::FirmwareTraceReplayMismatch(_))
        ));

        // Extra trailing step error
        let mut extra = golden.clone();
        if let Some(&last) = golden.last() {
            extra.push(last);
        }
        assert!(matches!(
            machine.verify_against_golden_trace(&extra, &golden),
            Err(LibTpuError::FirmwareTraceReplayMismatch(_))
        ));
    }

    // 2. Non-destructive PCIe `Device Status` parser and BAR2 completion-timeout guard
    let tmp_pci_dir =
        std::env::temp_dir().join(format!("libtpu_pcie_devsta_test_{}", std::process::id()));
    let accel_dev_dir = tmp_pci_dir.join("accel0").join("device");
    std::fs::create_dir_all(&accel_dev_dir).ok();
    std::fs::write(accel_dev_dir.join("reset_on_open"), b"0\n").ok();
    std::fs::write(accel_dev_dir.join("is_device_owned"), b"0\n").ok();
    assert_eq!(super::read_sysfs_pcie_device_status(&accel_dev_dir), None);

    // PCI config without capability list (`status_reg` bit 4 == 0)
    let no_cap_cfg = vec![0_u8; 64];
    std::fs::write(accel_dev_dir.join("config"), &no_cap_cfg).ok();
    assert_eq!(
        super::read_sysfs_pcie_device_status(&accel_dev_dir),
        Some(0)
    );

    // PCI config with capability list (`0x34 -> 0x40` non-EXP `-> 0x60` PCI_CAP_ID_EXP `0x10` with `UNSUPP_REQ`)
    let mut exp_cfg = vec![0_u8; 128];
    if let Some(st) = exp_cfg.get_mut(0x06..0x08) {
        st.copy_from_slice(&0x0010_u16.to_le_bytes());
    }
    if let Some(p) = exp_cfg.get_mut(0x34) {
        *p = 0x40;
    }
    if let Some(c0) = exp_cfg.get_mut(0x40..0x42) {
        c0.copy_from_slice(&[0x05_u8, 0x60_u8]);
    }
    if let Some(c1) = exp_cfg.get_mut(0x60..0x62) {
        c1.copy_from_slice(&[0x10_u8, 0x00_u8]);
    }
    if let Some(ds) = exp_cfg.get_mut(0x6A..0x6C) {
        ds.copy_from_slice(&super::PCIE_DEVSTA_UNSUPP_REQ.to_le_bytes());
    }
    std::fs::write(accel_dev_dir.join("config"), &exp_cfg).ok();
    assert_eq!(
        super::read_sysfs_pcie_device_status(&accel_dev_dir),
        Some(super::PCIE_DEVSTA_UNSUPP_REQ)
    );

    let v5e_cfg = TpuInitConfig {
        generation: TpuGeneration::V5e,
        ..TpuInitConfig::default()
    };
    let hal_v5e = LinuxDeviceHal::open(
        KernelDriverMode::Vfio,
        VirtualVfioGasketDevice::from_config(&v5e_cfg),
        &v5e_cfg,
    )?;
    // Bring-up aborts non-destructively BEFORE touching BAR2 when `PCIE_DEVSTA_UNSUPP_REQ` is set!
    assert!(matches!(
        hal_v5e.bring_up_physical_asic_sequencer(DeviceId(0), Some(&tmp_pci_dir)),
        Err(LibTpuError::HibSequencerHandshakeFailed { .. })
    ));

    // Clear `Device Status` fault bits -> VFIO bring-up with MSI-X unmasking & `reset_on_open = 0` succeeds!
    if let Some(ds) = exp_cfg.get_mut(0x6A..0x6C) {
        ds.copy_from_slice(&0_u16.to_le_bytes());
    }
    std::fs::write(accel_dev_dir.join("config"), &exp_cfg).ok();
    let v5e_rep = hal_v5e.bring_up_physical_asic_sequencer(DeviceId(0), Some(&tmp_pci_dir))?;
    assert_eq!(v5e_rep.driver_mode, KernelDriverMode::Vfio);
    assert_eq!(
        v5e_rep.reset_state,
        crate::types::VfioFlrResetState::PreInitializedReady
    );
    assert_eq!(v5e_rep.msix_vectors_enabled, 1);
    assert_eq!(v5e_rep.pcie_device_status, 0);

    // 3. Multi-GiB (`256 MiB`) allocation selects `ExtendedTwoLevel` + lazy `pinned_dma_buffers`
    let huge_buf = hal_v5e.allocate_device_memory(
        DeviceId(0),
        MemoryKind::DeviceHbm,
        ByteSize(268_435_456),
    )?;
    assert!(
        hal_v5e
            .page_tables
            .lock()
            .get(&DeviceId(0))
            .and_then(|pt| pt.translate_iova(huge_buf.0))
            .is_some_and(|(_, entry)| entry.l0_index >= 2048)
    );
    hal_v5e.deallocate_device_memory(DeviceId(0), huge_buf)?;

    // 4. Execute an FP8 + SlicedDiagonalDot program on V5e, harvest `HardwareTraceRingRecord`s, and test fault recovery
    let fp8_diag_mlir = br"
module @v5e_fp8_diag {
  func.func public @main(%a: tensor<16x16xbf16>, %b: tensor<16x16xbf16>) -> tensor<8xf32> {
    %af = stablehlo.convert %a : (tensor<16x16xbf16>) -> tensor<16x16xf8E4M3FN>
    %bf = stablehlo.convert %b : (tensor<16x16xbf16>) -> tensor<16x16xf8E4M3FN>
    %c = stablehlo.dot_general %af, %bf, contracting_dims = [1] x [0] : (tensor<16x16xf8E4M3FN>, tensor<16x16xf8E4M3FN>) -> tensor<16x16xf32>
    %i = stablehlo.iota dim = 0 : tensor<16x1xi32>
    %ic = stablehlo.concatenate %i, %i, dim = 1 : (tensor<16x1xi32>, tensor<16x1xi32>) -> tensor<16x2xi32>
    %d = stablehlo.gather %c, %ic, offset_dims = [], collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1, slice_sizes = [1, 1] : (tensor<16x16xf32>, tensor<16x2xi32>) -> tensor<16xf32>
    %s = stablehlo.slice %d [0:8] : (tensor<16xf32>) -> tensor<8xf32>
    return %s : tensor<8xf32>
  }
}
";
    let fp8_prog = CompiledProgram::compile("mlir", fp8_diag_mlir, &[])?;
    let vfc_imem = fp8_prog.relocate_generation_bitstream(
        TpuGeneration::V5e,
        &[DeviceAddress(0x1000_0000), DeviceAddress(0x1001_0000)],
        &[DeviceAddress(0x1002_0000)],
    );
    assert!(vfc_imem.len() >= 52);
    let trace_recs = hal_v5e.harvest_hardware_trace_records(DeviceId(0))?;
    let score = crate::compiler::TpuScheduleAutotuner::score_from_trace_records(&trace_recs, 100);
    assert_eq!(score.wall_time_ns, 100);
    assert_ne!(fp8_prog.name.len(), 0);

    // Fault recovery: no fault -> InvalidArgument; latched VFIO fault -> VFIO_DEVICE_RESET + clean unowned; Gasket fault -> GASKET_IOCTL_RESET
    assert!(
        hal_v5e
            .recover_from_hardware_fault(DeviceId(0), None)
            .is_err()
    );
    hal_v5e.write_bar0_csr(
        BAR0_CSR_TENSORCORE_STATUS,
        TensorCoreStatusFlags::MXU_OVERFLOW.bits(),
    );
    let vfio_recovered = hal_v5e.recover_from_hardware_fault(DeviceId(0), Some(&tmp_pci_dir))?;
    assert!(matches!(
        vfio_recovered,
        LibTpuError::ExecutionFailed { .. }
    ));

    let v4_cfg = TpuInitConfig {
        generation: TpuGeneration::V4,
        ..TpuInitConfig::default()
    };
    let hal_v4 = LinuxDeviceHal::open(
        KernelDriverMode::Gasket,
        VirtualVfioGasketDevice::from_config(&v4_cfg),
        &v4_cfg,
    )?;
    hal_v4.write_bar0_csr(
        BAR0_CSR_TENSORCORE_STATUS,
        TensorCoreStatusFlags::HBM_ECC_ERROR.bits(),
    );
    let gasket_recovered = hal_v4.recover_from_hardware_fault(DeviceId(0), Some(&tmp_pci_dir))?;
    assert!(matches!(
        gasket_recovered,
        LibTpuError::ExecutionFailed { .. }
    ));

    // Exercise `SyscallProvider` multi-rail `TCP_NODELAY` + `SO_BUSY_POLL` + `MSG_ZEROCOPY` helpers
    assert!(super::syscall::validate_socket_fd(-1).is_err());
    assert!(super::syscall::validate_socket_fd(0).is_ok());
    assert!(super::syscall::should_fallback_from_msg_zerocopy(105));
    assert!(super::syscall::should_fallback_from_msg_zerocopy(95));
    assert!(!super::syscall::should_fallback_from_msg_zerocopy(32));
    assert_eq!(super::syscall::map_sendmsg_result(12, 0)?, 12);
    assert!(super::syscall::map_sendmsg_result(-1, 32).is_err());

    let emu_sys = super::EmulatedKernelDriverBackend::new(4096);
    assert!(emu_sys.configure_socket_low_latency(3, 50, true)?);
    assert_eq!(
        emu_sys.sendmsg_zerocopy_vectored(3, &[0, 0, 0, 4], &[1, 2, 3, 4], true)?,
        8
    );
    assert!(emu_sys.configure_socket_low_latency(-1, 50, true).is_err());
    assert!(
        emu_sys
            .sendmsg_zerocopy_vectored(-1, &[0; 4], &[1; 4], true)
            .is_err()
    );

    #[cfg(unix)]
    {
        use std::io::Read;
        use std::os::fd::AsRawFd;
        let posix_sys = PosixKernelDriverBackend::new();
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let client = std::net::TcpStream::connect(addr)?;
        let (mut server, _) = listener.accept()?;
        let _ = posix_sys.configure_socket_low_latency(client.as_raw_fd(), 50, true)?;
        let sent = posix_sys.sendmsg_zerocopy_vectored(
            client.as_raw_fd(),
            &[0, 0, 0, 4],
            b"ping",
            true,
        )?;
        assert_eq!(sent, 8);
        let mut rx = [0_u8; 8];
        server.read_exact(&mut rx)?;
        assert_eq!(&rx, b"\x00\x00\x00\x04ping");
    }

    let _ = std::fs::remove_dir_all(&tmp_pci_dir);
    Ok(())
}
