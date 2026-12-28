//! Unit tests for `AMX` tile lifecycle, `PCIe` ACS distance classification, and MMIO transports.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::hal::{PCI_ACS_CTRL_REQ_REDIRECT, PCI_EXT_CAP_ID_ACS};

#[test]
fn test_amx_tile_lifecycle_port_and_grant_branches() {
    let full_mask = XfeatureTilePermissionFlags::AMX_FULL.bits();
    assert_eq!(
        evaluate_amx_xtiledata_grant(true, 0, full_mask, 0),
        Ok(XfeatureTilePermissionFlags::AMX_FULL)
    );
    assert!(matches!(
        evaluate_amx_xtiledata_grant(false, 0, full_mask, 0),
        Err(LibTpuError::AmxTileConfigurationError(_))
    ));
    assert!(matches!(
        evaluate_amx_xtiledata_grant(true, -1, 0, POSIX_ERRNO_EPERM),
        Err(LibTpuError::AmxTileConfigurationError(_))
    ));
    assert!(matches!(
        evaluate_amx_xtiledata_grant(true, 0, XfeatureTilePermissionFlags::XTILECFG.bits(), 0),
        Err(LibTpuError::AmxTileConfigurationError(_))
    ));

    let first = HostAmxTileLifecycle::process_amx_bf16_ready();
    let second = HostAmxTileLifecycle::process_amx_bf16_ready();
    assert_eq!(first, second);
    let _ = HostAmxTileLifecycle.request_xtiledata_permission();

    let granted_cache = AtomicI32::new(0);
    assert!(HostAmxTileLifecycle::resolve_cached_amx_bf16_ready(
        &granted_cache,
        true,
        || (0, XfeatureTilePermissionFlags::AMX_FULL.bits(), 0),
    ));
    assert!(HostAmxTileLifecycle::resolve_cached_amx_bf16_ready(
        &granted_cache,
        true,
        || (-1, 0, POSIX_ERRNO_EPERM),
    ));
    let denied_cache = AtomicI32::new(0);
    assert!(!HostAmxTileLifecycle::resolve_cached_amx_bf16_ready(
        &denied_cache,
        false,
        || (0, XfeatureTilePermissionFlags::AMX_FULL.bits(), 0),
    ));
    assert!(!HostAmxTileLifecycle::resolve_cached_amx_bf16_ready(
        &denied_cache,
        false,
        || (0, XfeatureTilePermissionFlags::AMX_FULL.bits(), 0),
    ));
    let _ = request_xtiledata_permission_with(
        true,
        emulator::simd_microkernels::invoke_os_amx_xtiledata_arch_prctl,
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_pci_acs_distance_classifier_and_dmabuf_io_uring_syscall_defaults() -> LibTpuResult<()> {
    let tmp = std::env::temp_dir().join(format!("libtpu_p2p_sysfs_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let devs = tmp.join("bus").join("pci").join("devices");
    let nvme_dir = devs.join(if cfg!(windows) {
        "0000-81-00.0"
    } else {
        "0000:81:00.0"
    });
    let tpu_dir = devs.join(if cfg!(windows) {
        "0000-82-00.0"
    } else {
        "0000:82:00.0"
    });
    std::fs::create_dir_all(&nvme_dir).map_err(|e| LibTpuError::HardwareIoError {
        operation: "mkdir",
        errno: 1,
        message: e.to_string(),
    })?;
    std::fs::create_dir_all(&tpu_dir).map_err(|e| LibTpuError::HardwareIoError {
        operation: "mkdir",
        errno: 1,
        message: e.to_string(),
    })?;

    // Missing BDF (either peer or TPU) -> CrossSocketHostBounceRequired
    assert_eq!(
        classify_sysfs_pci_p2p_distance(&tmp, "0000:ff:00.0", "0000:82:00.0"),
        PcieP2pDistanceClass::CrossSocketHostBounceRequired
    );
    assert_eq!(
        classify_sysfs_pci_p2p_distance(&tmp, "0000:81:00.0", "0000:ff:00.0"),
        PcieP2pDistanceClass::CrossSocketHostBounceRequired
    );
    // Unspecified (-1) NUMA without switch -> CrossSocketHostBounceRequired
    assert_eq!(
        classify_sysfs_pci_p2p_distance(&tmp, "0000:81:00.0", "0000:82:00.0"),
        PcieP2pDistanceClass::CrossSocketHostBounceRequired
    );
    // Peer NUMA >= 0 while TPU NUMA < 0 + whitespace-only parent_switch -> CrossSocketHostBounceRequired
    let _ = std::fs::write(nvme_dir.join("numa_node"), "0\n");
    let _ = std::fs::write(tpu_dir.join("numa_node"), "-1\n");
    let _ = std::fs::write(nvme_dir.join("parent_switch"), "   \n");
    assert_eq!(
        classify_sysfs_pci_p2p_distance(&tmp, "0000:81:00.0", "0000:82:00.0"),
        PcieP2pDistanceClass::CrossSocketHostBounceRequired
    );
    // Cross-NUMA -> CrossSocketHostBounceRequired
    let _ = std::fs::write(tpu_dir.join("numa_node"), "1\n");
    assert_eq!(
        classify_sysfs_pci_p2p_distance(&tmp, "0000:81:00.0", "0000:82:00.0"),
        PcieP2pDistanceClass::CrossSocketHostBounceRequired
    );
    // Same NUMA root complex with distinct parent_switch tags -> SameRootComplexPeer
    let _ = std::fs::write(tpu_dir.join("numa_node"), "0\n");
    let _ = std::fs::write(nvme_dir.join("parent_switch"), "0000:80:01.0\n");
    let _ = std::fs::write(tpu_dir.join("parent_switch"), "0000:80:02.0\n");
    assert_eq!(
        classify_sysfs_pci_p2p_distance(&tmp, "0000:81:00.0", "0000:82:00.0"),
        PcieP2pDistanceClass::SameRootComplexPeer
    );
    // Shared parent_switch with cleared ACS -> SamePciSwitchAcsCleared
    let _ = std::fs::write(nvme_dir.join("parent_switch"), "0000:80:01.0\n");
    let _ = std::fs::write(tpu_dir.join("parent_switch"), "0000:80:01.0\n");
    let mut cfg_clear = vec![0_u8; 0x140];
    // Capability 0 at 0x100: vendor cap 0x0001 -> next 0x120; Capability 1 at 0x120: ACS 0x000D with ctrl=0
    let hdr0 = 0x0001_u32 | (0x120_u32 << 20);
    if let Some(s) = cfg_clear.get_mut(0x100..0x104) {
        s.copy_from_slice(&hdr0.to_le_bytes());
    }
    if let Some(s) = cfg_clear.get_mut(0x120..0x124) {
        s.copy_from_slice(&u32::from(PCI_EXT_CAP_ID_ACS).to_le_bytes());
    }
    let _ = std::fs::write(tpu_dir.join("config"), &cfg_clear);
    assert_eq!(
        classify_sysfs_pci_p2p_distance(&tmp, "0000:81:00.0", "0000:82:00.0"),
        PcieP2pDistanceClass::SamePciSwitchAcsCleared
    );
    // ACS Request Redirect set -> CrossSocketHostBounceRequired
    let mut cfg_acs = cfg_clear;
    if let Some(s) = cfg_acs.get_mut(0x126..0x128) {
        s.copy_from_slice(&PCI_ACS_CTRL_REQ_REDIRECT.to_le_bytes());
    }
    let _ = std::fs::write(tpu_dir.join("config"), &cfg_acs);
    assert_eq!(
        classify_sysfs_pci_p2p_distance(&tmp, "0000:81:00.0", "0000:82:00.0"),
        PcieP2pDistanceClass::CrossSocketHostBounceRequired
    );
    assert!(!pcie_config_has_acs_p2p_redirect(&[0_u8; 0x104]));
    assert!(!pcie_config_has_acs_p2p_redirect(&[0_u8; 0x108]));
    assert!(!pcie_config_has_acs_p2p_redirect(&[0xFF_u8; 0x108]));
    let mut cfg_self_loop = vec![0_u8; 0x110];
    let self_loop_hdr = 0x0001_u32 | (0x100_u32 << 20);
    if let Some(s) = cfg_self_loop.get_mut(0x100..0x104) {
        s.copy_from_slice(&self_loop_hdr.to_le_bytes());
    }
    assert!(!pcie_config_has_acs_p2p_redirect(&cfg_self_loop));
    let mut cfg_max_hops = vec![0_u8; 0x100 + 50 * 8];
    for hop in 0..50_usize {
        let cur_off = 0x100 + hop * 8;
        let next_off = u32::try_from(cur_off + 8).unwrap_or(0);
        let hop_hdr = 0x0001_u32 | (next_off << 20);
        if let Some(s) = cfg_max_hops.get_mut(cur_off..cur_off + 4) {
            s.copy_from_slice(&hop_hdr.to_le_bytes());
        }
    }
    assert!(!pcie_config_has_acs_p2p_redirect(&cfg_max_hops));

    // Default SyscallProvider trait methods via MockKernelSyscalls
    let mock = MockKernelSyscalls::new(65_536);
    assert_eq!(
        mock.probe_sysfs_pci_p2p_topology(&tmp, "0000:81:00.0", "0000:82:00.0"),
        PcieP2pDistanceClass::CrossSocketHostBounceRequired
    );
    let exported = mock.export_vfio_bar2_dmabuf(10, Bar2PinnedApertureOffset(0), ByteSize(4096))?;
    assert!(exported.as_raw_fd() >= 0);
    mock.attach_gasket_bar2_dmabuf(10, exported, DeviceAddress(0x1000))?;
    assert!(
        mock.register_io_uring_fixed_buffer(IoUringFixedBufferSlot(0), 0, 4096)
            .is_err()
    );
    assert!(
        mock.register_io_uring_fixed_buffer(IoUringFixedBufferSlot(0), 0x2000_0000, 0)
            .is_err()
    );
    mock.register_io_uring_fixed_buffer(IoUringFixedBufferSlot(0), 0x2000_0000, 4096)?;
    let (read_event_fd, signal_event_fd) = PosixKernelDriverBackend::new().create_eventfd_pair()?;
    PosixKernelDriverBackend::new().signal_eventfd(signal_event_fd, 3)?;
    assert_eq!(mock.wait_for_interrupt_eventfd(read_event_fd, 100)?, 3);
    PosixKernelDriverBackend::new().close_eventfd_pair(read_event_fd, signal_event_fd)?;

    let ckpt = tmp.join("tensor.safetensors");
    let _ = std::fs::write(&ckpt, vec![0xAB_u8; 8192]);
    let mut read_buf = [0_u8; 4096];
    let n = mock.io_uring_read_fixed_direct(
        &ckpt,
        IoUringFixedBufferSlot(0),
        NvmeDirectBlockOffset(4096),
        &mut read_buf,
    )?;
    assert_eq!(n, 4096);
    assert_eq!(read_buf.first().copied(), Some(0xAB));
    let mut eof_buf = [0_u8; 8192];
    let short_n = mock.io_uring_read_fixed_direct(
        &ckpt,
        IoUringFixedBufferSlot(0),
        NvmeDirectBlockOffset(4096),
        &mut eof_buf,
    )?;
    assert_eq!(short_n, 4096);
    assert!(matches!(
        mock.io_uring_read_fixed_direct(
            &ckpt,
            IoUringFixedBufferSlot(0),
            NvmeDirectBlockOffset(0x8000_0000_0000_0000),
            &mut read_buf,
        ),
        Err(LibTpuError::P2pDmaBufTransferError(_))
    ));
    assert!(matches!(
        mock.io_uring_read_fixed_direct(
            &tmp,
            IoUringFixedBufferSlot(0),
            NvmeDirectBlockOffset(0),
            &mut read_buf,
        ),
        Err(LibTpuError::P2pDmaBufTransferError(_))
    ));
    assert!(
        mock.io_uring_read_fixed_direct(
            &tmp.join("missing.bin"),
            IoUringFixedBufferSlot(0),
            NvmeDirectBlockOffset(0),
            &mut read_buf,
        )
        .is_err()
    );
    let _ = std::fs::remove_dir_all(&tmp);
    assert_eq!(
        resolve_io_uring_poll_mode_with_probe(
            crate::types::IoUringPollMode::NvmeIoPoll,
            true,
            true
        ),
        crate::types::IoUringPollMode::NvmeIoPoll
    );
    assert_eq!(
        resolve_io_uring_poll_mode_with_probe(
            crate::types::IoUringPollMode::NvmeIoPoll,
            false,
            true
        ),
        crate::types::IoUringPollMode::KernelSqPoll
    );
    assert_eq!(
        resolve_io_uring_poll_mode_with_probe(
            crate::types::IoUringPollMode::NvmeIoPoll,
            false,
            false
        ),
        crate::types::IoUringPollMode::InterruptDriven
    );
    assert_eq!(
        resolve_io_uring_poll_mode_with_probe(
            crate::types::IoUringPollMode::KernelSqPoll,
            false,
            true
        ),
        crate::types::IoUringPollMode::KernelSqPoll
    );
    assert_eq!(
        resolve_io_uring_poll_mode_with_probe(
            crate::types::IoUringPollMode::KernelSqPoll,
            false,
            false
        ),
        crate::types::IoUringPollMode::InterruptDriven
    );
    assert_eq!(
        resolve_io_uring_poll_mode_with_probe(
            crate::types::IoUringPollMode::InterruptDriven,
            true,
            true
        ),
        crate::types::IoUringPollMode::InterruptDriven
    );
    assert_eq!(
        mock.negotiate_io_uring_poll_mode(
            crate::types::IoUringPollMode::NvmeIoPoll,
            crate::types::IoUringQueueDepth(64),
        )?,
        crate::types::IoUringPollMode::NvmeIoPoll
    );
    assert!(
        mock.negotiate_io_uring_poll_mode(
            crate::types::IoUringPollMode::NvmeIoPoll,
            crate::types::IoUringQueueDepth(0),
        )
        .is_err()
    );
    let posix = PosixKernelDriverBackend::new();
    let negotiated = posix.negotiate_io_uring_poll_mode(
        crate::types::IoUringPollMode::NvmeIoPoll,
        crate::types::IoUringQueueDepth(64),
    )?;
    assert!(matches!(
        negotiated,
        crate::types::IoUringPollMode::NvmeIoPoll | crate::types::IoUringPollMode::InterruptDriven
    ));
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_physical_and_golden_trace_replay_mmio_transports() -> LibTpuResult<()> {
    // 1. Default SyscallProvider trait methods via EmulatedKernelDriverBackend (`mock_sys`)
    let mock_sys = EmulatedKernelDriverBackend::default();
    assert_eq!(mock_sys.ioctl_int(1, 0x3B65, 2)?, 0);
    assert!(mock_sys.ioctl_int(-1, 0x3B65, 2).is_err());
    let mut pread_buf = [0xAA_u8; 4];
    assert_eq!(mock_sys.pread_device(1, &mut pread_buf, 0)?, 4);
    assert_eq!(pread_buf, [0, 0, 0, 0]);
    assert_eq!(mock_sys.pwrite_device(1, &[1, 2, 3, 4], 0)?, 4);
    assert!(
        mock_sys
            .mmap_device_region(FileDescriptor(-1), 2, ByteSize(0), 0)
            .is_err()
    );
    let def_ap = mock_sys.mmap_device_region(FileDescriptor(-1), 2, ByteSize(4096), 0)?;
    assert_eq!(def_ap.bar_index, 2);
    mock_sys.munmap_device_region(def_ap)?;
    let def_ev = mock_sys.create_nonblocking_eventfd()?;
    assert!(def_ev.0 >= 0);
    let _ = PosixKernelDriverBackend::new().close_device(def_ev.0);
    assert!(validate_created_eventfd(EventFdHandle(-1)).is_err());
    assert_eq!(
        validate_created_eventfd(EventFdHandle(7))?,
        EventFdHandle(7)
    );

    // 2. PosixKernelDriverBackend implementations of ioctl_int, pread_device, pwrite_device, mmap_device_region
    let posix = PosixKernelDriverBackend::new();
    let (pipe_r, pipe_w) = posix.create_eventfd_pair()?;
    #[cfg(unix)]
    assert_eq!(posix.ioctl_int(pipe_r.0, POSIX_FIOCLEX_IOCTL, 0)?, 0);
    #[cfg(not(unix))]
    assert!(posix.ioctl_int(pipe_r.0, POSIX_FIOCLEX_IOCTL, 0).is_err());
    assert!(posix.ioctl_int(-1, POSIX_FIOCLEX_IOCTL, 0).is_err());
    posix.close_eventfd_pair(pipe_r, pipe_w)?;

    assert!(posix.pread_device(-1, &mut pread_buf, u64::MAX).is_err());
    assert!(posix.pread_device(-1, &mut pread_buf, 0).is_err());
    assert!(posix.pwrite_device(-1, &[1, 2], u64::MAX).is_err());
    assert!(posix.pwrite_device(-1, &[1, 2], 0).is_err());

    let tmp_rw = std::env::temp_dir().join(format!(
        "ltpu_posix_pread_pwrite_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    std::fs::write(&tmp_rw, [0_u8; 16]).map_err(|e| LibTpuError::HardwareIoError {
        operation: "write",
        errno: 5,
        message: e.to_string(),
    })?;
    let tmp_rw_str = tmp_rw.to_string_lossy().into_owned();
    #[cfg(unix)]
    {
        let rw_fd = posix.open_device(&tmp_rw_str)?;
        assert_eq!(posix.pwrite_device(rw_fd, &[0xDE, 0xAD, 0xBE, 0xEF], 4)?, 4);
        assert_eq!(posix.pread_device(rw_fd, &mut pread_buf, 4)?, 4);
        assert_eq!(pread_buf, [0xDE, 0xAD, 0xBE, 0xEF]);
        posix.close_device(rw_fd)?;
    }
    #[cfg(not(unix))]
    assert!(posix.open_device(&tmp_rw_str).is_err());
    let _ = std::fs::remove_file(&tmp_rw);

    assert!(
        posix
            .mmap_device_region(FileDescriptor(-1), 4, ByteSize(0), 0)
            .is_err()
    );
    let bar4_ap = posix.mmap_device_region(FileDescriptor(-1), 4, ByteSize(4096), 0)?;
    assert_eq!(bar4_ap.bar_index, 4);

    let mut bar0_ap = posix.mmap_bar_aperture(FileDescriptor(-1), ByteSize(4096))?;
    bar0_ap.bar_index = 0;
    let mut bar2_ap = posix.mmap_bar_aperture(FileDescriptor(-1), ByteSize(8192))?;
    bar2_ap.bar_index = 2;

    let phys = PhysicalMmioTransport::new(Some(bar0_ap), Some(bar2_ap), None);
    let phys_with_bar4 = PhysicalMmioTransport::new(Some(bar0_ap), Some(bar2_ap), Some(bar4_ap));
    assert_eq!(phys.bar_aperture_size(0), Some(ByteSize(4096)));
    assert_eq!(phys.bar_aperture_size(2), Some(ByteSize(8192)));
    assert_eq!(phys.bar_aperture_size(4), None);
    assert_eq!(phys_with_bar4.bar_aperture_size(4), Some(ByteSize(4096)));
    assert_eq!(phys.bar_aperture_size(99), None);

    phys.write_gcsr_u32(0, MmioOffset(0x100), 0xDEAD_BEEF)?;
    assert_eq!(phys.read_gcsr_u32(0, MmioOffset(0x100))?, 0xDEAD_BEEF);

    phys.write_gcsr_u64(2, MmioOffset(0x200), 0x0123_4567_89AB_CDEF)?;
    assert_eq!(
        phys.read_gcsr_u64(2, MmioOffset(0x200))?,
        0x0123_4567_89AB_CDEF
    );

    phys.write_doorbell_u64(2, MmioOffset(0x208), 0x55AA_55AA_0000_0001)?;
    assert_eq!(
        phys.read_completion_status_u64(2, MmioOffset(0x208))?,
        0x55AA_55AA_0000_0001
    );

    // Bounds, alignment, overflow, unmapped BAR, invalid BAR, and read-only enforcement
    assert!(phys.read_gcsr_u32(0, MmioOffset(0x102)).is_err());
    assert!(phys.write_gcsr_u32(0, MmioOffset(0x102), 1).is_err());
    assert!(phys.read_gcsr_u64(0, MmioOffset(0x104)).is_err());
    assert!(phys.write_gcsr_u64(0, MmioOffset(0x104), 1).is_err());
    assert!(phys.read_gcsr_u32(0, MmioOffset(4096)).is_err());
    assert!(phys.write_gcsr_u64(0, MmioOffset(4096), 1).is_err());
    assert!(
        phys.read_gcsr_u64(0, MmioOffset(0xFFFF_FFFF_FFFF_FFF8))
            .is_err()
    );
    assert!(phys.read_gcsr_u32(4, MmioOffset(0)).is_err());
    assert!(phys.write_gcsr_u32(4, MmioOffset(0), 1).is_err());
    assert!(phys.read_gcsr_u64(4, MmioOffset(0)).is_err());
    assert!(phys.write_gcsr_u64(4, MmioOffset(0), 1).is_err());
    assert!(phys.write_doorbell_u64(4, MmioOffset(0), 1).is_err());
    assert!(phys.read_completion_status_u64(4, MmioOffset(0)).is_err());
    assert!(phys.read_gcsr_u32(99, MmioOffset(0)).is_err());

    let mut ro_bar0 = bar0_ap;
    ro_bar0.writable = false;
    let mut ro_bar2 = bar2_ap;
    ro_bar2.writable = false;
    let mut ro_bar4 = bar4_ap;
    ro_bar4.writable = false;
    let ro_phys = PhysicalMmioTransport::new(Some(ro_bar0), Some(ro_bar2), Some(ro_bar4));
    assert!(phys_with_bar4.is_bar_writable(0));
    assert!(phys_with_bar4.is_bar_writable(2));
    assert!(phys_with_bar4.is_bar_writable(4));
    assert!(!phys_with_bar4.is_bar_writable(99));
    assert!(!ro_phys.is_bar_writable(0));
    assert!(!ro_phys.is_bar_writable(2));
    assert!(!ro_phys.is_bar_writable(4));
    assert!(!phys.is_bar_writable(4));
    let replay_empty = GoldenTraceReplayMmioTransport::new(Vec::new());
    assert!(replay_empty.is_bar_writable(0));
    assert!(!replay_empty.is_bar_writable(4));
    assert!(ro_phys.write_gcsr_u32(0, MmioOffset(0), 7).is_err());
    assert!(ro_phys.write_gcsr_u64(0, MmioOffset(0), 7).is_err());

    let mut null_bar0 = bar0_ap;
    null_bar0.base_vaddr = 0;
    let null_phys = PhysicalMmioTransport::new(Some(null_bar0), None, None);
    assert!(null_phys.read_gcsr_u32(0, MmioOffset(0)).is_err());
    assert!(null_phys.read_gcsr_u64(0, MmioOffset(0)).is_err());

    let ovf_phys = PhysicalMmioTransport::new(
        Some(MappedBarAperture {
            bar_index: 0,
            base_vaddr: usize::MAX - 3,
            size: ByteSize(64),
            writable: true,
        }),
        None,
        None,
    );
    assert!(ovf_phys.read_gcsr_u32(0, MmioOffset(8)).is_err());

    let misalign_phys = PhysicalMmioTransport::new(
        Some(MappedBarAperture {
            bar_index: 0,
            base_vaddr: 1,
            size: ByteSize(64),
            writable: true,
        }),
        None,
        None,
    );
    assert!(misalign_phys.read_gcsr_u32(0, MmioOffset(0)).is_err());

    // GoldenTraceReplayMmioTransport from JSONL (with blank line) & proto (with non-MMIO record)
    let jsonl = concat!(
        "\n   \n",
        "{\"seq\":1,\"kind\":\"open\",\"fd_or_bar\":3,\"offset_or_cmd\":2,\"value_or_size\":1}\n",
        "{\"seq\":2,\"kind\":\"mmio_read\",\"fd_or_bar\":0,\"offset_or_cmd\":16,\"value_or_size\":305419896}\n",
        "{\"seq\":3,\"kind\":\"mmio_write\",\"fd_or_bar\":0,\"offset_or_cmd\":24,\"value_or_size\":31}\n",
        "{\"seq\":4,\"kind\":\"mmio_write\",\"fd_or_bar\":2,\"offset_or_cmd\":64,\"value_or_size\":99}\n",
        "{\"seq\":5,\"kind\":\"mmio_read\",\"fd_or_bar\":2,\"offset_or_cmd\":72,\"value_or_size\":1}\n",
    );
    let replay = GoldenTraceReplayMmioTransport::from_phase0_mmio_jsonl(jsonl)?;
    assert_eq!(replay.total_steps(), 4);
    assert_eq!(replay.remaining_steps(), 4);
    assert!(!replay.is_complete());
    assert_eq!(
        replay.bar_aperture_size(0),
        Some(ByteSize(64 * 1024 * 1024))
    );
    assert_eq!(
        replay.bar_aperture_size(2),
        Some(ByteSize(2 * 1024 * 1024 * 1024))
    );
    assert_eq!(replay.bar_aperture_size(4), None);

    assert_eq!(replay.read_gcsr_u32(0, MmioOffset(16))?, 305_419_896);
    replay.write_gcsr_u32(0, MmioOffset(24), 31)?;
    replay.write_doorbell_u64(2, MmioOffset(64), 99)?;
    assert_eq!(replay.read_completion_status_u64(2, MmioOffset(72))?, 1);
    assert!(replay.is_complete());
    assert_eq!(replay.remaining_steps(), 0);
    assert!(replay.read_gcsr_u64(0, MmioOffset(0)).is_err());
    assert!(replay.read_gcsr_u32(0, MmioOffset(0)).is_err());
    assert!(replay.write_gcsr_u64(0, MmioOffset(0), 0).is_err());
    assert!(replay.write_gcsr_u32(0, MmioOffset(0), 0).is_err());

    // Mismatch assertions & proto constructor
    let proto_records = vec![
        crate::proto::SiliconMmioTraceRecordProto {
            seq: 0,
            timestamp_ns: 0,
            event_kind: String::from("ioctl"),
            target_path: String::new(),
            fd_or_bar: 3,
            cmd_or_offset: 0x3B64,
            value_or_size: 0,
            return_code: 0,
            symbol_name: String::new(),
            struct_payload: Vec::new(),
        },
        crate::proto::SiliconMmioTraceRecordProto {
            seq: 1,
            timestamp_ns: 0,
            event_kind: String::from("mmio_write"),
            target_path: String::new(),
            fd_or_bar: 0,
            cmd_or_offset: 0x20,
            value_or_size: 0xABCD,
            return_code: 0,
            symbol_name: String::new(),
            struct_payload: Vec::new(),
        },
        crate::proto::SiliconMmioTraceRecordProto {
            seq: 2,
            timestamp_ns: 0,
            event_kind: String::from("mmio_read"),
            target_path: String::new(),
            fd_or_bar: 2,
            cmd_or_offset: 0x40,
            value_or_size: 0x1234,
            return_code: 0,
            symbol_name: String::new(),
            struct_payload: Vec::new(),
        },
    ];
    let replay_proto = GoldenTraceReplayMmioTransport::from_proto_records(&proto_records);
    assert!(replay_proto.read_gcsr_u64(0, MmioOffset(0x20)).is_err());
    assert!(
        replay_proto
            .write_gcsr_u64(2, MmioOffset(0x20), 0xABCD)
            .is_err()
    );
    assert!(
        replay_proto
            .write_gcsr_u64(0, MmioOffset(0x28), 0xABCD)
            .is_err()
    );
    assert!(
        replay_proto
            .write_gcsr_u64(0, MmioOffset(0x20), 0x9999)
            .is_err()
    );
    replay_proto.write_gcsr_u64(0, MmioOffset(0x20), 0xABCD)?;
    assert!(
        replay_proto
            .write_gcsr_u64(2, MmioOffset(0x40), 0x1234)
            .is_err()
    );
    assert!(replay_proto.read_gcsr_u64(0, MmioOffset(0x40)).is_err());
    assert!(replay_proto.read_gcsr_u64(2, MmioOffset(0x48)).is_err());
    assert_eq!(replay_proto.read_gcsr_u64(2, MmioOffset(0x40))?, 0x1234);
    assert!(replay_proto.is_complete());
    assert_eq!(replay_proto.replayed_history().len(), 2);

    assert!(GoldenTraceReplayMmioTransport::from_phase0_mmio_jsonl("not_json").is_err());
    assert!(GoldenTraceReplayMmioTransport::from_golden_json_array("not_json").is_err());
    let golden_arr = r#"[
            {"seq":1,"kind":"open","fd_or_bar":3,"offset_or_cmd":2,"value_or_size":1},
            {"seq":2,"kind":"mmio_read","fd_or_bar":0,"offset_or_cmd":16,"value_or_size":42},
            {"seq":3,"kind":"mmio_write","fd_or_bar":2,"offset_or_cmd":32,"value_or_size":99}
        ]"#;
    let replay_arr = GoldenTraceReplayMmioTransport::from_golden_json_array(golden_arr)?;
    assert_eq!(replay_arr.total_steps(), 2);
    assert_eq!(replay_arr.read_gcsr_u64(0, MmioOffset(16))?, 42);
    replay_arr.write_gcsr_u64(2, MmioOffset(32), 99)?;
    assert!(replay_arr.is_complete());

    posix.munmap_device_region(bar4_ap)?;
    posix.munmap_bar_aperture(bar0_ap)?;
    posix.munmap_bar_aperture(bar2_ap)?;
    Ok(())
}
