//! Hugepage staging pool recycle cap, `VfioBar2ApertureRegistry`, and P2P `dma-buf` stream tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Verifies that [`HugepageStagingPool::recycle_buffer`] caps retained slabs per capacity class
/// at [`MAX_RECYCLED_BUFFERS_PER_CLASS`] and drops excess buffers cleanly.
#[test]
fn test_hugepage_staging_pool_recycle_buffer_capacity_cap() {
    let mut pool = HugepageStagingPool::new();
    for idx in 0_u64..=(MAX_RECYCLED_BUFFERS_PER_CLASS as u64 + 1) {
        let iova = DeviceAddress(0x1000_0000 + idx * 4096);
        let reg = pool.register_buffer(DeviceId(0), iova, 4096);
        assert!(reg.is_ok());
    }
    let drained = pool.take_all_active_buffers();
    assert_eq!(drained.len(), MAX_RECYCLED_BUFFERS_PER_CLASS + 2);
    for (_dev, _addr, buf) in drained {
        pool.recycle_buffer(buf);
    }
    assert_eq!(
        pool.recycled.get(&4096).map(Vec::len),
        Some(MAX_RECYCLED_BUFFERS_PER_CLASS)
    );

    // Verify `>= 64 MiB` large slab recycling cap (`MAX_RECYCLED_LARGE_SLABS_PER_CLASS = 4`)
    for idx in 0_u64..=(MAX_RECYCLED_LARGE_SLABS_PER_CLASS as u64) {
        let iova = DeviceAddress(0x8000_0000 + idx * (LARGE_STAGING_SLAB_THRESHOLD_BYTES as u64));
        let reg = pool.register_buffer(DeviceId(0), iova, LARGE_STAGING_SLAB_THRESHOLD_BYTES);
        assert!(reg.is_ok());
    }
    for (_dev, _addr, buf) in pool.take_all_active_buffers() {
        pool.recycle_buffer(buf);
    }
    assert_eq!(
        pool.recycled
            .get(&LARGE_STAGING_SLAB_THRESHOLD_BYTES)
            .map(Vec::len),
        Some(MAX_RECYCLED_LARGE_SLABS_PER_CLASS)
    );
    // Verify reuse of a `2 MiB`-aligned hugepage slab on a non-`2 MiB` request
    let huge_reused = pool.register_buffer(
        DeviceId(0),
        DeviceAddress(0x9000_0000),
        LARGE_STAGING_SLAB_THRESHOLD_BYTES - 4096,
    );
    assert!(huge_reused.is_ok());
    advise_transparent_hugepages(std::ptr::null_mut(), 0);
}

/// Mock [`SyscallProvider`] with configurable `ioctl` and `bind_numa_memory_node` failures.
#[derive(Debug, Default)]
struct MockBar2SyscallProvider {
    /// Whether `ioctl_bytes` should fail.
    fail_ioctl: bool,
    /// Whether `ioctl_bytes` should return a non-errno [`LibTpuError::Internal`].
    fail_ioctl_internal: bool,
    /// Whether `bind_numa_memory_node` should fail.
    fail_numa: bool,
}

impl SyscallProvider for MockBar2SyscallProvider {
    fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
        Ok(42)
    }

    fn ioctl_device(&self, _fd: i32, request: u64, _payload_size: usize) -> LibTpuResult<i32> {
        if self.fail_ioctl_internal {
            return Err(LibTpuError::DeviceNotFound { device_id: 99 });
        }
        if self.fail_ioctl {
            return Err(LibTpuError::IoctlFailed {
                request,
                errno: 12,
                message: String::from("mock IOMMU quota exceeded"),
            });
        }
        Ok(0)
    }

    fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
        Ok(())
    }

    fn bind_numa_memory_node(
        &self,
        host_vaddr: u64,
        length_bytes: usize,
        policy: NumaMemoryPolicyKind,
        node_mask: NumaNodeMask,
    ) -> LibTpuResult<()> {
        let _ = syscall::validate_numa_mbind_request(host_vaddr, length_bytes, policy, node_mask)?;
        if self.fail_numa {
            return syscall::map_mbind_syscall_result(-1, 22);
        }
        syscall::map_mbind_syscall_result(0, 0)
    }
}

/// Exercises `VfioBar2ApertureRegistry`, `VfioP2pDmaPort`, `register_buffer_numa_bound`, `validate_numa_mbind_request`, `map_mbind_syscall_result`,
///
/// and `LinuxDeviceHal::pre_pin_bar2_hugepage_windows` across all `Ok` and `Err` branches.
#[test]
#[allow(clippy::too_many_lines)]
fn test_vfio_bar2_aperture_registry_and_numa_mbind_exhaustive() -> LibTpuResult<()> {
    use super::super::syscall::{
        EmulatedKernelDriverBackend, map_mbind_syscall_result, validate_numa_mbind_request,
    };
    let mask0 = NumaNodeMask::from_node_id(0);
    assert!(
        validate_numa_mbind_request(0x1000, 0, NumaMemoryPolicyKind::DefaultLocal, mask0).is_err()
    );
    assert!(
        validate_numa_mbind_request(0x1001, 4096, NumaMemoryPolicyKind::DefaultLocal, mask0)
            .is_err()
    );
    assert_eq!(
        validate_numa_mbind_request(
            0x1000,
            4096,
            NumaMemoryPolicyKind::DefaultLocal,
            NumaNodeMask(0)
        )?,
        (0, 0)
    );
    assert!(
        validate_numa_mbind_request(
            0x1000,
            4096,
            NumaMemoryPolicyKind::StrictBindChipNode,
            NumaNodeMask(0)
        )
        .is_err()
    );
    assert_eq!(
        validate_numa_mbind_request(
            0x1000,
            4096,
            NumaMemoryPolicyKind::StrictBindChipNode,
            mask0
        )?,
        (2, 65)
    );
    assert!(
        validate_numa_mbind_request(
            0x1000,
            4096,
            NumaMemoryPolicyKind::InterleaveSocketGroup,
            NumaNodeMask(0)
        )
        .is_err()
    );
    assert_eq!(
        validate_numa_mbind_request(
            0x1000,
            4096,
            NumaMemoryPolicyKind::InterleaveSocketGroup,
            mask0
        )?,
        (3, 65)
    );
    assert!(map_mbind_syscall_result(0, 0).is_ok());
    assert!(map_mbind_syscall_result(-1, 1).is_err());

    let emu_sys = EmulatedKernelDriverBackend::default();
    emu_sys.bind_numa_memory_node(
        0x2000,
        4096,
        NumaMemoryPolicyKind::StrictBindChipNode,
        mask0,
    )?;
    let posix_sys = PosixKernelDriverBackend::new();
    let _ = posix_sys.bind_numa_memory_node(
        0x2000,
        4096,
        NumaMemoryPolicyKind::DefaultLocal,
        NumaNodeMask(0),
    );

    let mut pool = HugepageStagingPool::new();
    let (_, _, bound_ok) =
        pool.register_buffer_numa_bound(DeviceId(0), DeviceAddress(0x1000), 4096, 0, &emu_sys)?;
    assert!(bound_ok);
    let (_, _, bound_neg) =
        pool.register_buffer_numa_bound(DeviceId(0), DeviceAddress(0x2000), 4096, -1, &emu_sys)?;
    assert!(!bound_neg);
    let fail_numa_sys = MockBar2SyscallProvider {
        fail_numa: true,
        ..MockBar2SyscallProvider::default()
    };
    let (_, _, bound_fail) = pool.register_buffer_numa_bound(
        DeviceId(0),
        DeviceAddress(0x3000),
        4096,
        1,
        &fail_numa_sys,
    )?;
    assert!(!bound_fail);

    let ok_sys = MockBar2SyscallProvider::default();
    let mut reg = VfioBar2ApertureRegistry::new();
    let rw_flags = VfioDmaMapFlags::READ | VfioDmaMapFlags::WRITE | VfioDmaMapFlags::P2P_BAR_PEER;

    // Zero length & unaligned BAR2 offset rejection
    assert!(matches!(
        reg.pin_bar2_hugepage_window(
            &ok_sys,
            DeviceId(0),
            10,
            KernelDriverMode::Vfio,
            0,
            0,
            Bar2PinnedApertureOffset(0),
            DeviceAddress(0x0400_0000),
            0,
            rw_flags,
        ),
        Err(LibTpuError::VfioBar2P2pPinningError(_))
    ));
    assert!(matches!(
        reg.pin_bar2_hugepage_window(
            &ok_sys,
            DeviceId(0),
            10,
            KernelDriverMode::Vfio,
            0,
            0,
            Bar2PinnedApertureOffset(4096),
            DeviceAddress(0x0400_0000),
            2_097_152,
            rw_flags,
        ),
        Err(LibTpuError::VfioBar2P2pPinningError(_))
    ));

    // IOMMU map ioctl failure (`IoctlFailed` + non-errno `Internal`)
    let fail_ioctl_sys = MockBar2SyscallProvider {
        fail_ioctl: true,
        ..MockBar2SyscallProvider::default()
    };
    assert!(matches!(
        reg.pin_bar2_hugepage_window(
            &fail_ioctl_sys,
            DeviceId(0),
            10,
            KernelDriverMode::Vfio,
            0,
            -1,
            Bar2PinnedApertureOffset(0),
            DeviceAddress(0x0400_0000),
            2_097_152,
            rw_flags,
        ),
        Err(LibTpuError::VfioBar2P2pPinningError(_))
    ));
    let fail_int_sys = MockBar2SyscallProvider {
        fail_ioctl_internal: true,
        ..MockBar2SyscallProvider::default()
    };
    assert!(matches!(
        reg.pin_bar2_hugepage_window(
            &fail_int_sys,
            DeviceId(0),
            10,
            KernelDriverMode::Gasket,
            0,
            0,
            Bar2PinnedApertureOffset(0),
            DeviceAddress(0x0400_0000),
            2_097_152,
            rw_flags,
        ),
        Err(LibTpuError::VfioBar2P2pPinningError(_))
    ));

    // Fallback before pin (`< 16 MiB` and `>= 16 MiB` unpinned)
    let big_payload = vec![0x5A_u8; DIRECT_BAR2_P2P_THRESHOLD_BYTES + 2_097_152];
    assert_eq!(reg.stage_direct_bar2_p2p(DeviceId(0), &[1_u8; 64])?, None);
    assert_eq!(reg.stage_direct_bar2_p2p(DeviceId(0), &big_payload)?, None);

    // Pin `DeviceId(0)` (`Vfio`), idempotent re-pin, growth re-pin, and `DeviceId(1)` (`Gasket` read-only)
    let v0 = reg.pin_bar2_hugepage_window(
        &ok_sys,
        DeviceId(0),
        10,
        KernelDriverMode::Vfio,
        3,
        0,
        Bar2PinnedApertureOffset(0),
        DeviceAddress(0x0400_0000),
        2_097_152,
        rw_flags,
    )?;
    let v0_same = reg.pin_bar2_hugepage_window(
        &ok_sys,
        DeviceId(0),
        10,
        KernelDriverMode::Vfio,
        3,
        0,
        Bar2PinnedApertureOffset(0),
        DeviceAddress(0x0400_0000),
        2_097_152,
        rw_flags,
    )?;
    assert_eq!(v0, v0_same);
    let _v0_grown = reg.pin_bar2_hugepage_window(
        &ok_sys,
        DeviceId(0),
        10,
        KernelDriverMode::Vfio,
        3,
        0,
        Bar2PinnedApertureOffset(0),
        DeviceAddress(0x0400_0000),
        4_194_304,
        rw_flags,
    )?;
    let _v1 = reg.pin_bar2_hugepage_window(
        &ok_sys,
        DeviceId(1),
        11,
        KernelDriverMode::Gasket,
        4,
        -1,
        Bar2PinnedApertureOffset(BAR2_HUGEPAGE_ALIGNMENT_BYTES),
        DeviceAddress(0x0800_0000),
        2_097_152,
        VfioDmaMapFlags::READ,
    )?;

    // Multi-stripe `stage_direct_bar2_p2p` on `DeviceId(0)` + read-only rejection on `DeviceId(1)`
    let staged_ok = reg.stage_direct_bar2_p2p(DeviceId(0), &big_payload)?;
    assert!(staged_ok.is_some());
    assert!(matches!(
        reg.stage_direct_bar2_p2p(DeviceId(1), &big_payload),
        Err(LibTpuError::VfioBar2P2pPinningError(_))
    ));

    // VMA cap overflow (`bar_vmas_per_chip >= 2` without active window)
    reg.bar_vmas_per_chip
        .insert(DeviceId(9), MAX_PINNED_BAR_VMAS_PER_CHIP);
    assert!(matches!(
        reg.pin_bar2_hugepage_window(
            &ok_sys,
            DeviceId(9),
            19,
            KernelDriverMode::Vfio,
            9,
            0,
            Bar2PinnedApertureOffset(0),
            DeviceAddress(0x0C00_0000),
            2_097_152,
            rw_flags,
        ),
        Err(LibTpuError::VfioBar2P2pPinningError(_))
    ));

    assert_eq!(reg.pinning_stats().direct_p2p_transfers, 1);
    assert_eq!(reg.unpin_all_bar2_windows(&ok_sys)?, 2);

    // Unpin ioctl error branch across 2 windows (`first_err.is_none()` true then false)
    // plus empty prefault and oversized `PinnedDmaBuffer::allocate` error closure.
    assert_eq!(VfioBar2ApertureRegistry::prefault_next_host_stripe(&[]), 0);
    assert!(matches!(
        reg.pin_bar2_hugepage_window(
            &ok_sys,
            DeviceId(7),
            17,
            KernelDriverMode::Vfio,
            7,
            0,
            Bar2PinnedApertureOffset(0),
            DeviceAddress(0x0400_0000),
            (isize::MAX as usize) & !2_097_151,
            rw_flags,
        ),
        Err(LibTpuError::VfioBar2P2pPinningError(_))
    ));
    let _ = reg.pin_bar2_hugepage_window(
        &ok_sys,
        DeviceId(0),
        10,
        KernelDriverMode::Vfio,
        3,
        0,
        Bar2PinnedApertureOffset(0),
        DeviceAddress(0x0400_0000),
        2_097_152,
        rw_flags,
    )?;
    let _ = reg.pin_bar2_hugepage_window(
        &ok_sys,
        DeviceId(1),
        11,
        KernelDriverMode::Gasket,
        4,
        0,
        Bar2PinnedApertureOffset(0),
        DeviceAddress(0x0800_0000),
        2_097_152,
        rw_flags,
    )?;
    assert!(matches!(
        reg.unpin_all_bar2_windows(&fail_ioctl_sys),
        Err(LibTpuError::VfioBar2P2pPinningError(_))
    ));

    // End-to-end `LinuxDeviceHal::pre_pin_bar2_hugepage_windows` + `>= 16 MiB` pinned H2D + teardown
    let cfg = crate::config::TpuInitConfig::default();
    let hal = LinuxDeviceHal::open(
        KernelDriverMode::Vfio,
        VirtualVfioGasketDevice::from_config(&cfg),
        &cfg,
    )?;
    let _ = hal.graduate_post_flr_sequencer_with_policy(
        DeviceId(0),
        crate::types::SequencerGraduationPolicy::VerifiedTraceAuto,
        None,
        None,
    )?;
    let pinned_cnt = hal.pre_pin_bar2_hugepage_windows(4_194_304)?;
    assert!(pinned_cnt >= 1);
    let addr = TpuHal::allocate_device_memory(
        &hal,
        DeviceId(0),
        MemoryKind::DeviceHbm,
        ByteSize(DIRECT_BAR2_P2P_THRESHOLD_BYTES),
    )?;
    let h2d_data = vec![0x3C_u8; DIRECT_BAR2_P2P_THRESHOLD_BYTES];
    TpuHal::write_device_memory(&hal, DeviceId(0), addr, &h2d_data)?;
    let mut readback = vec![0_u8; DIRECT_BAR2_P2P_THRESHOLD_BYTES];
    TpuHal::read_device_memory(&hal, DeviceId(0), addr, &mut readback)?;
    assert_eq!(readback.first().copied(), Some(0x3C));
    assert_eq!(readback.last().copied(), Some(0x3C));
    let stats = hal.vfio_bar2_pinning_stats();
    assert_eq!(stats.direct_p2p_transfers, 1);
    assert!(stats.max_bar_vmas_per_chip <= MAX_PINNED_BAR_VMAS_PER_CHIP);
    TpuHal::deallocate_device_memory(&hal, DeviceId(0), addr)?;
    let _ = hal.graceful_teardown_with_sysfs(None)?;
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_p2p_dmabuf_stream_port_io_uring_gasket_rdma_and_numa_fallbacks() -> LibTpuResult<()> {
    /// Mock [`SyscallProvider`] exercising `VFIO_DEVICE_FEATURE_DMA_BUF`, `GASKET_IOCTL_MAP_DMABUF`, `io_uring` fixed-buffer registration, short reads,
    ///
    /// and `PCIe` `ACS` distance branches.
    #[derive(Debug)]
    struct MockP2pSyscalls {
        /// Simulated `PCIe` P2P distance class.
        distance: PcieP2pDistanceClass,
        /// Whether `VFIO_DEVICE_FEATURE_DMA_BUF` / `GASKET_IOCTL_MAP_DMABUF` fails.
        fail_export: bool,
        /// Whether `IORING_REGISTER_BUFFERS` fails.
        fail_uring_reg: bool,
        /// Optional simulated short `io_uring_read_fixed_direct` byte count (`usize::MAX` = error).
        uring_override: Option<usize>,
    }

    impl SyscallProvider for MockP2pSyscalls {
        fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
            Ok(15)
        }
        fn ioctl_device(&self, _fd: i32, request: u64, _payload_size: usize) -> LibTpuResult<i32> {
            if self.fail_export
                && (request == VFIO_DEVICE_FEATURE_IOCTL || request == GASKET_IOCTL_MAP_DMABUF)
            {
                return Err(LibTpuError::IoctlFailed {
                    request,
                    errno: 95,
                    message: String::from("EOPNOTSUPP"),
                });
            }
            Ok(88)
        }
        fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
            Ok(())
        }
        fn probe_sysfs_pci_p2p_topology(
            &self,
            _sysfs_root: &std::path::Path,
            _peer_bdf: &str,
            _tpu_bdf: &str,
        ) -> PcieP2pDistanceClass {
            self.distance
        }
        fn register_io_uring_fixed_buffer(
            &self,
            _slot: IoUringFixedBufferSlot,
            host_vaddr: u64,
            len_bytes: usize,
        ) -> LibTpuResult<()> {
            if self.fail_uring_reg || host_vaddr == 0 || len_bytes == 0 {
                return Err(LibTpuError::p2p_dmabuf_transfer_error(
                    0,
                    -1,
                    0,
                    len_bytes,
                    "SamePciSwitchAcsCleared",
                    Some(12),
                    String::from("ENOMEM"),
                ));
            }
            Ok(())
        }
        fn io_uring_read_fixed_direct(
            &self,
            file_path: &std::path::Path,
            slot: IoUringFixedBufferSlot,
            block_offset: NvmeDirectBlockOffset,
            dst: &mut [u8],
        ) -> LibTpuResult<usize> {
            if let Some(ov) = self.uring_override {
                if ov == usize::MAX {
                    return Err(LibTpuError::p2p_dmabuf_transfer_error(
                        0,
                        -1,
                        block_offset.0,
                        dst.len(),
                        "SamePciSwitchAcsCleared",
                        Some(22),
                        String::from("O_DIRECT EINVAL"),
                    ));
                }
                return Ok(ov);
            }
            MockKernelSyscalls::new(65_536).io_uring_read_fixed_direct(
                file_path,
                slot,
                block_offset,
                dst,
            )
        }
    }

    let tmp = std::env::temp_dir().join(format!("libtpu_p2p_iommu_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    let ckpt_path = tmp.join("weights.safetensors");
    let payload_len = IO_URING_P2P_STRIPE_BYTES + 8192;
    let expected_bytes: Vec<u8> = (0..payload_len)
        .map(|i| u8::try_from((i * 7 + 3) & 0xFF).unwrap_or(0))
        .collect();
    let mut full_file = vec![0xEE_u8; 4096];
    full_file.extend_from_slice(&expected_bytes);
    std::fs::write(&ckpt_path, &full_file).map_err(|e| LibTpuError::HardwareIoError {
        operation: "write",
        errno: 5,
        message: e.to_string(),
    })?;

    let ok_p2p = MockP2pSyscalls {
        distance: PcieP2pDistanceClass::SamePciSwitchAcsCleared,
        fail_export: false,
        fail_uring_reg: false,
        uring_override: None,
    };
    let mut reg = VfioBar2ApertureRegistry::new();
    let mut peers = DmaBufPeerRegistry::new();
    let mut pool = HugepageStagingPool::new();

    // Error branches before pinning window
    assert!(
        reg.export_bar2_subrange_dmabuf(
            &ok_p2p,
            &mut peers,
            DeviceId(0),
            Bar2PinnedApertureOffset(0),
            ByteSize(0),
            None,
        )
        .is_err()
    );
    assert!(
        reg.export_bar2_subrange_dmabuf(
            &ok_p2p,
            &mut peers,
            DeviceId(0),
            Bar2PinnedApertureOffset(0),
            ByteSize(4096),
            None,
        )
        .is_err()
    );

    // Pin BAR2 windows on Device 0 (Vfio) and Device 1 (Gasket) across 4 chips (`<= 2` VMAs/chip)
    let rw = VfioDmaMapFlags::READ | VfioDmaMapFlags::WRITE;
    for dev in 0_u32..4 {
        let mode = if dev == 1 {
            KernelDriverMode::Gasket
        } else {
            KernelDriverMode::Vfio
        };
        let _ = reg.pin_bar2_hugepage_window(
            &ok_p2p,
            DeviceId(dev),
            10 + i32::try_from(dev).unwrap_or(0),
            mode,
            dev,
            0,
            Bar2PinnedApertureOffset(0x0020_0000),
            DeviceAddress(0x1000_0000 + u64::from(dev) * 0x0100_0000),
            IO_URING_P2P_STRIPE_BYTES,
            rw,
        )?;
    }
    // Out-of-bounds subrange export -> error (both `< win_start` and `req_end > win_end`)
    assert!(
        reg.export_bar2_subrange_dmabuf(
            &ok_p2p,
            &mut peers,
            DeviceId(0),
            Bar2PinnedApertureOffset(0),
            ByteSize(4096),
            None,
        )
        .is_err()
    );
    assert!(
        reg.export_bar2_subrange_dmabuf(
            &ok_p2p,
            &mut peers,
            DeviceId(0),
            Bar2PinnedApertureOffset(0x0020_0000),
            ByteSize(IO_URING_P2P_STRIPE_BYTES + 4096),
            None,
        )
        .is_err()
    );
    // Gasket attach + VFIO export -> zero extra BAR VMAs (`max_bar_vmas_per_chip == 1 <= 2`)
    let vfio_fd = reg.export_bar2_subrange_dmabuf(
        &ok_p2p,
        &mut peers,
        DeviceId(0),
        Bar2PinnedApertureOffset(0x0020_0000),
        ByteSize(65_536),
        None,
    )?;
    let gasket_fd = reg.export_bar2_subrange_dmabuf(
        &ok_p2p,
        &mut peers,
        DeviceId(1),
        Bar2PinnedApertureOffset(0x0020_0000),
        ByteSize(65_536),
        Some(DmaBufFd(91)),
    )?;
    assert_eq!(gasket_fd, DmaBufFd(91));
    assert_eq!(reg.pinning_stats().max_bar_vmas_per_chip, 1);
    assert!(peers.attachment_flags(vfio_fd.as_raw_fd()).is_some());

    // Export error branches on Vfio & Gasket
    let fail_exp = MockP2pSyscalls {
        fail_export: true,
        ..ok_p2p
    };
    assert!(
        reg.export_bar2_subrange_dmabuf(
            &fail_exp,
            &mut peers,
            DeviceId(0),
            Bar2PinnedApertureOffset(0x0020_0000),
            ByteSize(4096),
            None,
        )
        .is_err()
    );
    assert!(
        reg.export_bar2_subrange_dmabuf(
            &fail_exp,
            &mut peers,
            DeviceId(1),
            Bar2PinnedApertureOffset(0x0020_0000),
            ByteSize(4096),
            None,
        )
        .is_err()
    );

    // RDMA NIC `ibv_reg_dmabuf_mr` registration (valid + invalid branches)
    assert!(
        peers
            .register_rdma_nic_dmabuf_mr(
                DeviceId(0),
                vfio_fd,
                Bar2PinnedApertureOffset(0x0020_0000),
                DeviceAddress(0x1000_0000),
                0,
                DmaBufPeerAttachmentFlags::RDMA_NIC_MR,
            )
            .is_err()
    );
    assert!(
        peers
            .register_rdma_nic_dmabuf_mr(
                DeviceId(0),
                vfio_fd,
                Bar2PinnedApertureOffset(0x0020_0000),
                DeviceAddress(0x1000_0000),
                65_536,
                DmaBufPeerAttachmentFlags::BAR2_EXPORT,
            )
            .is_err()
    );
    let mr = peers.register_rdma_nic_dmabuf_mr(
        DeviceId(0),
        vfio_fd,
        Bar2PinnedApertureOffset(0x0020_0000),
        DeviceAddress(0x1000_0000),
        65_536,
        DmaBufPeerAttachmentFlags::RDMA_NIC_MR,
    )?;
    assert_eq!(peers.lookup_rdma_mr(vfio_fd), Some(mr));
    assert_ne!(mr.lkey, mr.rkey);

    // Zero-byte P2P request
    let zero_req = P2pFileStreamRequest {
        device_id: DeviceId(0),
        file_path: &ckpt_path,
        file_offset_bytes: 4096,
        transfer_bytes: 0,
        sysfs_root: &tmp,
        peer_bdf: "0000:81:00.0",
        tpu_bdf: "0000:82:00.0",
        numa_node: 0,
        fixed_buffer_slot: IoUringFixedBufferSlot(0),
        strict_p2p: true,
    };
    let (z_bytes, z_rep) =
        reg.stream_nvme_file_slice_to_bar2(&ok_p2p, &mut pool, &mut peers, &zero_req)?;
    assert_eq!(z_bytes, [] as [u8; 0]);
    assert_eq!(z_rep.stripes_issued, 0);

    // Multi-stripe (`4 MiB + 8 KiB` = 2 stripes) zero-copy P2P `io_uring` read
    let p2p_req = P2pFileStreamRequest {
        transfer_bytes: payload_len,
        ..zero_req
    };
    let (got_p2p, rep_p2p) =
        reg.stream_nvme_file_slice_to_bar2(&ok_p2p, &mut pool, &mut peers, &p2p_req)?;
    assert_eq!(got_p2p, expected_bytes);
    assert!(rep_p2p.used_zero_copy_p2p);
    assert!(!rep_p2p.used_numa_hugepage_fallback);
    assert_eq!(rep_p2p.stripes_issued, 2);
    assert!(rep_p2p.bar_vmas_on_chip <= MAX_PINNED_BAR_VMAS_PER_CHIP);

    // Fallback & strict_p2p error matrix:
    // 1) CrossSocketHostBounceRequired (fallback Ok, strict Err)
    let cross_sys = MockP2pSyscalls {
        distance: PcieP2pDistanceClass::CrossSocketHostBounceRequired,
        ..ok_p2p
    };
    assert!(matches!(
        reg.stream_nvme_file_slice_to_bar2(&cross_sys, &mut pool, &mut peers, &p2p_req),
        Err(LibTpuError::P2pDmaBufTransferError(_))
    ));
    let non_strict_req = P2pFileStreamRequest {
        strict_p2p: false,
        ..p2p_req
    };
    let (fb_bytes, fb_rep) =
        reg.stream_nvme_file_slice_to_bar2(&cross_sys, &mut pool, &mut peers, &non_strict_req)?;
    assert_eq!(fb_bytes, expected_bytes);
    assert!(fb_rep.used_numa_hugepage_fallback);
    assert_eq!(fb_rep.stripes_issued, 2);

    // 2) Unaligned offset, unpinned device, failed export, failed uring register, short read, uring err
    let misaligned_input = P2pFileStreamRequest {
        file_offset_bytes: 128,
        transfer_bytes: 4096,
        strict_p2p: false,
        ..p2p_req
    };
    let (_, misaligned_out) =
        reg.stream_nvme_file_slice_to_bar2(&ok_p2p, &mut pool, &mut peers, &misaligned_input)?;
    assert!(misaligned_out.used_numa_hugepage_fallback);

    let cold_dev_input = P2pFileStreamRequest {
        device_id: DeviceId(9),
        transfer_bytes: 4096,
        strict_p2p: false,
        ..p2p_req
    };
    let (_, cold_dev_out) =
        reg.stream_nvme_file_slice_to_bar2(&ok_p2p, &mut pool, &mut peers, &cold_dev_input)?;
    assert!(cold_dev_out.used_numa_hugepage_fallback);

    for sys_variant in [
        MockP2pSyscalls {
            fail_export: true,
            ..ok_p2p
        },
        MockP2pSyscalls {
            fail_uring_reg: true,
            ..ok_p2p
        },
        MockP2pSyscalls {
            uring_override: Some(16),
            ..ok_p2p
        },
        MockP2pSyscalls {
            uring_override: Some(usize::MAX),
            ..ok_p2p
        },
    ] {
        let small_fb = P2pFileStreamRequest {
            transfer_bytes: 4096,
            strict_p2p: false,
            ..p2p_req
        };
        let (_, rep) =
            reg.stream_nvme_file_slice_to_bar2(&sys_variant, &mut pool, &mut peers, &small_fb)?;
        assert!(rep.used_numa_hugepage_fallback);
    }

    // Truncated/missing/overflow-seek/zero-byte file branches in NUMA fallback
    let (fb_zero_bytes, fb_zero_stripes) = stream_file_via_numa_hugepage_staging_fallback(
        &cross_sys,
        &mut pool,
        &zero_req,
        "CrossSocketHostBounceRequired",
    )?;
    assert_eq!(fb_zero_bytes, [] as [u8; 0]);
    assert_eq!(fb_zero_stripes, 0);

    let seek_overflow_req = P2pFileStreamRequest {
        file_offset_bytes: u64::MAX,
        transfer_bytes: 4096,
        strict_p2p: false,
        ..p2p_req
    };
    assert!(matches!(
        reg.stream_nvme_file_slice_to_bar2(&cross_sys, &mut pool, &mut peers, &seek_overflow_req),
        Err(LibTpuError::P2pDmaBufTransferError(_))
    ));

    let trunc_req = P2pFileStreamRequest {
        transfer_bytes: payload_len + 65_536,
        strict_p2p: false,
        ..p2p_req
    };
    assert!(
        reg.stream_nvme_file_slice_to_bar2(&cross_sys, &mut pool, &mut peers, &trunc_req)
            .is_err()
    );
    let missing_path = tmp.join("nonexistent.safetensors");
    let missing_req = P2pFileStreamRequest {
        file_path: &missing_path,
        strict_p2p: false,
        ..p2p_req
    };
    assert!(
        reg.stream_nvme_file_slice_to_bar2(&cross_sys, &mut pool, &mut peers, &missing_req)
            .is_err()
    );
    assert_eq!(
        p2p_distance_class_label(PcieP2pDistanceClass::SameRootComplexPeer),
        "SameRootComplexPeer"
    );
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}
