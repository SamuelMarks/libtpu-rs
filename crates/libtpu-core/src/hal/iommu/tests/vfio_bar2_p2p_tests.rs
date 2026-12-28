//! `VfioMultiChipDriver` kernel `ioctl` lifecycle and `PhysicalHibDmaEngine` hardware descriptor tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Stateful mock [`SyscallProvider`] verifying the full 4-chip Linux `VFIO` (`0x3B`) protocol, `PCI_COMMAND` Bus-Master enablement, BAR0/BAR2/BAR4 `mmap`,
///
/// MSI-X `eventfd` binding, `VFIO_IOMMU_MAP_DMA`/`UNMAP_DMA`, and `VFIO_GROUP_UNSET_CONTAINER` teardown.
#[derive(Debug, Default)]
struct MockVfioKernelSyscalls {
    next_fd: std::sync::atomic::AtomicI32,
    fail_step: parking_lot::Mutex<Option<&'static str>>,
    iommu_ext_mode: std::sync::atomic::AtomicU8,
    api_version: std::sync::atomic::AtomicI32,
    group_viable: std::sync::atomic::AtomicBool,
    pci_flag_set: std::sync::atomic::AtomicBool,
    num_regions: std::sync::atomic::AtomicU32,
    bar0_size: std::sync::atomic::AtomicU64,
    bar0_mappable: std::sync::atomic::AtomicBool,
    bar2_size: std::sync::atomic::AtomicU64,
    bar2_mappable: std::sync::atomic::AtomicBool,
    bar4_size: std::sync::atomic::AtomicU64,
    bar4_mappable: std::sync::atomic::AtomicBool,
    eventfd_calls: std::sync::atomic::AtomicUsize,
    set_irqs_calls: std::sync::atomic::AtomicUsize,
    pci_cmd_word: parking_lot::Mutex<u16>,
    unset_container_calls: std::sync::atomic::AtomicUsize,
}

impl MockVfioKernelSyscalls {
    fn healthy() -> Self {
        Self {
            next_fd: std::sync::atomic::AtomicI32::new(100),
            fail_step: parking_lot::Mutex::new(None),
            iommu_ext_mode: std::sync::atomic::AtomicU8::new(2),
            api_version: std::sync::atomic::AtomicI32::new(0),
            group_viable: std::sync::atomic::AtomicBool::new(true),
            pci_flag_set: std::sync::atomic::AtomicBool::new(true),
            num_regions: std::sync::atomic::AtomicU32::new(9),
            bar0_size: std::sync::atomic::AtomicU64::new(65_536),
            bar0_mappable: std::sync::atomic::AtomicBool::new(true),
            bar2_size: std::sync::atomic::AtomicU64::new(65_536),
            bar2_mappable: std::sync::atomic::AtomicBool::new(true),
            bar4_size: std::sync::atomic::AtomicU64::new(16_384),
            bar4_mappable: std::sync::atomic::AtomicBool::new(true),
            eventfd_calls: std::sync::atomic::AtomicUsize::new(0),
            set_irqs_calls: std::sync::atomic::AtomicUsize::new(0),
            pci_cmd_word: parking_lot::Mutex::new(0x0000),
            unset_container_calls: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

impl SyscallProvider for MockVfioKernelSyscalls {
    fn open_device(&self, path: &str) -> LibTpuResult<i32> {
        let fail = *self.fail_step.lock();
        if (fail == Some("open_container") && path == "/dev/vfio/vfio")
            || (fail == Some("open_group")
                && path.starts_with("/dev/vfio/")
                && path != "/dev/vfio/vfio")
            || (fail == Some("open_iommufd") && path == "/dev/iommu")
        {
            return Err(LibTpuError::HardwareIoError {
                operation: "open",
                errno: 2,
                message: format!("injected open failure for {path}"),
            });
        }
        if fail == Some("neg_container_fd") && path == "/dev/vfio/vfio" {
            return Ok(-5);
        }
        if fail == Some("neg_group_fd") && path != "/dev/vfio/vfio" {
            return Ok(-6);
        }
        Ok(self
            .next_fd
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst))
    }

    fn ioctl_device(&self, _fd: i32, request: u64, _payload_size: usize) -> LibTpuResult<i32> {
        if request == VFIO_GROUP_UNSET_CONTAINER {
            self.unset_container_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        Ok(0)
    }

    fn ioctl_int(&self, _fd: i32, request: u64, arg_val: usize) -> LibTpuResult<i32> {
        let fail = *self.fail_step.lock();
        if request == VFIO_GET_API_VERSION {
            if fail == Some("api_ver_ioctl") {
                return Err(LibTpuError::IoctlFailed {
                    request,
                    errno: 22,
                    message: String::from("api version ioctl error"),
                });
            }
            return Ok(self.api_version.load(std::sync::atomic::Ordering::SeqCst));
        }
        if request == VFIO_CHECK_EXTENSION {
            let mode = self
                .iommu_ext_mode
                .load(std::sync::atomic::Ordering::SeqCst);
            if mode == 2 && arg_val == VFIO_TYPE1v2_IOMMU {
                return Ok(1);
            }
            if mode == 1 && arg_val == VFIO_TYPE1_IOMMU {
                return Ok(1);
            }
            return Ok(0);
        }
        if request == VFIO_SET_IOMMU {
            if fail == Some("set_iommu") {
                return Err(LibTpuError::IoctlFailed {
                    request,
                    errno: 22,
                    message: String::from("set_iommu error"),
                });
            }
            return Ok(0);
        }
        Ok(0)
    }

    #[allow(clippy::too_many_lines)]
    fn ioctl_bytes(&self, _fd: i32, request: u64, payload: &mut [u8]) -> LibTpuResult<i32> {
        use super::super::registers::{
            VFIO_DEVICE_FLAGS_PCI, VFIO_DEVICE_FLAGS_RESET, VFIO_GROUP_FLAGS_VIABLE,
            VFIO_REGION_INFO_FLAG_MMAP, VFIO_REGION_INFO_FLAG_READ, VFIO_REGION_INFO_FLAG_WRITE,
            VfioDeviceInfoIoctl, VfioGroupStatusIoctl, VfioIrqInfoIoctl,
        };
        let fail = *self.fail_step.lock();
        match request {
            VFIO_GROUP_GET_STATUS => {
                if fail == Some("group_status") {
                    return Err(LibTpuError::IoctlFailed {
                        request,
                        errno: 22,
                        message: String::from("group_status error"),
                    });
                }
                let st = VfioGroupStatusIoctl {
                    argsz: 8,
                    flags: if self.group_viable.load(std::sync::atomic::Ordering::SeqCst) {
                        VFIO_GROUP_FLAGS_VIABLE
                    } else {
                        0
                    },
                };
                payload.copy_from_slice(bytemuck::bytes_of(&st));
                Ok(0)
            }
            VFIO_GROUP_SET_CONTAINER => {
                if fail == Some("set_container") {
                    return Err(LibTpuError::IoctlFailed {
                        request,
                        errno: 22,
                        message: String::from("set_container error"),
                    });
                }
                Ok(0)
            }
            VFIO_GROUP_GET_DEVICE_FD => {
                if fail == Some("get_device_fd") {
                    return Err(LibTpuError::IoctlFailed {
                        request,
                        errno: 19,
                        message: String::from("get_device_fd error"),
                    });
                }
                if fail == Some("neg_device_fd") {
                    return Ok(-9);
                }
                Ok(self
                    .next_fd
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst))
            }
            VFIO_DEVICE_GET_INFO => {
                if fail == Some("device_info") {
                    return Err(LibTpuError::IoctlFailed {
                        request,
                        errno: 22,
                        message: String::from("device_info error"),
                    });
                }
                let info = VfioDeviceInfoIoctl {
                    argsz: 16,
                    flags: if self.pci_flag_set.load(std::sync::atomic::Ordering::SeqCst) {
                        VFIO_DEVICE_FLAGS_PCI | VFIO_DEVICE_FLAGS_RESET
                    } else {
                        0
                    },
                    num_regions: self.num_regions.load(std::sync::atomic::Ordering::SeqCst),
                    num_irqs: 5,
                };
                payload.copy_from_slice(bytemuck::bytes_of(&info));
                Ok(0)
            }
            VFIO_DEVICE_GET_REGION_INFO => {
                let mut ri: VfioRegionInfoIoctl = bytemuck::pod_read_unaligned(payload);
                if (fail == Some("reg_bar0") && ri.index == 0)
                    || (fail == Some("reg_bar1") && ri.index == 1)
                    || (fail == Some("reg_bar2") && ri.index == 2)
                    || (fail == Some("reg_bar4") && ri.index == 4)
                    || (fail == Some("reg_cfg") && ri.index == 7)
                {
                    return Err(LibTpuError::IoctlFailed {
                        request,
                        errno: 22,
                        message: String::from("region_info error"),
                    });
                }
                match ri.index {
                    0 => {
                        ri.flags = if self.bar0_mappable.load(std::sync::atomic::Ordering::SeqCst) {
                            VFIO_REGION_INFO_FLAG_READ
                                | VFIO_REGION_INFO_FLAG_WRITE
                                | VFIO_REGION_INFO_FLAG_MMAP
                        } else {
                            VFIO_REGION_INFO_FLAG_READ
                        };
                        ri.size = self.bar0_size.load(std::sync::atomic::Ordering::SeqCst);
                        ri.offset = 0;
                    }
                    2 => {
                        ri.flags = if self.bar2_mappable.load(std::sync::atomic::Ordering::SeqCst) {
                            VFIO_REGION_INFO_FLAG_READ
                                | VFIO_REGION_INFO_FLAG_WRITE
                                | VFIO_REGION_INFO_FLAG_MMAP
                        } else {
                            VFIO_REGION_INFO_FLAG_READ
                        };
                        ri.size = self.bar2_size.load(std::sync::atomic::Ordering::SeqCst);
                        ri.offset = 0x1000_0000;
                    }
                    4 => {
                        ri.flags = if self.bar4_mappable.load(std::sync::atomic::Ordering::SeqCst) {
                            VFIO_REGION_INFO_FLAG_READ
                                | VFIO_REGION_INFO_FLAG_WRITE
                                | VFIO_REGION_INFO_FLAG_MMAP
                        } else {
                            VFIO_REGION_INFO_FLAG_READ
                        };
                        ri.size = self.bar4_size.load(std::sync::atomic::Ordering::SeqCst);
                        ri.offset = 0x4000_0000;
                    }
                    7 => {
                        ri.flags = VFIO_REGION_INFO_FLAG_READ | VFIO_REGION_INFO_FLAG_WRITE;
                        ri.size = 4096;
                        ri.offset = 0x7000_0000_0000;
                    }
                    _ => {}
                }
                payload.copy_from_slice(bytemuck::bytes_of(&ri));
                Ok(0)
            }
            VFIO_DEVICE_GET_IRQ_INFO => {
                if fail == Some("irq_info") {
                    return Err(LibTpuError::IoctlFailed {
                        request,
                        errno: 22,
                        message: String::from("irq_info error"),
                    });
                }
                let mut ii: VfioIrqInfoIoctl = bytemuck::pod_read_unaligned(payload);
                ii.flags = 1;
                ii.count = 8;
                payload.copy_from_slice(bytemuck::bytes_of(&ii));
                Ok(0)
            }
            VFIO_DEVICE_SET_IRQS_IOCTL => {
                if payload.len() == 24 {
                    let nth = self
                        .set_irqs_calls
                        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    if fail == Some("set_irqs") || (fail == Some("set_irqs_second") && nth == 1) {
                        return Err(LibTpuError::IoctlFailed {
                            request,
                            errno: 22,
                            message: String::from("set_irqs error"),
                        });
                    }
                }
                Ok(0)
            }
            VFIO_IOMMU_MAP_DMA_IOCTL => {
                if fail == Some("map_dma") {
                    return Err(LibTpuError::IoctlFailed {
                        request,
                        errno: 12,
                        message: String::from("map_dma error"),
                    });
                }
                Ok(0)
            }
            VFIO_IOMMU_UNMAP_DMA_IOCTL => {
                if fail == Some("unmap_dma") {
                    return Err(LibTpuError::IoctlFailed {
                        request,
                        errno: 22,
                        message: String::from("unmap_dma error"),
                    });
                }
                Ok(0)
            }
            _ => Ok(0),
        }
    }

    fn pread_device(&self, _fd: i32, buf: &mut [u8], _offset: u64) -> LibTpuResult<usize> {
        if *self.fail_step.lock() == Some("pread_cfg") {
            return Err(LibTpuError::HardwareIoError {
                operation: "pread",
                errno: 5,
                message: String::from("pread error"),
            });
        }
        let cmd = *self.pci_cmd_word.lock();
        buf.copy_from_slice(&cmd.to_le_bytes());
        Ok(buf.len())
    }

    fn pwrite_device(&self, _fd: i32, buf: &[u8], _offset: u64) -> LibTpuResult<usize> {
        if *self.fail_step.lock() == Some("pwrite_cfg") {
            return Err(LibTpuError::HardwareIoError {
                operation: "pwrite",
                errno: 5,
                message: String::from("pwrite error"),
            });
        }
        if let [b0, b1] = buf {
            *self.pci_cmd_word.lock() = u16::from_le_bytes([*b0, *b1]);
        }
        Ok(buf.len())
    }

    fn mmap_device_region(
        &self,
        _fd: FileDescriptor,
        bar_index: u8,
        size: ByteSize,
        _offset_bytes: u64,
    ) -> LibTpuResult<MappedBarAperture> {
        let fail = *self.fail_step.lock();
        if (fail == Some("mmap_bar0") && bar_index == 0)
            || (fail == Some("mmap_bar2") && bar_index == 2)
            || (fail == Some("mmap_bar4") && bar_index == 4)
        {
            return Err(LibTpuError::HardwareIoError {
                operation: "mmap",
                errno: 12,
                message: String::from("mmap error"),
            });
        }
        let mut ap = PosixKernelDriverBackend::new().mmap_bar_aperture(FileDescriptor(-1), size)?;
        ap.bar_index = bar_index;
        Ok(ap)
    }

    fn create_nonblocking_eventfd(&self) -> LibTpuResult<crate::types::EventFdHandle> {
        let nth = self
            .eventfd_calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let fail = *self.fail_step.lock();
        if fail == Some("eventfd") || (fail == Some("eventfd_second") && nth == 1) {
            return Err(LibTpuError::EventFdError {
                operation: "eventfd2",
                errno: 24,
                message: String::from("eventfd error"),
            });
        }
        Ok(crate::types::EventFdHandle(
            self.next_fd
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst),
        ))
    }

    fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
        Ok(())
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_vfio_multichip_driver_lifecycle_and_error_branches() -> LibTpuResult<()> {
    use super::super::syscall::SiliconMmioTransport as _;
    use crate::types::{HardwareIova, MmioOffset, PcieCommandRegFlags};

    let mock: std::sync::Arc<dyn SyscallProvider> =
        std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
    assert!(VfioMultiChipDriver::attach_chips(&mock, &[]).is_err());

    let primary_spec = VfioChipAttachSpec {
        chip_ordinal: 0,
        device_ids: vec![DeviceId(0)],
        iommu_group_id: 0,
        pci_bdf: String::from("0000:00:08.0"),
        requested_msix_vectors: 5,
    };
    let specs = vec![
        primary_spec.clone(),
        VfioChipAttachSpec {
            chip_ordinal: 1,
            device_ids: vec![DeviceId(1)],
            iommu_group_id: 1,
            pci_bdf: String::from("0000:00:09.0"),
            requested_msix_vectors: 5,
        },
    ];
    let concrete_mock = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
    let dyn_mock: std::sync::Arc<dyn SyscallProvider> =
        std::sync::Arc::<MockVfioKernelSyscalls>::clone(&concrete_mock);
    let drv = VfioMultiChipDriver::attach_chips(&dyn_mock, &specs)?;
    assert_eq!(drv.chips.len(), 2);
    assert!(drv.chip_for_device(DeviceId(99)).is_err());

    let chip0 = drv.chip_for_device(DeviceId(0))?;
    assert_eq!(chip0.iommu_mode, VfioIommuMode::Type1v2);
    assert!(
        chip0
            .pci_command_reg
            .contains(PcieCommandRegFlags::MEMORY_SPACE | PcieCommandRegFlags::BUS_MASTER)
    );
    assert_eq!(*concrete_mock.pci_cmd_word.lock() & 0x0006, 0x0006);
    assert_eq!(chip0.msix_eventfds.len(), 5);
    assert_eq!(VfioMsixQueueKind::HibDma as u32, 0);
    assert_eq!(VfioMsixQueueKind::HardwareError as u32, 4);

    // Volatile MMIO transport on mapped BAR0, BAR2, & BAR4 (typed 64-bit VfioBar0Offset64 & VfioBar4Offset64)
    let mmio0 = chip0.physical_mmio_transport();
    mmio0.write_gcsr_u64(0, MmioOffset(0x40), 0xCAFE_BABE_1234_5678)?;
    assert_eq!(
        mmio0.read_gcsr_u64(0, MmioOffset(0x40))?,
        0xCAFE_BABE_1234_5678
    );
    let b0_typed = crate::types::VfioBar0Offset64::new_checked(0x80, 8)?;
    chip0.write_bar0_gcsr_u64(b0_typed, 0x1122_3344_5566_7788)?;
    assert_eq!(chip0.read_bar0_gcsr_u64(b0_typed)?, 0x1122_3344_5566_7788);
    let b4_typed = crate::types::VfioBar4Offset64::new_checked(0x20, 8)?;
    chip0.write_bar4_hib_u64(b4_typed, 0x8877_6655_4433_2211)?;
    assert_eq!(chip0.read_bar4_hib_u64(b4_typed)?, 0x8877_6655_4433_2211);
    assert_eq!(chip0.region_descriptors.len(), 9);

    // IOMMU DMA map/unmap + alignment/zero/ioctl failure guards + tracked remainder teardown
    assert!(
        chip0
            .map_dma_arena(HardwareIova(0x10_0000), 0x20_0000, ByteSize(0))
            .is_err()
    );
    assert!(
        chip0
            .map_dma_arena(HardwareIova(0x100), 0x2000, ByteSize(4096))
            .is_err()
    );
    assert!(
        chip0
            .map_dma_arena(HardwareIova(0x10_0000), 0x2001, ByteSize(4096))
            .is_err()
    );
    assert!(
        chip0
            .map_dma_arena(HardwareIova(0x10_0000), 0x20_0000, ByteSize(4097))
            .is_err()
    );
    *concrete_mock.fail_step.lock() = Some("map_dma");
    assert!(
        chip0
            .map_dma_arena(HardwareIova(0x10_0000), 0x20_0000, ByteSize(4096))
            .is_err()
    );
    *concrete_mock.fail_step.lock() = None;
    chip0.map_dma_arena(HardwareIova(0x10_0000), 0x20_0000, ByteSize(4096))?;
    chip0.map_dma_arena(HardwareIova(0x20_0000), 0x30_0000, ByteSize(8192))?;
    assert_eq!(chip0.active_dma_mapping_count(), 2);
    *concrete_mock.fail_step.lock() = Some("unmap_dma");
    assert!(chip0.unmap_dma_arena(HardwareIova(0x10_0000)).is_err());
    *concrete_mock.fail_step.lock() = None;
    assert_eq!(
        chip0.unmap_dma_arena(HardwareIova(0x20_0000))?,
        ByteSize(8192)
    );
    assert!(chip0.unmap_dma_arena(HardwareIova(0x20_0000)).is_err());
    assert_eq!(chip0.active_dma_mapping_count(), 0);
    chip0.map_dma_arena(HardwareIova(0x30_0000), 0x40_0000, ByteSize(4096))?;

    drv.teardown_all();
    drv.teardown_all(); // idempotent second call
    assert_eq!(
        concrete_mock
            .unset_container_calls
            .load(std::sync::atomic::Ordering::SeqCst),
        2
    );

    // Type1 & Iommufd & BAR2/BAR4 non-mappable/zero-size & 0-vector MSI-X compatibility modes
    let mock_t1 = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
    mock_t1
        .iommu_ext_mode
        .store(1, std::sync::atomic::Ordering::SeqCst);
    mock_t1
        .bar2_size
        .store(0, std::sync::atomic::Ordering::SeqCst);
    mock_t1
        .bar4_size
        .store(0, std::sync::atomic::Ordering::SeqCst);
    let zero_vec_spec = VfioChipAttachSpec {
        requested_msix_vectors: 0,
        ..primary_spec.clone()
    };
    let s_t1 = VfioChipSession::attach(mock_t1, &zero_vec_spec)?;
    assert_eq!(s_t1.iommu_mode, VfioIommuMode::Type1);
    assert!(s_t1.bar2_aperture.is_none());
    assert!(s_t1.bar4_aperture.is_none());
    assert_eq!(s_t1.msix_eventfds.len(), 0);
    let b4_unmapped = crate::types::VfioBar4Offset64::new_checked(0, 8)?;
    assert!(s_t1.read_bar4_hib_u64(b4_unmapped).is_err());
    assert!(s_t1.write_bar4_hib_u64(b4_unmapped, 1).is_err());
    drop(s_t1);

    // Non-mandatory region (BAR1) query error gracefully records zeroed descriptor
    let mock_bar1_err = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
    *mock_bar1_err.fail_step.lock() = Some("reg_bar1");
    let s_bar1_err = VfioChipSession::attach(mock_bar1_err, &zero_vec_spec)?;
    assert_eq!(
        s_bar1_err.region_descriptors.get(1).map_or(1, |r| r.size),
        0
    );
    drop(s_bar1_err);

    // BAR4 mmap failure both with BAR2 mapped and with BAR2 == 0 (`v6e` layout)
    let mock_b4_fail_with_b2 = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
    *mock_b4_fail_with_b2.fail_step.lock() = Some("mmap_bar4");
    assert!(VfioChipSession::attach(mock_b4_fail_with_b2, &primary_spec).is_err());

    let mock_b4_fail_no_b2 = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
    mock_b4_fail_no_b2
        .bar2_size
        .store(0, std::sync::atomic::Ordering::SeqCst);
    *mock_b4_fail_no_b2.fail_step.lock() = Some("mmap_bar4");
    assert!(VfioChipSession::attach(mock_b4_fail_no_b2, &primary_spec).is_err());

    let mock_unmap_bars = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
    mock_unmap_bars
        .bar2_mappable
        .store(false, std::sync::atomic::Ordering::SeqCst);
    mock_unmap_bars
        .bar4_mappable
        .store(false, std::sync::atomic::Ordering::SeqCst);
    *mock_unmap_bars.fail_step.lock() = Some("irq_info");
    assert!(VfioChipSession::attach(mock_unmap_bars, &primary_spec).is_err());

    let mock_ifd = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
    mock_ifd
        .iommu_ext_mode
        .store(0, std::sync::atomic::Ordering::SeqCst);
    let s_ifd = VfioChipSession::attach(mock_ifd, &primary_spec)?;
    assert_eq!(s_ifd.iommu_mode, VfioIommuMode::Iommufd);
    assert!(s_ifd.iommufd_fd.is_some());
    drop(s_ifd);

    // Iommufd rollback when open_group fails
    let mock_ifd_fail = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
    mock_ifd_fail
        .iommu_ext_mode
        .store(0, std::sync::atomic::Ordering::SeqCst);
    *mock_ifd_fail.fail_step.lock() = Some("open_group");
    assert!(VfioChipSession::attach(mock_ifd_fail, &primary_spec).is_err());

    // Exhaustive attach failure rollback branches
    let bad_bdf = VfioChipAttachSpec {
        pci_bdf: String::new(),
        ..primary_spec.clone()
    };
    assert!(VfioChipSession::attach(std::sync::Arc::clone(&mock), &bad_bdf).is_err());
    let long_bdf = VfioChipAttachSpec {
        pci_bdf: "0".repeat(32),
        ..primary_spec.clone()
    };
    assert!(VfioChipSession::attach(mock, &long_bdf).is_err());

    for step in [
        "open_container",
        "neg_container_fd",
        "api_ver_ioctl",
        "open_group",
        "neg_group_fd",
        "group_status",
        "set_container",
        "set_iommu",
        "get_device_fd",
        "neg_device_fd",
        "device_info",
        "reg_bar0",
        "reg_bar2",
        "reg_bar4",
        "reg_cfg",
        "pread_cfg",
        "pwrite_cfg",
        "mmap_bar0",
        "mmap_bar2",
        "irq_info",
        "eventfd",
        "eventfd_second",
        "set_irqs",
        "set_irqs_second",
    ] {
        let m = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
        *m.fail_step.lock() = Some(step);
        assert!(
            VfioChipSession::attach(m, &primary_spec).is_err(),
            "expected failure at step {step}"
        );
    }

    let m_ver = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
    m_ver
        .api_version
        .store(99, std::sync::atomic::Ordering::SeqCst);
    assert!(VfioChipSession::attach(m_ver, &primary_spec).is_err());

    let m_no_iommu = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
    m_no_iommu
        .iommu_ext_mode
        .store(0, std::sync::atomic::Ordering::SeqCst);
    *m_no_iommu.fail_step.lock() = Some("open_iommufd");
    assert!(VfioChipSession::attach(m_no_iommu, &primary_spec).is_err());

    let m_unviable = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
    m_unviable
        .group_viable
        .store(false, std::sync::atomic::Ordering::SeqCst);
    assert!(VfioChipSession::attach(m_unviable, &primary_spec).is_err());

    let m_non_pci = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
    m_non_pci
        .pci_flag_set
        .store(false, std::sync::atomic::Ordering::SeqCst);
    assert!(VfioChipSession::attach(m_non_pci, &primary_spec).is_err());

    let m_few_regs = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
    m_few_regs
        .num_regions
        .store(4, std::sync::atomic::Ordering::SeqCst);
    assert!(VfioChipSession::attach(m_few_regs, &primary_spec).is_err());

    let m_zero_bar0 = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
    m_zero_bar0
        .bar0_size
        .store(0, std::sync::atomic::Ordering::SeqCst);
    assert!(VfioChipSession::attach(m_zero_bar0, &primary_spec).is_err());

    let m_no_bar0 = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
    m_no_bar0
        .bar0_mappable
        .store(false, std::sync::atomic::Ordering::SeqCst);
    assert!(VfioChipSession::attach(m_no_bar0, &primary_spec).is_err());

    Ok(())
}

/// Injectable [`SyscallProvider`] for deterministic 100% branch testing of [`PhysicalHibDmaEngine`].
#[derive(Debug, Default)]
struct MockHibDmaSyscalls {
    map_calls: std::sync::atomic::AtomicU32,
    fail_on_map_call: std::sync::atomic::AtomicU32,
    fail_wait_eventfd: std::sync::atomic::AtomicBool,
    fail_numa_bind: std::sync::atomic::AtomicBool,
}

impl SyscallProvider for MockHibDmaSyscalls {
    fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
        Ok(10)
    }

    fn ioctl_device(&self, _fd: i32, _request: u64, _arg: usize) -> LibTpuResult<i32> {
        Ok(0)
    }

    fn ioctl_bytes(&self, _fd: i32, request: u64, _payload: &mut [u8]) -> LibTpuResult<i32> {
        if request == VFIO_IOMMU_MAP_DMA_IOCTL || request == GASKET_IOCTL_MAP_BUFFER {
            let call_no = self
                .map_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                + 1;
            let target_fail = self
                .fail_on_map_call
                .load(std::sync::atomic::Ordering::SeqCst);
            if target_fail != 0 && call_no == target_fail {
                return Err(LibTpuError::HardwareIoError {
                    operation: "iommu_map",
                    errno: 12,
                    message: String::from("simulated IOMMU map failure"),
                });
            }
        }
        Ok(0)
    }

    fn bind_numa_memory_node(
        &self,
        _vaddr: u64,
        _size_bytes: usize,
        _policy: NumaMemoryPolicyKind,
        _nodemask: NumaNodeMask,
    ) -> LibTpuResult<()> {
        if self
            .fail_numa_bind
            .load(std::sync::atomic::Ordering::SeqCst)
        {
            return Err(LibTpuError::HardwareIoError {
                operation: "mbind",
                errno: 22,
                message: String::from("simulated mbind error"),
            });
        }
        Ok(())
    }

    fn wait_for_interrupt_eventfd(
        &self,
        read_fd: crate::types::EventFdHandle,
        timeout_ms: i32,
    ) -> LibTpuResult<u64> {
        if self
            .fail_wait_eventfd
            .load(std::sync::atomic::Ordering::SeqCst)
        {
            return Err(LibTpuError::EventFdError {
                operation: "poll",
                errno: 110,
                message: String::from("simulated eventfd timeout"),
            });
        }
        PosixKernelDriverBackend::new().wait_for_interrupt_eventfd(read_fd, timeout_ms)
    }

    fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
        Ok(())
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase4_physical_hib_dma_engine_descriptors_tiling_and_all_error_branches()
-> LibTpuResult<()> {
    use super::super::chip_config::{PhysicalHbmPartitionMap, PhysicalHbmRegionKind};
    use super::super::linux::MsiXInterruptReactor;
    use super::super::syscall::PhysicalMmioTransport;
    use crate::config::TpuInitConfig;
    use crate::hal::KernelDriverMode;
    use crate::types::{HardwareIova, HibQueueIndex, PhysicalHbmAddr, TpuGeneration};

    // 1. 16x256 tile/untile round-trip (including non-multiple-of-16x256 edge padding) & error branches
    let rows = 19;
    let cols = 260;
    let elem_bytes = 2;
    let mut mat_bytes = vec![0_u8; rows * cols * elem_bytes];
    for (i, b) in mat_bytes.iter_mut().enumerate() {
        #[allow(clippy::cast_possible_truncation)]
        {
            *b = ((i * 13 + 7) & 0xFF) as u8;
        }
    }
    let tiled_16x256 = tile_row_major_to_16x256(&mat_bytes, rows, cols, elem_bytes)?;
    let untiled_16x256 = untile_16x256_to_row_major(&tiled_16x256, rows, cols, elem_bytes)?;
    assert_eq!(mat_bytes, untiled_16x256);

    assert!(tile_row_major_to_16x256(&mat_bytes, 0, cols, 2).is_err());
    assert!(tile_row_major_to_16x256(&mat_bytes, rows, 0, 2).is_err());
    assert!(tile_row_major_to_16x256(&mat_bytes, rows, cols, 3).is_err());
    assert!(tile_row_major_to_16x256(&[1, 2], rows, cols, 2).is_err());
    assert!(tile_row_major_to_16x256(&[], usize::MAX, 4, 4).is_err());
    assert!(untile_16x256_to_row_major(&tiled_16x256, 0, cols, 2).is_err());
    assert!(untile_16x256_to_row_major(&tiled_16x256, rows, 0, 2).is_err());
    assert!(untile_16x256_to_row_major(&tiled_16x256, rows, cols, 3).is_err());
    assert!(untile_16x256_to_row_major(&[0_u8; 64], rows, cols, 2).is_err());

    // 2. Encode generation-authentic descriptors across V2 (`jxc`), V5p (`vxc`), V6e (`gxc`), V7x (`gfc`)
    let v7x_map = PhysicalHbmPartitionMap::for_chip(TpuGeneration::V7x, true, ByteSize(4096), 4)?;
    let v7x_part = v7x_map.partition_for_core(0)?;
    let user_base = v7x_part.region(PhysicalHbmRegionKind::UserTensorPool).start;
    for generation in [
        TpuGeneration::V2,
        TpuGeneration::V4,
        TpuGeneration::V5p,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        for (dir, src, dst, remote) in [
            (
                HibDmaTransferDirection::HostToDevice,
                0x4000_0000_u64,
                user_base.0,
                None,
            ),
            (
                HibDmaTransferDirection::DeviceToHost,
                user_base.0,
                0x4000_0000_u64,
                None,
            ),
            (
                HibDmaTransferDirection::DeviceToDevice,
                user_base.0,
                user_base.0 + 4096,
                None,
            ),
            (
                HibDmaTransferDirection::DeviceToDevice,
                user_base.0,
                user_base.0 + 4096,
                Some(1),
            ),
        ] {
            let d = EncodedHibDmaHardwareDescriptor::encode(
                DeviceId(0),
                HibQueueIndex(0),
                generation,
                dir,
                src,
                dst,
                4096,
                7,
                remote,
                Some(v7x_part),
            )?;
            assert_eq!(d.byte_len, 4096);
            assert_eq!(
                d.jxc_descriptor_proto.is_some(),
                matches!(generation, TpuGeneration::V2 | TpuGeneration::V3)
            );
            if generation == TpuGeneration::V7x && dir == HibDmaTransferDirection::HostToDevice {
                assert_eq!(d.source_memory_id, 3); // `GfcDmaMemoryIdProto::DmaMemoryIdHost == 3`
            }
        }
    }

    // Descriptor validation error branches (zero len, unaligned src/dst/len, out-of-bounds src/dst HBM)
    for (dir, bad_src, bad_dst, bad_len) in [
        (
            HibDmaTransferDirection::HostToDevice,
            0x4000_0000,
            user_base.0,
            0,
        ),
        (
            HibDmaTransferDirection::HostToDevice,
            0x4000_0001,
            user_base.0,
            64,
        ),
        (
            HibDmaTransferDirection::HostToDevice,
            0x4000_0000,
            user_base.0 + 1,
            64,
        ),
        (
            HibDmaTransferDirection::HostToDevice,
            0x4000_0000,
            user_base.0,
            65,
        ),
        (
            HibDmaTransferDirection::HostToDevice,
            0x4000_0000,
            v7x_part.physical_capacity_bytes + 4096,
            4096,
        ),
        (
            HibDmaTransferDirection::DeviceToHost,
            v7x_part.physical_capacity_bytes + 4096,
            0x4000_0000,
            4096,
        ),
    ] {
        assert!(matches!(
            EncodedHibDmaHardwareDescriptor::encode(
                DeviceId(0),
                HibQueueIndex(0),
                TpuGeneration::V6e,
                dir,
                bad_src,
                bad_dst,
                bad_len,
                1,
                None,
                Some(v7x_part),
            ),
            Err(LibTpuError::PhysicalHbmDmaEngineError(_))
        ));
    }
    // Also exercise `hbm_partition == None`
    assert!(
        EncodedHibDmaHardwareDescriptor::encode(
            DeviceId(0),
            HibQueueIndex(0),
            TpuGeneration::V6e,
            HibDmaTransferDirection::HostToDevice,
            0x4000_0000,
            0x1000_0000,
            256,
            1,
            None,
            None,
        )
        .is_ok()
    );

    // 3. Full PhysicalHibDmaEngine lifecycle on both `Vfio` (loopback pages + NUMA 0) and `Gasket`
    //    (direct BAR aperture + NUMA -1), exercising staging stripes, zero-copy dynamic pinning,
    //    `(8, 128)` sub-byte INT4 & BF16 tiling, `(16, 256)` Trillium tiling, `D2D`, and `PJRT_Event_OnReady`!
    let mut bar0_words = vec![0_u64; 0x3000];
    let mut bar_hbm_bytes = vec![0_u8; 2 * 1024 * 1024];
    let mmio_t: std::sync::Arc<dyn SiliconMmioTransport> =
        std::sync::Arc::new(PhysicalMmioTransport::new(
            Some(MappedBarAperture {
                bar_index: 0,
                base_vaddr: bar0_words.as_mut_ptr() as usize,
                size: ByteSize(bar0_words.len() * 8),
                writable: true,
            }),
            None,
            None,
        ));
    let direct_ap = MappedBarAperture {
        bar_index: 2,
        base_vaddr: bar_hbm_bytes.as_mut_ptr() as usize,
        size: ByteSize(bar_hbm_bytes.len()),
        writable: true,
    };

    let mut init_cfg = TpuInitConfig {
        generation: TpuGeneration::V6e,
        premapped_buffer_size: ByteSize(16 * 4096), // 4 partitions * 16 KiB
        ..TpuInitConfig::default()
    };
    init_cfg.extra_flags.insert(
        String::from("TPU_PREMAPPED_BUFFER_PARTITION_COUNT"),
        String::from("4"),
    );
    init_cfg.extra_flags.insert(
        String::from("TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES"),
        String::from("65536"),
    );

    let trillium_map = PhysicalHbmPartitionMap::from_init_config(&init_cfg)?;
    let trillium_part = trillium_map.partition_for_core(0)?.clone();
    let reactor = std::sync::Arc::new(MsiXInterruptReactor::new());

    for (drv_mode, numa_node, use_direct_ap) in [
        (KernelDriverMode::Vfio, 0, false),
        (KernelDriverMode::Gasket, -1, true),
    ] {
        let mock_sys = std::sync::Arc::new(MockHibDmaSyscalls::default());
        let (read_ev, write_ev) = PosixKernelDriverBackend::new().create_eventfd_pair()?;
        let mut st_cfg =
            HibDmaStagingConfig::from_init_config(&init_cfg, DeviceId(0), drv_mode, 42, numa_node);
        st_cfg.completion_eventfd = Some(read_ev);
        st_cfg.loopback_signal_eventfd = Some(write_ev);

        let mut eng = PhysicalHibDmaEngine::attach(
            mock_sys,
            std::sync::Arc::clone(&mmio_t),
            std::sync::Arc::clone(&reactor),
            st_cfg,
            trillium_part.clone(),
            use_direct_ap.then_some(direct_ap),
        )?;

        let target_base = if use_direct_ap {
            trillium_part.physical_base
        } else {
            trillium_part
                .region(PhysicalHbmRegionKind::UserTensorPool)
                .start
        };

        // (a) Multi-stripe premapped staging H2D -> D2H (`32 KiB < 64 KiB` threshold, spans 2 x 16 KiB partitions!)
        let mut raw_tx = vec![0_u8; 32 * 1024];
        blake3::Hasher::new()
            .update(b"raw-multi-stripe")
            .finalize_xof()
            .fill(&mut raw_tx);
        let cb_fired = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let h2d_rep =
            eng.submit_h2d(&raw_tx, target_base, &HibDmaHostLayoutPolicy::ContiguousRaw)?;
        assert!(!h2d_rep.used_zero_copy_dynamic_pin);
        assert!(h2d_rep.descriptors_submitted >= 2);
        let cb_clone = std::sync::Arc::clone(&cb_fired);
        h2d_rep.completion_event.on_ready(move |err| {
            if err.is_none() {
                cb_clone.store(true, std::sync::atomic::Ordering::SeqCst);
            }
        });
        assert!(cb_fired.load(std::sync::atomic::Ordering::SeqCst));

        // Read back Including an unwritten page tail when !use_direct_ap to exercise zero-fill branch
        let mut raw_rx = vec![0_u8; 32 * 1024];
        let d2h_rep = eng.submit_d2h(
            target_base,
            &mut raw_rx,
            &HibDmaHostLayoutPolicy::ContiguousRaw,
        )?;
        assert!(!d2h_rep.used_zero_copy_dynamic_pin);
        assert_eq!(raw_tx, raw_rx);

        if !use_direct_ap {
            let mut unwritten_rx = vec![0xFF_u8; 4096];
            let _ = eng.submit_d2h(
                PhysicalHbmAddr(target_base.0 + 16 * 1024 * 1024),
                &mut unwritten_rx,
                &HibDmaHostLayoutPolicy::ContiguousRaw,
            )?;
            assert!(unwritten_rx.iter().all(|&b| b == 0));
        }

        // (b) Dynamic zero-copy IOMMU-pinned H2D -> D2H (`128 KiB >= 64 KiB` threshold)
        let mut zc_tx = vec![0_u8; 128 * 1024];
        blake3::Hasher::new()
            .update(b"zero-copy-128k")
            .finalize_xof()
            .fill(&mut zc_tx);
        let zc_addr = PhysicalHbmAddr(target_base.0 + 64 * 1024);
        let zc_h2d = eng.submit_h2d(&zc_tx, zc_addr, &HibDmaHostLayoutPolicy::ContiguousRaw)?;
        assert!(zc_h2d.used_zero_copy_dynamic_pin);
        assert_eq!(eng.active_zero_copy_pin_count(), 0);
        let mut zc_rx = vec![0_u8; 128 * 1024];
        let zc_d2h = eng.submit_d2h(zc_addr, &mut zc_rx, &HibDmaHostLayoutPolicy::ContiguousRaw)?;
        assert!(zc_d2h.used_zero_copy_dynamic_pin);
        assert_eq!(zc_tx, zc_rx);

        // (c) `(8, 128)` + sub-byte `S4` (`4`-bit) packing H2D -> intra-chip D2D -> untiled D2H + remote D2D
        let s4_shape = Shape::new(ElementType::S4, vec![16, 128], None, None)?;
        let mut s4_tx = vec![0_u8; s4_shape.unpadded_byte_size().0];
        for (idx, b) in s4_tx.iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            {
                *b = ((idx * 29 + 3) & 0xFF) as u8;
            }
        }
        let s4_policy = HibDmaHostLayoutPolicy::RowMajorToTpuTiled8x128(s4_shape.clone());
        let s4_src = PhysicalHbmAddr(target_base.0 + 256 * 1024);
        let s4_dst = PhysicalHbmAddr(target_base.0 + 320 * 1024);
        let _ = eng.submit_h2d(&s4_tx, s4_src, &s4_policy)?;
        let _ = eng.submit_d2d(
            s4_src,
            s4_dst,
            s4_shape.on_device_byte_size().0 as u64,
            None,
        )?;
        let _ = eng.submit_d2d(
            s4_src,
            PhysicalHbmAddr(0x0010_0000),
            s4_shape.on_device_byte_size().0 as u64,
            Some(2),
        )?;
        let mut s4_rx = vec![0_u8; s4_tx.len()];
        let _ = eng.submit_d2h(s4_dst, &mut s4_rx, &s4_policy)?;
        assert_eq!(s4_tx, s4_rx);

        // (d) `(16, 256)` Trillium tiled H2D -> D2H (both < threshold and >= threshold!)
        let tril_policy = HibDmaHostLayoutPolicy::RowMajorToTrilliumTiled16x256 {
            rows: 32,
            cols: 256,
            elem_bytes: 4, // 32 * 256 * 4 = 32 KiB (< 64 KiB)
        };
        let mut tril_small_tx = vec![0_u8; 32 * 256 * 4];
        blake3::Hasher::new()
            .update(b"tril-small")
            .finalize_xof()
            .fill(&mut tril_small_tx);
        let tril_addr = PhysicalHbmAddr(target_base.0 + 512 * 1024);
        let _ = eng.submit_h2d(&tril_small_tx, tril_addr, &tril_policy)?;
        let mut tril_small_rx = vec![0_u8; tril_small_tx.len()];
        let _ = eng.submit_d2h(tril_addr, &mut tril_small_rx, &tril_policy)?;
        assert_eq!(tril_small_tx, tril_small_rx);

        // Leave one explicit dynamic zero-copy pin active to verify `teardown` cleans up active pins!
        let manual_pin_buf = PinnedDmaBuffer::allocate(4096)?;
        let pinned_iova =
            eng.pin_zero_copy_host_buffer(manual_pin_buf.host_vaddr(), ByteSize(4096))?;
        assert_eq!(eng.active_zero_copy_pin_count(), 1);
        assert!(
            eng.unpin_zero_copy_host_buffer(
                HardwareIova(pinned_iova.0 + 4096),
                manual_pin_buf.host_vaddr()
            )
            .is_err()
        );
        eng.clear_loopback_pages();
        eng.teardown();
        eng.teardown(); // idempotent second call
        let _ = PosixKernelDriverBackend::new().close_eventfd_pair(read_ev, write_ev);
    }

    // 4. Exhaustive negative & fault-injection branches on `PhysicalHibDmaEngine`
    let base_sys = std::sync::Arc::new(MockHibDmaSyscalls::default());
    base_sys
        .fail_numa_bind
        .store(true, std::sync::atomic::Ordering::SeqCst);

    // Invalid `partition_count` and `ring_capacity_descriptors`
    let mut bad_cfg = HibDmaStagingConfig::from_init_config(
        &init_cfg,
        DeviceId(0),
        KernelDriverMode::Vfio,
        42,
        0,
    );
    bad_cfg.partition_count = 0;
    assert!(
        PhysicalHibDmaEngine::attach(
            std::sync::Arc::<MockHibDmaSyscalls>::clone(&base_sys),
            std::sync::Arc::clone(&mmio_t),
            std::sync::Arc::clone(&reactor),
            bad_cfg.clone(),
            trillium_part.clone(),
            None
        )
        .is_err()
    );
    bad_cfg.partition_count = 65;
    assert!(
        PhysicalHibDmaEngine::attach(
            std::sync::Arc::<MockHibDmaSyscalls>::clone(&base_sys),
            std::sync::Arc::clone(&mmio_t),
            std::sync::Arc::clone(&reactor),
            bad_cfg.clone(),
            trillium_part.clone(),
            None
        )
        .is_err()
    );
    bad_cfg.partition_count = 2;
    bad_cfg.ring_capacity_descriptors = 3;
    assert!(
        PhysicalHibDmaEngine::attach(
            std::sync::Arc::<MockHibDmaSyscalls>::clone(&base_sys),
            std::sync::Arc::clone(&mmio_t),
            std::sync::Arc::clone(&reactor),
            bad_cfg.clone(),
            trillium_part.clone(),
            None
        )
        .is_err()
    );
    bad_cfg.ring_capacity_descriptors = 6;
    assert!(
        PhysicalHibDmaEngine::attach(
            base_sys,
            std::sync::Arc::clone(&mmio_t),
            std::sync::Arc::clone(&reactor),
            bad_cfg,
            trillium_part.clone(),
            None
        )
        .is_err()
    );

    // Exercise silent/SR-IOV mode (`ring_mmio_doorbell_enabled = false`, `completion_eventfd = None`,
    // `loopback_signal_eventfd = None`), read-only/null/zero-size `direct_bar_aperture` filtering,
    // out-of-window `direct_bar_aperture` fallback, and x86-64 `0xFE00_0000` MSI hole skip + multi-pin!
    for filtered_ap in [
        Some(MappedBarAperture {
            bar_index: 2,
            base_vaddr: direct_ap.base_vaddr,
            size: ByteSize(4096),
            writable: false,
        }),
        Some(MappedBarAperture {
            bar_index: 2,
            base_vaddr: 0,
            size: ByteSize(4096),
            writable: true,
        }),
        Some(MappedBarAperture {
            bar_index: 2,
            base_vaddr: direct_ap.base_vaddr,
            size: ByteSize(0),
            writable: true,
        }),
    ] {
        let mut silent_cfg = HibDmaStagingConfig::from_init_config(
            &init_cfg,
            DeviceId(0),
            KernelDriverMode::Vfio,
            42,
            0,
        );
        silent_cfg.ring_mmio_doorbell_enabled = false;
        silent_cfg.dynamic_zero_copy_base_iova = HardwareIova(0xFDFF_E000);
        let mut silent_eng = PhysicalHibDmaEngine::attach(
            std::sync::Arc::new(MockHibDmaSyscalls::default()),
            std::sync::Arc::clone(&mmio_t),
            std::sync::Arc::clone(&reactor),
            silent_cfg,
            trillium_part.clone(),
            filtered_ap,
        )?;
        let u_base = trillium_part
            .region(PhysicalHbmRegionKind::UserTensorPool)
            .start;
        let _ = silent_eng.submit_h2d(
            &[1_u8; 4096],
            u_base,
            &HibDmaHostLayoutPolicy::ContiguousRaw,
        )?;
        let mut silent_rx = [0_u8; 4096];
        let _ = silent_eng.submit_d2h(
            u_base,
            &mut silent_rx,
            &HibDmaHostLayoutPolicy::ContiguousRaw,
        )?;
        let p_buf0 = PinnedDmaBuffer::allocate(4096)?;
        let p_buf1 = PinnedDmaBuffer::allocate(8192)?;
        let p_buf2 = PinnedDmaBuffer::allocate(4096)?;
        let pre_hole_iova =
            silent_eng.pin_zero_copy_host_buffer(p_buf0.host_vaddr(), ByteSize(4096))?;
        assert_eq!(pre_hole_iova, HardwareIova(0xFDFF_E000));
        let msi_skipped_iova =
            silent_eng.pin_zero_copy_host_buffer(p_buf1.host_vaddr(), ByteSize(8192))?;
        assert_eq!(msi_skipped_iova, HardwareIova(0x0001_0000_0000));
        let second_iova =
            silent_eng.pin_zero_copy_host_buffer(p_buf2.host_vaddr(), ByteSize(4096))?;
        assert_eq!(
            silent_eng.unpin_zero_copy_host_buffer(pre_hole_iova, p_buf0.host_vaddr())?,
            ByteSize(4096)
        );
        assert_eq!(
            silent_eng.unpin_zero_copy_host_buffer(msi_skipped_iova, p_buf1.host_vaddr())?,
            ByteSize(8192)
        );
        assert_eq!(silent_eng.active_zero_copy_pin_count(), 1);
        assert_eq!(
            silent_eng.unpin_zero_copy_host_buffer(second_iova, p_buf2.host_vaddr())?,
            ByteSize(4096)
        );
        assert_eq!(silent_eng.active_zero_copy_pin_count(), 0);
    }

    // Also exercise `direct_bar_aperture` out-of-window offset (> 2 MiB) falling back cleanly
    let mut ap_oob_cfg = HibDmaStagingConfig::from_init_config(
        &init_cfg,
        DeviceId(0),
        KernelDriverMode::Gasket,
        42,
        -1,
    );
    ap_oob_cfg.ring_mmio_doorbell_enabled = false;
    let mut ap_oob_eng = PhysicalHibDmaEngine::attach(
        std::sync::Arc::new(MockHibDmaSyscalls::default()),
        std::sync::Arc::clone(&mmio_t),
        std::sync::Arc::clone(&reactor),
        ap_oob_cfg,
        trillium_part.clone(),
        Some(direct_ap),
    )?;
    let high_u_addr = PhysicalHbmAddr(
        trillium_part
            .region(PhysicalHbmRegionKind::UserTensorPool)
            .start
            .0
            + 8 * 1024 * 1024,
    );
    let _ = ap_oob_eng.submit_h2d(
        &[7_u8; 4096],
        high_u_addr,
        &HibDmaHostLayoutPolicy::ContiguousRaw,
    )?;
    let mut ap_oob_rx = [0_u8; 4096];
    let _ = ap_oob_eng.submit_d2h(
        high_u_addr,
        &mut ap_oob_rx,
        &HibDmaHostLayoutPolicy::ContiguousRaw,
    )?;

    // Partial attach rollback when ring map (`call 1`) or 2nd staging partition map (`call 3`) fails
    for fail_call in [1_u32, 3_u32] {
        let fail_map_sys = std::sync::Arc::new(MockHibDmaSyscalls::default());
        fail_map_sys
            .fail_on_map_call
            .store(fail_call, std::sync::atomic::Ordering::SeqCst);
        let ok_cfg = HibDmaStagingConfig::from_init_config(
            &init_cfg,
            DeviceId(0),
            KernelDriverMode::Vfio,
            42,
            0,
        );
        assert!(
            PhysicalHibDmaEngine::attach(
                fail_map_sys,
                std::sync::Arc::clone(&mmio_t),
                std::sync::Arc::clone(&reactor),
                ok_cfg,
                trillium_part.clone(),
                None
            )
            .is_err()
        );
    }

    // Fault branches on an attached engine: bad pin args, empty/unaligned H2D/D2H, mismatched D2H shape sizes,
    // zero-copy out-of-bounds H2D/D2H, D2D out-of-bounds, eventfd timeout, and HIB DMA status CSR fault bit `0x02`!
    let fault_sys = std::sync::Arc::new(MockHibDmaSyscalls::default());
    let (f_read_ev, f_write_ev) = PosixKernelDriverBackend::new().create_eventfd_pair()?;
    let mut f_cfg = HibDmaStagingConfig::from_init_config(
        &init_cfg,
        DeviceId(0),
        KernelDriverMode::Vfio,
        42,
        0,
    );
    f_cfg.completion_eventfd = Some(f_read_ev);
    f_cfg.loopback_signal_eventfd = Some(f_write_ev);
    let mut f_eng = PhysicalHibDmaEngine::attach(
        std::sync::Arc::<MockHibDmaSyscalls>::clone(&fault_sys),
        mmio_t,
        reactor,
        f_cfg,
        trillium_part.clone(),
        None,
    )?;
    assert!(
        f_eng
            .pin_zero_copy_host_buffer(0x1001, ByteSize(4096))
            .is_err()
    );
    assert!(
        f_eng
            .pin_zero_copy_host_buffer(0x1000, ByteSize(0))
            .is_err()
    );
    assert!(
        f_eng
            .pin_zero_copy_host_buffer(0x1000, ByteSize(123))
            .is_err()
    );

    let u_start = trillium_part
        .region(PhysicalHbmRegionKind::UserTensorPool)
        .start;
    assert!(
        f_eng
            .submit_h2d(&[], u_start, &HibDmaHostLayoutPolicy::ContiguousRaw)
            .is_err()
    );
    assert!(
        f_eng
            .submit_h2d(&[1, 2, 3], u_start, &HibDmaHostLayoutPolicy::ContiguousRaw)
            .is_err()
    );
    assert!(
        f_eng
            .submit_d2h(u_start, &mut [], &HibDmaHostLayoutPolicy::ContiguousRaw)
            .is_err()
    );
    let mut odd_out = [0_u8; 3];
    assert!(
        f_eng
            .submit_d2h(
                u_start,
                &mut odd_out,
                &HibDmaHostLayoutPolicy::ContiguousRaw
            )
            .is_err()
    );

    let f32_shape = Shape::new(ElementType::F32, vec![8, 128], None, None)?;
    let mut wrong_out = [0_u8; 16];
    assert!(
        f_eng
            .submit_d2h(
                u_start,
                &mut wrong_out,
                &HibDmaHostLayoutPolicy::RowMajorToTpuTiled8x128(f32_shape)
            )
            .is_err()
    );
    for (bad_r, bad_c, bad_eb) in [(0, 256, 4), (16, 0, 4), (16, 256, 3), (16, 256, 4)] {
        assert!(
            f_eng
                .submit_d2h(
                    u_start,
                    &mut wrong_out,
                    &HibDmaHostLayoutPolicy::RowMajorToTrilliumTiled16x256 {
                        rows: bad_r,
                        cols: bad_c,
                        elem_bytes: bad_eb
                    }
                )
                .is_err()
        );
    }

    // Out-of-bounds zero-copy H2D, zero-copy D2H, and D2D
    let big_buf = vec![0_u8; 128 * 1024];
    let oob_hbm = PhysicalHbmAddr(trillium_part.physical_capacity_bytes + 4096);
    assert!(
        f_eng
            .submit_h2d(&big_buf, oob_hbm, &HibDmaHostLayoutPolicy::ContiguousRaw)
            .is_err()
    );
    let mut big_out = vec![0_u8; 128 * 1024];
    assert!(
        f_eng
            .submit_d2h(
                oob_hbm,
                &mut big_out,
                &HibDmaHostLayoutPolicy::ContiguousRaw
            )
            .is_err()
    );
    assert!(f_eng.submit_d2d(u_start, oob_hbm, 4096, None).is_err());

    // Eventfd timeout fault on both H2D and zero-copy D2H
    fault_sys
        .fail_wait_eventfd
        .store(true, std::sync::atomic::Ordering::SeqCst);
    assert!(matches!(
        f_eng.submit_h2d(
            &[0_u8; 4096],
            u_start,
            &HibDmaHostLayoutPolicy::ContiguousRaw
        ),
        Err(LibTpuError::PhysicalHbmDmaEngineError(_))
    ));
    let _ = PosixKernelDriverBackend::new().read_eventfd(f_read_ev);
    assert!(matches!(
        f_eng.submit_d2h(
            u_start,
            &mut big_out,
            &HibDmaHostLayoutPolicy::ContiguousRaw
        ),
        Err(LibTpuError::PhysicalHbmDmaEngineError(_))
    ));
    let _ = PosixKernelDriverBackend::new().read_eventfd(f_read_ev);
    fault_sys
        .fail_wait_eventfd
        .store(false, std::sync::atomic::Ordering::SeqCst);

    // HIB DMA status CSR PF-masked `u64::MAX` (succeeds cleanly) vs. IOVA page-fault bit `0x02` (errors!)
    if let Some(status_slot) =
        bar0_words.get_mut(usize::try_from(BAR0_HIB_DMA_RING_STATUS_OFFSET / 8).unwrap_or(0))
    {
        *status_slot = u64::MAX;
    }
    assert!(
        f_eng
            .submit_h2d(
                &[0_u8; 4096],
                u_start,
                &HibDmaHostLayoutPolicy::ContiguousRaw
            )
            .is_ok()
    );
    if let Some(status_slot) =
        bar0_words.get_mut(usize::try_from(BAR0_HIB_DMA_RING_STATUS_OFFSET / 8).unwrap_or(0))
    {
        *status_slot = 0x02;
    }
    assert!(matches!(
        f_eng.submit_h2d(
            &[0_u8; 4096],
            u_start,
            &HibDmaHostLayoutPolicy::ContiguousRaw
        ),
        Err(LibTpuError::PhysicalHbmDmaEngineError(_))
    ));

    // Verify HugepageStagingPool::register_buffer does not assign a recycled 2 MiB slab to a
    // 4 KiB buffer, while a >= 2 MiB request reuses a recycled hugepage-aligned slab.
    let mut pool = HugepageStagingPool::new();
    let big_slab = PinnedDmaBuffer::allocate_with_mapper(2_100_000, true, &mut |sz, _| {
        os_mmap_anonymous(sz, false)
    })?;
    assert_eq!(big_slab.capacity(), 4_194_304);
    pool.recycle_buffer(big_slab);
    let (_, small_cap) = pool.register_buffer(DeviceId(0), DeviceAddress(0x1000), 4096)?;
    assert_eq!(small_cap, 4096);
    let (_, huge_reused_cap) =
        pool.register_buffer(DeviceId(0), DeviceAddress(0x0040_0000), 2_100_000)?;
    assert_eq!(huge_reused_cap, 4_194_304);
    let _ = PosixKernelDriverBackend::new().close_eventfd_pair(f_read_ev, f_write_ev);
    Ok(())
}
