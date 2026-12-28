//! `MockGasketAndVfioSyscalls`, pure Gasket multi-chip driver, and `PhysicalPosixHardwareBackend` tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::proto::{ProgramRelocationProtoExt as _, ProtoSchemaMessage as _};

/// Stateful mock [`SyscallProvider`] verifying pure-hardware [`GasketMultiChipDriver`] and
/// [`PhysicalPosixHardwareBackend`] (`is_hardware_emulated_device() == false`).
#[derive(Debug)]
pub(super) struct MockGasketAndVfioSyscalls {
    pub(super) next_fd: AtomicI32,
    pub(super) fail_step: parking_lot::Mutex<Option<&'static str>>,
    pub(super) use_legacy_eventfd: std::sync::atomic::AtomicBool,
    pub(super) real_posix_flag: std::sync::atomic::AtomicBool,
    pub(super) total_pt_entries: std::sync::atomic::AtomicU64,
    pub(super) simple_pt_size: std::sync::atomic::AtomicU64,
    pub(super) eventfd_calls: std::sync::atomic::AtomicUsize,
    pub(super) irq_calls: std::sync::atomic::AtomicUsize,
    pub(super) sysfs_owned_file: parking_lot::Mutex<Option<std::path::PathBuf>>,
    pub(super) keep_owned_on_close: std::sync::atomic::AtomicBool,
}

use std::sync::atomic::AtomicI32;

impl MockGasketAndVfioSyscalls {
    pub(super) fn new() -> Self {
        Self {
            next_fd: AtomicI32::new(50),
            fail_step: parking_lot::Mutex::new(None),
            use_legacy_eventfd: std::sync::atomic::AtomicBool::new(false),
            real_posix_flag: std::sync::atomic::AtomicBool::new(false),
            total_pt_entries: std::sync::atomic::AtomicU64::new(8192),
            simple_pt_size: std::sync::atomic::AtomicU64::new(2048),
            eventfd_calls: std::sync::atomic::AtomicUsize::new(0),
            irq_calls: std::sync::atomic::AtomicUsize::new(0),
            sysfs_owned_file: parking_lot::Mutex::new(None),
            keep_owned_on_close: std::sync::atomic::AtomicBool::new(false),
        }
    }
}

impl SyscallProvider for MockGasketAndVfioSyscalls {
    fn open_device(&self, path: &str) -> LibTpuResult<i32> {
        let fail = *self.fail_step.lock();
        if fail == Some("open") {
            return Err(LibTpuError::HardwareIoError {
                operation: "open",
                errno: 2,
                message: format!("open failed: {path}"),
            });
        }
        if fail == Some("neg_fd") {
            return Ok(-3);
        }
        if fail != Some("leave_unowned")
            && let Some(ref p) = *self.sysfs_owned_file.lock()
        {
            let _ = std::fs::write(p, "1\n");
        }
        Ok(self.next_fd.fetch_add(1, Ordering::SeqCst))
    }

    fn ioctl_device(&self, _fd: i32, _request: u64, _payload_size: usize) -> LibTpuResult<i32> {
        Ok(0)
    }

    fn ioctl_int(&self, _fd: i32, request: u64, arg_val: usize) -> LibTpuResult<i32> {
        if request == VFIO_GET_API_VERSION {
            return Ok(0);
        }
        if request == VFIO_CHECK_EXTENSION && arg_val == VFIO_TYPE1v2_IOMMU {
            return Ok(1);
        }
        Ok(0)
    }

    #[allow(clippy::too_many_lines)]
    fn ioctl_bytes(&self, _fd: i32, request: u64, payload: &mut [u8]) -> LibTpuResult<i32> {
        use super::super::registers::{
            GASKET_IOCTL_REGISTER_INTERRUPT, GASKET_IOCTL_SIMPLE_PAGE_TABLE_SIZE,
            VFIO_DEVICE_FLAGS_PCI, VFIO_GROUP_FLAGS_VIABLE, VFIO_REGION_INFO_FLAG_MMAP,
            VFIO_REGION_INFO_FLAG_READ, VFIO_REGION_INFO_FLAG_WRITE, VfioDeviceInfoIoctl,
            VfioGroupStatusIoctl, VfioIrqInfoIoctl, VfioRegionInfoIoctl,
        };
        let fail = *self.fail_step.lock();
        match request {
            GASKET_IOCTL_NUMBER_PAGE_TABLES => {
                if fail == Some("num_pts") {
                    return Err(LibTpuError::IoctlFailed {
                        request,
                        errno: 22,
                        message: String::from("num_pts failed"),
                    });
                }
                payload.copy_from_slice(&1_u64.to_le_bytes());
                Ok(0)
            }
            GASKET_IOCTL_PAGE_TABLE_SIZE => {
                if fail == Some("pt_size") {
                    return Err(LibTpuError::IoctlFailed {
                        request,
                        errno: 22,
                        message: String::from("pt_size failed"),
                    });
                }
                let mut pt: GasketPageTableIoctl = bytemuck::pod_read_unaligned(payload);
                pt.size = self.total_pt_entries.load(Ordering::SeqCst);
                payload.copy_from_slice(bytemuck::bytes_of(&pt));
                Ok(0)
            }
            GASKET_IOCTL_SIMPLE_PAGE_TABLE_SIZE => {
                let mut pt: GasketPageTableIoctl = bytemuck::pod_read_unaligned(payload);
                pt.size = self.simple_pt_size.load(Ordering::SeqCst);
                payload.copy_from_slice(bytemuck::bytes_of(&pt));
                Ok(0)
            }
            GASKET_IOCTL_PARTITION_PAGE_TABLE => {
                if fail == Some("partition_pt") {
                    return Err(LibTpuError::IoctlFailed {
                        request,
                        errno: 22,
                        message: String::from("partition failed"),
                    });
                }
                Ok(0)
            }
            GASKET_IOCTL_REGISTER_INTERRUPT => {
                let nth = self.irq_calls.fetch_add(1, Ordering::SeqCst);
                if self.use_legacy_eventfd.load(Ordering::SeqCst)
                    || fail == Some("irq_both_fail")
                    || (fail == Some("irq_u64_fallback") && (nth % 2) == 0)
                    || (fail == Some("irq_both_fail_second") && nth >= 1)
                {
                    return Err(LibTpuError::IoctlFailed {
                        request,
                        errno: 25,
                        message: String::from("ENOTTY"),
                    });
                }
                Ok(0)
            }
            GASKET_IOCTL_SET_EVENTFD => {
                if fail == Some("irq_both_fail") || fail == Some("irq_both_fail_second") {
                    return Err(LibTpuError::IoctlFailed {
                        request,
                        errno: 22,
                        message: String::from("set_eventfd failed"),
                    });
                }
                Ok(0)
            }
            GASKET_IOCTL_MAP_BUFFER => {
                if fail == Some("gasket_map") {
                    return Err(LibTpuError::IoctlFailed {
                        request,
                        errno: 12,
                        message: String::from("gasket_map failed"),
                    });
                }
                Ok(0)
            }
            GASKET_IOCTL_UNMAP_BUFFER => {
                if fail == Some("gasket_unmap") {
                    return Err(LibTpuError::IoctlFailed {
                        request,
                        errno: 22,
                        message: String::from("gasket_unmap failed"),
                    });
                }
                Ok(0)
            }
            VFIO_GROUP_GET_STATUS => {
                let st = VfioGroupStatusIoctl {
                    argsz: 8,
                    flags: VFIO_GROUP_FLAGS_VIABLE,
                };
                payload.copy_from_slice(bytemuck::bytes_of(&st));
                Ok(0)
            }
            VFIO_GROUP_GET_DEVICE_FD => Ok(self.next_fd.fetch_add(1, Ordering::SeqCst)),
            VFIO_DEVICE_GET_INFO => {
                let di = VfioDeviceInfoIoctl {
                    argsz: 16,
                    flags: VFIO_DEVICE_FLAGS_PCI,
                    num_regions: 9,
                    num_irqs: 5,
                };
                payload.copy_from_slice(bytemuck::bytes_of(&di));
                Ok(0)
            }
            VFIO_DEVICE_GET_REGION_INFO => {
                let mut ri: VfioRegionInfoIoctl = bytemuck::pod_read_unaligned(payload);
                ri.flags = VFIO_REGION_INFO_FLAG_READ
                    | VFIO_REGION_INFO_FLAG_WRITE
                    | VFIO_REGION_INFO_FLAG_MMAP;
                ri.size = 65_536;
                ri.offset = u64::from(ri.index) * 0x1000_0000;
                payload.copy_from_slice(bytemuck::bytes_of(&ri));
                Ok(0)
            }
            VFIO_DEVICE_GET_IRQ_INFO => {
                let mut ii: VfioIrqInfoIoctl = bytemuck::pod_read_unaligned(payload);
                ii.flags = 1;
                ii.count = 5;
                payload.copy_from_slice(bytemuck::bytes_of(&ii));
                Ok(0)
            }
            _ => Ok(0),
        }
    }

    fn mmap_device_region(
        &self,
        _fd: crate::types::FileDescriptor,
        bar_index: u8,
        size: ByteSize,
        _offset_bytes: u64,
    ) -> LibTpuResult<MappedBarAperture> {
        let fail = *self.fail_step.lock();
        if (fail == Some("mmap_bar0") && bar_index == 0)
            || (fail == Some("mmap_bar2") && bar_index == 2)
        {
            return Err(LibTpuError::HardwareIoError {
                operation: "mmap",
                errno: 12,
                message: String::from("mmap failed"),
            });
        }
        let capped = ByteSize(size.0.clamp(4096, 65_536));
        let mut ap = PosixKernelDriverBackend::new()
            .mmap_bar_aperture(crate::types::FileDescriptor(-1), capped)?;
        ap.bar_index = bar_index;
        Ok(ap)
    }

    fn create_nonblocking_eventfd(&self) -> LibTpuResult<EventFdHandle> {
        let nth = self.eventfd_calls.fetch_add(1, Ordering::SeqCst);
        let fail = *self.fail_step.lock();
        if fail == Some("eventfd") || (fail == Some("eventfd_second") && nth == 1) {
            return Err(LibTpuError::EventFdError {
                operation: "eventfd2",
                errno: 24,
                message: String::from("eventfd failed"),
            });
        }
        Ok(EventFdHandle(self.next_fd.fetch_add(1, Ordering::SeqCst)))
    }

    fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
        if !self.keep_owned_on_close.load(Ordering::SeqCst)
            && let Some(ref p) = *self.sysfs_owned_file.lock()
        {
            let _ = std::fs::write(p, "0\n");
        }
        Ok(())
    }

    fn is_real_posix_kernel_driver(&self) -> bool {
        self.real_posix_flag.load(Ordering::SeqCst)
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_pure_gasket_driver_physical_backend_and_target_modes() -> LibTpuResult<()> {
    use super::super::syscall::SiliconMmioTransport as _;
    use crate::config::{ExecutionBackendProvenance, TpuExecutionTargetMode};
    use crate::types::HardwareIova;

    let parsed = parse_gasket_sysfs_bar_map(
        "0: 0x0\n2: 0x10000000\n4: 16777216\nmalformed\n9: nope\nxx: 0x1\n",
    );
    assert_eq!(parsed.get(&0), Some(&0));
    assert_eq!(parsed.get(&2), Some(&0x1000_0000));
    assert_eq!(parsed.get(&4), Some(&16_777_216));

    let tmp = std::env::temp_dir().join(format!(
        "ltpu_phys_backend_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let sysfs_accel0 = tmp.join("sys_accel0");
    let sysfs_dev0 = sysfs_accel0.join("device");
    std::fs::create_dir_all(&sysfs_dev0)?;
    let owned_path = sysfs_dev0.join("is_device_owned");
    std::fs::write(&owned_path, "0\n")?;
    std::fs::write(sysfs_accel0.join("bar_offsets"), "0: 0x0\n2: 0x10000000\n")?;
    std::fs::write(sysfs_accel0.join("bar_sizes"), "0: 0x10000\n2: 0x10000\n")?;

    assert_eq!(GasketChipSession::probe_is_device_owned(None), None);
    let alt_sysfs = tmp.join("alt_sysfs");
    std::fs::create_dir_all(&alt_sysfs)?;
    assert_eq!(
        GasketChipSession::probe_is_device_owned(Some(&alt_sysfs)),
        None
    );
    std::fs::write(alt_sysfs.join("is_device_owned"), "maybe\n")?;
    assert_eq!(
        GasketChipSession::probe_is_device_owned(Some(&alt_sysfs)),
        None
    );
    std::fs::write(alt_sysfs.join("is_device_owned"), "1\n")?;
    assert_eq!(
        GasketChipSession::probe_is_device_owned(Some(&alt_sysfs)),
        Some(true)
    );
    std::fs::write(
        alt_sysfs.join("user_mem_ranges"),
        "0: 0x10000\n2: 0x10000\n",
    )?;

    let mock = Arc::new(MockGasketAndVfioSyscalls::new());
    *mock.sysfs_owned_file.lock() = Some(owned_path.clone());
    let dyn_mock: Arc<dyn SyscallProvider> = Arc::<MockGasketAndVfioSyscalls>::clone(&mock);

    assert!(GasketMultiChipDriver::attach_chips(&dyn_mock, &[]).is_err());

    // Real character device (`/dev/null`) remaining `is_device_owned == 0` on open -> rejected
    *mock.fail_step.lock() = Some("leave_unowned");
    let char_unowned_spec = GasketChipAttachSpec {
        chip_ordinal: 0,
        device_ids: vec![DeviceId(0)],
        accel_path: String::from("/dev/null"),
        sysfs_accel_dir: Some(sysfs_accel0.clone()),
        requested_interrupt_vectors: 1,
        requested_simple_entries: None,
    };
    #[cfg(unix)]
    assert!(GasketChipSession::attach(Arc::clone(&dyn_mock), &char_unowned_spec).is_err());
    #[cfg(not(unix))]
    GasketChipSession::attach(Arc::clone(&dyn_mock), &char_unowned_spec)?.teardown();
    *mock.fail_step.lock() = None;
    // Real character device (`/dev/null`) transitioning `is_device_owned` 0 -> 1 succeeds!
    let char_owned_ok = GasketChipSession::attach(Arc::clone(&dyn_mock), &char_unowned_spec)?;
    char_owned_ok.teardown_and_verify_unowned()?;

    // Attach without sysfs_accel_dir (`None`) + simple_pt_size == 0 fallback + explicit simple entries
    mock.simple_pt_size.store(0, Ordering::SeqCst);
    let nosys_spec = GasketChipAttachSpec {
        chip_ordinal: 0,
        device_ids: vec![DeviceId(0)],
        accel_path: String::from("/dev/accel_nosys"),
        sysfs_accel_dir: None,
        requested_interrupt_vectors: 1,
        requested_simple_entries: Some(1024),
    };
    let s_nosys = GasketChipSession::attach(Arc::clone(&dyn_mock), &nosys_spec)?;
    assert_eq!(s_nosys.simple_page_table_entries, 1024);
    drop(s_nosys);

    // Attach with `user_mem_ranges` fallback & `simple_pt_size > total_entries` fallback
    std::fs::write(alt_sysfs.join("is_device_owned"), "0\n")?;
    mock.simple_pt_size.store(99_999, Ordering::SeqCst);
    let alt_spec = GasketChipAttachSpec {
        chip_ordinal: 0,
        device_ids: vec![DeviceId(0)],
        accel_path: String::from("/dev/accel_alt"),
        sysfs_accel_dir: Some(alt_sysfs),
        requested_interrupt_vectors: 0,
        requested_simple_entries: None,
    };
    let s_alt = GasketChipSession::attach(Arc::clone(&dyn_mock), &alt_spec)?;
    assert_eq!(s_alt.simple_page_table_entries, 4096);
    drop(s_alt);
    mock.simple_pt_size.store(2048, Ordering::SeqCst);
    std::fs::write(&owned_path, "0\n")?;

    let spec0 = GasketChipAttachSpec {
        chip_ordinal: 0,
        device_ids: vec![DeviceId(0), DeviceId(1)],
        accel_path: String::from("/dev/accel0"),
        sysfs_accel_dir: Some(sysfs_accel0.clone()),
        requested_interrupt_vectors: 4,
        requested_simple_entries: None,
    };
    let g_specs = vec![spec0.clone()];
    let g_drv = GasketMultiChipDriver::attach_chips(&dyn_mock, &g_specs)?;
    assert!(g_drv.chip_for_device(DeviceId(99)).is_err());
    let chip0 = g_drv.chip_for_device(DeviceId(0))?;
    assert_eq!(
        GasketChipSession::probe_is_device_owned(Some(&sysfs_accel0)),
        Some(true)
    );
    assert_eq!(chip0.simple_page_table_entries, 2048);

    // Reject opening an already-owned Gasket device
    assert!(GasketChipSession::attach(Arc::clone(&dyn_mock), &spec0).is_err());

    let chip0_mmio = chip0.physical_mmio_transport();
    chip0_mmio.write_gcsr_u64(0, MmioOffset(0x20), 0x1122_3344)?;
    assert_eq!(chip0_mmio.read_gcsr_u64(0, MmioOffset(0x20))?, 0x1122_3344);

    assert!(
        chip0
            .map_dma_buffer(HardwareIova(0x10_0000), 0x1000, ByteSize(0))
            .is_err()
    );
    assert!(
        chip0
            .map_dma_buffer(HardwareIova(0x123), 0x1000, ByteSize(4096))
            .is_err()
    );
    assert!(
        chip0
            .map_dma_buffer(HardwareIova(0x10_0000), 0x1001, ByteSize(4096))
            .is_err()
    );
    assert!(
        chip0
            .map_dma_buffer(HardwareIova(0x10_0000), 0x1000, ByteSize(4097))
            .is_err()
    );
    *mock.fail_step.lock() = Some("gasket_map");
    assert!(
        chip0
            .map_dma_buffer(HardwareIova(0x10_0000), 0x20_0000, ByteSize(4096))
            .is_err()
    );
    *mock.fail_step.lock() = None;
    chip0.map_dma_buffer(HardwareIova(0x10_0000), 0x20_0000, ByteSize(4096))?;
    chip0.map_dma_buffer(HardwareIova(0x20_0000), 0x30_0000, ByteSize(8192))?;
    *mock.fail_step.lock() = Some("gasket_unmap");
    assert!(chip0.unmap_dma_buffer(HardwareIova(0x10_0000)).is_err());
    *mock.fail_step.lock() = None;
    assert_eq!(
        chip0.unmap_dma_buffer(HardwareIova(0x20_0000))?,
        ByteSize(8192)
    );
    assert!(chip0.unmap_dma_buffer(HardwareIova(0x20_0000)).is_err());
    chip0.map_dma_buffer(HardwareIova(0x30_0000), 0x40_0000, ByteSize(4096))?;

    chip0.teardown_and_verify_unowned()?;
    chip0.teardown(); // idempotent second call
    assert_eq!(
        GasketChipSession::probe_is_device_owned(Some(&sysfs_accel0)),
        Some(false)
    );
    drop(g_drv);

    // Legacy SET_EVENTFD fallback + sticky ownership error detection
    mock.use_legacy_eventfd.store(true, Ordering::SeqCst);
    mock.keep_owned_on_close.store(true, Ordering::SeqCst);
    let s_legacy = GasketChipSession::attach(Arc::clone(&dyn_mock), &spec0)?;
    assert!(s_legacy.teardown_and_verify_unowned().is_err());
    mock.keep_owned_on_close.store(false, Ordering::SeqCst);
    mock.use_legacy_eventfd.store(false, Ordering::SeqCst);
    std::fs::write(&owned_path, "0\n")?;

    // Default Cloud TPU attach (`requested_simple_entries == None`) must NOT call `GASKET_IOCTL_PARTITION_PAGE_TABLE`
    *mock.fail_step.lock() = Some("partition_pt");
    let s_nopart = GasketChipSession::attach(Arc::clone(&dyn_mock), &spec0)?;
    s_nopart.teardown_and_verify_unowned()?;
    *mock.fail_step.lock() = None;

    // 4x`u64` `GASKET_IOCTL_REGISTER_INTERRUPT` fallback + real-POSIX graceful IRQ skip & BAR geometry
    *mock.fail_step.lock() = Some("irq_u64_fallback");
    mock.irq_calls.store(0, Ordering::SeqCst);
    let s_u64_irq = GasketChipSession::attach(Arc::clone(&dyn_mock), &spec0)?;
    assert_eq!(s_u64_irq.interrupt_eventfds.len(), 4);
    s_u64_irq.teardown_and_verify_unowned()?;

    mock.real_posix_flag.store(true, Ordering::SeqCst);
    *mock.fail_step.lock() = Some("irq_both_fail");
    let real_nosys_spec = GasketChipAttachSpec {
        chip_ordinal: 0,
        device_ids: vec![DeviceId(0)],
        accel_path: String::from("/dev/accel_real_nosys"),
        sysfs_accel_dir: None,
        requested_interrupt_vectors: 1,
        requested_simple_entries: None,
    };
    let s_real_skip_irq = GasketChipSession::attach(Arc::clone(&dyn_mock), &real_nosys_spec)?;
    assert_eq!(s_real_skip_irq.interrupt_eventfds.len(), 0);
    s_real_skip_irq.map_dma_buffer(HardwareIova(0x1_0000_0000), 0x10_0000, ByteSize(67_108_864))?;
    assert_eq!(
        s_real_skip_irq.unmap_dma_buffer(HardwareIova(0x1_0000_0000))?,
        ByteSize(67_108_864)
    );
    drop(s_real_skip_irq);
    std::fs::write(&owned_path, "0\n")?;
    mock.real_posix_flag.store(false, Ordering::SeqCst);
    *mock.fail_step.lock() = None;

    // Gasket ATT in-place remap, LRU eviction (`256 KiB` min ATT = `2 x 128 KiB` slabs), evicted unmap, and oversized map
    mock.total_pt_entries.store(64, Ordering::SeqCst);
    let lru_spec = GasketChipAttachSpec {
        chip_ordinal: 0,
        device_ids: vec![DeviceId(0)],
        accel_path: String::from("/dev/accel_lru"),
        sysfs_accel_dir: None,
        requested_interrupt_vectors: 0,
        requested_simple_entries: None,
    };
    let s_lru = GasketChipSession::attach(Arc::clone(&dyn_mock), &lru_spec)?;
    s_lru.map_dma_buffer(HardwareIova(0x1_0000_0000), 0x10_0000, ByteSize(131_072))?;
    s_lru.map_dma_buffer(HardwareIova(0x1_0000_0000), 0x11_0000, ByteSize(131_072))?; // in-place remap
    s_lru.map_dma_buffer(HardwareIova(0x2_0000_0000), 0x20_0000, ByteSize(131_072))?;
    s_lru.map_dma_buffer(HardwareIova(0x3_0000_0000), 0x30_0000, ByteSize(131_072))?; // evicts `0x1_0000_0000`
    assert_eq!(
        s_lru.unmap_dma_buffer(HardwareIova(0x1_0000_0000))?,
        ByteSize(0)
    );
    assert!(
        s_lru
            .map_dma_buffer(HardwareIova(0x4_0000_0000), 0x40_0000, ByteSize(524_288))
            .is_err()
    );
    drop(s_lru);
    mock.total_pt_entries.store(8192, Ordering::SeqCst);
    std::fs::write(&owned_path, "0\n")?;

    let mut spec_with_part = spec0.clone();
    spec_with_part.requested_simple_entries = Some(1024);
    for step in [
        "open",
        "neg_fd",
        "mmap_bar0",
        "mmap_bar2",
        "num_pts",
        "pt_size",
        "partition_pt",
        "eventfd",
        "eventfd_second",
        "irq_both_fail",
        "irq_both_fail_second",
    ] {
        std::fs::write(&owned_path, "0\n")?;
        mock.eventfd_calls.store(0, Ordering::SeqCst);
        mock.irq_calls.store(0, Ordering::SeqCst);
        *mock.fail_step.lock() = Some(step);
        let target_spec = if step == "partition_pt" {
            &spec_with_part
        } else {
            &spec0
        };
        assert!(
            GasketChipSession::attach(Arc::clone(&dyn_mock), target_spec).is_err(),
            "expected failure at step {step}"
        );
    }
    *mock.fail_step.lock() = None;
    std::fs::write(&owned_path, "0\n")?;

    // PhysicalPosixHardwareBackend + GoldenTraceReplayMmioTransport + provenance verification
    let g_drv2 = GasketMultiChipDriver::attach_chips(&dyn_mock, &g_specs)?;
    let g0_fd = g_drv2.chips.first().map_or(1, |c| c.accel_fd.as_raw_fd());
    let mut phys_be =
        PhysicalPosixHardwareBackend::from_gasket_driver(Arc::clone(&dyn_mock), g_drv2);
    let mut g_map_req = GasketPageTableIoctl {
        page_table_index: 0,
        size: 4096,
        host_address: 0x50_0000,
        device_address: 0x4_1000_0000,
    };
    let mut short_g_buf = [0_u8; 8];
    let _ = phys_be.ioctl_bytes(g0_fd, GASKET_IOCTL_MAP_BUFFER, &mut short_g_buf)?;
    let _ = phys_be.ioctl_bytes(
        g0_fd,
        GASKET_IOCTL_MAP_BUFFER,
        bytemuck::bytes_of_mut(&mut g_map_req),
    )?;
    let _ = phys_be.ioctl_bytes(
        999,
        GASKET_IOCTL_UNMAP_BUFFER,
        bytemuck::bytes_of_mut(&mut g_map_req),
    )?;
    let empty_gasket_be = PhysicalPosixHardwareBackend::from_gasket_driver(
        Arc::clone(&dyn_mock),
        GasketMultiChipDriver {
            chips: Vec::new(),
            device_to_chip_idx: BTreeMap::new(),
        },
    );
    let _ = empty_gasket_be.ioctl_bytes(
        7,
        GASKET_IOCTL_MAP_BUFFER,
        bytemuck::bytes_of_mut(&mut g_map_req),
    )?;
    assert!(!phys_be.is_hardware_emulated_device());
    assert!(phys_be.is_real_posix_kernel_driver());
    phys_be.mmio_write_u64(0, MmioOffset(0x10), 0x7788_99AA)?;
    assert_eq!(phys_be.mmio_read_u64(0, MmioOffset(0x10))?, 0x7788_99AA);

    let golden = Arc::new(GoldenTraceReplayMmioTransport::new(vec![
        GoldenMmioStep {
            kind: GoldenMmioStepKind::Write,
            bar_index: 2,
            offset: MmioOffset(0x80),
            value: 0x42,
        },
        GoldenMmioStep {
            kind: GoldenMmioStepKind::Read,
            bar_index: 2,
            offset: MmioOffset(0x88),
            value: 0x1,
        },
    ]));
    let dyn_golden: Arc<dyn SiliconMmioTransport> =
        Arc::<GoldenTraceReplayMmioTransport>::clone(&golden);
    phys_be.set_chip_mmio_transport(99, Arc::<GoldenTraceReplayMmioTransport>::clone(&golden));
    phys_be.set_chip_mmio_transport(0, dyn_golden);
    phys_be.mmio_write_u64(2, MmioOffset(0x80), 0x42)?;
    assert_eq!(phys_be.mmio_read_u64(2, MmioOffset(0x88))?, 0x1);
    assert!(golden.is_complete());
    let _ = phys_be.open_device("/dev/accel0")?;
    let _ = phys_be.ioctl_device(1, 0, 8)?;
    let mut ioctl_buf = [0_u8; 8];
    let _ = phys_be.ioctl_bytes(1, 0, &mut ioctl_buf)?;
    let _ = phys_be.ioctl_int(1, 0, 0)?;
    let mut rw_buf = [0_u8; 2];
    let _ = phys_be.pread_device(1, &mut rw_buf, 0)?;
    let _ = phys_be.pwrite_device(1, &rw_buf, 0)?;
    phys_be.mmio_transports.clear();
    assert!(phys_be.mmio_read_u64(0, MmioOffset(0)).is_err());
    assert!(phys_be.mmio_write_u64(0, MmioOffset(0), 1).is_err());
    phys_be.close_device(1)?;
    phys_be.close_device(1)?; // idempotent second close
    assert!(phys_be.mmio_read_u64(0, MmioOffset(0)).is_err());
    assert!(phys_be.mmio_write_u64(0, MmioOffset(0), 1).is_err());

    // Exercise VFIO-backed PhysicalPosixHardwareBackend::ioctl_bytes (DMA vs non-DMA routing)
    let vfio_drv_direct = VfioMultiChipDriver::attach_chips(
        &dyn_mock,
        &[
            VfioChipAttachSpec {
                chip_ordinal: 0,
                device_ids: vec![DeviceId(0)],
                iommu_group_id: 0,
                pci_bdf: String::from("0000:00:08.0"),
                requested_msix_vectors: 1,
            },
            VfioChipAttachSpec {
                chip_ordinal: 1,
                device_ids: vec![DeviceId(1)],
                iommu_group_id: 1,
                pci_bdf: String::from("0000:00:09.0"),
                requested_msix_vectors: 1,
            },
        ],
    )?;
    let chip1_dev_fd = vfio_drv_direct
        .chips
        .get(1)
        .map_or(1, |c| c.device_fd.as_raw_fd());
    let chip1_cnt_fd = vfio_drv_direct
        .chips
        .get(1)
        .map_or(1, |c| c.container_fd.as_raw_fd());
    let vfio_phys_be =
        PhysicalPosixHardwareBackend::from_vfio_driver(Arc::clone(&dyn_mock), vfio_drv_direct);
    let mut dma_payload = [0_u8; 32];
    let mut unmap_payload = [0_u8; 24];
    let mut reset_payload = [0_u8; 4];
    let _ = vfio_phys_be.ioctl_bytes(chip1_dev_fd, VFIO_IOMMU_MAP_DMA_IOCTL, &mut dma_payload)?;
    let _ = vfio_phys_be.ioctl_bytes(chip1_cnt_fd, VFIO_IOMMU_MAP_DMA_IOCTL, &mut dma_payload)?;
    let _ = vfio_phys_be.ioctl_bytes(1, VFIO_IOMMU_MAP_DMA_IOCTL, &mut dma_payload)?;
    let _ = vfio_phys_be.ioctl_bytes(1, VFIO_IOMMU_UNMAP_DMA_IOCTL, &mut unmap_payload)?;
    let _ = vfio_phys_be.ioctl_bytes(1, 0x3B6F, &mut reset_payload)?;
    vfio_phys_be.close_device(1)?;

    // Also cover empty `vfio.chips` fallback in `PhysicalPosixHardwareBackend::ioctl_bytes`
    let empty_vfio_be = PhysicalPosixHardwareBackend::from_vfio_driver(
        Arc::clone(&dyn_mock),
        VfioMultiChipDriver {
            chips: Vec::new(),
            device_to_chip_idx: BTreeMap::new(),
        },
    );
    let _ = empty_vfio_be.ioctl_bytes(7, VFIO_IOMMU_MAP_DMA_IOCTL, &mut dma_payload)?;

    // Verify `try_create_default_hal_with_syscalls` across all 3 TpuExecutionTargetModes
    let empty_pci = tmp.join("empty_pci");
    let dev_dir = tmp.join("dev");
    std::fs::create_dir_all(&empty_pci)?;
    std::fs::create_dir_all(dev_dir.join("vfio"))?;
    std::fs::write(dev_dir.join("vfio/vfio"), b"")?;
    std::fs::write(dev_dir.join("vfio/0"), b"")?;
    std::fs::write(dev_dir.join("accel0"), b"")?;

    let mut strict_vfio_cfg = TpuInitConfig {
        generation: TpuGeneration::V6e,
        chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
        ..TpuInitConfig::default()
    };
    strict_vfio_cfg.apply_init_args("--tpu_driver_mode=hardware")?;
    assert_eq!(
        strict_vfio_cfg.execution_target_mode(),
        TpuExecutionTargetMode::PhysicalSiliconStrict
    );
    // Empty sysfs under PhysicalSiliconStrict must fail immediately with VfioContainerAttachError
    assert!(matches!(
        try_create_default_hal_with_sysfs(&strict_vfio_cfg, &empty_pci, &dev_dir),
        Err(LibTpuError::VfioContainerAttachError(_))
    ));

    let mut strict_gasket_cfg = strict_vfio_cfg.clone();
    strict_gasket_cfg.generation = TpuGeneration::V4;
    assert!(matches!(
        try_create_default_hal_with_sysfs(&strict_gasket_cfg, &empty_pci, &dev_dir),
        Err(LibTpuError::HardwareIoError { .. })
    ));

    let mut sim_cfg = TpuInitConfig::default();
    sim_cfg.apply_init_args("--tpu_driver_mode=simulated")?;
    let default_sim_hal = try_create_default_hal(&sim_cfg)?;
    assert_eq!(
        default_sim_hal.execution_backend_provenance(),
        ExecutionBackendProvenance::VirtualEmulator
    );
    assert!(!default_sim_hal.uses_bare_metal_physical_ici(DeviceId(0)));
    let sim_hal = try_create_default_hal_with_sysfs(&sim_cfg, &empty_pci, &dev_dir)?;
    assert_eq!(
        sim_hal.execution_backend_provenance(),
        ExecutionBackendProvenance::VirtualEmulator
    );

    let auto_cfg = TpuInitConfig::default();
    let mock_only_hal = LinuxDeviceHal::with_raw_fd(
        KernelDriverMode::Vfio,
        MockKernelSyscalls::default(),
        3,
        &auto_cfg,
    );
    assert_eq!(
        mock_only_hal.execution_backend_provenance(),
        ExecutionBackendProvenance::VirtualEmulator
    );
    let auto_empty_hal = try_create_default_hal_with_sysfs(&auto_cfg, &empty_pci, &dev_dir)?;
    assert_eq!(
        auto_empty_hal.execution_backend_provenance(),
        ExecutionBackendProvenance::VirtualEmulator
    );
    assert!(!auto_empty_hal.uses_bare_metal_physical_ici(DeviceId(0)));

    // Populated VFIO sysfs (with extra 2nd BDF exceeding 1-chip topology + owned BDF) -> PhysicalTpuSilicon provenance!
    let bdf_fs = |s: &str| {
        if cfg!(windows) {
            s.replace(':', "-")
        } else {
            String::from(s)
        }
    };
    let vfio_pci = tmp.join("vfio_pci");
    let bdf0 = vfio_pci.join(bdf_fs("0000:00:08.0"));
    std::fs::create_dir_all(bdf0.join("vfio-dev/vfio0"))?;
    std::fs::write(bdf0.join("vendor"), "0x1ae0\n")?;
    std::fs::write(bdf0.join("device"), "0x006f\n")?;
    std::fs::write(
        bdf0.join("resource"),
        "0x0000003100000000 0x00000031ffffffff 0x000000000014220c\n",
    )?;
    let bdf1 = vfio_pci.join(bdf_fs("0000:00:09.0"));
    std::fs::create_dir_all(bdf1.join("vfio-dev/vfio1"))?;
    std::fs::write(bdf1.join("vendor"), "0x1ae0\n")?;
    std::fs::write(bdf1.join("device"), "0x006f\n")?;
    std::fs::write(dev_dir.join("vfio/1"), b"")?;

    // Auto mode when char_dev_check is false -> falls back to VirtualEmulator; when true -> PhysicalTpuSilicon
    let auto_no_char = try_create_default_hal_with_syscalls(
        &auto_cfg,
        &vfio_pci,
        &dev_dir,
        Arc::clone(&dyn_mock),
        |_| false,
    )?;
    assert_eq!(
        auto_no_char.execution_backend_provenance(),
        ExecutionBackendProvenance::VirtualEmulator
    );
    let auto_with_char = create_default_hal_with_syscalls(
        &auto_cfg,
        &vfio_pci,
        &dev_dir,
        Arc::clone(&dyn_mock),
        |_| true,
    );
    assert_eq!(
        auto_with_char.execution_backend_provenance(),
        ExecutionBackendProvenance::PhysicalTpuSilicon
    );
    auto_with_char.release_hardware_resources();

    let strict_empty_fallback =
        create_default_hal_with_sysfs(&strict_vfio_cfg, &empty_pci, &dev_dir);
    assert_eq!(
        strict_empty_fallback.execution_backend_provenance(),
        ExecutionBackendProvenance::VirtualEmulator
    );

    *mock.fail_step.lock() = Some("open");
    assert!(
        try_create_default_hal_with_syscalls(
            &strict_vfio_cfg,
            &vfio_pci,
            &dev_dir,
            Arc::clone(&dyn_mock),
            |_| true,
        )
        .is_err()
    );
    let auto_busy_fallback = try_create_default_hal_with_syscalls(
        &auto_cfg,
        &vfio_pci,
        &dev_dir,
        Arc::clone(&dyn_mock),
        |_| true,
    )?;
    assert_eq!(
        auto_busy_fallback.execution_backend_provenance(),
        ExecutionBackendProvenance::VirtualEmulator
    );
    *mock.fail_step.lock() = None;

    let phys_vfio_hal = try_create_default_hal_with_syscalls(
        &strict_vfio_cfg,
        &vfio_pci,
        &dev_dir,
        Arc::clone(&dyn_mock),
        |_| true,
    )?;
    assert_eq!(
        phys_vfio_hal.execution_backend_provenance(),
        ExecutionBackendProvenance::PhysicalTpuSilicon
    );

    let shared_slot: parking_lot::Mutex<Option<std::sync::Weak<LinuxDeviceHal>>> =
        parking_lot::Mutex::new(None);
    let shared_first = try_create_default_hal_with_syscalls_and_cache(
        &strict_vfio_cfg,
        &vfio_pci,
        &dev_dir,
        Arc::clone(&dyn_mock),
        |_| true,
        Some(&shared_slot),
    )?;
    let shared_second = try_create_default_hal_with_syscalls_and_cache(
        &strict_vfio_cfg,
        &vfio_pci,
        &dev_dir,
        Arc::clone(&dyn_mock),
        |_| true,
        Some(&shared_slot),
    )?;
    assert!(Arc::ptr_eq(&shared_first, &shared_second));
    let auto_mismatch_cached = try_create_default_hal_with_syscalls_and_cache(
        &auto_cfg,
        &vfio_pci,
        &dev_dir,
        Arc::clone(&dyn_mock),
        |_| true,
        Some(&shared_slot),
    )?;
    assert_eq!(
        auto_mismatch_cached.execution_backend_provenance(),
        ExecutionBackendProvenance::VirtualEmulator
    );
    let mut strict_2chip_cfg = strict_vfio_cfg.clone();
    strict_2chip_cfg.chips_per_host_bounds = ChipCoordinates::new(2, 1, 1);
    let strict_mismatch_cached = try_create_default_hal_with_syscalls_and_cache(
        &strict_2chip_cfg,
        &vfio_pci,
        &dev_dir,
        Arc::clone(&dyn_mock),
        |_| true,
        Some(&shared_slot),
    )?;
    assert!(Arc::ptr_eq(&shared_first, &strict_mismatch_cached));
    drop(strict_mismatch_cached);
    shared_first.release_hardware_resources();
    let active_buf =
        shared_second.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;
    shared_second.deallocate_device_memory(DeviceId(0), active_buf)?;
    drop(shared_second);
    let late_gc_buf =
        shared_first.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;
    let derived_buffer_arc_clone = Arc::clone(&shared_first);
    shared_first.release_hardware_resources();
    shared_first.deallocate_device_memory(DeviceId(0), late_gc_buf)?;
    drop(derived_buffer_arc_clone);
    drop(shared_first);
    let shared_reopened = try_create_default_hal_with_syscalls_and_cache(
        &strict_vfio_cfg,
        &vfio_pci,
        &dev_dir,
        Arc::clone(&dyn_mock),
        |_| true,
        Some(&shared_slot),
    )?;
    assert_eq!(
        shared_reopened.execution_backend_provenance(),
        ExecutionBackendProvenance::PhysicalTpuSilicon
    );
    drop(shared_reopened);
    // Under `PhysicalSiliconStrict`, host-CPU `execute_sriov_vf_iommu_staged_bitstream` fallback is hard-forbidden (§5.1):
    assert_eq!(
        phys_vfio_hal.pci_device_attachment(),
        crate::types::PciDeviceAttachmentKind::LinuxVfioPci
    );
    assert_eq!(
        phys_vfio_hal.compute_execution_provenance(DeviceId(0)),
        crate::types::ComputeExecutionProvenance::HostCpuSimdRuntime
    );
    let strict_va =
        phys_vfio_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(64))?;
    let add_mlir = br"module @p7_sriov { func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> { %z = stablehlo.add %x, %y : tensor<4xf32> return %z : tensor<4xf32> } }";
    let add_prog = CompiledProgram::compile("mlir", add_mlir, b"")?;
    assert!(matches!(
        phys_vfio_hal.execute_program(
            DeviceId(0),
            &add_prog,
            &[strict_va, strict_va],
            &[strict_va]
        ),
        Err(LibTpuError::RealHardwareComputeUnavailable(_))
    ));
    phys_vfio_hal.deallocate_device_memory(DeviceId(0), strict_va)?;
    phys_vfio_hal.release_hardware_resources();
    drop(phys_vfio_hal);

    // Under `PciAttachedHostCpu` (`--tpu_driver_mode=pci_attached_cpu`), VFIO/Gasket leasing & IOMMU pinning
    // attach cleanly while compute explicitly runs on the host CPU SIMD runtime (§5.1 & §5.2):
    let mut pci_cpu_vfio_cfg = strict_vfio_cfg.clone();
    pci_cpu_vfio_cfg.apply_init_args("--tpu_driver_mode=pci_attached_cpu")?;
    let pci_cpu_vfio_hal = try_create_default_hal_with_syscalls(
        &pci_cpu_vfio_cfg,
        &vfio_pci,
        &dev_dir,
        Arc::clone(&dyn_mock),
        |_| true,
    )?;
    assert_eq!(
        pci_cpu_vfio_hal.execution_target_mode(),
        TpuExecutionTargetMode::PciAttachedHostCpu
    );
    assert_eq!(
        pci_cpu_vfio_hal.pci_device_attachment(),
        crate::types::PciDeviceAttachmentKind::LinuxVfioPci
    );
    assert_eq!(
        pci_cpu_vfio_hal.compute_execution_provenance(DeviceId(0)),
        crate::types::ComputeExecutionProvenance::HostCpuSimdRuntime
    );
    let va1 = pci_cpu_vfio_hal.allocate_device_memory(
        DeviceId(0),
        MemoryKind::DeviceHbm,
        ByteSize(64),
    )?;
    let va2 = pci_cpu_vfio_hal.allocate_device_memory(
        DeviceId(0),
        MemoryKind::DeviceHbm,
        ByteSize(64),
    )?;
    let va_out = pci_cpu_vfio_hal.allocate_device_memory(
        DeviceId(0),
        MemoryKind::DeviceHbm,
        ByteSize(64),
    )?;
    assert_eq!(va1.0 & 0xFFF, 0);
    assert_eq!(va2.0 & 0xFFF, 0);
    assert!(va2.0.abs_diff(va1.0) >= 4096);
    let in_f32_a = [10.0_f32, 20.0, 30.0, 40.0];
    let in_f32_b = [1.0_f32, 2.0, 3.0, 4.0];
    pci_cpu_vfio_hal.write_device_memory(DeviceId(0), va1, bytemuck::cast_slice(&in_f32_a))?;
    pci_cpu_vfio_hal.write_device_memory(DeviceId(0), va2, bytemuck::cast_slice(&in_f32_b))?;
    pci_cpu_vfio_hal.execute_program(DeviceId(0), &add_prog, &[va1, va2], &[va_out])?;
    let mut sum_bytes = [0_u8; 16];
    pci_cpu_vfio_hal.read_device_memory(DeviceId(0), va_out, &mut sum_bytes)?;
    let sum_f32: [f32; 4] = bytemuck::pod_read_unaligned(&sum_bytes);
    assert_eq!(sum_f32, [11.0, 22.0, 33.0, 44.0]);

    let cst_mlir = br"module @p7_cst { func.func @main() -> tensor<4xf32> { %c = stablehlo.constant dense<7.0> : tensor<4xf32> return %c : tensor<4xf32> } }";
    let cst_prog = CompiledProgram::compile("mlir", cst_mlir, b"")?;
    pci_cpu_vfio_hal.execute_program(DeviceId(0), &cst_prog, &[], &[va_out])?;

    // Cover `execute_from_hbm_with_cached_outputs` error propagation (`Err` branch)
    let direct_sriov_hal =
        LinuxDeviceHal::with_raw_fd(KernelDriverMode::Vfio, empty_vfio_be, 7, &pci_cpu_vfio_cfg);
    assert!(
        direct_sriov_hal
            .execute_sriov_vf_iommu_staged_bitstream(DeviceId(0), 0, 0, 0, 0, &[], &[], 0)
            .is_err()
    );

    pci_cpu_vfio_hal.deallocate_device_memory(DeviceId(0), va1)?;
    pci_cpu_vfio_hal.deallocate_device_memory(DeviceId(0), va2)?;
    pci_cpu_vfio_hal.deallocate_device_memory(DeviceId(0), va_out)?;
    pci_cpu_vfio_hal.release_hardware_resources();

    // Populated Gasket sysfs (with 2nd BDF + 3rd already-owned BDF) -> PhysicalTpuSilicon provenance!
    let gasket_pci = tmp.join("gasket_pci");
    let gbdf0 = gasket_pci.join(bdf_fs("0000:00:04.0"));
    std::fs::create_dir_all(gbdf0.join("accel/accel0"))?;
    std::fs::write(gbdf0.join("vendor"), "0x1ae0\n")?;
    std::fs::write(gbdf0.join("device"), "0x005e\n")?;
    let gbdf1 = gasket_pci.join(bdf_fs("0000:00:05.0"));
    std::fs::create_dir_all(gbdf1.join("accel/accel1"))?;
    std::fs::write(gbdf1.join("vendor"), "0x1ae0\n")?;
    std::fs::write(gbdf1.join("device"), "0x005e\n")?;
    std::fs::write(dev_dir.join("accel1"), b"")?;
    let gbdf2 = gasket_pci.join(bdf_fs("0000:00:06.0"));
    std::fs::create_dir_all(gbdf2.join("accel/accel2"))?;
    std::fs::write(gbdf2.join("vendor"), "0x1ae0\n")?;
    std::fs::write(gbdf2.join("device"), "0x005e\n")?;
    std::fs::write(gbdf2.join("is_device_owned"), "1\n")?;
    std::fs::write(&owned_path, "0\n")?;

    *mock.fail_step.lock() = Some("open");
    assert!(
        try_create_default_hal_with_syscalls(
            &strict_gasket_cfg,
            &gasket_pci,
            &dev_dir,
            Arc::clone(&dyn_mock),
            |_| true,
        )
        .is_err()
    );
    *mock.fail_step.lock() = None;
    std::fs::write(&owned_path, "0\n")?;

    let mut pci_cpu_gasket_cfg = strict_gasket_cfg;
    pci_cpu_gasket_cfg.apply_init_args("--tpu_driver_mode=pci_attached_cpu")?;
    let phys_gasket_hal = try_create_default_hal_with_syscalls(
        &pci_cpu_gasket_cfg,
        &gasket_pci,
        &dev_dir,
        Arc::clone(&dyn_mock),
        |_| true,
    )?;
    assert_eq!(
        phys_gasket_hal.execution_backend_provenance(),
        ExecutionBackendProvenance::PhysicalTpuSilicon
    );
    assert_eq!(
        phys_gasket_hal.pci_device_attachment(),
        crate::types::PciDeviceAttachmentKind::LinuxGasketAccel
    );
    assert_eq!(
        phys_gasket_hal.compute_execution_provenance(DeviceId(0)),
        crate::types::ComputeExecutionProvenance::HostCpuSimdRuntime
    );
    // Cover Gasket branch of `kernel_iommu_device_iova` and lazy output staging error in `execute_sriov_vf_iommu_staged_bitstream`
    let ga1 =
        phys_gasket_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(64))?;
    let ga_lazy_out = phys_gasket_hal.allocate_device_memory(
        DeviceId(0),
        MemoryKind::DeviceHbm,
        ByteSize(LAZY_HOST_DMA_STAGING_THRESHOLD_BYTES),
    )?;
    let big_cst_mlir = br"module @p7_big { func.func @main() -> tensor<4xf32> { %c = stablehlo.constant dense<3.0> : tensor<4xf32> return %c : tensor<4xf32> } }";
    let big_cst_prog = CompiledProgram::compile("mlir", big_cst_mlir, b"")?;
    *mock.fail_step.lock() = Some("gasket_map");
    assert!(
        phys_gasket_hal
            .execute_program(DeviceId(0), &big_cst_prog, &[], &[ga_lazy_out])
            .is_err()
    );
    *mock.fail_step.lock() = None;
    phys_gasket_hal.deallocate_device_memory(DeviceId(0), ga1)?;
    let _ = phys_gasket_hal.deallocate_device_memory(DeviceId(0), ga_lazy_out);
    phys_gasket_hal.release_hardware_resources();

    // Cover `HalBackend::Linux` `execution_target_mode` & `output_memoization_policy`,
    // `LinuxDeviceHal::real_hardware_compute_unavailable_error` with ungated `HibSiliconSecurityState`,
    // `map_chip_bar_apertures_with_bar4` (`Vfio` `bar2_size == 0` & `bar4_size > 0` on char-dev vs regular file),
    // `msix_reactor_overlap.rs` BAR4 aperture attach, and `physical_posix_backend.rs` cache-slot device-count mismatch.
    let linux_raw = LinuxDeviceHal::with_raw_fd(
        KernelDriverMode::Vfio,
        PhysicalPosixHardwareBackend::from_vfio_driver(
            Arc::clone(&dyn_mock),
            VfioMultiChipDriver {
                chips: Vec::new(),
                device_to_chip_idx: BTreeMap::new(),
            },
        ),
        9,
        &pci_cpu_vfio_cfg,
    );
    linux_raw.hib_security_states.lock().insert(
        DeviceId(0),
        crate::types::HibSiliconSecurityState::AuthenticatedBareMetal,
    );
    let ungated_err =
        linux_raw.real_hardware_compute_unavailable_error(DeviceId(0), "ungated diagnostic");
    assert!(ungated_err.to_string().contains("BareMetalUngated"));
    let linux_hb = HalBackend::Linux(linux_raw);
    assert_eq!(
        TpuHal::pci_device_attachment(&linux_hb),
        crate::types::PciDeviceAttachmentKind::LinuxVfioPci
    );
    assert_eq!(
        TpuHal::compute_execution_provenance(&linux_hb, DeviceId(0)),
        crate::types::ComputeExecutionProvenance::HostCpuSimdRuntime
    );
    assert_eq!(
        TpuHal::execution_target_mode(&linux_hb),
        linux_hb.execution_target_mode()
    );
    assert_eq!(
        TpuHal::output_memoization_policy(&linux_hb),
        linux_hb.output_memoization_policy()
    );
    let emu_linux = LinuxDeviceHal::with_raw_fd(
        KernelDriverMode::Gasket,
        EmulatedKernelDriverBackend::default(),
        3,
        &TpuInitConfig::default(),
    );
    assert_eq!(
        emu_linux.pci_device_attachment(),
        crate::types::PciDeviceAttachmentKind::OfflineUnattached
    );
    let sim_hb = HalBackend::Simulated(SimulatedTpuHal::new(&TpuInitConfig::default()));
    assert_eq!(
        TpuHal::pci_device_attachment(&sim_hb),
        crate::types::PciDeviceAttachmentKind::OfflineUnattached
    );
    assert_eq!(
        TpuHal::compute_execution_provenance(&sim_hb, DeviceId(0)),
        crate::types::ComputeExecutionProvenance::HostCpuSimdRuntime
    );
    assert_eq!(
        TpuHal::execution_target_mode(&sim_hb),
        TpuExecutionTargetMode::PhysicalSiliconOrOfflineEmulator
    );
    assert_eq!(
        TpuHal::output_memoization_policy(&sim_hb),
        crate::types::OutputMemoizationPolicy::Disabled
    );

    let bar4_sparse_path = tmp.join("bar4_sparse_node");
    std::fs::File::create(&bar4_sparse_path)?.set_len(0x4001_0000)?;
    let posix_real = PosixKernelDriverBackend::new();
    let vfio_char_bar4 = DiscoveredPciTpuDevice {
        bdf_slot: String::from("0000:00:04.0"),
        vendor_id: crate::types::PciVendorId(0x1ae0),
        device_id: crate::types::PciDeviceId(0x006f),
        generation: TpuGeneration::V6e,
        driver_mode: KernelDriverMode::Vfio,
        device_node_path: String::from("/dev/null"),
        iommu_group_id: Some(0),
        numa_node: 0,
        bar0_phys_addr: 0,
        bar0_size: 65_536,
        bar0_mmap_offset: 0,
        bar2_phys_addr: 0,
        bar2_size: 0,
        bar2_mmap_offset: 0,
        bar4_phys_addr: 0,
        bar4_size: 0x0100_0000,
        bar4_mmap_offset: 0,
        driver_version: String::from("1.0"),
        chip_model: String::from("v6e"),
        is_device_owned: false,
    };
    let (_b0_c, b2_c, _b4_c) = map_chip_bar_apertures_with_bar4(
        posix_real,
        crate::types::FileDescriptor(99_999),
        &vfio_char_bar4,
    );
    assert!(b2_c.is_none());

    #[cfg(unix)]
    let open_sparse_fd = posix_real.open_device(&bar4_sparse_path.to_string_lossy())?;
    #[cfg(not(unix))]
    let open_sparse_fd = -1_i32;
    let mut vfio_file_bar4 = vfio_char_bar4;
    vfio_file_bar4.device_node_path = bar4_sparse_path.to_string_lossy().into_owned();
    let (b0_f, b2_f, b4_f) = map_chip_bar_apertures_with_bar4(
        posix_real,
        crate::types::FileDescriptor(open_sparse_fd),
        &vfio_file_bar4,
    );
    assert!(b2_f.is_none());
    assert_eq!(b4_f.as_ref().map(|ap| ap.bar_index), Some(4));
    if let Some(ap0) = b0_f {
        let _ = posix_real.munmap_bar_aperture(ap0);
    }
    if let Some(ap4) = b4_f {
        let _ = posix_real.munmap_bar_aperture(ap4);
    }
    #[cfg(unix)]
    let _ = posix_real.close_device(open_sparse_fd);

    // Exercise `msix_reactor_overlap.rs` line 313 (`ctx.bar4_aperture` `Some(ap4)`) via VFIO `create_default_hal_with_syscalls`.
    let sysfs_bar4_pci = tmp.join("sysfs_bar4_pci");
    let sysfs_bar4_dev = tmp.join("sysfs_bar4_dev");
    let sbdf = sysfs_bar4_pci.join(bdf_fs("0000:00:08.0"));
    std::fs::create_dir_all(sbdf.join("vfio-dev"))?;
    std::fs::create_dir_all(sysfs_bar4_dev.join("vfio"))?;
    std::fs::write(sbdf.join("vendor"), "0x1ae0\n")?;
    std::fs::write(sbdf.join("device"), "0x006f\n")?;
    std::fs::write(
        sbdf.join("resource"),
        "0x0000000000000000 0x000000000000ffff 0x000000000014020c\n\
         0x0000000000000000 0x0000000000000000 0x0000000000000000\n\
         0x0000000000000000 0x0000000000000000 0x0000000000000000\n\
         0x0000000000000000 0x0000000000000000 0x0000000000000000\n\
         0x0000000040000000 0x000000004000ffff 0x000000000014020c\n",
    )?;
    std::fs::File::create(sysfs_bar4_dev.join("vfio/0"))?.set_len(0x4001_0000)?;
    let mut auto_bar4_cfg = TpuInitConfig {
        generation: TpuGeneration::V6e,
        chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
        ..TpuInitConfig::default()
    };
    auto_bar4_cfg.apply_init_args("--tpu_driver_mode=auto")?;
    let bar4_sysfs_hal = create_default_hal_with_syscalls(
        &auto_bar4_cfg,
        &sysfs_bar4_pci,
        &sysfs_bar4_dev,
        Arc::clone(&dyn_mock),
        |_| false,
    );
    bar4_sysfs_hal.release_hardware_resources();

    // Exercise `LinuxDeviceHal::compute_execution_provenance` `PhysicalAsicTensorCore` arm + `physical_posix_backend.rs` line 630.
    let mut cached_4chip_cfg = TpuInitConfig {
        generation: TpuGeneration::V6e,
        chips_per_host_bounds: ChipCoordinates::new(2, 2, 1),
        ..TpuInitConfig::default()
    };
    cached_4chip_cfg.apply_init_args("--tpu_driver_mode=auto")?;
    let cached_4chip = Arc::new(LinuxDeviceHal::with_raw_fd(
        KernelDriverMode::Vfio,
        PhysicalPosixHardwareBackend::from_vfio_driver(
            Arc::clone(&dyn_mock),
            VfioMultiChipDriver {
                chips: Vec::new(),
                device_to_chip_idx: BTreeMap::new(),
            },
        ),
        11,
        &cached_4chip_cfg,
    ));
    cached_4chip
        .sequencer_ready_devices
        .lock()
        .insert(DeviceId(0));
    assert_eq!(
        cached_4chip.compute_execution_provenance(DeviceId(0)),
        crate::types::ComputeExecutionProvenance::PhysicalAsicTensorCore
    );
    let cache_slot = parking_lot::Mutex::new(Some(Arc::downgrade(&cached_4chip)));
    let mismatch_fallback = try_create_default_hal_with_syscalls_and_cache(
        &auto_bar4_cfg,
        &sysfs_bar4_pci,
        &sysfs_bar4_dev,
        Arc::clone(&dyn_mock),
        |_| false,
        Some(&cache_slot),
    )?;
    assert_eq!(mismatch_fallback.discover_topology()?.devices.len(), 1);
    drop(cached_4chip);

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}
