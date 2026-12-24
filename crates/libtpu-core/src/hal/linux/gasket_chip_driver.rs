//! Pure `Gasket` (`/dev/accel*`) [`GasketChipSession`] and [`GasketMultiChipDriver`].

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::proto::{ProgramRelocationProtoExt as _, ProtoSchemaMessage as _};

/// Per-chip `sysfs` & `/dev/accel<N>` discovery descriptor for [`GasketMultiChipDriver`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GasketChipAttachSpec {
    /// Physical chip ordinal (`0..N-1`).
    pub chip_ordinal: u32,
    /// Logical [`DeviceId`]s hosted on this physical TPU chip.
    pub device_ids: Vec<DeviceId>,
    /// Character device node path (e.g., `"/dev/accel0"`).
    pub accel_path: String,
    /// Optional `/sys/class/accel/accel<N>` directory containing `bar_offsets`, `bar_sizes`,
    /// and `device/is_device_owned`.
    pub sysfs_accel_dir: Option<std::path::PathBuf>,
    /// Desired number of hardware MSI-X interrupt vectors to bind (`1..=31`).
    pub requested_interrupt_vectors: u32,
    /// Desired simple linear page-table slot count (`0` uses half of total entries for 2-level ATT).
    pub requested_simple_entries: Option<u64>,
}

/// Pure-hardware Linux `Gasket` (`0xDC`) per-chip `/dev/accel<N>` session.
///
/// Owns physical `mmap`-ed BAR0 & BAR2 apertures, 2-level ATT page-table configuration, MSI-X
/// `eventfd`s, and tracked `(HardwareIova, ByteSize)` DMA mappings — with **zero** [`VirtualVfioGasketDevice`].
#[derive(Debug)]
pub struct GasketChipSession {
    /// Underlying OS syscall provider.
    pub(super) syscalls: Arc<dyn SyscallProvider>,
    /// Physical chip ordinal (`0..N-1`).
    pub chip_ordinal: u32,
    /// Logical [`DeviceId`]s hosted on this chip.
    pub device_ids: Vec<DeviceId>,
    /// Character device path (`"/dev/accel<N>"`).
    pub accel_path: String,
    /// Optional `/sys/class/accel/accel<N>` directory for `is_device_owned` verification.
    pub sysfs_accel_dir: Option<std::path::PathBuf>,
    /// Validated `/dev/accel<N>` file descriptor.
    pub accel_fd: crate::types::GasketDeviceFd,
    /// Number of hardware ATT page tables reported by `GASKET_IOCTL_NUMBER_PAGE_TABLES`.
    pub num_page_tables: u64,
    /// Total L0 ATT page-table entries reported by `GASKET_IOCTL_PAGE_TABLE_SIZE`.
    pub total_page_table_entries: u64,
    /// Configured simple linear page-table entries (`GASKET_IOCTL_PARTITION_PAGE_TABLE`).
    pub simple_page_table_entries: u64,
    /// Mapped physical `BAR0` MMIO aperture (`64 MiB` on `v4`).
    pub bar0_aperture: MappedBarAperture,
    /// Mapped physical `BAR2` MMIO aperture (`2 GiB` on `v4`).
    pub bar2_aperture: MappedBarAperture,
    /// Registered hardware MSI-X `(MsixVectorIndex, EventFdHandle, used_register_interrupt)` bindings.
    pub interrupt_eventfds: Vec<(crate::types::MsixVectorIndex, EventFdHandle, bool)>,
    /// Bounded hardware ATT (`[0, total_page_table_entries * 4096)`) IOVA translator & LRU cache.
    pub(super) att_mappings: parking_lot::Mutex<GasketAttMappingTable>,
    /// Guard ensuring `teardown` runs at most once across explicit release and `Drop`.
    pub(super) torn_down: std::sync::atomic::AtomicBool,
}

/// Per-chip Gasket Address Translation Table (`ATT`) IOVA allocator and LRU eviction state.
///
/// Translates arbitrary logical buffer IOVAs (including `SplitDualCore` `Core 1` `16 GiB+` HBM
/// addresses and cumulative `> 2 GiB` LLM weight staging buffers) into non-overlapping `4 KiB`-aligned
/// hardware ATT offsets within `[0, att_capacity_bytes)` (`2 GiB` = `524,288` pages on `TPU v4`).
#[derive(Debug)]
pub(super) struct GasketAttMappingTable {
    /// Hardware ATT byte capacity (`total_page_table_entries * 4096`).
    pub(super) att_capacity_bytes: u64,
    /// Power-of-two buddy allocator over `[0, att_capacity_bytes)`.
    pub(super) allocator: BuddySlabHbmAllocator,
    /// Active `logical_iova -> (hw_att_iova, host_vaddr, mapped_pin_size, requested_size)` records.
    pub(super) active:
        BTreeMap<crate::types::HardwareIova, (crate::types::HardwareIova, u64, ByteSize, ByteSize)>,
    /// FIFO/LRU insertion queue `(logical_iova, hw_att_iova, host_vaddr, mapped_pin_size)` used to
    /// evict the oldest ATT pin when `[0, att_capacity_bytes)` fills.
    pub(super) lru_order: std::collections::VecDeque<(
        crate::types::HardwareIova,
        crate::types::HardwareIova,
        u64,
        ByteSize,
    )>,
    /// Logical IOVAs whose ATT mappings were evicted under capacity pressure before explicit unmap.
    pub(super) evicted: std::collections::BTreeSet<crate::types::HardwareIova>,
}

impl GasketAttMappingTable {
    /// Creates a new [`GasketAttMappingTable`] spanning `[0, att_capacity_bytes)`.
    ///
    /// # Arguments
    ///
    /// * `att_capacity_bytes` - Total hardware ATT byte window (`>= 8192`).
    pub(super) fn new(att_capacity_bytes: u64) -> Self {
        let cap = att_capacity_bytes.max(8192).next_power_of_two();
        Self {
            att_capacity_bytes: cap,
            allocator: BuddySlabHbmAllocator::new(0, cap),
            active: BTreeMap::new(),
            lru_order: std::collections::VecDeque::new(),
            evicted: std::collections::BTreeSet::new(),
        }
    }
}

impl GasketChipSession {
    /// Reads `/sys/class/accel/accel<N>/device/is_device_owned` (or `is_device_owned`), returning `Some(true)` for `"1"`, `Some(false)` for `"0"`,
    ///
    /// or `None` when no `sysfs` file is present.
    ///
    /// # Arguments
    ///
    /// * `sysfs_dir` - Optional `/sys/class/accel/accel<N>` path.
    #[must_use]
    pub fn probe_is_device_owned(sysfs_dir: Option<&std::path::Path>) -> Option<bool> {
        let dir = sysfs_dir?;
        for rel in ["device/is_device_owned", "is_device_owned"] {
            if let Ok(raw) = std::fs::read_to_string(dir.join(rel)) {
                let trimmed = raw.trim();
                if trimmed == "1" {
                    return Some(true);
                }
                if trimmed == "0" {
                    return Some(false);
                }
            }
        }
        None
    }

    /// Opens `/dev/accel<N>`, verifies `is_device_owned` (`0 -> 1`), parses `bar_offsets`/`bar_sizes`, maps physical `BAR0` & `BAR2`, configures 2-level ATT page tables,
    ///
    /// and binds MSI-X `eventfd`s.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - Shared [`SyscallProvider`] invoking OS kernel calls.
    /// * `spec` - Per-chip [`GasketChipAttachSpec`] discovery metadata.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if device ownership verification, `mmap`, ATT page-table partitioning,
    /// or MSI-X interrupt binding fails.
    #[allow(clippy::too_many_lines)]
    pub fn attach(
        syscalls: Arc<dyn SyscallProvider>,
        spec: &GasketChipAttachSpec,
    ) -> LibTpuResult<Self> {
        use super::registers::{
            GASKET_IOCTL_REGISTER_INTERRUPT, GASKET_IOCTL_SIMPLE_PAGE_TABLE_SIZE,
            GasketInterruptMappingIoctl,
        };
        use crate::types::{GasketDeviceFd, MsixVectorIndex};

        if Self::probe_is_device_owned(spec.sysfs_accel_dir.as_deref()) == Some(true) {
            return Err(LibTpuError::HardwareIoError {
                operation: "gasket_open_owned",
                errno: 16,
                message: format!(
                    "Gasket TPU device '{}' is already owned by another process (is_device_owned == 1)",
                    spec.accel_path
                ),
            });
        }

        let raw_fd = syscalls.open_device(&spec.accel_path)?;
        let accel_fd = GasketDeviceFd::new(raw_fd).inspect_err(|_| {
            let _ = syscalls.close_device(raw_fd);
        })?;

        // When backed by real Linux Gasket sysfs, opening `/dev/accel<N>` transitions `is_device_owned` 0 -> 1.
        // If a test or sysfs node explicitly reports `0` after open AND `is_character_special_device` is true,
        // reject unowned attach.
        if is_character_special_device(&spec.accel_path)
            && Self::probe_is_device_owned(spec.sysfs_accel_dir.as_deref()) == Some(false)
        {
            let _ = syscalls.close_device(accel_fd.as_raw_fd());
            return Err(LibTpuError::HardwareIoError {
                operation: "gasket_verify_owned",
                errno: 19,
                message: format!(
                    "Gasket TPU device '{}' did not transition is_device_owned 0 -> 1 on open",
                    spec.accel_path
                ),
            });
        }

        let default_bar_geom = if syscalls.is_real_posix_kernel_driver() {
            (0_u64, 0x0400_0000_u64, 0x1000_0000_u64, 0x8000_0000_u64)
        } else {
            (0_u64, 65_536_u64, 0x1000_0000_u64, 65_536_u64)
        };
        let (bar0_off, bar0_sz, bar2_off, bar2_sz) =
            spec.sysfs_accel_dir
                .as_ref()
                .map_or(default_bar_geom, |sdir| {
                    let offs = std::fs::read_to_string(sdir.join("bar_offsets"))
                        .map(|s| parse_gasket_sysfs_bar_map(&s))
                        .unwrap_or_default();
                    let sizes = std::fs::read_to_string(sdir.join("bar_sizes"))
                        .or_else(|_| std::fs::read_to_string(sdir.join("user_mem_ranges")))
                        .map(|s| parse_gasket_sysfs_bar_map(&s))
                        .unwrap_or_default();
                    (
                        offs.get(&0).copied().unwrap_or(0),
                        sizes
                            .get(&0)
                            .copied()
                            .unwrap_or(default_bar_geom.1)
                            .max(4096),
                        offs.get(&2).copied().unwrap_or(0x1000_0000),
                        sizes
                            .get(&2)
                            .copied()
                            .unwrap_or(default_bar_geom.3)
                            .max(4096),
                    )
                });

        let bar0_aperture = match syscalls.mmap_device_region(
            crate::types::FileDescriptor(accel_fd.as_raw_fd()),
            0,
            ByteSize(usize::try_from(bar0_sz).unwrap_or(65_536)),
            bar0_off,
        ) {
            Ok(ap) => ap,
            Err(err) => {
                let _ = syscalls.close_device(accel_fd.as_raw_fd());
                return Err(err);
            }
        };
        let bar2_aperture = match syscalls.mmap_device_region(
            crate::types::FileDescriptor(accel_fd.as_raw_fd()),
            2,
            ByteSize(usize::try_from(bar2_sz).unwrap_or(65_536)),
            bar2_off,
        ) {
            Ok(ap) => ap,
            Err(err) => {
                let _ = syscalls.munmap_device_region(bar0_aperture);
                let _ = syscalls.close_device(accel_fd.as_raw_fd());
                return Err(err);
            }
        };

        let cleanup_bars = |sys: &dyn SyscallProvider| {
            let _ = sys.munmap_device_region(bar2_aperture);
            let _ = sys.munmap_device_region(bar0_aperture);
            let _ = sys.close_device(accel_fd.as_raw_fd());
        };

        let mut num_pts = 0_u64;
        if let Err(err) = syscalls.ioctl_bytes(
            accel_fd.as_raw_fd(),
            GASKET_IOCTL_NUMBER_PAGE_TABLES,
            bytemuck::bytes_of_mut(&mut num_pts),
        ) {
            cleanup_bars(&*syscalls);
            return Err(err);
        }
        let mut pt_total = GasketPageTableIoctl {
            page_table_index: 0,
            size: 0,
            host_address: 0,
            device_address: 0,
        };
        if let Err(err) = syscalls.ioctl_bytes(
            accel_fd.as_raw_fd(),
            GASKET_IOCTL_PAGE_TABLE_SIZE,
            bytemuck::bytes_of_mut(&mut pt_total),
        ) {
            cleanup_bars(&*syscalls);
            return Err(err);
        }
        let total_entries = pt_total.size.max(64);
        let mut pt_simple = GasketPageTableIoctl {
            page_table_index: 0,
            size: 0,
            host_address: 0,
            device_address: 0,
        };
        let _ = syscalls.ioctl_bytes(
            accel_fd.as_raw_fd(),
            GASKET_IOCTL_SIMPLE_PAGE_TABLE_SIZE,
            bytemuck::bytes_of_mut(&mut pt_simple),
        );
        let default_simple = if pt_simple.size > 0 && pt_simple.size <= total_entries {
            pt_simple.size
        } else {
            total_entries / 2
        };
        let target_simple = if let Some(explicit_simple) = spec.requested_simple_entries {
            let clamped = explicit_simple.min(total_entries);
            // Only issue `GASKET_IOCTL_PARTITION_PAGE_TABLE` when caller explicitly requests custom
            // dual-mode ATT partitioning (`requested_simple_entries == Some(_)`). On fixed-mode Cloud
            // TPU `v4` (`gasket.ko`), `Page table ID 0` is non-configurable and `gasket.ko`'s error
            // path leaks `pg_tbl->mutex`, deadlocking subsequent `close(accel_fd)` in `gasket_page_table_reset`.
            let mut part_req = GasketPageTableIoctl {
                page_table_index: 0,
                size: clamped,
                host_address: 0,
                device_address: 0,
            };
            if let Err(err) = syscalls.ioctl_bytes(
                accel_fd.as_raw_fd(),
                GASKET_IOCTL_PARTITION_PAGE_TABLE,
                bytemuck::bytes_of_mut(&mut part_req),
            ) {
                cleanup_bars(&*syscalls);
                return Err(err);
            }
            clamped
        } else {
            default_simple
        };

        let mut interrupt_eventfds: Vec<(MsixVectorIndex, EventFdHandle, bool)> = Vec::new();
        for vec_idx in 0..spec.requested_interrupt_vectors {
            let ev_fd = match syscalls.create_nonblocking_eventfd() {
                Ok(ev) => ev,
                Err(err) => {
                    for &(_, opened_ev, _) in &interrupt_eventfds {
                        let _ = syscalls.close_device(opened_ev.0);
                    }
                    cleanup_bars(&*syscalls);
                    return Err(err);
                }
            };
            let ev_fd_u64 = u64::try_from(ev_fd.0).unwrap_or(0);
            // Exact BAR2 interrupt status/clear CSR stride from `kernel_hardware_protocol.md` §7.2,
            // with 4x`u64` (`gasket_interrupt_eventfd` v1.1) and 2x`u64` (`GASKET_IOCTL_SET_EVENTFD`) fallbacks.
            let mut reg_irq = GasketInterruptMappingIoctl {
                interrupt: u64::from(vec_idx),
                event_fd: ev_fd.0,
                bar_index: 2,
                reg_offset: 0x0000_2000_u64 + u64::from(vec_idx) * 8,
                reserved: 0,
            };
            let mut reg_irq_u64 = [u64::from(vec_idx), ev_fd_u64, 0_u64, 0_u64];
            let reg_ok = syscalls
                .ioctl_bytes(
                    accel_fd.as_raw_fd(),
                    GASKET_IOCTL_REGISTER_INTERRUPT,
                    bytemuck::bytes_of_mut(&mut reg_irq),
                )
                .is_ok()
                || syscalls
                    .ioctl_bytes(
                        accel_fd.as_raw_fd(),
                        GASKET_IOCTL_REGISTER_INTERRUPT,
                        bytemuck::bytes_of_mut(&mut reg_irq_u64),
                    )
                    .is_ok();
            if reg_ok {
                interrupt_eventfds.push((MsixVectorIndex(vec_idx), ev_fd, true));
            } else {
                let mut legacy_irq = GasketInterruptEventFd {
                    interrupt: u64::from(vec_idx),
                    event_fd: ev_fd_u64,
                };
                match syscalls.ioctl_bytes(
                    accel_fd.as_raw_fd(),
                    GASKET_IOCTL_SET_EVENTFD,
                    bytemuck::bytes_of_mut(&mut legacy_irq),
                ) {
                    Ok(_) => {
                        interrupt_eventfds.push((MsixVectorIndex(vec_idx), ev_fd, false));
                    }
                    Err(err) => {
                        let _ = syscalls.close_device(ev_fd.0);
                        if !syscalls.is_real_posix_kernel_driver() {
                            for &(_, opened_ev, _) in &interrupt_eventfds {
                                let _ = syscalls.close_device(opened_ev.0);
                            }
                            cleanup_bars(&*syscalls);
                            return Err(err);
                        }
                    }
                }
            }
        }

        let raw_att_bytes = total_entries.saturating_mul(4096);
        let att_window_bytes = raw_att_bytes.max(8192);
        Ok(Self {
            syscalls,
            chip_ordinal: spec.chip_ordinal,
            device_ids: spec.device_ids.clone(),
            accel_path: spec.accel_path.clone(),
            sysfs_accel_dir: spec.sysfs_accel_dir.clone(),
            accel_fd,
            num_page_tables: num_pts.max(1),
            total_page_table_entries: total_entries,
            simple_page_table_entries: target_simple,
            bar0_aperture,
            bar2_aperture,
            interrupt_eventfds,
            att_mappings: parking_lot::Mutex::new(GasketAttMappingTable::new(att_window_bytes)),
            torn_down: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// Maps a pinned host buffer `[host_vaddr, host_vaddr + size)` at `iova` in Gasket ATT table `0`.
    ///
    /// # Arguments
    ///
    /// * `iova` - Target `4096`-byte aligned [`crate::types::HardwareIova`].
    /// * `host_vaddr` - Pinned `4096`-byte aligned host virtual address.
    /// * `size` - Mapping byte size (`> 0`, `4096`-byte aligned).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if unaligned or zero-sized, or [`LibTpuError`] if
    /// `GASKET_IOCTL_MAP_BUFFER` fails.
    #[allow(clippy::too_many_lines)]
    pub fn map_dma_buffer(
        &self,
        iova: crate::types::HardwareIova,
        host_vaddr: u64,
        size: ByteSize,
    ) -> LibTpuResult<()> {
        if size.0 == 0
            || (iova.0 & 0xFFF) != 0
            || (host_vaddr & 0xFFF) != 0
            || (size.0 & 0xFFF) != 0
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "gasket_dma_map",
                reason: format!(
                    "GASKET_IOCTL_MAP_BUFFER requires non-zero 4 KiB-aligned iova=0x{:x}, vaddr=0x{host_vaddr:x}, size={}",
                    iova.0, size.0
                ),
            });
        }
        let mut guard = self.att_mappings.lock();
        if let Some((prev_hw, prev_vaddr, prev_pin, _)) = guard.active.remove(&iova) {
            guard.lru_order.retain(|&(k, _, _, _)| k != iova);
            let mut prev_req = GasketPageTableIoctl {
                page_table_index: 0,
                size: prev_pin.0 as u64,
                host_address: prev_vaddr,
                device_address: prev_hw.0,
            };
            let _ = self.syscalls.ioctl_bytes(
                self.accel_fd.as_raw_fd(),
                GASKET_IOCTL_UNMAP_BUFFER,
                bytemuck::bytes_of_mut(&mut prev_req),
            );
            let _ = guard.allocator.deallocate(DeviceAddress(prev_hw.0));
        }
        guard.evicted.remove(&iova);

        let pin_bytes = if self.syscalls.is_real_posix_kernel_driver() {
            let max_window = usize::try_from(guard.att_capacity_bytes / 2)
                .unwrap_or(usize::MAX)
                .max(4096)
                & !0xFFF;
            size.0.min(max_window)
        } else {
            size.0
        };
        let hw_addr = loop {
            if let Ok(allocated) = guard.allocator.allocate(pin_bytes) {
                break crate::types::HardwareIova(allocated.0);
            }
            let Some((oldest_key, ev_hw, ev_vaddr, ev_pin)) = guard.lru_order.pop_front() else {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "gasket_dma_map",
                    reason: format!(
                        "Requested pin_bytes={pin_bytes} exceeds Gasket ATT capacity {}",
                        guard.att_capacity_bytes
                    ),
                });
            };
            let _ = guard.active.remove(&oldest_key);
            let mut ev_req = GasketPageTableIoctl {
                page_table_index: 0,
                size: ev_pin.0 as u64,
                host_address: ev_vaddr,
                device_address: ev_hw.0,
            };
            let _ = self.syscalls.ioctl_bytes(
                self.accel_fd.as_raw_fd(),
                GASKET_IOCTL_UNMAP_BUFFER,
                bytemuck::bytes_of_mut(&mut ev_req),
            );
            let _ = guard.allocator.deallocate(DeviceAddress(ev_hw.0));
            guard.evicted.insert(oldest_key);
        };

        let mut req = GasketPageTableIoctl {
            page_table_index: 0,
            size: pin_bytes as u64,
            host_address: host_vaddr,
            device_address: hw_addr.0,
        };
        if let Err(err) = self.syscalls.ioctl_bytes(
            self.accel_fd.as_raw_fd(),
            GASKET_IOCTL_MAP_BUFFER,
            bytemuck::bytes_of_mut(&mut req),
        ) {
            let _ = guard.allocator.deallocate(DeviceAddress(hw_addr.0));
            return Err(err);
        }
        let pinned_sz = ByteSize(pin_bytes);
        guard
            .active
            .insert(iova, (hw_addr, host_vaddr, pinned_sz, size));
        guard
            .lru_order
            .push_back((iova, hw_addr, host_vaddr, pinned_sz));
        drop(guard);
        Ok(())
    }

    /// Unmaps a previously mapped `iova` from Gasket ATT page table `0`.
    ///
    /// # Arguments
    ///
    /// * `iova` - Starting [`crate::types::HardwareIova`] to unmap.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `iova` is not tracked, or [`LibTpuError`] if
    /// `GASKET_IOCTL_UNMAP_BUFFER` fails.
    pub fn unmap_dma_buffer(&self, iova: crate::types::HardwareIova) -> LibTpuResult<ByteSize> {
        let mut guard = self.att_mappings.lock();
        if let Some((hw_addr, host_vaddr, pin_sz, req_sz)) = guard.active.remove(&iova) {
            guard.lru_order.retain(|&(k, _, _, _)| k != iova);
            let mut req = GasketPageTableIoctl {
                page_table_index: 0,
                size: pin_sz.0 as u64,
                host_address: host_vaddr,
                device_address: hw_addr.0,
            };
            if let Err(err) = self.syscalls.ioctl_bytes(
                self.accel_fd.as_raw_fd(),
                GASKET_IOCTL_UNMAP_BUFFER,
                bytemuck::bytes_of_mut(&mut req),
            ) {
                guard
                    .active
                    .insert(iova, (hw_addr, host_vaddr, pin_sz, req_sz));
                guard
                    .lru_order
                    .push_back((iova, hw_addr, host_vaddr, pin_sz));
                return Err(err);
            }
            let _ = guard.allocator.deallocate(DeviceAddress(hw_addr.0));
            return Ok(req_sz);
        }
        if guard.evicted.remove(&iova) {
            return Ok(ByteSize(0));
        }
        drop(guard);
        Err(LibTpuError::InvalidArgument {
            parameter: "iova",
            reason: format!(
                "Gasket IOVA 0x{:x} is not mapped on chip {}",
                iova.0, self.chip_ordinal
            ),
        })
    }

    /// Returns a [`super::syscall::PhysicalMmioTransport`] bound to this chip's BAR0 & BAR2 apertures.
    #[must_use]
    pub const fn physical_mmio_transport(&self) -> PhysicalMmioTransport {
        PhysicalMmioTransport::new(Some(self.bar0_aperture), Some(self.bar2_aperture), None)
    }

    /// Executes clean teardown (`GASKET_IOCTL_UNMAP_BUFFER`, `GASKET_IOCTL_UNREGISTER_INTERRUPT` / `GASKET_IOCTL_CLEAR_EVENTFD`, `munmap` BAR2 & BAR0,
    ///
    /// `close` `eventfd`s and `accel_fd`) and verifies `is_device_owned` returns `0` when `sysfs_accel_dir` is present.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `sysfs` still reports `is_device_owned == 1`
    /// after closing `accel_fd`.
    pub fn teardown_and_verify_unowned(&self) -> LibTpuResult<()> {
        self.teardown();
        if Self::probe_is_device_owned(self.sysfs_accel_dir.as_deref()) == Some(true) {
            return Err(LibTpuError::HardwareIoError {
                operation: "gasket_release_ownership",
                errno: 16,
                message: format!(
                    "Gasket device '{}' still reports is_device_owned == 1 after close",
                    self.accel_path
                ),
            });
        }
        Ok(())
    }

    /// Idempotent teardown helper invoked by [`Self::teardown_and_verify_unowned`] and [`Drop`].
    pub fn teardown(&self) {
        use super::registers::GASKET_IOCTL_UNREGISTER_INTERRUPT;

        if self.torn_down.swap(true, Ordering::AcqRel) {
            return;
        }
        let remaining: Vec<(crate::types::HardwareIova, u64, ByteSize)> = {
            let mut guard = self.att_mappings.lock();
            let items = guard
                .active
                .values()
                .map(|&(hw_iova, vaddr, pin_sz, _)| (hw_iova, vaddr, pin_sz))
                .collect();
            guard.active.clear();
            guard.lru_order.clear();
            guard.evicted.clear();
            items
        };
        for (hw_iova, host_vaddr, sz) in remaining {
            let mut req = GasketPageTableIoctl {
                page_table_index: 0,
                size: sz.0 as u64,
                host_address: host_vaddr,
                device_address: hw_iova.0,
            };
            let _ = self.syscalls.ioctl_bytes(
                self.accel_fd.as_raw_fd(),
                GASKET_IOCTL_UNMAP_BUFFER,
                bytemuck::bytes_of_mut(&mut req),
            );
        }
        for &(vec_idx, ev_fd, used_reg_irq) in &self.interrupt_eventfds {
            let mut idx_bytes = u64::from(vec_idx.0).to_le_bytes();
            let unreg_cmd = if used_reg_irq {
                GASKET_IOCTL_UNREGISTER_INTERRUPT
            } else {
                GASKET_IOCTL_CLEAR_EVENTFD
            };
            let _ = self
                .syscalls
                .ioctl_bytes(self.accel_fd.as_raw_fd(), unreg_cmd, &mut idx_bytes);
            let _ = self.syscalls.close_device(ev_fd.0);
        }
        let _ = self.syscalls.munmap_device_region(self.bar2_aperture);
        let _ = self.syscalls.munmap_device_region(self.bar0_aperture);
        let _ = self.syscalls.close_device(self.accel_fd.as_raw_fd());
    }
}

impl Drop for GasketChipSession {
    fn drop(&mut self) {
        self.teardown();
    }
}

/// Pure-hardware multi-chip Linux `Gasket` (`0xDC`) `/dev/accel0..N-1` driver (`v2`, `v3`, `v4`).
#[derive(Debug)]
pub struct GasketMultiChipDriver {
    /// Active per-chip [`GasketChipSession`] handles in ascending chip ordinal order.
    pub chips: Vec<GasketChipSession>,
    /// Lookup map from logical [`DeviceId`] to chip index inside `self.chips`.
    pub(super) device_to_chip_idx: BTreeMap<DeviceId, usize>,
}

impl GasketMultiChipDriver {
    /// Attaches all Gasket chips listed in `specs` without [`VirtualVfioGasketDevice`].
    ///
    /// # Arguments
    ///
    /// * `syscalls` - Shared [`SyscallProvider`] implementation.
    /// * `specs` - Non-empty slice of [`GasketChipAttachSpec`] descriptors.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `specs` is empty or any chip fails to attach.
    pub fn attach_chips(
        syscalls: &Arc<dyn SyscallProvider>,
        specs: &[GasketChipAttachSpec],
    ) -> LibTpuResult<Self> {
        if specs.is_empty() {
            return Err(LibTpuError::HardwareIoError {
                operation: "gasket_attach_chips",
                errno: 19,
                message: String::from("No Gasket /dev/accel* TPU chips specified"),
            });
        }
        let mut chips = Vec::with_capacity(specs.len());
        let mut device_to_chip_idx = BTreeMap::new();
        for spec in specs {
            let session = GasketChipSession::attach(Arc::clone(syscalls), spec)?;
            let idx = chips.len();
            for &dev_id in &spec.device_ids {
                device_to_chip_idx.insert(dev_id, idx);
            }
            chips.push(session);
        }
        Ok(Self {
            chips,
            device_to_chip_idx,
        })
    }

    /// Looks up the [`GasketChipSession`] hosting logical `device_id`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeviceNotFound`] if `device_id` is not bound to any attached Gasket chip.
    pub fn chip_for_device(&self, device_id: DeviceId) -> LibTpuResult<&GasketChipSession> {
        self.device_to_chip_idx
            .get(&device_id)
            .and_then(|&idx| self.chips.get(idx))
            .ok_or(LibTpuError::DeviceNotFound {
                device_id: device_id.0,
            })
    }

    /// Deterministically tears down every attached [`GasketChipSession`].
    pub fn teardown_all(&self) {
        for chip in &self.chips {
            chip.teardown();
        }
    }
}
