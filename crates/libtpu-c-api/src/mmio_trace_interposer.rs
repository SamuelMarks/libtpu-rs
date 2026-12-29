//! Clean-room `LD_PRELOAD` kernel `ioctl`, BAR0/BAR2 MMIO, and DMA ring trace interposer.
//!
//! Tracks Linux `VFIO` (`/dev/vfio/vfio`, `/dev/vfio/<group>`, `VFIO_GROUP_GET_DEVICE_FD` child
//! descriptors, `VFIO_DEVICE_GET_REGION_INFO` BAR0/BAR2/BAR4 windows, `VFIO_IOMMU_MAP_DMA`,
//! `VFIO_DEVICE_SET_IRQS`) and `Gasket` (`/dev/accel0..N` `0xDC` page-table/buffer/interrupt
//! `ioctl`s), `eventfd2`, `poll`/`epoll_wait`, `mmap`/`munmap`, and `SIGSEGV` single-step MMIO
//! page-fault CSR reads/writes, serializing trace streams and relocated `IMEM`/`CMEM` kernel
//! captures into [`libtpu_core::proto::SiliconMmioTraceRecordProto`] and
//! [`libtpu_core::proto::SiliconKernelCaptureProto`].
#![allow(variant_size_differences)]

use crate::pjrt_helpers::ffi_catch_unwind;
use crate::rust_ergonomic_api::{c_status_err, c_status_ok};
use crate::tpu_driver_types::LibTpuCStatus;
use libtpu_core::error::{LibTpuError, LibTpuResult};
use libtpu_core::proto::{
    ProtoSchemaMessage, SiliconKernelCaptureProto, SiliconMmioTraceRecordProto,
    TpuCoreProgramProto, TpuExecutableProto, tpu_memory_segment_proto,
};
use libtpu_core::types::{
    Bar0MmioOffset, Bar2MmioOffset, GasketDeviceFd, MsixVectorIndex, VfioBar0Offset64,
    VfioBar4Offset64, VfioContainerFd, VfioDeviceFd, VfioGroupFd, VfioPciRegionKind,
    VfioRegionIndex,
};
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::ptr;
use std::sync::OnceLock;

/// Linux `Gasket` BAR2 `mmap` file offset (`0x1000_0000`).
pub const GASKET_BAR2_MMAP_OFFSET: u64 = 0x1000_0000;

/// Number of tracked standard `VFIO` PCI region slots (`BAR0..BAR5`, `ROM`, `CONFIG`, `VGA`).
const NUM_VFIO_PCI_REGIONS: usize = 9;

/// Provenance classification for an intercepted POSIX file descriptor (`TracedFdKind`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TracedFdKind {
    /// Root `/dev/vfio/vfio` IOMMU container file descriptor.
    VfioContainer(VfioContainerFd),
    /// Per-chip `/dev/vfio/<group_id>` IOMMU group file descriptor.
    VfioGroup {
        /// Typed VFIO group descriptor.
        fd: VfioGroupFd,
        /// Numeric IOMMU group ID parsed from `/dev/vfio/<group_id>`.
        group_id: u32,
    },
    /// Child `VFIO` `PCIe` device file descriptor returned by `VFIO_GROUP_GET_DEVICE_FD` (`0x3b6a`).
    VfioDevice {
        /// Typed VFIO device descriptor.
        fd: VfioDeviceFd,
        /// Parent IOMMU group ID.
        group_id: u32,
        /// Canonical `PCIe` Bus:Device.Function address (e.g. `"0000:00:04.0"`).
        pci_bdf: String,
        /// Per-region file offsets reported by `VFIO_DEVICE_GET_REGION_INFO` (`0x3b6c`).
        region_offsets: [u64; NUM_VFIO_PCI_REGIONS],
        /// Per-region byte sizes reported by `VFIO_DEVICE_GET_REGION_INFO` (`0x3b6c`).
        region_sizes: [u64; NUM_VFIO_PCI_REGIONS],
    },
    /// Linux `Gasket` `/dev/accel<N>` character device file descriptor.
    GasketAccel {
        /// Typed Gasket device descriptor.
        fd: GasketDeviceFd,
        /// Zero-based `/dev/accel<N>` chip ordinal.
        accel_index: u32,
        /// Observed `/sys/class/accel/accel<N>/device/reset_on_open` state on open.
        reset_on_open: bool,
    },
    /// Non-blocking Linux `eventfd` / `eventfd2` interrupt notification descriptor.
    EventFd {
        /// Raw POSIX file descriptor integer.
        raw_fd: i32,
        /// Bound hardware MSI-X interrupt vector index once registered via `SET_IRQS` / `SET_EVENTFD`.
        vector_index: Option<MsixVectorIndex>,
    },
}

/// Active virtual memory `mmap` window backing a physical `PCIe` BAR aperture (`MappedBarWindow`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MappedBarWindow {
    /// Virtual start address returned by `mmap` / `mmap64`.
    pub base_vaddr: u64,
    /// Mapped region byte length.
    pub byte_len: u64,
    /// Resolved `VFIO` / `PCIe` BAR region kind (`Bar0`, `Bar2`, `Bar4`, or `Config`).
    pub region_kind: VfioPciRegionKind,
    /// Backing `VFIO` or `Gasket` device file descriptor.
    pub device_fd: i32,
    /// Whether `mprotect(PROT_NONE)` + `SIGSEGV` single-step MMIO fault tracing is active.
    pub sigsegv_protected: bool,
}

impl MappedBarWindow {
    /// Returns the numeric BAR index (`0`, `2`, `4`, or `7` for PCI config space).
    #[must_use]
    pub const fn bar_number(self) -> i32 {
        match self.region_kind {
            VfioPciRegionKind::Bar0 => 0,
            VfioPciRegionKind::Bar1 => 1,
            VfioPciRegionKind::Bar2 => 2,
            VfioPciRegionKind::Bar3 => 3,
            VfioPciRegionKind::Bar4 => 4,
            VfioPciRegionKind::Bar5 => 5,
            VfioPciRegionKind::Rom => 6,
            VfioPciRegionKind::PciConfig => 7,
            VfioPciRegionKind::Vga => 8,
        }
    }

    /// Checks whether `fault_vaddr` lies within `[base_vaddr, base_vaddr + byte_len)`.
    ///
    /// # Arguments
    ///
    /// * `fault_vaddr` - Faulting virtual address from `siginfo_t::si_addr`.
    #[must_use]
    pub const fn contains_vaddr(self, fault_vaddr: u64) -> bool {
        if self.byte_len == 0 || fault_vaddr < self.base_vaddr {
            return false;
        }
        fault_vaddr.saturating_sub(self.base_vaddr) < self.byte_len
    }
}

/// Deterministic `LD_PRELOAD` kernel `ioctl`, `mmap`, and `SIGSEGV` BAR0/BAR2 MMIO trace collector
/// (`SiliconTraceInterposerState`).
#[derive(Debug, Default)]
pub struct SiliconTraceInterposerState {
    /// Monotonically increasing 1-based trace sequence number.
    next_seq: u64,
    /// Active traced file descriptors keyed by raw POSIX `fd`.
    active_fds: BTreeMap<i32, TracedFdKind>,
    /// Active `mmap` BAR apertures keyed by `base_vaddr`.
    mapped_windows: BTreeMap<u64, MappedBarWindow>,
    /// Chronological trace records emitted during the session.
    records: Vec<SiliconMmioTraceRecordProto>,
}

impl SiliconTraceInterposerState {
    /// Creates an empty [`SiliconTraceInterposerState`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets all tracked file descriptors, BAR windows, and trace records.
    pub fn reset(&mut self) {
        self.next_seq = 0;
        self.active_fds.clear();
        self.mapped_windows.clear();
        self.records.clear();
    }

    /// Returns the ordered slice of captured [`SiliconMmioTraceRecordProto`] records.
    #[must_use]
    pub fn records(&self) -> &[SiliconMmioTraceRecordProto] {
        &self.records
    }

    /// Looks up the tracked [`TracedFdKind`] for `fd`, if currently open.
    ///
    /// # Arguments
    ///
    /// * `fd` - POSIX file descriptor to query.
    #[must_use]
    pub fn lookup_fd(&self, fd: i32) -> Option<&TracedFdKind> {
        self.active_fds.get(&fd)
    }

    /// Allocates the next monotonic 1-based sequence index and appends a trace record.
    ///
    /// # Arguments
    ///
    /// * `kind` - Event classification (`"open"`, `"ioctl"`, `"mmap"`, `"mmio_read"`, etc.).
    /// * `fd_or_bar` - POSIX `fd` or resolved BAR number (`0`, `2`, `4`).
    /// * `offset_or_cmd` - BAR byte offset, `mmap` file offset, or `ioctl` command code.
    /// * `value_or_size` - Observed CSR word, region length, or `ioctl` payload word.
    /// * `return_code` - Syscall return value (`0` or child `fd` on success).
    /// * `symbol_name` - Resolved `VFIO_*` / `GASKET_IOCTL_*` / GCSR register name.
    fn push_record(
        &mut self,
        kind: &str,
        fd_or_bar: i32,
        offset_or_cmd: u64,
        value_or_size: u64,
        return_code: i64,
        symbol_name: String,
    ) -> SiliconMmioTraceRecordProto {
        self.push_record_with_payload(
            kind,
            fd_or_bar,
            offset_or_cmd,
            value_or_size,
            return_code,
            symbol_name,
            Vec::new(),
        )
    }

    /// Allocates the next monotonic 1-based sequence index and appends a trace record carrying `struct_payload`.
    ///
    /// # Arguments
    ///
    /// * `kind` - Event classification (`"mmio_read"`, `"mmio_write"`, `"dma_snapshot"`, etc.).
    /// * `fd_or_bar` - POSIX `fd` or resolved BAR number (`0`, `2`, `4`).
    /// * `offset_or_cmd` - BAR byte offset, `mmap` file offset, or `ioctl` command code.
    /// * `value_or_size` - Observed CSR word, region length, or `ioctl` payload word.
    /// * `return_code` - Syscall return value (`0` or child `fd` on success).
    /// * `symbol_name` - Resolved `VFIO_*` / `GASKET_IOCTL_*` / GCSR register name.
    /// * `struct_payload` - Optional raw binary payload attached to the trace record.
    #[allow(clippy::too_many_arguments)]
    fn push_record_with_payload(
        &mut self,
        kind: &str,
        fd_or_bar: i32,
        offset_or_cmd: u64,
        value_or_size: u64,
        return_code: i64,
        symbol_name: String,
        struct_payload: Vec<u8>,
    ) -> SiliconMmioTraceRecordProto {
        self.next_seq = self.next_seq.saturating_add(1);
        let rec = SiliconMmioTraceRecordProto {
            seq: self.next_seq,
            timestamp_ns: self.next_seq.saturating_mul(100),
            event_kind: String::from(kind),
            target_path: String::new(),
            fd_or_bar,
            cmd_or_offset: offset_or_cmd,
            value_or_size,
            return_code,
            struct_payload,
            symbol_name,
        };
        self.records.push(rec.clone());
        rec
    }

    /// Records an `open` / `openat` call against `/dev/vfio/vfio`, `/dev/vfio/<group>`, or `/dev/accel<N>`.
    ///
    /// # Arguments
    ///
    /// * `path` - Device path passed to `open` or `openat`.
    /// * `flags` - POSIX open flags (`O_RDWR | O_CLOEXEC`, etc.).
    /// * `returned_fd` - Non-negative file descriptor returned by the kernel.
    /// * `reset_on_open` - Observed `reset_on_open` sysfs flag (`true` on cold Gasket attach).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::VfioContainerAttachError`] or [`LibTpuError::InvalidArgument`] if
    /// `returned_fd < 0` or `path` is not a recognized `/dev/vfio/*` or `/dev/accel*` node.
    pub fn record_open(
        &mut self,
        path: &str,
        flags: u64,
        returned_fd: i32,
        reset_on_open: bool,
    ) -> LibTpuResult<SiliconMmioTraceRecordProto> {
        if path == "/dev/vfio/vfio" {
            let typed_fd = VfioContainerFd::new(returned_fd)?;
            self.active_fds
                .insert(returned_fd, TracedFdKind::VfioContainer(typed_fd));
            return Ok(self.push_record(
                "open",
                returned_fd,
                flags,
                u64::from(reset_on_open),
                i64::from(returned_fd),
                String::from("VFIO_CONTAINER(/dev/vfio/vfio)"),
            ));
        }
        if let Some(rest) = path.strip_prefix("/dev/vfio/") {
            let group_str = rest.strip_prefix("devices/vfio").unwrap_or(rest);
            let group_id = group_str.parse::<u32>().map_err(|_| {
                LibTpuError::vfio_container_attach_error(
                    0,
                    -1,
                    String::new(),
                    String::from("open(/dev/vfio/<group>)"),
                    None,
                    format!("Unrecognized VFIO group path '{path}'"),
                )
            })?;
            let typed_fd = VfioGroupFd::new(returned_fd)?;
            self.active_fds.insert(
                returned_fd,
                TracedFdKind::VfioGroup {
                    fd: typed_fd,
                    group_id,
                },
            );
            return Ok(self.push_record(
                "open",
                returned_fd,
                flags,
                u64::from(group_id),
                i64::from(returned_fd),
                format!("VFIO_GROUP({group_id})"),
            ));
        }
        if let Some(accel_str) = path.strip_prefix("/dev/accel") {
            let accel_index =
                accel_str
                    .parse::<u32>()
                    .map_err(|_| LibTpuError::InvalidArgument {
                        parameter: "path",
                        reason: format!("Invalid Gasket /dev/accel index in '{path}'"),
                    })?;
            let typed_fd = GasketDeviceFd::new(returned_fd)?;
            self.active_fds.insert(
                returned_fd,
                TracedFdKind::GasketAccel {
                    fd: typed_fd,
                    accel_index,
                    reset_on_open,
                },
            );
            return Ok(self.push_record(
                "open",
                returned_fd,
                flags,
                u64::from(reset_on_open),
                i64::from(returned_fd),
                format!("GASKET_ACCEL(/dev/accel{accel_index})"),
            ));
        }
        Err(LibTpuError::InvalidArgument {
            parameter: "path",
            reason: format!("Untraced non-TPU character device path '{path}'"),
        })
    }

    /// Records a `VFIO_GROUP_GET_DEVICE_FD` (`0x3b6a`) `ioctl` that spawns a child `PCIe` `VfioDeviceFd`.
    ///
    /// # Arguments
    ///
    /// * `group_fd` - Parent `/dev/vfio/<group>` descriptor.
    /// * `pci_bdf` - Target `PCIe` `BDF` string (e.g. `"0000:00:04.0"`).
    /// * `returned_device_fd` - Child device file descriptor returned by `ioctl(0x3b6a)`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::VfioContainerAttachError`] if `group_fd` is not an active `VfioGroup`
    /// or `returned_device_fd < 0`.
    pub fn record_vfio_get_device_fd(
        &mut self,
        group_fd: i32,
        pci_bdf: &str,
        returned_device_fd: i32,
    ) -> LibTpuResult<SiliconMmioTraceRecordProto> {
        let resolved_group_num = match self.active_fds.get(&group_fd) {
            Some(TracedFdKind::VfioGroup { group_id, .. }) => *group_id,
            _ => {
                return Err(LibTpuError::vfio_container_attach_error(
                    0,
                    group_fd,
                    String::from(pci_bdf),
                    String::from("VFIO_GROUP_GET_DEVICE_FD"),
                    None,
                    format!("FD {group_fd} is not a registered VfioGroupFd"),
                ));
            }
        };
        let typed_dev = VfioDeviceFd::new(returned_device_fd)?;
        self.active_fds.insert(
            returned_device_fd,
            TracedFdKind::VfioDevice {
                fd: typed_dev,
                group_id: resolved_group_num,
                pci_bdf: String::from(pci_bdf),
                region_offsets: [0; NUM_VFIO_PCI_REGIONS],
                region_sizes: [0; NUM_VFIO_PCI_REGIONS],
            },
        );
        Ok(self.push_record(
            "ioctl",
            group_fd,
            0x0000_3B6A,
            u64::try_from(returned_device_fd).unwrap_or(0),
            i64::from(returned_device_fd),
            format!("VFIO_GROUP_GET_DEVICE_FD({pci_bdf}->fd={returned_device_fd})"),
        ))
    }

    /// Records a `VFIO_DEVICE_GET_REGION_INFO` (`0x3b6c`) result so subsequent `mmap` calls on `device_fd` map exact kernel region offsets back to `BAR0`, `BAR2`, `BAR4`,
    ///
    /// or `CONFIG`.
    ///
    /// # Arguments
    ///
    /// * `device_fd` - Active `VfioDeviceFd` integer.
    /// * `region_index` - Queried [`VfioRegionIndex`] (`0..=8`).
    /// * `region_offset` - `vfio_region_info.offset` returned by the Linux kernel.
    /// * `region_size` - `vfio_region_info.size` returned by the Linux kernel.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::VfioRegionMapError`] if `device_fd` is not a tracked `VfioDevice`
    /// or `region_index` exceeds `VFIO_PCI_NUM_REGIONS` (`8`).
    pub fn record_vfio_region_info(
        &mut self,
        device_fd: i32,
        region_index: VfioRegionIndex,
        region_offset: u64,
        region_size: u64,
    ) -> LibTpuResult<SiliconMmioTraceRecordProto> {
        let kind = region_index.to_pci_region_kind()?;
        let idx_usize = usize::try_from(region_index.0).unwrap_or(NUM_VFIO_PCI_REGIONS);
        match self.active_fds.get_mut(&device_fd) {
            Some(TracedFdKind::VfioDevice {
                region_offsets,
                region_sizes,
                ..
            }) => {
                for off_slot in region_offsets.iter_mut().skip(idx_usize).take(1) {
                    *off_slot = region_offset;
                }
                for sz_slot in region_sizes.iter_mut().skip(idx_usize).take(1) {
                    *sz_slot = region_size;
                }
            }
            _ => {
                return Err(LibTpuError::vfio_region_map_error(
                    0,
                    region_index.0,
                    region_offset,
                    region_size,
                    None,
                    format!("FD {device_fd} is not an active VfioDeviceFd"),
                ));
            }
        }
        Ok(self.push_record(
            "ioctl",
            device_fd,
            0x0000_3B6C,
            region_size,
            0,
            format!(
                "VFIO_DEVICE_GET_REGION_INFO({kind:?},off={region_offset:#x},sz={region_size:#x})"
            ),
        ))
    }

    /// Records an `eventfd` / `eventfd2` interrupt descriptor creation.
    ///
    /// # Arguments
    ///
    /// * `init_val` - Initial 64-bit eventfd counter value.
    /// * `flags` - `EFD_NONBLOCK | EFD_CLOEXEC` flags.
    /// * `returned_fd` - File descriptor returned by `eventfd2`.
    pub fn record_eventfd(
        &mut self,
        init_val: u64,
        flags: u64,
        returned_fd: i32,
    ) -> SiliconMmioTraceRecordProto {
        if returned_fd >= 0 {
            self.active_fds.insert(
                returned_fd,
                TracedFdKind::EventFd {
                    raw_fd: returned_fd,
                    vector_index: None,
                },
            );
        }
        self.push_record(
            "eventfd2",
            returned_fd,
            flags,
            init_val,
            i64::from(returned_fd),
            String::from("SYS_EVENTFD2"),
        )
    }

    /// Binds a previously created `eventfd` to a hardware [`MsixVectorIndex`].
    ///
    /// # Arguments
    ///
    /// * `device_fd` - Target `VfioDeviceFd` or `GasketDeviceFd`.
    /// * `event_fd` - Registered `eventfd` file descriptor.
    /// * `vector` - Hardware MSI-X vector index.
    /// * `ioctl_cmd` - Underlying `VFIO_DEVICE_SET_IRQS` (`0x3b6e`) or `GASKET_IOCTL_SET_EVENTFD` (`0x4010dc01`).
    pub fn record_bind_msix_eventfd(
        &mut self,
        device_fd: i32,
        event_fd: i32,
        vector: MsixVectorIndex,
        ioctl_cmd: u64,
    ) -> SiliconMmioTraceRecordProto {
        if let Some(TracedFdKind::EventFd { vector_index, .. }) = self.active_fds.get_mut(&event_fd)
        {
            *vector_index = Some(vector);
        }
        self.push_record(
            "ioctl",
            device_fd,
            ioctl_cmd,
            u64::from(vector.0),
            0,
            format!("BIND_MSIX_EVENTFD(vec={},efd={event_fd})", vector.0),
        )
    }

    /// Records a generic `VFIO` (`0x3B`) or `Gasket` (`0xDC`) `ioctl` invocation.
    ///
    /// # Arguments
    ///
    /// * `fd` - Target file descriptor.
    /// * `request_cmd` - Raw Linux `ioctl` command number.
    /// * `arg_payload` - Primary 64-bit integer / size / IOVA extracted from `argp`.
    /// * `return_code` - Kernel return code.
    /// * `symbol_hint` - Optional symbol override (auto-resolved when empty).
    pub fn record_ioctl(
        &mut self,
        fd: i32,
        request_cmd: u64,
        arg_payload: u64,
        return_code: i64,
        symbol_hint: &str,
    ) -> SiliconMmioTraceRecordProto {
        let resolved = if symbol_hint.is_empty() {
            classify_ioctl_symbol(request_cmd)
        } else {
            String::from(symbol_hint)
        };
        self.push_record("ioctl", fd, request_cmd, arg_payload, return_code, resolved)
    }

    /// Records an `mmap` / `mmap64` call on a tracked `VFIO` or `Gasket` device descriptor and
    /// registers the corresponding [`MappedBarWindow`].
    ///
    /// # Arguments
    ///
    /// * `fd` - Backing `VfioDeviceFd` or `GasketDeviceFd`.
    /// * `file_offset` - Byte offset passed to `mmap` / `mmap64`.
    /// * `length` - Mapped aperture size in bytes.
    /// * `mapped_vaddr` - Virtual base address returned by `mmap`.
    /// * `sigsegv_protected` - Whether `mprotect(PROT_NONE)` single-step MMIO tracing is enabled.
    pub fn record_mmap(
        &mut self,
        fd: i32,
        file_offset: u64,
        length: u64,
        mapped_vaddr: u64,
        sigsegv_protected: bool,
    ) -> SiliconMmioTraceRecordProto {
        let region_kind = self.resolve_bar_region_for_mmap(fd, file_offset);
        if let Some(kind) = region_kind {
            self.mapped_windows.insert(
                mapped_vaddr,
                MappedBarWindow {
                    base_vaddr: mapped_vaddr,
                    byte_len: length,
                    region_kind: kind,
                    device_fd: fd,
                    sigsegv_protected,
                },
            );
        }
        let symbol = region_kind.map_or_else(
            || format!("SYS_MMAP(off={file_offset:#x})"),
            |k| format!("{k:?}_APERTURE"),
        );
        self.push_record("mmap", fd, file_offset, length, 0, symbol)
    }

    /// Resolves which `PCIe` BAR region an `mmap(fd, file_offset)` corresponds to across both `VFIO` (dynamic `VFIO_DEVICE_GET_REGION_INFO` offsets) and `Gasket` (`0x0` /
    ///
    /// `0x1000_0000`).
    ///
    /// # Arguments
    ///
    /// * `fd` - File descriptor passed to `mmap`.
    /// * `file_offset` - `off_t` file offset passed to `mmap`.
    #[must_use]
    pub fn resolve_bar_region_for_mmap(
        &self,
        fd: i32,
        file_offset: u64,
    ) -> Option<VfioPciRegionKind> {
        match self.active_fds.get(&fd) {
            Some(TracedFdKind::VfioDevice {
                region_offsets,
                region_sizes,
                ..
            }) => {
                for idx in 0..NUM_VFIO_PCI_REGIONS {
                    let reg_off = region_offsets.get(idx).copied().unwrap_or(0);
                    let reg_sz = region_sizes.get(idx).copied().unwrap_or(0);
                    if reg_sz > 0 && reg_off == file_offset {
                        let idx_u32 = u32::try_from(idx).unwrap_or(0);
                        return VfioPciRegionKind::try_from(idx_u32).ok();
                    }
                }
                None
            }
            Some(TracedFdKind::GasketAccel { .. }) => match file_offset {
                0 => Some(VfioPciRegionKind::Bar0),
                GASKET_BAR2_MMAP_OFFSET => Some(VfioPciRegionKind::Bar2),
                _ => None,
            },
            _ => None,
        }
    }

    /// Records a `munmap` teardown of a previously mapped BAR aperture.
    ///
    /// # Arguments
    ///
    /// * `mapped_vaddr` - Virtual start address passed to `munmap`.
    /// * `length` - Unmapped byte length.
    pub fn record_munmap(&mut self, mapped_vaddr: u64, length: u64) -> SiliconMmioTraceRecordProto {
        let removed = self.mapped_windows.remove(&mapped_vaddr);
        let bar_or_fd = removed.map_or(-1, MappedBarWindow::bar_number);
        self.push_record(
            "munmap",
            bar_or_fd,
            mapped_vaddr,
            length,
            0,
            String::from("SYS_MUNMAP"),
        )
    }

    /// Records a `poll` or `epoll_wait` interrupt completion wait.
    ///
    /// # Arguments
    ///
    /// * `syscall_name` - `"poll"` or `"epoll_wait"`.
    /// * `fd_or_epfd` - Primary polled `eventfd` or `epfd`.
    /// * `timeout_ms` - Timeout in milliseconds (`-1` for infinite).
    /// * `ready_count` - Number of signalled descriptors returned.
    pub fn record_poll_or_epoll(
        &mut self,
        syscall_name: &str,
        fd_or_epfd: i32,
        timeout_ms: i64,
        ready_count: i64,
    ) -> SiliconMmioTraceRecordProto {
        let encoded_timeout = u64::try_from(timeout_ms.max(0)).unwrap_or(0);
        self.push_record(
            syscall_name,
            fd_or_epfd,
            encoded_timeout,
            u64::try_from(ready_count.max(0)).unwrap_or(0),
            ready_count,
            format!("SYS_{}", syscall_name.to_ascii_uppercase()),
        )
    }

    /// Records a `SIGSEGV` single-step MMIO page-fault read or write inside a mapped BAR0/BAR2/BAR4 window.
    ///
    /// # Arguments
    ///
    /// * `fault_vaddr` - Faulting virtual address (`siginfo_t::si_addr`).
    /// * `is_write` - `true` when the x86-64/aarch64 fault error code indicates a store (`PF_WRITE`).
    /// * `observed_word` - 32-bit or 64-bit CSR value read or written at `fault_vaddr`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::VfioRegionMapError`] if `fault_vaddr` does not belong to any active
    /// mapped BAR aperture.
    pub fn record_sigsegv_mmio_fault(
        &mut self,
        fault_vaddr: u64,
        is_write: bool,
        observed_word: u64,
    ) -> LibTpuResult<SiliconMmioTraceRecordProto> {
        self.record_sigsegv_mmio_fault_sized(fault_vaddr, 8, is_write, observed_word)
    }

    /// Records a width-annotated (`4`-byte or `8`-byte) `SIGSEGV` MMIO page-fault transaction
    /// across `BAR0` (`4 GiB` `VfioBar0Offset64`), `BAR2` (`Bar2MmioOffset`), or `BAR4` (`16 MiB` `VfioBar4Offset64`).
    ///
    /// # Arguments
    ///
    /// * `fault_vaddr` - Faulting virtual address (`siginfo_t::si_addr`).
    /// * `width_bytes` - Access byte width (`1`, `2`, `4`, or `8`).
    /// * `is_write` - `true` when the page-fault error code indicates a store (`PF_WRITE`).
    /// * `observed_word` - Observed register word read or written at `fault_vaddr`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `width_bytes` is not in `{1, 2, 4, 8}`, or
    /// [`LibTpuError::VfioRegionMapError`] if `fault_vaddr` lies outside all mapped BAR windows.
    pub fn record_sigsegv_mmio_fault_sized(
        &mut self,
        fault_vaddr: u64,
        width_bytes: u8,
        is_write: bool,
        observed_word: u64,
    ) -> LibTpuResult<SiliconMmioTraceRecordProto> {
        if !matches!(width_bytes, 1 | 2 | 4 | 8) {
            return Err(LibTpuError::InvalidArgument {
                parameter: "width_bytes",
                reason: format!("Expected MMIO access width in {{1, 2, 4, 8}}, got {width_bytes}"),
            });
        }
        let hit = self
            .mapped_windows
            .values()
            .copied()
            .find(|win| win.contains_vaddr(fault_vaddr))
            .ok_or_else(|| {
                LibTpuError::vfio_region_map_error(
                    0,
                    0,
                    fault_vaddr,
                    u64::from(width_bytes),
                    None,
                    format!(
                        "SIGSEGV address {fault_vaddr:#x} lies outside all mapped BAR apertures"
                    ),
                )
            })?;
        let rel_offset = fault_vaddr.saturating_sub(hit.base_vaddr);
        let (bar_num, canonical_off, sym) = match hit.region_kind {
            VfioPciRegionKind::Bar0 => {
                let b0 = VfioBar0Offset64::new_checked(rel_offset, u64::from(width_bytes))
                    .map_or(Bar0MmioOffset(rel_offset).0, |v| v.0);
                (0, b0, format!("BAR0_CSR({b0:#x},w={width_bytes})"))
            }
            VfioPciRegionKind::Bar2 => {
                let b2 = Bar2MmioOffset(rel_offset);
                (2, b2.0, format!("BAR2_CSR({b2},w={width_bytes})"))
            }
            VfioPciRegionKind::Bar4 => {
                let b4 = VfioBar4Offset64::new_checked(rel_offset, u64::from(width_bytes))
                    .map_or(rel_offset, |v| v.0);
                (4, b4, format!("BAR4_CSR({b4:#x},w={width_bytes})"))
            }
            other => (
                hit.bar_number(),
                rel_offset,
                format!("{other:?}_CSR({rel_offset:#x},w={width_bytes})"),
            ),
        };
        let kind = if is_write { "mmio_write" } else { "mmio_read" };
        Ok(self.push_record_with_payload(
            kind,
            bar_num,
            canonical_off,
            observed_word,
            0,
            sym,
            vec![width_bytes],
        ))
    }

    /// Snapshots host memory bytes from a `VFIO_IOMMU_MAP_DMA` or `GASKET_IOCTL_MAP_BUFFER` arena
    /// at doorbell launch time so `IMEM`/`CMEM`/`continuation_bootloader` bytes are preserved (§7.2).
    ///
    /// # Arguments
    ///
    /// * `device_fd` - Owning `VfioContainerFd` or `GasketDeviceFd`.
    /// * `iova` - Mapped device IOVA start address.
    /// * `arena_size` - Total IOMMU-mapped arena byte length.
    /// * `snapshot_bytes` - Captured raw host memory bytes from the mapped arena.
    /// * `is_vfio` - `true` for `VFIO_IOMMU_MAP_DMA`, `false` for `GASKET_IOCTL_MAP_BUFFER`.
    pub fn record_dma_arena_snapshot(
        &mut self,
        device_fd: i32,
        iova: u64,
        arena_size: u64,
        snapshot_bytes: &[u8],
        is_vfio: bool,
    ) -> SiliconMmioTraceRecordProto {
        let driver_tag = if is_vfio { "VFIO_DMA" } else { "GASKET_DMA" };
        let sym = format!(
            "{driver_tag}_SNAPSHOT(iova={iova:#x},arena={arena_size:#x},captured={}B)",
            snapshot_bytes.len()
        );
        self.push_record_with_payload(
            "dma_snapshot",
            device_fd,
            iova,
            arena_size,
            0,
            sym,
            snapshot_bytes.to_vec(),
        )
    }

    /// Records a `close` syscall and removes `fd` from the active descriptor table.
    ///
    /// # Arguments
    ///
    /// * `fd` - Closed POSIX file descriptor.
    pub fn record_close(&mut self, fd: i32) -> SiliconMmioTraceRecordProto {
        let removed = self.active_fds.remove(&fd);
        let sym = match removed {
            Some(TracedFdKind::VfioContainer(_)) => String::from("CLOSE_VFIO_CONTAINER"),
            Some(TracedFdKind::VfioGroup { group_id, .. }) => {
                format!("CLOSE_VFIO_GROUP({group_id})")
            }
            Some(TracedFdKind::VfioDevice { pci_bdf, .. }) => {
                format!("CLOSE_VFIO_DEVICE({pci_bdf})")
            }
            Some(TracedFdKind::GasketAccel { accel_index, .. }) => {
                format!("CLOSE_GASKET_ACCEL({accel_index})")
            }
            Some(TracedFdKind::EventFd { .. }) => String::from("CLOSE_EVENTFD"),
            None => String::from("SYS_CLOSE"),
        };
        self.push_record("close", fd, 0, 0, 0, sym)
    }

    /// Serializes all captured [`SiliconMmioTraceRecordProto`] records to deterministic JSONL
    /// compatible with `scripts/differential_oracle.py::parse_mmio_trace_jsonl`.
    #[must_use]
    pub fn export_jsonl(&self) -> String {
        let mut out = String::with_capacity(self.records.len().saturating_mul(128));
        for rec in &self.records {
            use std::fmt::Write as _;
            let _ = writeln!(
                out,
                "{{\"seq\":{},\"kind\":\"{}\",\"fd_or_bar\":{},\"offset_or_cmd\":{},\"value_or_size\":{},\"return_code\":{},\"symbol_name\":\"{}\"}}",
                rec.seq,
                rec.event_kind,
                rec.fd_or_bar,
                rec.cmd_or_offset,
                rec.value_or_size,
                rec.return_code,
                rec.symbol_name
            );
        }
        out
    }
}

/// Maps raw Linux `VFIO` (`0x3B`) and `Gasket` (`0xDC`) `ioctl` request codes to canonical names.
///
/// # Arguments
///
/// * `request_cmd` - Raw `unsigned long` Linux `ioctl` request code.
#[must_use]
pub fn classify_ioctl_symbol(request_cmd: u64) -> String {
    match request_cmd {
        0x4008_DC00 => String::from("GASKET_IOCTL_RESET"),
        0x4010_DC01 => String::from("GASKET_IOCTL_SET_EVENTFD"),
        0x4008_DC02 => String::from("GASKET_IOCTL_CLEAR_EVENTFD"),
        0x8008_DC04 => String::from("GASKET_IOCTL_NUMBER_PAGE_TABLES"),
        0xC020_DC05 => String::from("GASKET_IOCTL_PAGE_TABLE_SIZE"),
        0xC020_DC06 => String::from("GASKET_IOCTL_SIMPLE_PAGE_TABLE_SIZE"),
        0x4020_DC07 => String::from("GASKET_IOCTL_PARTITION_PAGE_TABLE"),
        0x4020_DC08 => String::from("GASKET_IOCTL_MAP_BUFFER"),
        0x4020_DC09 => String::from("GASKET_IOCTL_UNMAP_BUFFER"),
        0x0000_DC0A => String::from("GASKET_IOCTL_CLEAR_INTERRUPT_COUNTS"),
        0x4020_DC0B => String::from("GASKET_IOCTL_REGISTER_INTERRUPT"),
        0x4008_DC0C => String::from("GASKET_IOCTL_UNREGISTER_INTERRUPT"),
        0x4018_DC0D => String::from("GASKET_IOCTL_MAP_DMABUF"),
        0x0000_3B64 => String::from("VFIO_GET_API_VERSION"),
        0x0000_3B65 => String::from("VFIO_CHECK_EXTENSION"),
        0x0000_3B66 => String::from("VFIO_SET_IOMMU"),
        0x0000_3B67 => String::from("VFIO_GROUP_GET_STATUS"),
        0x0000_3B68 => String::from("VFIO_GROUP_SET_CONTAINER"),
        0x0000_3B6A => String::from("VFIO_GROUP_GET_DEVICE_FD"),
        0x0000_3B6B => String::from("VFIO_DEVICE_GET_INFO"),
        0x0000_3B6C => String::from("VFIO_DEVICE_GET_REGION_INFO"),
        0x0000_3B6D => String::from("VFIO_DEVICE_GET_IRQ_INFO"),
        0x0000_3B6E => String::from("VFIO_DEVICE_SET_IRQS"),
        0x0000_3B6F => String::from("VFIO_DEVICE_RESET"),
        0x0000_3B71 => String::from("VFIO_IOMMU_MAP_DMA"),
        0x0000_3B72 => String::from("VFIO_IOMMU_UNMAP_DMA"),
        other => format!("IOCTL_{other:#010x}"),
    }
}

/// Extracts relocated `CODE` (`IMEM`) and `DATA` (`CMEM`) binary segments into a [`SiliconKernelCaptureProto`].
///
/// Decodes `serialized_executable` as either [`TpuExecutableProto`] or [`TpuCoreProgramProto`] and
/// pairs the unpacked segments with `mmio_records`.
///
/// # Arguments
///
/// * `workload_name` - Reference workload identifier (e.g. `"matmul_128x128_bf16"`).
/// * `generation` - Target Cloud TPU generation (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`).
/// * `serialized_executable` - Raw `PJRT_Executable_Serialize` (`xla.TpuExecutableProto`) or
///   `tpu.TpuCoreProgramProto` wire bytes.
/// * `mmio_records` - Ordered [`SiliconMmioTraceRecordProto`] sequence captured during execution.
///
/// # Errors
///
/// Returns [`LibTpuError::ExecutableRelocationSegmentError`] if `serialized_executable` is empty
/// or cannot be decoded as either [`TpuExecutableProto`] or [`TpuCoreProgramProto`].
pub fn extract_kernel_capture_from_executable_bytes(
    workload_name: &str,
    generation: &str,
    serialized_executable: &[u8],
    mmio_records: Vec<SiliconMmioTraceRecordProto>,
) -> LibTpuResult<SiliconKernelCaptureProto> {
    if serialized_executable.is_empty() {
        return Err(LibTpuError::executable_relocation_segment_error(
            String::from("CODE"),
            0,
            0,
            0,
            String::from("Empty serialized executable payload"),
        ));
    }

    let core_prog = if let Ok(exec_pb) = TpuExecutableProto::decode_proto(serialized_executable)
        && let Some(ds) = exec_pb.ds_executable
        && let Some(cp) = ds.core_program
    {
        cp
    } else if let Ok(cp) = TpuCoreProgramProto::decode_proto(serialized_executable)
        && (!cp.memory_segments.is_empty() || cp.abi.is_some())
    {
        cp
    } else {
        return Err(LibTpuError::executable_relocation_segment_error(
            String::from("CODE"),
            0,
            0,
            u64::try_from(serialized_executable.len()).unwrap_or(0),
            String::from(
                "Payload did not contain a valid TpuExecutableProto or TpuCoreProgramProto",
            ),
        ));
    };

    if let Some(ref abi) = core_prog.abi
        && abi.base_abi_version != 0
        && !libtpu_core::types::TpuRuntimeBaseAbiVersion(abi.base_abi_version)
            .is_backward_compatible()
    {
        return Err(LibTpuError::executable_relocation_segment_error(
            String::from("ABI"),
            u32::try_from(abi.base_abi_version).unwrap_or(0),
            0,
            0,
            format!(
                "Unsupported TpuCoreProgramAbiProto.base_abi_version {} (expected 166..=168)",
                abi.base_abi_version
            ),
        ));
    }

    let mut imem_code = Vec::new();
    let mut cmem_data = Vec::new();

    for seg_set in &core_prog.memory_segments {
        let blob = &seg_set.initialized_data;
        if seg_set.segments.is_empty() {
            if seg_set.memory_type == 1 {
                imem_code.extend_from_slice(blob);
            } else {
                cmem_data.extend_from_slice(blob);
            }
            continue;
        }
        for seg in &seg_set.segments {
            let slice = extract_segment_range_bytes(blob, seg.segment.as_ref());
            if seg.segment_type == 1 {
                imem_code.extend_from_slice(slice);
            } else if seg.segment_type == 2 {
                cmem_data.extend_from_slice(slice);
            }
        }
    }

    Ok(SiliconKernelCaptureProto {
        generation: String::from(generation),
        workload_name: String::from(workload_name),
        tpu_executable_proto_bytes: serialized_executable.to_vec(),
        imem_code_segment_bytes: imem_code,
        cmem_data_segment_bytes: cmem_data,
        entry_point_pc: 0,
        trace_records: mmio_records,
    })
}

/// Slices a validated byte window out of `initialized_data` according to `TpuMemorySegmentProto.segment`.
///
/// # Arguments
///
/// * `initialized_data` - Backing `TpuMemorySegmentSetProto.initialized_data` buffer.
/// * `segment` - Optional oneof range selector (`InitializedDataRange`).
fn extract_segment_range_bytes<'a>(
    initialized_data: &'a [u8],
    segment: Option<&tpu_memory_segment_proto::Segment>,
) -> &'a [u8] {
    if let Some(tpu_memory_segment_proto::Segment::InitializedDataRange(range)) = segment
        && let Ok(start) = usize::try_from(range.start_byte_offset)
        && let Ok(len) = usize::try_from(range.size)
        && let Some(sub) = initialized_data.get(start..start.saturating_add(len))
    {
        return sub;
    }
    initialized_data
}

/// Process-global [`SiliconTraceInterposerState`] singleton protected by a `parking_lot::Mutex`.
fn global_trace_interposer() -> &'static Mutex<SiliconTraceInterposerState> {
    static INSTANCE: OnceLock<Mutex<SiliconTraceInterposerState>> = OnceLock::new();
    INSTANCE.get_or_init(|| Mutex::new(SiliconTraceInterposerState::new()))
}

/// Resets the process-global [`SiliconTraceInterposerState`] (`libtpu_rs_mmio_trace_reset`).
///
/// # Safety
///
/// Safe to invoke from any C thread; acquires the internal trace mutex without dereferencing raw pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_mmio_trace_reset() {
    ffi_catch_unwind((), || {
        global_trace_interposer().lock().reset();
    });
}

/// Queries the number of recorded trace events in the process-global interposer (`libtpu_rs_mmio_trace_count`).
///
/// # Arguments
///
/// * `count_out` - Non-null output pointer receiving the event count.
///
/// # Safety
///
/// `count_out` must be null or a valid writable `*mut usize` pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_mmio_trace_count(count_out: *mut usize) -> LibTpuCStatus {
    ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: ptr::null_mut(),
        },
        || {
            if count_out.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "count_out",
                });
            }
            let len = global_trace_interposer().lock().records().len();
            // SAFETY: `count_out` was verified non-null above.
            unsafe {
                *count_out = len;
            }
            c_status_ok()
        },
    )
}

/// Appends a hardware trace event into the process-global interposer (`libtpu_rs_mmio_trace_record_event`).
///
/// # Arguments
///
/// * `kind` - NUL-terminated ASCII event kind (`"open"`, `"ioctl"`, `"mmap"`, `"mmio_read"`, etc.).
/// * `fd_or_bar` - POSIX file descriptor or BAR index.
/// * `offset_or_cmd` - Register offset, `mmap` offset, or `ioctl` command code.
/// * `value_or_size` - Observed CSR value, mapped byte length, or `ioctl` payload.
/// * `return_code` - Syscall return code.
///
/// # Safety
///
/// `kind` must be null or a valid NUL-terminated C string pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_mmio_trace_record_event(
    kind: *const c_char,
    fd_or_bar: i32,
    offset_or_cmd: u64,
    value_or_size: u64,
    return_code: i64,
) -> LibTpuCStatus {
    ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: ptr::null_mut(),
        },
        || {
            if kind.is_null() {
                return c_status_err(&LibTpuError::NullPointer { parameter: "kind" });
            }
            // SAFETY: `kind` was verified non-null and points to a NUL-terminated C string.
            let kind_str = unsafe { CStr::from_ptr(kind) }.to_string_lossy();
            let mut guard = global_trace_interposer().lock();
            let sym = if kind_str == "ioctl" {
                classify_ioctl_symbol(offset_or_cmd)
            } else {
                format!("FFI_{}", kind_str.to_ascii_uppercase())
            };
            let _ = guard.push_record(
                &kind_str,
                fd_or_bar,
                offset_or_cmd,
                value_or_size,
                return_code,
                sym,
            );
            c_status_ok()
        },
    )
}

/// Exports the process-global MMIO/ioctl trace buffer as a NUL-terminated JSONL string
/// (`libtpu_rs_mmio_trace_export_jsonl`, freeable via [`libtpu_rs_mmio_trace_string_free`]).
///
/// # Arguments
///
/// * `jsonl_out` - Non-null output pointer receiving the newly allocated C string.
///
/// # Safety
///
/// `jsonl_out` must be null or a valid writable `*mut *mut c_char` pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_mmio_trace_export_jsonl(
    jsonl_out: *mut *mut c_char,
) -> LibTpuCStatus {
    ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: ptr::null_mut(),
        },
        || {
            if jsonl_out.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "jsonl_out",
                });
            }
            let rendered = global_trace_interposer().lock().export_jsonl();
            let c_str = CString::new(rendered).unwrap_or_default();
            // SAFETY: `jsonl_out` was verified non-null above.
            unsafe {
                *jsonl_out = c_str.into_raw();
            }
            c_status_ok()
        },
    )
}

/// Frees a NUL-terminated string allocated by [`libtpu_rs_mmio_trace_export_jsonl`]
/// (`libtpu_rs_mmio_trace_string_free`).
///
/// # Arguments
///
/// * `str_ptr` - C string pointer previously returned by [`libtpu_rs_mmio_trace_export_jsonl`], or null.
///
/// # Safety
///
/// `str_ptr` must be null or a pointer returned by [`libtpu_rs_mmio_trace_export_jsonl`] that has
/// not yet been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_mmio_trace_string_free(str_ptr: *mut c_char) {
    ffi_catch_unwind((), || {
        if !str_ptr.is_null() {
            // SAFETY: `str_ptr` was allocated via `CString::into_raw`.
            unsafe {
                drop(CString::from_raw(str_ptr));
            }
        }
    });
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit and 100% branch coverage tests for [`super::SiliconTraceInterposerState`].

    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::rust_ergonomic_api::libtpu_rs_status_free;
    use libtpu_core::proto::{
        DeepseaExecutableProto, TpuCoreProgramAbiProto, TpuMemorySegmentProto,
        TpuMemorySegmentRangeProto, TpuMemorySegmentSetProto,
    };

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_vfio_and_gasket_lifecycle_and_sigsegv_mmio_tracing() -> LibTpuResult<()> {
        let mut tracer = SiliconTraceInterposerState::new();
        assert_eq!(tracer.records(), []);

        // 1. VFIO container -> group -> device FD -> region info -> eventfd -> mmap -> SIGSEGV -> munmap -> close
        let r_cont = tracer.record_open("/dev/vfio/vfio", 2, 10, false)?;
        assert_eq!(r_cont.seq, 1);
        assert!(matches!(
            tracer.lookup_fd(10),
            Some(TracedFdKind::VfioContainer(_))
        ));

        let _ = tracer.record_open("/dev/vfio/3", 2, 11, false)?;
        let _ = tracer.record_open("/dev/vfio/devices/vfio4", 2, 12, false)?;
        assert!(tracer.record_open("/dev/vfio/vfio", 2, -1, false).is_err());
        assert!(tracer.record_open("/dev/vfio/3", 2, -1, false).is_err());
        assert!(tracer.record_open("/dev/accel0", 2, -1, false).is_err());
        assert!(
            tracer
                .record_open("/dev/vfio/not_a_number", 2, 13, false)
                .is_err()
        );
        assert!(tracer.record_open("/dev/null", 2, 14, false).is_err());
        assert!(tracer.record_open("/dev/accelXYZ", 2, 15, false).is_err());

        // VFIO_GROUP_GET_DEVICE_FD on non-group or negative child FD fails
        assert!(
            tracer
                .record_vfio_get_device_fd(10, "0000:00:04.0", 20)
                .is_err()
        );
        assert!(
            tracer
                .record_vfio_get_device_fd(11, "0000:00:04.0", -1)
                .is_err()
        );
        let r_dev = tracer.record_vfio_get_device_fd(11, "0000:00:04.0", 20)?;
        assert_eq!(r_dev.return_code, 20);
        // Unpopulated (size == 0) VFIO regions must not match mmap offsets
        assert_eq!(tracer.resolve_bar_region_for_mmap(20, 0), None);

        // Region info on invalid FD or invalid index fails
        assert!(
            tracer
                .record_vfio_region_info(99, VfioRegionIndex::BAR0, 0x1000, 0x0400_0000)
                .is_err()
        );
        assert!(
            tracer
                .record_vfio_region_info(20, VfioRegionIndex(99), 0, 0)
                .is_err()
        );

        // Register all BAR variants for 100% bar_number() coverage
        for (idx, off, sz) in [
            (0_u32, 0x0000_0000_u64, 0x0400_0000_u64),
            (1, 0x0400_0000, 0x1000),
            (2, 0x1_0000_0000, 0x8000_0000),
            (3, 0x2_0000_0000, 0x1000),
            (4, 0x3_0000_0000, 0x1000_0000),
            (5, 0x4_0000_0000, 0x1000),
            (6, 0x5_0000_0000, 0x1000),
            (7, 0x7000_0000_0000, 0x1000),
            (8, 0x8000_0000_0000, 0x1000),
        ] {
            let _ = tracer.record_vfio_region_info(20, VfioRegionIndex(idx), off, sz)?;
        }

        for (kind, expected_bar) in [
            (VfioPciRegionKind::Bar0, 0),
            (VfioPciRegionKind::Bar1, 1),
            (VfioPciRegionKind::Bar2, 2),
            (VfioPciRegionKind::Bar3, 3),
            (VfioPciRegionKind::Bar4, 4),
            (VfioPciRegionKind::Bar5, 5),
            (VfioPciRegionKind::Rom, 6),
            (VfioPciRegionKind::PciConfig, 7),
            (VfioPciRegionKind::Vga, 8),
        ] {
            let win = MappedBarWindow {
                base_vaddr: 0x1000,
                byte_len: 0x1000,
                region_kind: kind,
                device_fd: 20,
                sigsegv_protected: true,
            };
            assert_eq!(win.bar_number(), expected_bar);
        }
        let empty_win = MappedBarWindow {
            base_vaddr: 0x2000,
            byte_len: 0,
            region_kind: VfioPciRegionKind::Bar0,
            device_fd: 20,
            sigsegv_protected: false,
        };
        assert!(!empty_win.contains_vaddr(0x2000));
        assert!(
            !MappedBarWindow {
                base_vaddr: 0x2000,
                byte_len: 0x100,
                region_kind: VfioPciRegionKind::Bar0,
                device_fd: 20,
                sigsegv_protected: false,
            }
            .contains_vaddr(0x1FFF)
        );

        // Eventfd + MSI-X bind (including negative eventfd ignored branch & unbound eventfd branch)
        let _ = tracer.record_eventfd(0, 0x80800, -1);
        let _ = tracer.record_eventfd(0, 0x80800, 30);
        let _ = tracer.record_bind_msix_eventfd(20, 30, MsixVectorIndex(3), 0x0000_3B6E);
        let _ = tracer.record_bind_msix_eventfd(20, 999, MsixVectorIndex(4), 0x0000_3B6E);

        // Generic ioctls (empty hint + explicit hint + all classify_ioctl_symbol arms)
        let _ = tracer.record_ioctl(10, 0x0000_3B64, 0, 0, "");
        let _ = tracer.record_ioctl(10, 0x0000_3B71, 0x40_0000, 0, "CUSTOM_DMA_MAP");
        for cmd in [
            0x4008_DC00,
            0x4010_DC01,
            0x4008_DC02,
            0x8008_DC04,
            0xC020_DC05,
            0xC020_DC06,
            0x4020_DC07,
            0x4020_DC08,
            0x4020_DC09,
            0x0000_DC0A,
            0x4020_DC0B,
            0x4008_DC0C,
            0x4018_DC0D,
            0x0000_3B64,
            0x0000_3B65,
            0x0000_3B66,
            0x0000_3B67,
            0x0000_3B68,
            0x0000_3B6A,
            0x0000_3B6B,
            0x0000_3B6C,
            0x0000_3B6D,
            0x0000_3B6E,
            0x0000_3B6F,
            0x0000_3B71,
            0x0000_3B72,
            0xDEAD_BEEF,
        ] {
            assert_ne!(classify_ioctl_symbol(cmd), "");
        }

        // mmap on VFIO BAR0, BAR2, BAR4, unknown offset, and untracked FD
        let _ = tracer.record_mmap(20, 0x0000_0000, 0x0400_0000, 0x7F00_0000_0000, true);
        let _ = tracer.record_mmap(20, 0x1_0000_0000, 0x8000_0000, 0x7F01_0000_0000, true);
        let _ = tracer.record_mmap(20, 0x3_0000_0000, 0x1000_0000, 0x7F03_0000_0000, true);
        let _ = tracer.record_mmap(20, 0x9999_0000, 0x1000, 0x7F04_0000_0000, false);
        let _ = tracer.record_mmap(999, 0, 0x1000, 0x7F05_0000_0000, false);

        // Gasket /dev/accel0 open + mmap BAR0, BAR2, and unknown offset
        let _ = tracer.record_open("/dev/accel0", 2, 40, true)?;
        let _ = tracer.record_mmap(40, 0, 0x0400_0000, 0x7F10_0000_0000, false);
        let _ = tracer.record_mmap(
            40,
            GASKET_BAR2_MMAP_OFFSET,
            0x8000_0000,
            0x7F20_0000_0000,
            false,
        );
        let _ = tracer.record_mmap(40, 0x2000_0000, 0x1000, 0x7F30_0000_0000, false);

        // SIGSEGV MMIO read/write on BAR0, BAR2, BAR4, and unmapped fault error
        let m0 = tracer.record_sigsegv_mmio_fault(0x7F00_0001_0008, true, 0x1F)?;
        assert_eq!(m0.event_kind, "mmio_write");
        assert_eq!(m0.fd_or_bar, 0);
        assert_eq!(m0.cmd_or_offset, 0x0001_0008);

        let m2 = tracer.record_sigsegv_mmio_fault(0x7F01_0020_2018, false, 0x1)?;
        assert_eq!(m2.event_kind, "mmio_read");
        assert_eq!(m2.fd_or_bar, 2);

        let m4 = tracer.record_sigsegv_mmio_fault(0x7F03_0000_0010, false, 0xAA)?;
        assert_eq!(m4.fd_or_bar, 4);

        assert!(
            tracer
                .record_sigsegv_mmio_fault(0x1234_5678, false, 0)
                .is_err()
        );

        // poll / epoll_wait (positive & negative timeout/ready branches)
        let _ = tracer.record_poll_or_epoll("poll", 30, -1, 1);
        let _ = tracer.record_poll_or_epoll("epoll_wait", 31, 50, -4);

        // munmap tracked + untracked
        let _ = tracer.record_munmap(0x7F00_0000_0000, 0x0400_0000);
        let _ = tracer.record_munmap(0xDEAD_0000, 0x1000);

        // close all 5 TracedFdKind variants + untracked FD
        let _ = tracer.record_close(10);
        let _ = tracer.record_close(11);
        let _ = tracer.record_close(20);
        let _ = tracer.record_close(40);
        let _ = tracer.record_close(30);
        let _ = tracer.record_close(777);

        let jsonl = tracer.export_jsonl();
        assert!(jsonl.contains("\"kind\":\"mmio_write\""));
        assert!(jsonl.contains("CLOSE_VFIO_DEVICE"));

        tracer.reset();
        assert_eq!(tracer.records(), []);
        Ok(())
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_extract_kernel_capture_from_executable_bytes_and_c_ffi() -> LibTpuResult<()> {
        assert!(
            extract_kernel_capture_from_executable_bytes("scalar_add", "v6e", b"", Vec::new())
                .is_err()
        );
        assert!(
            extract_kernel_capture_from_executable_bytes(
                "scalar_add",
                "v6e",
                b"\xff\xff\xff",
                Vec::new()
            )
            .is_err()
        );

        assert!(
            extract_kernel_capture_from_executable_bytes(
                "scalar_add",
                "v6e",
                &TpuExecutableProto {
                    ds_executable: Some(DeepseaExecutableProto {
                        core_program: None,
                        ..DeepseaExecutableProto::default()
                    }),
                    ..TpuExecutableProto::default()
                }
                .encode_proto(),
                Vec::new(),
            )
            .is_err()
        );

        // ABI mismatch check (`base_abi_version != 167`)
        let bad_abi_prog = TpuCoreProgramProto {
            abi: Some(TpuCoreProgramAbiProto {
                base_abi_version: 99,
                ..TpuCoreProgramAbiProto::default()
            }),
            ..TpuCoreProgramProto::default()
        };
        assert!(
            extract_kernel_capture_from_executable_bytes(
                "scalar_add",
                "v6e",
                &bad_abi_prog.encode_proto(),
                Vec::new(),
            )
            .is_err()
        );

        // Valid TpuExecutableProto with ranged CODE + DATA + out-of-range fallback + segmentless sets
        let combined_blob = vec![0x11, 0x22, 0x33, 0x44, 0xAA, 0xBB];
        let core_prog = TpuCoreProgramProto {
            memory_segments: vec![
                TpuMemorySegmentSetProto {
                    memory_type: 1,
                    segments: vec![
                        TpuMemorySegmentProto {
                            segment_type: 1,
                            memory_type: 1,
                            segment: Some(tpu_memory_segment_proto::Segment::InitializedDataRange(
                                TpuMemorySegmentRangeProto {
                                    start_byte_offset: 0,
                                    size: 4,
                                },
                            )),
                        },
                        TpuMemorySegmentProto {
                            segment_type: 2,
                            memory_type: 2,
                            segment: Some(tpu_memory_segment_proto::Segment::InitializedDataRange(
                                TpuMemorySegmentRangeProto {
                                    start_byte_offset: 4,
                                    size: 2,
                                },
                            )),
                        },
                        TpuMemorySegmentProto {
                            segment_type: 3,
                            memory_type: 1,
                            segment: None,
                        },
                        TpuMemorySegmentProto {
                            segment_type: 1,
                            memory_type: 1,
                            segment: Some(tpu_memory_segment_proto::Segment::InitializedDataRange(
                                TpuMemorySegmentRangeProto {
                                    start_byte_offset: 0,
                                    size: 999,
                                },
                            )),
                        },
                        TpuMemorySegmentProto {
                            segment_type: 1,
                            memory_type: 1,
                            segment: Some(tpu_memory_segment_proto::Segment::InitializedDataRange(
                                TpuMemorySegmentRangeProto {
                                    start_byte_offset: -1,
                                    size: 2,
                                },
                            )),
                        },
                        TpuMemorySegmentProto {
                            segment_type: 1,
                            memory_type: 1,
                            segment: Some(tpu_memory_segment_proto::Segment::InitializedDataRange(
                                TpuMemorySegmentRangeProto {
                                    start_byte_offset: 0,
                                    size: -2,
                                },
                            )),
                        },
                    ],
                    initialized_data: combined_blob,
                    ..TpuMemorySegmentSetProto::default()
                },
                TpuMemorySegmentSetProto {
                    memory_type: 1,
                    segments: Vec::new(),
                    initialized_data: vec![0x53],
                    ..TpuMemorySegmentSetProto::default()
                },
                TpuMemorySegmentSetProto {
                    memory_type: 2,
                    segments: Vec::new(),
                    initialized_data: vec![0xCC],
                    ..TpuMemorySegmentSetProto::default()
                },
            ],
            abi: Some(TpuCoreProgramAbiProto {
                base_abi_version: 168,
                ..TpuCoreProgramAbiProto::default()
            }),
            ..TpuCoreProgramProto::default()
        };
        let tpu_exec = TpuExecutableProto {
            ds_executable: Some(DeepseaExecutableProto {
                core_program: Some(core_prog.clone()),
                ..DeepseaExecutableProto::default()
            }),
            ..TpuExecutableProto::default()
        };
        let cap = extract_kernel_capture_from_executable_bytes(
            "matmul_128x128_bf16",
            "v6e",
            &tpu_exec.encode_proto(),
            Vec::new(),
        )?;
        assert_eq!(cap.workload_name, "matmul_128x128_bf16");
        assert_eq!(cap.cmem_data_segment_bytes, vec![0xAA, 0xBB, 0xCC]);
        assert_ne!(cap.imem_code_segment_bytes, [] as [u8; 0]);

        // Direct TpuCoreProgramProto decode path with base_abi_version == 0 and abi == None
        let mut bare_prog = core_prog;
        if let Some(ref mut abi) = bare_prog.abi {
            abi.base_abi_version = 0;
        }
        let cap2 = extract_kernel_capture_from_executable_bytes(
            "scalar_add",
            "v5e",
            &bare_prog.encode_proto(),
            Vec::new(),
        )?;
        assert_eq!(cap2.generation, "v5e");
        bare_prog.abi = None;
        let cap3 = extract_kernel_capture_from_executable_bytes(
            "scalar_add",
            "v5p",
            &bare_prog.encode_proto(),
            Vec::new(),
        )?;
        assert_eq!(cap3.generation, "v5p");

        // Exercise C FFI entrypoints (null pointer guards + valid calls)
        // SAFETY: Exercising C FFI trace entrypoints with valid stack pointers and null checks.
        unsafe {
            libtpu_rs_mmio_trace_reset();

            let err_st = libtpu_rs_mmio_trace_count(ptr::null_mut());
            assert_ne!(err_st.code, 0);
            libtpu_rs_status_free(err_st);

            let null_event_err = libtpu_rs_mmio_trace_record_event(ptr::null(), 0, 0, 0, 0);
            assert_ne!(null_event_err.code, 0);
            libtpu_rs_status_free(null_event_err);

            let null_export_err = libtpu_rs_mmio_trace_export_jsonl(ptr::null_mut());
            assert_ne!(null_export_err.code, 0);
            libtpu_rs_status_free(null_export_err);

            let kind_ioctl = CString::new("ioctl").unwrap_or_default();
            let kind_mmio = CString::new("mmio_read").unwrap_or_default();
            assert_eq!(
                libtpu_rs_mmio_trace_record_event(kind_ioctl.as_ptr(), 3, 0x0000_3B64, 0, 0).code,
                0
            );
            assert_eq!(
                libtpu_rs_mmio_trace_record_event(kind_mmio.as_ptr(), 0, 0x10000, 0x55, 0).code,
                0
            );

            let mut cnt = 0_usize;
            assert_eq!(libtpu_rs_mmio_trace_count(ptr::addr_of_mut!(cnt)).code, 0);
            assert_eq!(cnt, 2);

            let mut jsonl_ptr: *mut c_char = ptr::null_mut();
            assert_eq!(
                libtpu_rs_mmio_trace_export_jsonl(ptr::addr_of_mut!(jsonl_ptr)).code,
                0
            );
            assert!(!jsonl_ptr.is_null());
            let exported = CStr::from_ptr(jsonl_ptr).to_string_lossy().into_owned();
            assert!(exported.contains("VFIO_GET_API_VERSION"));
            libtpu_rs_mmio_trace_string_free(ptr::null_mut());
            libtpu_rs_mmio_trace_string_free(jsonl_ptr);
            libtpu_rs_mmio_trace_reset();
        }

        // Exercise BAR4 + PCI_CONFIG width-annotated SIGSEGV faults and VFIO/Gasket DMA snapshots (§7.2)
        let mut st = SiliconTraceInterposerState::new();
        st.record_open("/dev/vfio/0", 2, 11, false)?;
        st.record_vfio_get_device_fd(11, "0000:00:04.0", 12)?;
        st.record_vfio_region_info(12, VfioRegionIndex::BAR4, 0x4000_0000, 0x0100_0000)?;
        st.record_vfio_region_info(12, VfioRegionIndex::PCI_CONFIG, 0x7000_0000, 0x1000)?;
        st.record_mmap(12, 0x4000_0000, 0x0100_0000, 0x7F00_0000_0000, true);
        st.record_mmap(12, 0x7000_0000, 0x1000, 0x7F01_0000_0000, true);
        assert!(
            st.record_sigsegv_mmio_fault_sized(0x7F00_0000_0010, 3, true, 0x1)
                .is_err()
        );
        assert!(
            st.record_sigsegv_mmio_fault_sized(0x9999_0000_0000, 4, false, 0x0)
                .is_err()
        );
        let b4_w = st.record_sigsegv_mmio_fault_sized(0x7F00_0000_0020, 4, true, 0xABCD)?;
        assert_eq!(b4_w.fd_or_bar, 4);
        assert_eq!(b4_w.struct_payload, vec![4]);
        let cfg_r = st.record_sigsegv_mmio_fault_sized(0x7F01_0000_0004, 2, false, 0x0006)?;
        assert_eq!(cfg_r.fd_or_bar, 7);
        assert_eq!(cfg_r.struct_payload, vec![2]);

        let snap_vfio = st.record_dma_arena_snapshot(12, 0x1000_0000, 65_536, &[0x53, 0x01], true);
        assert_eq!(snap_vfio.event_kind, "dma_snapshot");
        assert!(snap_vfio.symbol_name.starts_with("VFIO_DMA_SNAPSHOT"));
        assert_eq!(snap_vfio.struct_payload, vec![0x53, 0x01]);
        let snap_gsk = st.record_dma_arena_snapshot(12, 0x2000_0000, 4_096, &[0x55], false);
        assert!(snap_gsk.symbol_name.starts_with("GASKET_DMA_SNAPSHOT"));
        Ok(())
    }
}
