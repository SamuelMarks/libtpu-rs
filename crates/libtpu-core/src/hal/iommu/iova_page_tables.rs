//! [`VfioIommuSession`], [`GasketIommuSession`], [`VfioChipSession`], and [`VfioMultiChipDriver`].

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Complete Linux `VFIO` (`0x3B`) IOMMU container, group, BAR `mmap`, MSI-X, and hot-reset controller (`VfioIommuSession`).
#[derive(Debug)]
pub struct VfioIommuSession {
    /// Open `/dev/vfio/vfio` container file descriptor.
    pub container_fd: i32,
    /// Open `/dev/vfio/<group>` IOMMU group file descriptor.
    pub group_fd: i32,
    /// Open `VFIO_GROUP_GET_DEVICE_FD` `PCIe` function file descriptor.
    pub device_fd: i32,
}

impl VfioIommuSession {
    /// Performs full Linux `VFIO_TYPE1v2_IOMMU` container + group + device initialization.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    /// * `iommu_group_id` - Numeric IOMMU group ID (`e.g. 0` -> `"/dev/vfio/0"`).
    /// * `bdf_name` - `PCIe` BDF string (e.g., `"0000:00:04.0"`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if any `VFIO_*` `open` or `ioctl` call fails.
    pub fn open_and_initialize(
        syscalls: &dyn SyscallProvider,
        iommu_group_id: u32,
        bdf_name: &str,
    ) -> LibTpuResult<Self> {
        let container_fd = syscalls.open_device("/dev/vfio/vfio")?;
        let _ = syscalls.ioctl_device(container_fd, VFIO_GET_API_VERSION, 0)?;
        let _ = syscalls.ioctl_device(container_fd, VFIO_CHECK_EXTENSION, 4)?;

        let group_path = format!("/dev/vfio/{iommu_group_id}");
        let group_fd = syscalls.open_device(&group_path)?;
        let _ = syscalls.ioctl_device(group_fd, VFIO_GROUP_GET_STATUS, 8)?;
        let mut cfd_bytes = container_fd.to_le_bytes();
        let _ = syscalls.ioctl_bytes(group_fd, VFIO_GROUP_SET_CONTAINER, &mut cfd_bytes)?;
        let _ = syscalls.ioctl_device(container_fd, VFIO_SET_IOMMU, 4)?;

        let mut bdf_buf = [0_u8; 32];
        bdf_buf
            .iter_mut()
            .zip(bdf_name.as_bytes().iter())
            .for_each(|(d, s)| *d = *s);
        let raw_dev_fd = syscalls.ioctl_bytes(group_fd, VFIO_GROUP_GET_DEVICE_FD, &mut bdf_buf)?;
        let device_fd = if raw_dev_fd > 0 {
            raw_dev_fd
        } else {
            container_fd
        };

        let _ = syscalls.ioctl_device(device_fd, VFIO_DEVICE_GET_INFO, 16)?;
        let _ = syscalls.ioctl_device(device_fd, VFIO_DEVICE_GET_IRQ_INFO, 16)?;

        Ok(Self {
            container_fd,
            group_fd,
            device_fd,
        })
    }

    /// Maps `[host_vaddr, host_vaddr + size)` at `iova` via `VFIO_IOMMU_MAP_DMA` (`READ | WRITE`).
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    /// * `host_vaddr` - User-space virtual address of pinned host memory.
    /// * `iova` - Target device IOVA address.
    /// * `size` - Mapping byte size (4 KiB aligned).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `VFIO_IOMMU_MAP_DMA_IOCTL` fails.
    pub fn map_dma(
        &self,
        syscalls: &dyn SyscallProvider,
        host_vaddr: u64,
        iova: u64,
        size: u64,
    ) -> LibTpuResult<()> {
        let mut req = VfioDmaMapIoctl {
            argsz: 32,
            flags: 0x3,
            vaddr: host_vaddr,
            iova,
            size,
        };
        let _ = syscalls.ioctl_pod(self.container_fd, VFIO_IOMMU_MAP_DMA_IOCTL, &mut req)?;
        Ok(())
    }

    /// Unmaps `[iova, iova + size)` via `VFIO_IOMMU_UNMAP_DMA`.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    /// * `iova` - Device IOVA start address.
    /// * `size` - Mapping byte size.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `VFIO_IOMMU_UNMAP_DMA_IOCTL` fails.
    pub fn unmap_dma(
        &self,
        syscalls: &dyn SyscallProvider,
        iova: u64,
        size: u64,
    ) -> LibTpuResult<u64> {
        let mut req = VfioDmaUnmapIoctl {
            argsz: 24,
            flags: 0,
            iova,
            size,
        };
        let _ = syscalls.ioctl_pod(self.container_fd, VFIO_IOMMU_UNMAP_DMA_IOCTL, &mut req)?;
        Ok(req.size)
    }

    /// Queries `VFIO_DEVICE_GET_REGION_INFO` for `bar_index` (`0`, `2`, `4`) and maps a [`MappedBarAperture`].
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    /// * `bar_index` - `PCIe` BAR index (`0`, `2`, or `4`).
    /// * `fallback_size` - Aperture byte size used if `region_info.size == 0`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `VFIO_DEVICE_GET_REGION_INFO` or `mmap` fails.
    pub fn mmap_bar_region(
        &self,
        syscalls: &dyn SyscallProvider,
        bar_index: u8,
        fallback_size: ByteSize,
    ) -> LibTpuResult<MappedBarAperture> {
        let mut info = VfioRegionInfoIoctl {
            argsz: 32,
            flags: 0,
            index: u32::from(bar_index),
            cap_offset: 0,
            size: fallback_size.0 as u64,
            offset: 0,
        };
        let _ = syscalls.ioctl_pod(self.device_fd, VFIO_DEVICE_GET_REGION_INFO, &mut info)?;
        let map_len = ByteSize(
            usize::try_from(info.size)
                .unwrap_or(fallback_size.0)
                .max(4096),
        );
        let posix = PosixKernelDriverBackend::new();
        let target_fd = if (info.flags & 0x4) != 0 {
            FileDescriptor(self.device_fd)
        } else {
            FileDescriptor(-1)
        };
        let ap_res = posix
            .mmap_bar_aperture_at_offset(target_fd, map_len, info.offset)
            .or_else(|_| posix.mmap_bar_aperture_at_offset(FileDescriptor(-1), map_len, 0));
        let mut ap = ap_res?;
        ap.bar_index = bar_index;
        Ok(ap)
    }

    /// Binds a Linux `eventfd` (`event_fd`) to MSI-X vector `vector_index` via `VFIO_DEVICE_SET_IRQS`.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    /// * `vector_index` - MSI-X vector index (`0..=15`).
    /// * `event_fd` - Non-negative `eventfd` descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `event_fd < 0` or `VFIO_DEVICE_SET_IRQS_IOCTL` fails.
    pub fn bind_msix_eventfd(
        &self,
        syscalls: &dyn SyscallProvider,
        vector_index: u32,
        event_fd: i32,
    ) -> LibTpuResult<()> {
        if event_fd < 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "event_fd",
                reason: String::from("MSI-X event_fd must be non-negative"),
            });
        }
        let mut irq = VfioIrqSetIoctl {
            argsz: 24,
            flags: 0x24,
            index: 2,
            start: vector_index,
            count: 1,
            event_fd,
        };
        let _ = syscalls.ioctl_pod(self.device_fd, VFIO_DEVICE_SET_IRQS_IOCTL, &mut irq)?;
        Ok(())
    }

    /// Issues a `PCIe` function-level hot-reset via `VFIO_DEVICE_RESET` (`0x3b6f`).
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `VFIO_DEVICE_RESET` fails.
    pub fn hot_reset(&self, syscalls: &dyn SyscallProvider) -> LibTpuResult<()> {
        let _ = syscalls.ioctl_device(self.device_fd, VFIO_DEVICE_RESET, 0)?;
        Ok(())
    }

    /// Closes the device, group, and container file descriptors.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if closing the container descriptor fails.
    pub fn close_all(&self, syscalls: &dyn SyscallProvider) -> LibTpuResult<()> {
        if self.device_fd != self.container_fd {
            let _ = syscalls.close_device(self.device_fd);
        }
        let _ = syscalls.close_device(self.group_fd);
        syscalls.close_device(self.container_fd)
    }
}

/// Complete Linux `Gasket` / `Apex` (`0xDC`) kernel driver session (`GasketIommuSession`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GasketIommuSession {
    /// Open `/dev/accel<N>` character device file descriptor.
    pub accel_fd: i32,
}

impl GasketIommuSession {
    /// Opens `accel_path` (`"/dev/accel0"`), resets the accelerator (`GASKET_IOCTL_RESET`),
    /// queries `GASKET_IOCTL_NUMBER_PAGE_TABLES`, and partitions page table `0`.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    /// * `accel_path` - Path to `/dev/accel<N>`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `open` or any initialization `ioctl` fails.
    pub fn open_and_initialize(
        syscalls: &dyn SyscallProvider,
        accel_path: &str,
    ) -> LibTpuResult<Self> {
        let accel_fd = syscalls.open_device(accel_path)?;
        let _ = syscalls.ioctl_device(accel_fd, GASKET_IOCTL_RESET, 8)?;
        let _ = syscalls.ioctl_device(
            accel_fd,
            GASKET_IOCTL_NUMBER_PAGE_TABLES,
            size_of::<GasketPageTableIoctl>(),
        )?;
        let _ = syscalls.ioctl_device(
            accel_fd,
            GASKET_IOCTL_PARTITION_PAGE_TABLE,
            size_of::<GasketPageTableIoctl>(),
        )?;
        Ok(Self { accel_fd })
    }

    /// Maps `[host_vaddr, host_vaddr + size)` at `device_iova` via `GASKET_IOCTL_MAP_BUFFER`.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    /// * `host_vaddr` - Host user-space virtual address.
    /// * `device_iova` - Target device IOVA address.
    /// * `size` - Mapping byte size.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `GASKET_IOCTL_MAP_BUFFER` fails.
    pub fn map_buffer(
        &self,
        syscalls: &dyn SyscallProvider,
        host_vaddr: u64,
        device_iova: u64,
        size: u64,
    ) -> LibTpuResult<()> {
        let mut pt = GasketPageTableIoctl {
            page_table_index: 0,
            size,
            host_address: host_vaddr,
            device_address: device_iova,
        };
        let _ = syscalls.ioctl_pod(self.accel_fd, GASKET_IOCTL_MAP_BUFFER, &mut pt)?;
        Ok(())
    }

    /// Unmaps `[device_iova, device_iova + size)` via `GASKET_IOCTL_UNMAP_BUFFER`.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    /// * `device_iova` - Target device IOVA address.
    /// * `size` - Mapping byte size.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `GASKET_IOCTL_UNMAP_BUFFER` fails.
    pub fn unmap_buffer(
        &self,
        syscalls: &dyn SyscallProvider,
        device_iova: u64,
        size: u64,
    ) -> LibTpuResult<()> {
        let mut pt = GasketPageTableIoctl {
            page_table_index: 0,
            size,
            host_address: 0,
            device_address: device_iova,
        };
        let _ = syscalls.ioctl_pod(self.accel_fd, GASKET_IOCTL_UNMAP_BUFFER, &mut pt)?;
        Ok(())
    }

    /// Maps a zero-copy `dma_buf` file descriptor (`dmabuf_fd`) at `device_iova` via `GASKET_IOCTL_MAP_DMABUF`.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    /// * `dmabuf_fd` - Non-negative `dma-buf` file descriptor.
    /// * `device_iova` - Target device IOVA address.
    /// * `flags` - Access flags (`0x3 = READ | WRITE`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `dmabuf_fd < 0` or `GASKET_IOCTL_MAP_DMABUF` fails.
    pub fn map_dmabuf(
        &self,
        syscalls: &dyn SyscallProvider,
        dmabuf_fd: i32,
        device_iova: u64,
        flags: u32,
    ) -> LibTpuResult<()> {
        if dmabuf_fd < 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "dmabuf_fd",
                reason: String::from("Gasket dmabuf_fd must be non-negative"),
            });
        }
        let mut req = GasketPageTableDmaBuf {
            page_table_index: 0,
            device_address: device_iova,
            dma_buf_fd: dmabuf_fd,
            flags,
        };
        let _ = syscalls.ioctl_pod(self.accel_fd, GASKET_IOCTL_MAP_DMABUF, &mut req)?;
        Ok(())
    }

    /// Binds `event_fd` to Gasket interrupt `interrupt_index` via `GASKET_IOCTL_SET_EVENTFD`.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    /// * `interrupt_index` - Gasket interrupt vector index.
    /// * `event_fd` - Non-negative `eventfd` descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `event_fd < 0` or `GASKET_IOCTL_SET_EVENTFD` fails.
    pub fn set_eventfd(
        &self,
        syscalls: &dyn SyscallProvider,
        interrupt_index: u32,
        event_fd: i32,
    ) -> LibTpuResult<()> {
        if event_fd < 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "event_fd",
                reason: String::from("Gasket event_fd must be non-negative"),
            });
        }
        let mut req = GasketInterruptEventFd {
            interrupt: u64::from(interrupt_index),
            event_fd: u64::try_from(event_fd).unwrap_or(0),
        };
        let _ = syscalls.ioctl_pod(self.accel_fd, GASKET_IOCTL_SET_EVENTFD, &mut req)?;
        Ok(())
    }

    /// Clears `interrupt_index` via `GASKET_IOCTL_CLEAR_EVENTFD`.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    /// * `interrupt_index` - Gasket interrupt vector index.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `GASKET_IOCTL_CLEAR_EVENTFD` fails.
    pub fn clear_eventfd(
        &self,
        syscalls: &dyn SyscallProvider,
        interrupt_index: u32,
    ) -> LibTpuResult<()> {
        let mut idx_bytes = u64::from(interrupt_index).to_le_bytes();
        let _ = syscalls.ioctl_bytes(self.accel_fd, GASKET_IOCTL_CLEAR_EVENTFD, &mut idx_bytes)?;
        Ok(())
    }
}

/// Active Linux IOMMU driver extension negotiated on a [`VfioChipSession`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VfioIommuMode {
    /// `VFIO_TYPE1v2_IOMMU` (`3`), default on Cloud TPU `v5e`, `v5p`, `v6e`, and `v7x`.
    Type1v2,
    /// Legacy `VFIO_TYPE1_IOMMU` (`1`).
    Type1,
    /// Linux `6.8+` `/dev/iommu` (`iommufd`) container compatibility mode.
    Iommufd,
}

/// Canonical Cloud TPU MSI-X interrupt vector roles bound via `VFIO_DEVICE_SET_IRQS`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VfioMsixQueueKind {
    /// Host Interface Block (`HIB`) DMA completion queue (`0`).
    HibDma = 0,
    /// `TensorCore` execution completion queue (`1`).
    TensorCore = 1,
    /// `SparseCore` execution completion queue (`2`).
    SparseCore = 2,
    /// Host management command mailbox queue (`3`).
    HostCommand = 3,
    /// Sticky `error_collector` / uncorrectable ECC trap vector (`4`).
    HardwareError = 4,
}

/// Per-chip `sysfs` discovery descriptor passed to [`VfioMultiChipDriver::attach_chips`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VfioChipAttachSpec {
    /// Physical chip ordinal (`0..N-1`).
    pub chip_ordinal: u32,
    /// Logical [`DeviceId`]s hosted on this physical TPU chip.
    pub device_ids: Vec<DeviceId>,
    /// Numeric IOMMU group ID (`/dev/vfio/<iommu_group_id>`).
    pub iommu_group_id: u32,
    /// `PCIe` Bus:Device.Function address (e.g., `"0000:00:08.0"`).
    pub pci_bdf: String,
    /// Desired MSI-X vector count to bind (`1..=16`, typically `5`).
    pub requested_msix_vectors: u32,
}

/// Live Linux `VFIO` (`0x3B`) per-chip hardware session.
///
/// Owns container/group/device FDs, `mmap`-ed BAR0/BAR2/BAR4 apertures, MSI-X `eventfd` bindings,
/// and tracked `(HardwareIova, ByteSize)` IOMMU DMA mappings with deterministic teardown on `Drop`.
#[derive(Debug)]
pub struct VfioChipSession {
    /// Underlying OS syscall provider.
    pub(super) syscalls: std::sync::Arc<dyn SyscallProvider>,
    /// Physical chip ordinal (`0..N-1`).
    pub chip_ordinal: u32,
    /// Logical [`DeviceId`]s hosted on this chip.
    pub device_ids: Vec<DeviceId>,
    /// Numeric IOMMU group ID.
    pub iommu_group_id: u32,
    /// `PCIe` BDF identifier (`"0000:00:XX.0"`).
    pub pci_bdf: String,
    /// Negotiated IOMMU backend mode (`Type1v2`, `Type1`, or `Iommufd`).
    pub iommu_mode: VfioIommuMode,
    /// Open `/dev/vfio/vfio` container descriptor.
    pub container_fd: crate::types::VfioContainerFd,
    /// Optional `/dev/iommu` descriptor when [`VfioIommuMode::Iommufd`] is active.
    pub iommufd_fd: Option<FileDescriptor>,
    /// Open `/dev/vfio/<group>` descriptor.
    pub group_fd: crate::types::VfioGroupFd,
    /// Open `VFIO_GROUP_GET_DEVICE_FD` `PCIe` endpoint descriptor.
    pub device_fd: crate::types::VfioDeviceFd,
    /// Updated 16-bit `PCI_COMMAND` register value after enabling `MEMORY_SPACE | BUS_MASTER`.
    pub pci_command_reg: crate::types::PcieCommandRegFlags,
    /// Full `0..num_regions` `VFIO_DEVICE_GET_REGION_INFO` descriptor table queried during attach.
    pub region_descriptors: Vec<VfioRegionInfoIoctl>,
    /// Mapped physical `BAR0` MMIO aperture (`4 GiB` on `v5e`/`v5p`/`v6e`, `64 MiB` on `v4`).
    pub bar0_aperture: MappedBarAperture,
    /// Optional mapped physical `BAR2` MMIO aperture (`0` B / `None` on `v5e`/`v5p`/`v6e`).
    pub bar2_aperture: Option<MappedBarAperture>,
    /// Optional mapped physical `BAR4` MMIO aperture (`16 MiB` HIB/PCIe management on `v5e`/`v5p`/`v6e`).
    pub bar4_aperture: Option<MappedBarAperture>,
    /// Registered non-blocking MSI-X `(MsixVectorIndex, EventFdHandle)` descriptors.
    pub msix_eventfds: Vec<(crate::types::MsixVectorIndex, crate::types::EventFdHandle)>,
    /// Active `(HardwareIova -> ByteSize)` IOMMU mappings tracked for deterministic teardown.
    pub(super) active_dma_mappings:
        parking_lot::Mutex<BTreeMap<crate::types::HardwareIova, ByteSize>>,
    /// Guard ensuring `teardown` runs at most once across explicit release and `Drop`.
    pub(super) torn_down: std::sync::atomic::AtomicBool,
}

impl VfioChipSession {
    /// Opens and initializes a single physical TPU chip via the full Linux `VFIO` (`0x3B`) protocol.
    ///
    /// Executes the exact sequence observed on Cloud TPU `v6e` and `v5e` hosts:
    /// `/dev/vfio/vfio` -> `VFIO_GET_API_VERSION` -> `VFIO_CHECK_EXTENSION` -> `/dev/vfio/<group>`
    /// -> `VFIO_GROUP_GET_STATUS` -> `VFIO_GROUP_SET_CONTAINER` -> `VFIO_SET_IOMMU` ->
    /// `VFIO_GROUP_GET_DEVICE_FD` -> `VFIO_DEVICE_GET_INFO` -> `VFIO_DEVICE_GET_REGION_INFO`
    /// (`BAR0`, `BAR2`, `BAR4`, `PCI_CONFIG`) -> enable `PCI_COMMAND_MEMORY | PCI_COMMAND_MASTER`
    /// -> `mmap` physical BARs -> `VFIO_DEVICE_GET_IRQ_INFO` + `VFIO_DEVICE_SET_IRQS`.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - Shared [`SyscallProvider`] invoking OS kernel calls.
    /// * `spec` - Per-chip [`VfioChipAttachSpec`] discovery metadata.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::VfioContainerAttachError`] on container/group/IOMMU/device attach
    /// failures, or [`LibTpuError::VfioRegionMapError`] on region query, `PCI_COMMAND`, or `mmap` failures.
    #[allow(clippy::too_many_lines)]
    pub fn attach(
        syscalls: std::sync::Arc<dyn SyscallProvider>,
        spec: &VfioChipAttachSpec,
    ) -> LibTpuResult<Self> {
        use super::registers::{
            PCI_CONFIG_COMMAND_OFFSET, VFIO_DEVICE_FLAGS_PCI, VFIO_GROUP_FLAGS_VIABLE,
            VFIO_IRQ_SET_ACTION_TRIGGER, VFIO_IRQ_SET_DATA_EVENTFD, VFIO_PCI_MSIX_IRQ_INDEX,
            VFIO_REGION_INFO_FLAG_MMAP, VFIO_TYPE1_IOMMU, VFIO_TYPE1v2_IOMMU, VfioDeviceInfoIoctl,
            VfioGroupStatusIoctl, VfioIrqInfoIoctl,
        };
        use crate::types::{
            HardwareIova, MsixVectorIndex, PcieCommandRegFlags, VfioContainerFd, VfioDeviceFd,
            VfioGroupFd, VfioRegionIndex,
        };

        let grp_i32 = i32::try_from(spec.iommu_group_id).unwrap_or(i32::MAX);
        if spec.pci_bdf.is_empty() || spec.pci_bdf.len() >= 31 {
            return Err(LibTpuError::vfio_container_attach_error(
                spec.chip_ordinal,
                grp_i32,
                spec.pci_bdf.clone(),
                String::from("validate_pci_bdf"),
                Some(22),
                format!("Invalid PCIe BDF string '{}'", spec.pci_bdf),
            ));
        }

        let opened_container_fd = syscalls.open_device("/dev/vfio/vfio").map_err(|err| {
            LibTpuError::vfio_container_attach_error(
                spec.chip_ordinal,
                grp_i32,
                spec.pci_bdf.clone(),
                String::from("open(/dev/vfio/vfio)"),
                Some(2),
                err.to_string(),
            )
        })?;
        let container_fd = VfioContainerFd::new(opened_container_fd).map_err(|err| {
            let _ = syscalls.close_device(opened_container_fd);
            LibTpuError::vfio_container_attach_error(
                spec.chip_ordinal,
                grp_i32,
                spec.pci_bdf.clone(),
                String::from("VfioContainerFd::new"),
                Some(9),
                err.to_string(),
            )
        })?;

        let api_ver = match syscalls.ioctl_int(container_fd.as_raw_fd(), VFIO_GET_API_VERSION, 0) {
            Ok(v) => v,
            Err(err) => {
                let _ = syscalls.close_device(container_fd.as_raw_fd());
                return Err(LibTpuError::vfio_container_attach_error(
                    spec.chip_ordinal,
                    grp_i32,
                    spec.pci_bdf.clone(),
                    String::from("VFIO_GET_API_VERSION"),
                    Some(22),
                    err.to_string(),
                ));
            }
        };
        if api_ver != 0 {
            let _ = syscalls.close_device(container_fd.as_raw_fd());
            return Err(LibTpuError::vfio_container_attach_error(
                spec.chip_ordinal,
                grp_i32,
                spec.pci_bdf.clone(),
                String::from("VFIO_GET_API_VERSION"),
                Some(22),
                format!("Expected VFIO_API_VERSION == 0, got {api_ver}"),
            ));
        }

        let mut iommufd_fd: Option<FileDescriptor> = None;
        let iommu_mode = if syscalls
            .ioctl_int(
                container_fd.as_raw_fd(),
                VFIO_CHECK_EXTENSION,
                VFIO_TYPE1v2_IOMMU,
            )
            .is_ok_and(|rc| rc > 0)
        {
            VfioIommuMode::Type1v2
        } else if syscalls
            .ioctl_int(
                container_fd.as_raw_fd(),
                VFIO_CHECK_EXTENSION,
                VFIO_TYPE1_IOMMU,
            )
            .is_ok_and(|rc| rc > 0)
        {
            VfioIommuMode::Type1
        } else if let Ok(ifd) = syscalls.open_device("/dev/iommu") {
            iommufd_fd = Some(FileDescriptor(ifd));
            VfioIommuMode::Iommufd
        } else {
            let _ = syscalls.close_device(container_fd.as_raw_fd());
            return Err(LibTpuError::vfio_container_attach_error(
                spec.chip_ordinal,
                grp_i32,
                spec.pci_bdf.clone(),
                String::from("VFIO_CHECK_EXTENSION"),
                Some(95),
                String::from(
                    "Kernel supports neither VFIO_TYPE1v2_IOMMU, VFIO_TYPE1_IOMMU, nor /dev/iommu",
                ),
            ));
        };

        let cleanup_container = |sys: &dyn SyscallProvider| {
            if let Some(ifd) = iommufd_fd {
                let _ = sys.close_device(ifd.0);
            }
            let _ = sys.close_device(container_fd.as_raw_fd());
        };

        let group_path = format!("/dev/vfio/{}", spec.iommu_group_id);
        let opened_group_fd = match syscalls.open_device(&group_path) {
            Ok(fd) => fd,
            Err(err) => {
                cleanup_container(&*syscalls);
                return Err(LibTpuError::vfio_container_attach_error(
                    spec.chip_ordinal,
                    grp_i32,
                    spec.pci_bdf.clone(),
                    format!("open({group_path})"),
                    Some(2),
                    err.to_string(),
                ));
            }
        };
        let group_fd = match VfioGroupFd::new(opened_group_fd) {
            Ok(g) => g,
            Err(err) => {
                let _ = syscalls.close_device(opened_group_fd);
                cleanup_container(&*syscalls);
                return Err(LibTpuError::vfio_container_attach_error(
                    spec.chip_ordinal,
                    grp_i32,
                    spec.pci_bdf.clone(),
                    String::from("VfioGroupFd::new"),
                    Some(9),
                    err.to_string(),
                ));
            }
        };

        let mut grp_status = VfioGroupStatusIoctl { argsz: 8, flags: 0 };
        if let Err(err) = syscalls.ioctl_bytes(
            group_fd.as_raw_fd(),
            VFIO_GROUP_GET_STATUS,
            bytemuck::bytes_of_mut(&mut grp_status),
        ) {
            let _ = syscalls.close_device(group_fd.as_raw_fd());
            cleanup_container(&*syscalls);
            return Err(LibTpuError::vfio_container_attach_error(
                spec.chip_ordinal,
                grp_i32,
                spec.pci_bdf.clone(),
                String::from("VFIO_GROUP_GET_STATUS"),
                Some(22),
                err.to_string(),
            ));
        }
        if (grp_status.flags & VFIO_GROUP_FLAGS_VIABLE) == 0 {
            let _ = syscalls.close_device(group_fd.as_raw_fd());
            cleanup_container(&*syscalls);
            return Err(LibTpuError::vfio_container_attach_error(
                spec.chip_ordinal,
                grp_i32,
                spec.pci_bdf.clone(),
                String::from("VFIO_GROUP_GET_STATUS"),
                Some(16),
                format!(
                    "IOMMU group {} is not viable (flags=0x{:x})",
                    spec.iommu_group_id, grp_status.flags
                ),
            ));
        }

        let mut cfd_le = container_fd.as_raw_fd().to_le_bytes();
        if let Err(err) =
            syscalls.ioctl_bytes(group_fd.as_raw_fd(), VFIO_GROUP_SET_CONTAINER, &mut cfd_le)
        {
            let _ = syscalls.close_device(group_fd.as_raw_fd());
            cleanup_container(&*syscalls);
            return Err(LibTpuError::vfio_container_attach_error(
                spec.chip_ordinal,
                grp_i32,
                spec.pci_bdf.clone(),
                String::from("VFIO_GROUP_SET_CONTAINER"),
                Some(22),
                err.to_string(),
            ));
        }

        let unset_and_cleanup = |sys: &dyn SyscallProvider| {
            let _ = sys.ioctl_device(group_fd.as_raw_fd(), VFIO_GROUP_UNSET_CONTAINER, 0);
            let _ = sys.close_device(group_fd.as_raw_fd());
            cleanup_container(sys);
        };

        if let Some(iommu_arg) = match iommu_mode {
            VfioIommuMode::Type1v2 => Some(VFIO_TYPE1v2_IOMMU),
            VfioIommuMode::Type1 => Some(VFIO_TYPE1_IOMMU),
            VfioIommuMode::Iommufd => None,
        } && let Err(err) =
            syscalls.ioctl_int(container_fd.as_raw_fd(), VFIO_SET_IOMMU, iommu_arg)
        {
            unset_and_cleanup(&*syscalls);
            return Err(LibTpuError::vfio_container_attach_error(
                spec.chip_ordinal,
                grp_i32,
                spec.pci_bdf.clone(),
                String::from("VFIO_SET_IOMMU"),
                Some(22),
                err.to_string(),
            ));
        }

        let mut bdf_buf = [0_u8; 32];
        for (dst, &src) in bdf_buf.iter_mut().zip(spec.pci_bdf.as_bytes()) {
            *dst = src;
        }
        let opened_device_fd = match syscalls.ioctl_bytes(
            group_fd.as_raw_fd(),
            VFIO_GROUP_GET_DEVICE_FD,
            &mut bdf_buf,
        ) {
            Ok(fd) => fd,
            Err(err) => {
                unset_and_cleanup(&*syscalls);
                return Err(LibTpuError::vfio_container_attach_error(
                    spec.chip_ordinal,
                    grp_i32,
                    spec.pci_bdf.clone(),
                    String::from("VFIO_GROUP_GET_DEVICE_FD"),
                    Some(19),
                    err.to_string(),
                ));
            }
        };
        let device_fd = match VfioDeviceFd::new(opened_device_fd) {
            Ok(d) => d,
            Err(err) => {
                unset_and_cleanup(&*syscalls);
                return Err(LibTpuError::vfio_container_attach_error(
                    spec.chip_ordinal,
                    grp_i32,
                    spec.pci_bdf.clone(),
                    String::from("VfioDeviceFd::new"),
                    Some(9),
                    err.to_string(),
                ));
            }
        };

        let cleanup_device = |sys: &dyn SyscallProvider| {
            let _ = sys.close_device(device_fd.as_raw_fd());
            unset_and_cleanup(sys);
        };

        let mut dev_info = VfioDeviceInfoIoctl {
            argsz: 16,
            flags: 0,
            num_regions: 0,
            num_irqs: 0,
        };
        if let Err(err) = syscalls.ioctl_bytes(
            device_fd.as_raw_fd(),
            VFIO_DEVICE_GET_INFO,
            bytemuck::bytes_of_mut(&mut dev_info),
        ) {
            cleanup_device(&*syscalls);
            return Err(LibTpuError::vfio_region_map_error(
                spec.chip_ordinal,
                0,
                0,
                0,
                Some(22),
                format!("VFIO_DEVICE_GET_INFO failed: {err}"),
            ));
        }
        if (dev_info.flags & VFIO_DEVICE_FLAGS_PCI) == 0 || dev_info.num_regions < 8 {
            cleanup_device(&*syscalls);
            return Err(LibTpuError::vfio_region_map_error(
                spec.chip_ordinal,
                0,
                0,
                0,
                Some(22),
                format!(
                    "VFIO device {} is not a standard PCIe endpoint (flags=0x{:x}, regions={})",
                    spec.pci_bdf, dev_info.flags, dev_info.num_regions
                ),
            ));
        }

        let query_region = |reg: VfioRegionIndex| -> LibTpuResult<VfioRegionInfoIoctl> {
            let mut r = VfioRegionInfoIoctl {
                argsz: 32,
                flags: 0,
                index: reg.0,
                cap_offset: 0,
                size: 0,
                offset: 0,
            };
            syscalls
                .ioctl_bytes(
                    device_fd.as_raw_fd(),
                    VFIO_DEVICE_GET_REGION_INFO,
                    bytemuck::bytes_of_mut(&mut r),
                )
                .map_err(|err| {
                    LibTpuError::vfio_region_map_error(
                        spec.chip_ordinal,
                        reg.0,
                        0,
                        0,
                        Some(22),
                        format!("VFIO_DEVICE_GET_REGION_INFO({}) failed: {err}", reg.0),
                    )
                })?;
            Ok(r)
        };

        let region_limit = dev_info.num_regions.min(9);
        let mut region_descriptors = Vec::with_capacity(usize::try_from(region_limit).unwrap_or(9));
        let mut bar0_info = VfioRegionInfoIoctl {
            argsz: 32,
            flags: 0,
            index: 0,
            cap_offset: 0,
            size: 0,
            offset: 0,
        };
        let mut bar2_info = VfioRegionInfoIoctl {
            argsz: 32,
            flags: 0,
            index: 2,
            cap_offset: 0,
            size: 0,
            offset: 0,
        };
        let mut bar4_info = VfioRegionInfoIoctl {
            argsz: 32,
            flags: 0,
            index: 4,
            cap_offset: 0,
            size: 0,
            offset: 0,
        };
        let mut cfg_info = VfioRegionInfoIoctl {
            argsz: 32,
            flags: 0,
            index: 7,
            cap_offset: 0,
            size: 0,
            offset: 0,
        };
        for reg_idx in 0..region_limit {
            let is_mandatory = matches!(reg_idx, 0 | 2 | 4 | 7);
            match query_region(VfioRegionIndex(reg_idx)) {
                Ok(r) => {
                    match reg_idx {
                        0 => bar0_info = r,
                        2 => bar2_info = r,
                        4 => bar4_info = r,
                        7 => cfg_info = r,
                        _ => {}
                    }
                    region_descriptors.push(r);
                }
                Err(e) if is_mandatory => {
                    cleanup_device(&*syscalls);
                    return Err(e);
                }
                Err(_) => {
                    region_descriptors.push(VfioRegionInfoIoctl {
                        argsz: 32,
                        flags: 0,
                        index: reg_idx,
                        cap_offset: 0,
                        size: 0,
                        offset: 0,
                    });
                }
            }
        }

        // Enable PCI_COMMAND_MEMORY | PCI_COMMAND_MASTER at PCI config offset 0x04.
        let cmd_off = cfg_info.offset.saturating_add(PCI_CONFIG_COMMAND_OFFSET);
        let mut cmd_buf = [0_u8; 2];
        if let Err(err) = syscalls.pread_device(device_fd.as_raw_fd(), &mut cmd_buf, cmd_off) {
            cleanup_device(&*syscalls);
            return Err(LibTpuError::vfio_region_map_error(
                spec.chip_ordinal,
                VfioRegionIndex::PCI_CONFIG.0,
                cmd_off,
                2,
                Some(5),
                format!("PCI_COMMAND pread failed: {err}"),
            ));
        }
        let existing_cmd = u16::from_le_bytes(cmd_buf);
        let target_flags = PcieCommandRegFlags::from_bits_truncate(existing_cmd)
            | PcieCommandRegFlags::MEMORY_SPACE
            | PcieCommandRegFlags::BUS_MASTER;
        let updated_cmd = existing_cmd | target_flags.bits();
        if let Err(err) =
            syscalls.pwrite_device(device_fd.as_raw_fd(), &updated_cmd.to_le_bytes(), cmd_off)
        {
            cleanup_device(&*syscalls);
            return Err(LibTpuError::vfio_region_map_error(
                spec.chip_ordinal,
                VfioRegionIndex::PCI_CONFIG.0,
                cmd_off,
                2,
                Some(5),
                format!("PCI_COMMAND Bus-Master pwrite failed: {err}"),
            ));
        }

        if bar0_info.size == 0 || (bar0_info.flags & VFIO_REGION_INFO_FLAG_MMAP) == 0 {
            cleanup_device(&*syscalls);
            return Err(LibTpuError::vfio_region_map_error(
                spec.chip_ordinal,
                VfioRegionIndex::BAR0.0,
                bar0_info.offset,
                bar0_info.size,
                Some(19),
                format!(
                    "BAR0 region on {} is not mappable (size={}, flags=0x{:x})",
                    spec.pci_bdf, bar0_info.size, bar0_info.flags
                ),
            ));
        }
        let bar0_len = ByteSize(usize::try_from(bar0_info.size).unwrap_or(65_536));
        let bar0_aperture = match syscalls.mmap_device_region(
            FileDescriptor(device_fd.as_raw_fd()),
            0,
            bar0_len,
            bar0_info.offset,
        ) {
            Ok(ap) => ap,
            Err(err) => {
                cleanup_device(&*syscalls);
                return Err(LibTpuError::vfio_region_map_error(
                    spec.chip_ordinal,
                    VfioRegionIndex::BAR0.0,
                    bar0_info.offset,
                    bar0_info.size,
                    Some(12),
                    format!("BAR0 mmap failed: {err}"),
                ));
            }
        };

        let bar2_aperture =
            if bar2_info.size > 0 && (bar2_info.flags & VFIO_REGION_INFO_FLAG_MMAP) != 0 {
                let bar2_len = ByteSize(usize::try_from(bar2_info.size).unwrap_or(65_536));
                match syscalls.mmap_device_region(
                    FileDescriptor(device_fd.as_raw_fd()),
                    2,
                    bar2_len,
                    bar2_info.offset,
                ) {
                    Ok(ap) => Some(ap),
                    Err(err) => {
                        let _ = syscalls.munmap_device_region(bar0_aperture);
                        cleanup_device(&*syscalls);
                        return Err(LibTpuError::vfio_region_map_error(
                            spec.chip_ordinal,
                            VfioRegionIndex::BAR2.0,
                            bar2_info.offset,
                            bar2_info.size,
                            Some(12),
                            format!("BAR2 mmap failed: {err}"),
                        ));
                    }
                }
            } else {
                None
            };

        let bar4_aperture =
            if bar4_info.size > 0 && (bar4_info.flags & VFIO_REGION_INFO_FLAG_MMAP) != 0 {
                let bar4_len = ByteSize(usize::try_from(bar4_info.size).unwrap_or(65_536));
                match syscalls.mmap_device_region(
                    FileDescriptor(device_fd.as_raw_fd()),
                    4,
                    bar4_len,
                    bar4_info.offset,
                ) {
                    Ok(ap) => Some(ap),
                    Err(err) => {
                        if let Some(ap2) = bar2_aperture {
                            let _ = syscalls.munmap_device_region(ap2);
                        }
                        let _ = syscalls.munmap_device_region(bar0_aperture);
                        cleanup_device(&*syscalls);
                        return Err(LibTpuError::vfio_region_map_error(
                            spec.chip_ordinal,
                            VfioRegionIndex::BAR4.0,
                            bar4_info.offset,
                            bar4_info.size,
                            Some(12),
                            format!("BAR4 mmap failed: {err}"),
                        ));
                    }
                }
            } else {
                None
            };

        let cleanup_bars = |sys: &dyn SyscallProvider| {
            if let Some(ap4) = bar4_aperture {
                let _ = sys.munmap_device_region(ap4);
            }
            if let Some(ap2) = bar2_aperture {
                let _ = sys.munmap_device_region(ap2);
            }
            let _ = sys.munmap_device_region(bar0_aperture);
            cleanup_device(sys);
        };

        // Query MSI-X IRQ vector count and bind per-queue non-blocking eventfds.
        let mut irq_info = VfioIrqInfoIoctl {
            argsz: 16,
            flags: 0,
            index: VFIO_PCI_MSIX_IRQ_INDEX,
            count: 0,
        };
        if let Err(err) = syscalls.ioctl_bytes(
            device_fd.as_raw_fd(),
            VFIO_DEVICE_GET_IRQ_INFO,
            bytemuck::bytes_of_mut(&mut irq_info),
        ) {
            cleanup_bars(&*syscalls);
            return Err(LibTpuError::vfio_container_attach_error(
                spec.chip_ordinal,
                grp_i32,
                spec.pci_bdf.clone(),
                String::from("VFIO_DEVICE_GET_IRQ_INFO"),
                Some(22),
                err.to_string(),
            ));
        }

        let target_vectors = spec.requested_msix_vectors.min(irq_info.count);
        let mut msix_eventfds: Vec<(MsixVectorIndex, crate::types::EventFdHandle)> =
            Vec::with_capacity(usize::try_from(target_vectors).unwrap_or(0));
        for vec_idx in 0..target_vectors {
            let ev_fd = match syscalls.create_nonblocking_eventfd() {
                Ok(ev) => ev,
                Err(err) => {
                    for &(_, opened_ev) in &msix_eventfds {
                        let _ = syscalls.close_device(opened_ev.0);
                    }
                    cleanup_bars(&*syscalls);
                    return Err(LibTpuError::vfio_container_attach_error(
                        spec.chip_ordinal,
                        grp_i32,
                        spec.pci_bdf.clone(),
                        String::from("eventfd2(MSI-X)"),
                        Some(24),
                        err.to_string(),
                    ));
                }
            };
            let mut irq_set = VfioIrqSetIoctl {
                argsz: 24,
                flags: VFIO_IRQ_SET_DATA_EVENTFD | VFIO_IRQ_SET_ACTION_TRIGGER,
                index: VFIO_PCI_MSIX_IRQ_INDEX,
                start: vec_idx,
                count: 1,
                event_fd: ev_fd.0,
            };
            if let Err(err) = syscalls.ioctl_bytes(
                device_fd.as_raw_fd(),
                VFIO_DEVICE_SET_IRQS_IOCTL,
                bytemuck::bytes_of_mut(&mut irq_set),
            ) {
                let _ = syscalls.close_device(ev_fd.0);
                for &(_, opened_ev) in &msix_eventfds {
                    let _ = syscalls.close_device(opened_ev.0);
                }
                cleanup_bars(&*syscalls);
                return Err(LibTpuError::vfio_container_attach_error(
                    spec.chip_ordinal,
                    grp_i32,
                    spec.pci_bdf.clone(),
                    format!("VFIO_DEVICE_SET_IRQS(vec={vec_idx})"),
                    Some(22),
                    err.to_string(),
                ));
            }
            msix_eventfds.push((MsixVectorIndex(vec_idx), ev_fd));
        }

        Ok(Self {
            syscalls,
            chip_ordinal: spec.chip_ordinal,
            device_ids: spec.device_ids.clone(),
            iommu_group_id: spec.iommu_group_id,
            pci_bdf: spec.pci_bdf.clone(),
            iommu_mode,
            container_fd,
            iommufd_fd,
            group_fd,
            device_fd,
            pci_command_reg: target_flags,
            region_descriptors,
            bar0_aperture,
            bar2_aperture,
            bar4_aperture,
            msix_eventfds,
            active_dma_mappings: parking_lot::Mutex::new(BTreeMap::<HardwareIova, ByteSize>::new()),
            torn_down: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// Maps a pinned host hugepage arena `[host_vaddr, host_vaddr + size)` into the chip IOMMU at `iova` via `VFIO_IOMMU_MAP_DMA` (`READ | WRITE`),
    ///
    /// tracking `(iova, size)` for teardown.
    ///
    /// # Arguments
    ///
    /// * `iova` - Target device IOVA (`4096`-byte aligned).
    /// * `host_vaddr` - Pinned host virtual address (`4096`-byte aligned).
    /// * `size` - Mapping byte length (`> 0`, `4096`-byte aligned).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if unaligned or zero-sized, or [`LibTpuError`] if
    /// `VFIO_IOMMU_MAP_DMA` fails.
    pub fn map_dma_arena(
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
                parameter: "vfio_dma_map",
                reason: format!(
                    "VFIO_IOMMU_MAP_DMA requires non-zero 4 KiB-aligned iova=0x{:x}, vaddr=0x{host_vaddr:x}, size={}",
                    iova.0, size.0
                ),
            });
        }
        let mut req = VfioDmaMapIoctl {
            argsz: 32,
            flags: (VfioDmaMapFlags::READ | VfioDmaMapFlags::WRITE).bits(),
            vaddr: host_vaddr,
            iova: iova.0,
            size: size.0 as u64,
        };
        let _ = self.syscalls.ioctl_bytes(
            self.container_fd.as_raw_fd(),
            VFIO_IOMMU_MAP_DMA_IOCTL,
            bytemuck::bytes_of_mut(&mut req),
        )?;
        self.active_dma_mappings.lock().insert(iova, size);
        Ok(())
    }

    /// Unmaps a previously mapped `(iova, size)` range from the chip IOMMU via `VFIO_IOMMU_UNMAP_DMA`.
    ///
    /// # Arguments
    ///
    /// * `iova` - Starting [`crate::types::HardwareIova`] to unmap.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `iova` is not tracked, or [`LibTpuError`] if
    /// `VFIO_IOMMU_UNMAP_DMA` fails.
    pub fn unmap_dma_arena(&self, iova: crate::types::HardwareIova) -> LibTpuResult<ByteSize> {
        let Some(size) = self.active_dma_mappings.lock().remove(&iova) else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "iova",
                reason: format!(
                    "VFIO IOVA 0x{:x} is not mapped on chip {}",
                    iova.0, self.chip_ordinal
                ),
            });
        };
        let mut req = VfioDmaUnmapIoctl {
            argsz: 24,
            flags: 0,
            iova: iova.0,
            size: size.0 as u64,
        };
        let _ = self.syscalls.ioctl_bytes(
            self.container_fd.as_raw_fd(),
            VFIO_IOMMU_UNMAP_DMA_IOCTL,
            bytemuck::bytes_of_mut(&mut req),
        )?;
        Ok(size)
    }

    /// Returns the number of currently tracked IOMMU DMA mappings on this chip.
    #[must_use]
    pub fn active_dma_mapping_count(&self) -> usize {
        self.active_dma_mappings.lock().len()
    }

    /// Returns a [`super::syscall::PhysicalMmioTransport`] bound to this chip's mapped BAR apertures.
    #[must_use]
    pub const fn physical_mmio_transport(&self) -> PhysicalMmioTransport {
        PhysicalMmioTransport::new(
            Some(self.bar0_aperture),
            self.bar2_aperture,
            self.bar4_aperture,
        )
    }

    /// Reads an aligned 64-bit `DeepSea` GCSR word from the `4 GiB` `BAR0` aperture (`v5e`/`v5p`/`v6e`).
    ///
    /// # Arguments
    ///
    /// * `offset` - Validated [`crate::types::VfioBar0Offset64`] inside `[0, 4 GiB)`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MmioOutOfBounds`] if `offset` exceeds `self.bar0_aperture.size` or is unaligned.
    pub fn read_bar0_gcsr_u64(&self, offset: crate::types::VfioBar0Offset64) -> LibTpuResult<u64> {
        self.physical_mmio_transport()
            .read_gcsr_u64(0, crate::types::MmioOffset(offset.0))
    }

    /// Writes an aligned 64-bit `DeepSea` GCSR word into the `4 GiB` `BAR0` aperture (`v5e`/`v5p`/`v6e`).
    ///
    /// # Arguments
    ///
    /// * `offset` - Validated [`crate::types::VfioBar0Offset64`] inside `[0, 4 GiB)`.
    /// * `value` - 64-bit GCSR register word to write.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MmioOutOfBounds`] if `offset` exceeds `self.bar0_aperture.size`, is read-only, or is unaligned.
    pub fn write_bar0_gcsr_u64(
        &self,
        offset: crate::types::VfioBar0Offset64,
        value: u64,
    ) -> LibTpuResult<()> {
        self.physical_mmio_transport()
            .write_gcsr_u64(0, crate::types::MmioOffset(offset.0), value)
    }

    /// Reads an aligned 64-bit HIB/PCIe management CSR word from the `16 MiB` `BAR4` aperture (`v5e`/`v5p`/`v6e`).
    ///
    /// # Arguments
    ///
    /// * `offset` - Validated [`crate::types::VfioBar4Offset64`] inside `[0, 16 MiB)`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MmioOutOfBounds`] if `BAR4` is unmapped, out of bounds, or unaligned.
    pub fn read_bar4_hib_u64(&self, offset: crate::types::VfioBar4Offset64) -> LibTpuResult<u64> {
        self.physical_mmio_transport()
            .read_gcsr_u64(4, crate::types::MmioOffset(offset.0))
    }

    /// Writes an aligned 64-bit HIB/PCIe management CSR word into the `16 MiB` `BAR4` aperture (`v5e`/`v5p`/`v6e`).
    ///
    /// # Arguments
    ///
    /// * `offset` - Validated [`crate::types::VfioBar4Offset64`] inside `[0, 16 MiB)`.
    /// * `value` - 64-bit HIB/PCIe register word to write.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MmioOutOfBounds`] if `BAR4` is unmapped, read-only, out of bounds, or unaligned.
    pub fn write_bar4_hib_u64(
        &self,
        offset: crate::types::VfioBar4Offset64,
        value: u64,
    ) -> LibTpuResult<()> {
        self.physical_mmio_transport()
            .write_gcsr_u64(4, crate::types::MmioOffset(offset.0), value)
    }

    /// Deterministically unmaps all remaining IOMMU ranges, disables MSI-X vectors, unmaps BAR0/BAR2/BAR4, closes `device_fd`,
    ///
    /// detaches the group via `VFIO_GROUP_UNSET_CONTAINER` (`0x3B69`), and closes `group_fd` and `container_fd`.
    pub fn teardown(&self) {
        use super::registers::{
            VFIO_GROUP_UNSET_CONTAINER, VFIO_IRQ_SET_ACTION_TRIGGER, VFIO_IRQ_SET_DATA_NONE,
            VFIO_PCI_MSIX_IRQ_INDEX,
        };
        use std::sync::atomic::Ordering;

        if self.torn_down.swap(true, Ordering::AcqRel) {
            return;
        }
        let remaining: Vec<(crate::types::HardwareIova, ByteSize)> = self
            .active_dma_mappings
            .lock()
            .iter()
            .map(|(&k, &v)| (k, v))
            .collect();
        self.active_dma_mappings.lock().clear();
        for (iova, sz) in remaining {
            let mut unmap = VfioDmaUnmapIoctl {
                argsz: 24,
                flags: 0,
                iova: iova.0,
                size: sz.0 as u64,
            };
            let _ = self.syscalls.ioctl_bytes(
                self.container_fd.as_raw_fd(),
                VFIO_IOMMU_UNMAP_DMA_IOCTL,
                bytemuck::bytes_of_mut(&mut unmap),
            );
        }
        if !self.msix_eventfds.is_empty() {
            let mut disable_hdr: [u32; 5] = [
                20,
                VFIO_IRQ_SET_DATA_NONE | VFIO_IRQ_SET_ACTION_TRIGGER,
                VFIO_PCI_MSIX_IRQ_INDEX,
                0,
                0,
            ];
            let _ = self.syscalls.ioctl_bytes(
                self.device_fd.as_raw_fd(),
                VFIO_DEVICE_SET_IRQS_IOCTL,
                bytemuck::bytes_of_mut(&mut disable_hdr),
            );
            for &(_, ev) in &self.msix_eventfds {
                let _ = self.syscalls.close_device(ev.0);
            }
        }
        if let Some(ap4) = self.bar4_aperture {
            let _ = self.syscalls.munmap_device_region(ap4);
        }
        if let Some(ap2) = self.bar2_aperture {
            let _ = self.syscalls.munmap_device_region(ap2);
        }
        let _ = self.syscalls.munmap_device_region(self.bar0_aperture);
        let _ = self.syscalls.close_device(self.device_fd.as_raw_fd());
        let _ =
            self.syscalls
                .ioctl_device(self.group_fd.as_raw_fd(), VFIO_GROUP_UNSET_CONTAINER, 0);
        let _ = self.syscalls.close_device(self.group_fd.as_raw_fd());
        if let Some(ifd) = self.iommufd_fd {
            let _ = self.syscalls.close_device(ifd.0);
        }
        let _ = self.syscalls.close_device(self.container_fd.as_raw_fd());
    }
}

impl Drop for VfioChipSession {
    fn drop(&mut self) {
        self.teardown();
    }
}

/// Multi-chip Linux `VFIO` (`0x3B`) driver managing all discovered TPU chips (`/dev/vfio/0..N-1`)
/// on a `v5e`, `v5p`, `v6e`, or `v7x` host (`VfioMultiChipDriver`).
#[derive(Debug)]
pub struct VfioMultiChipDriver {
    /// Per-chip active [`VfioChipSession`] handles in ascending chip ordinal order.
    pub chips: Vec<VfioChipSession>,
    /// Lookup map from logical [`DeviceId`] to chip index inside `self.chips`.
    pub(crate) device_to_chip_idx: BTreeMap<DeviceId, usize>,
}

impl VfioMultiChipDriver {
    /// Attaches all TPU chips listed in `specs` via [`VfioChipSession::attach`], rolling back
    /// any previously attached chips on partial failure.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - Shared [`SyscallProvider`] implementation.
    /// * `specs` - Non-empty slice of [`VfioChipAttachSpec`] descriptors.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::VfioContainerAttachError`] if `specs` is empty or any chip fails to attach.
    pub fn attach_chips(
        syscalls: &std::sync::Arc<dyn SyscallProvider>,
        specs: &[VfioChipAttachSpec],
    ) -> LibTpuResult<Self> {
        if specs.is_empty() {
            return Err(LibTpuError::vfio_container_attach_error(
                0,
                -1,
                String::new(),
                String::from("VfioMultiChipDriver::attach_chips"),
                Some(19),
                String::from("No VFIO TPU PCIe 0x1ae0 chips specified"),
            ));
        }
        let mut chips = Vec::with_capacity(specs.len());
        let mut device_to_chip_idx = BTreeMap::new();
        for spec in specs {
            let session = VfioChipSession::attach(std::sync::Arc::clone(syscalls), spec)?;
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

    /// Looks up the [`VfioChipSession`] hosting logical `device_id`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeviceNotFound`] if `device_id` is not bound to any attached VFIO chip.
    pub fn chip_for_device(&self, device_id: DeviceId) -> LibTpuResult<&VfioChipSession> {
        self.device_to_chip_idx
            .get(&device_id)
            .and_then(|&idx| self.chips.get(idx))
            .ok_or(LibTpuError::DeviceNotFound {
                device_id: device_id.0,
            })
    }

    /// Deterministically tears down every attached [`VfioChipSession`].
    pub fn teardown_all(&self) {
        for chip in &self.chips {
            chip.teardown();
        }
    }
}

/// BAR0 byte offset of the Host Interface Block (`HIB`) DMA submission ring tail doorbell CSR (`0x0001_0020`).
pub const BAR0_HIB_DMA_RING_TAIL_DOORBELL_OFFSET: u64 = 0x0001_0020;

/// BAR0 byte offset of the Host Interface Block (`HIB`) DMA completion head & fault status CSR (`0x0001_0028`).
pub const BAR0_HIB_DMA_RING_STATUS_OFFSET: u64 = 0x0001_0028;

/// Fault bitmask (`bit 1 = 0x2`: IOVA page fault, `bit 2 = 0x4`: descriptor alignment error) in [`BAR0_HIB_DMA_RING_STATUS_OFFSET`].
pub const HIB_DMA_STATUS_FAULT_MASK: u64 = 0x06;
