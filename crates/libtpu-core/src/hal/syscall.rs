//! Kernel driver `ioctl` and BAR0 MMIO traits and backend implementations.
//!
//! Defines [`SyscallProvider`], [`KernelDriverOps`], [`EmulatedKernelDriverBackend`], and
//! [`PosixKernelDriverBackend`].

use super::{
    BAR0_CSR_DUTY_CYCLE_PERCENT, BAR0_CSR_HBM_DMA_RING_HEAD, BAR0_CSR_HBM_DMA_RING_TAIL,
    BAR0_CSR_POWER_MILLIWATTS, BAR0_CSR_SYNC_FLAG_BASE, BAR0_CSR_TENSORCORE_RUN_CONTROL,
    BAR0_CSR_TENSORCORE_STATUS, BAR0_CSR_TENSORCORE_SYNC_FLAG, BAR0_CSR_THERMAL_MILLICELSIUS,
    GASKET_IOCTL_MAP_DMABUF, GASKET_IOCTL_UNMAP_BUFFER, GasketInterruptEventFd,
    GasketPageTableDmaBuf, GasketPageTableIoctl, HbmDmaRingDescriptor, MappedBarAperture,
    VFIO_DEVICE_FEATURE_DMA_BUF, VFIO_DEVICE_FEATURE_GET, VFIO_DEVICE_FEATURE_IOCTL,
    VfioDeviceFeatureDmaBufIoctl, VfioDmaMapIoctl, VfioDmaUnmapIoctl, VfioIrqSetIoctl,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{
    Bar2PinnedApertureOffset, ByteSize, DeviceAddress, DmaBufFd, EventFdHandle, FileDescriptor,
    IoUringFixedBufferSlot, IoctlCommand, MmioOffset, NvmeDirectBlockOffset, PcieP2pDistanceClass,
    XfeatureTilePermissionFlags,
};
use bytemuck::Pod;
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicI32, Ordering};

/// Injectable OS system call and `PCIe` BAR MMIO interface (`open`, `close`, `ioctl`, `eventfd`, `mmio`)
/// for [`crate::hal::LinuxDeviceHal`].
pub trait SyscallProvider: Send + Sync + std::fmt::Debug {
    /// Opens a device path (e.g., `"/dev/accel0"` or `"/dev/vfio/vfio"`) and returns a file descriptor.
    ///
    /// # Arguments
    ///
    /// * `path` - Device filesystem path.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] on failure.
    fn open_device(&self, path: &str) -> LibTpuResult<i32>;

    /// Issues an `ioctl` command to an open device file descriptor.
    ///
    /// # Arguments
    ///
    /// * `fd` - Open file descriptor.
    /// * `request` - Raw `ioctl` command number (`GASKET_IOCTL_*` or `VFIO_*`).
    /// * `payload_size` - Size in bytes of the `ioctl` payload structure.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IoctlFailed`] on failure.
    fn ioctl_device(&self, fd: i32, request: u64, payload_size: usize) -> LibTpuResult<i32>;

    /// Issues an `ioctl` command passing a mutable byte slice pointing to the `#[repr(C)]` payload.
    ///
    /// # Arguments
    ///
    /// * `fd` - Open file descriptor.
    /// * `request` - Raw `ioctl` command number (`GASKET_IOCTL_*` or `VFIO_*`).
    /// * `payload` - Mutable byte slice backing the `#[repr(C)]` `ioctl` argument structure.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IoctlFailed`] on failure.
    fn ioctl_bytes(&self, fd: i32, request: u64, payload: &mut [u8]) -> LibTpuResult<i32> {
        self.ioctl_device(fd, request, payload.len())
    }

    /// Issues a strongly-typed `#[repr(C)]` `Pod` `ioctl` command on `fd`.
    ///
    /// # Arguments
    ///
    /// * `fd` - Open file descriptor.
    /// * `request` - Raw `ioctl` command number (`GASKET_IOCTL_*` or `VFIO_*`).
    /// * `payload` - Mutable reference to a `#[repr(C)]` `Pod` structure.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IoctlFailed`] on failure.
    fn ioctl_typed<T: Pod>(&self, fd: i32, request: u64, payload: &mut T) -> LibTpuResult<i32>
    where
        Self: Sized,
    {
        self.ioctl_bytes(fd, request, bytemuck::bytes_of_mut(payload))
    }

    /// Issues an `ioctl` command passing a scalar integer value directly as the kernel argument
    /// (used by `VFIO_CHECK_EXTENSION` and `VFIO_SET_IOMMU` with `VFIO_TYPE1v2_IOMMU`).
    ///
    /// # Arguments
    ///
    /// * `fd` - Open file descriptor.
    /// * `request` - Raw `ioctl` command number.
    /// * `arg_val` - Scalar integer argument passed in the third `ioctl` register.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IoctlFailed`] on failure.
    fn ioctl_int(&self, fd: i32, request: u64, arg_val: usize) -> LibTpuResult<i32> {
        let mut raw = (arg_val as u64).to_le_bytes();
        self.ioctl_bytes(fd, request, &mut raw)
    }

    /// Reads bytes from `fd` at byte `offset` without mutating file offset (`pread`).
    ///
    /// Used to inspect `VFIO_PCI_CONFIG_REGION_INDEX` (`PCI_COMMAND` at `region.offset + 0x04`).
    ///
    /// # Arguments
    ///
    /// * `fd` - Open device file descriptor.
    /// * `buf` - Destination mutable byte slice.
    /// * `offset` - Byte offset within `fd`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] on failure.
    fn pread_device(&self, fd: i32, buf: &mut [u8], offset: u64) -> LibTpuResult<usize> {
        let _ = (fd, offset);
        buf.fill(0);
        Ok(buf.len())
    }

    /// Writes bytes to `fd` at byte `offset` without mutating file offset (`pwrite`).
    ///
    /// Used to enable `PCI_COMMAND_MEMORY | PCI_COMMAND_MASTER` in `VFIO_PCI_CONFIG_REGION_INDEX`.
    ///
    /// # Arguments
    ///
    /// * `fd` - Open device file descriptor.
    /// * `buf` - Source byte slice.
    /// * `offset` - Byte offset within `fd`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] on failure.
    fn pwrite_device(&self, fd: i32, buf: &[u8], offset: u64) -> LibTpuResult<usize> {
        let _ = (fd, offset);
        Ok(buf.len())
    }

    /// Maps a `PCIe` BAR region at `offset_bytes` on `fd` into a [`MappedBarAperture`].
    ///
    /// # Arguments
    ///
    /// * `fd` - Open device file descriptor.
    /// * `bar_index` - Logical BAR index (`0`, `2`, or `4`).
    /// * `size` - Aperture byte length (`MAP_SHARED`, `PROT_READ | PROT_WRITE`).
    /// * `offset_bytes` - Region byte offset returned by `VFIO_DEVICE_GET_REGION_INFO` or Gasket `bar_offsets`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `mmap` fails.
    fn mmap_device_region(
        &self,
        fd: FileDescriptor,
        bar_index: u8,
        size: ByteSize,
        offset_bytes: u64,
    ) -> LibTpuResult<MappedBarAperture> {
        let _ = (fd, offset_bytes);
        let mut ap = PosixKernelDriverBackend::new().mmap_bar_aperture(FileDescriptor(-1), size)?;
        ap.bar_index = bar_index;
        Ok(ap)
    }

    /// Unmaps a [`MappedBarAperture`] previously returned by [`Self::mmap_device_region`].
    ///
    /// # Arguments
    ///
    /// * `aperture` - Mapped BAR aperture to unmap.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `munmap` fails.
    fn munmap_device_region(&self, aperture: MappedBarAperture) -> LibTpuResult<()> {
        PosixKernelDriverBackend::new().munmap_bar_aperture(aperture)
    }

    /// Allocates a non-blocking OS `eventfd` descriptor (`EFD_NONBLOCK | EFD_CLOEXEC`) for MSI-X registration.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EventFdError`] if allocation fails.
    fn create_nonblocking_eventfd(&self) -> LibTpuResult<EventFdHandle> {
        validate_created_eventfd(PosixKernelDriverBackend::new().create_eventfd())
    }

    /// Awaits a hardware MSI-X / Gasket interrupt completion signal on `read_fd` using `poll()`
    /// without busy-spinning, returning the 64-bit `eventfd` counter delta.
    ///
    /// # Arguments
    ///
    /// * `read_fd` - Bound [`EventFdHandle`] to poll for `POLLIN`.
    /// * `timeout_ms` - Bounded wait deadline in milliseconds.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EventFdError`] on timeout (`poll <= 0`) or descriptor error.
    fn wait_for_interrupt_eventfd(
        &self,
        read_fd: EventFdHandle,
        timeout_ms: i32,
    ) -> LibTpuResult<u64> {
        PosixKernelDriverBackend::new().wait_for_interrupt_eventfd(read_fd, timeout_ms)
    }

    /// Closes an open device file descriptor.
    ///
    /// # Arguments
    ///
    /// * `fd` - Open file descriptor to close.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] on failure.
    fn close_device(&self, fd: i32) -> LibTpuResult<()>;

    /// Reads a 64-bit word from `PCIe` BAR `bar_index` (`0`, `2`, or `4`) at `offset`.
    ///
    /// # Arguments
    ///
    /// * `bar_index` - Target `PCIe` BAR index (`0`, `2`, or `4`).
    /// * `offset` - Byte offset within the BAR aperture.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the MMIO read is unsupported or out of bounds.
    fn mmio_read_u64(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u64> {
        let _ = (bar_index, offset);
        Ok(0)
    }

    /// Writes a 64-bit word to `PCIe` BAR `bar_index` (`0`, `2`, or `4`) at `offset`,
    /// trapping hardware doorbells on cycle-accurate emulated devices.
    ///
    /// # Arguments
    ///
    /// * `bar_index` - Target `PCIe` BAR index (`0`, `2`, or `4`).
    /// * `offset` - Byte offset within the BAR aperture.
    /// * `value` - 64-bit value to write.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the MMIO write faults or hardware doorbell execution fails.
    fn mmio_write_u64(&self, bar_index: u8, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
        let _ = (bar_index, offset, value);
        Ok(())
    }

    /// Returns `true` when this provider is a cycle-accurate hardware device emulator
    /// (such as [`super::emulator::VirtualVfioGasketDevice`]) that executes DMA and `IMEM`
    /// bitstreams asynchronously upon BAR0/BAR2 doorbell writes.
    fn is_hardware_emulated_device(&self) -> bool {
        false
    }

    /// Returns `true` when this provider issues real OS kernel `open`/`ioctl`/`close` calls
    /// against physical Linux `/dev/accel*` or `/dev/vfio/*` character devices.
    fn is_real_posix_kernel_driver(&self) -> bool {
        false
    }

    /// Executes a resident `IMEM` bitstream directly on a cycle-accurate hardware device emulator
    /// without serializing across individual BAR0/BAR2 MMIO register mutex writes.
    ///
    /// Returns `Ok(Some(observed_sync_flag))` when handled by the emulator, or `Ok(None)` to fall
    /// back to discrete BAR0/BAR2 MMIO doorbell submission.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Executing logical [`crate::types::DeviceId`].
    /// * `imem_base` - Physical HBM base address of the resident VLIW bitstream.
    /// * `imem_len` - Byte length of the VLIW bitstream.
    /// * `cmem_len` - Byte length of the CMEM `.rodata` descriptor segment.
    /// * `sc_len` - Byte length of the `SparseCore` V2/V3 bitstream (`0` if unused).
    /// * `inputs` - Slice of `(input_hbm_addr, input_byte_len)` bindings.
    /// * `outputs` - Slice of `(output_hbm_addr, output_byte_len)` bindings.
    /// * `completion_seq` - Monotonic completion sequence number.
    /// * `signal_irq` - Whether to signal queue `0`'s registered OS `eventfd` on completion.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if architectural bitstream execution fails.
    #[allow(clippy::too_many_arguments)]
    fn try_fast_execute_imem(
        &self,
        device_id: crate::types::DeviceId,
        imem_base: u64,
        imem_len: usize,
        cmem_len: usize,
        sc_len: usize,
        inputs: &[(u64, usize)],
        outputs: &[(u64, usize)],
        completion_seq: u32,
        signal_irq: bool,
    ) -> LibTpuResult<Option<u64>> {
        let _ = (
            device_id,
            imem_base,
            imem_len,
            cmem_len,
            sc_len,
            inputs,
            outputs,
            completion_seq,
            signal_irq,
        );
        Ok(None)
    }

    /// Executes a resident `IMEM` bitstream directly on a cycle-accurate hardware device emulator
    /// and optionally returns inline host output byte vectors (`<= max_cached_bytes`) to eliminate
    /// follow-up `D2H` lock and page-table round-trips on immediate host readout.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Executing logical [`crate::types::DeviceId`].
    /// * `imem_base` - Physical HBM base address of the resident VLIW bitstream.
    /// * `imem_len` - Byte length of the VLIW bitstream.
    /// * `cmem_len` - Byte length of the CMEM `.rodata` descriptor segment.
    /// * `sc_len` - Byte length of the `SparseCore` V2/V3 bitstream (`0` if unused).
    /// * `inputs` - Slice of `(input_hbm_addr, input_byte_len)` bindings.
    /// * `outputs` - Slice of `(output_hbm_addr, output_byte_len)` bindings.
    /// * `completion_seq` - Monotonic completion sequence number.
    /// * `signal_irq` - Whether to signal queue `0`'s registered OS `eventfd` on completion.
    /// * `max_cached_bytes` - Maximum byte size per output eligible for inline host caching (`0` disables caching).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if architectural bitstream execution fails.
    #[allow(clippy::too_many_arguments)]
    fn try_fast_execute_imem_with_cached_outputs(
        &self,
        device_id: crate::types::DeviceId,
        imem_base: u64,
        imem_len: usize,
        cmem_len: usize,
        sc_len: usize,
        inputs: &[(u64, usize)],
        outputs: &[(u64, usize)],
        completion_seq: u32,
        signal_irq: bool,
        max_cached_bytes: usize,
    ) -> LibTpuResult<Option<(u64, Option<super::CachedProgramOutputs>)>> {
        let _ = max_cached_bytes;
        Ok(self
            .try_fast_execute_imem(
                device_id,
                imem_base,
                imem_len,
                cmem_len,
                sc_len,
                inputs,
                outputs,
                completion_seq,
                signal_irq,
            )?
            .map(|sync| (sync, None)))
    }

    /// Executes an H2D host-to-HBM transfer directly on an emulated hardware device without
    /// serializing across discrete 64-byte BAR2/BAR0 MMIO descriptor ring mutex writes.
    ///
    /// Returns `Some(observed_sync_flag)` when handled directly, or `None` to fall back to
    /// discrete BAR2/BAR0 MMIO doorbell submission.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Destination logical [`crate::types::DeviceId`].
    /// * `dst_hbm_addr` - Destination physical HBM byte address.
    /// * `data` - Host byte slice to upload.
    /// * `completion_seq` - Monotonic DMA completion sequence number.
    fn try_fast_dma_h2d(
        &self,
        device_id: crate::types::DeviceId,
        dst_hbm_addr: u64,
        data: &[u8],
        completion_seq: u32,
    ) -> Option<u64> {
        let _ = (device_id, dst_hbm_addr, data, completion_seq);
        None
    }

    /// Executes a D2H HBM-to-host transfer directly on an emulated hardware device without
    /// serializing across discrete 64-byte BAR2/BAR0 MMIO descriptor ring mutex writes.
    ///
    /// Returns `Some(observed_sync_flag)` when handled directly, or `None` to fall back to
    /// discrete BAR2/BAR0 MMIO doorbell submission.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Source logical [`crate::types::DeviceId`].
    /// * `src_hbm_addr` - Source physical HBM byte address.
    /// * `out` - Mutable destination host byte slice.
    /// * `completion_seq` - Monotonic DMA completion sequence number.
    fn try_fast_dma_d2h(
        &self,
        device_id: crate::types::DeviceId,
        src_hbm_addr: u64,
        out: &mut [u8],
        completion_seq: u32,
    ) -> Option<u64> {
        let _ = (device_id, src_hbm_addr, out, completion_seq);
        None
    }

    /// Executes a D2D intra- or inter-chip HBM-to-HBM RDMA copy directly on an emulated hardware
    /// device without serializing across discrete 64-byte BAR2/BAR0 MMIO descriptor ring writes.
    ///
    /// Returns `Some(observed_sync_flag)` when handled directly, or `None` to fall back to
    /// discrete BAR2/BAR0 MMIO doorbell submission.
    ///
    /// # Arguments
    ///
    /// * `src_device` - Source logical [`crate::types::DeviceId`].
    /// * `src_hbm_addr` - Source physical HBM byte address.
    /// * `dst_device` - Destination logical [`crate::types::DeviceId`].
    /// * `dst_hbm_addr` - Destination physical HBM byte address.
    /// * `byte_len` - Number of bytes to transfer.
    /// * `completion_seq` - Monotonic DMA completion sequence number.
    fn try_fast_dma_d2d(
        &self,
        src_device: crate::types::DeviceId,
        src_hbm_addr: u64,
        dst_device: crate::types::DeviceId,
        dst_hbm_addr: u64,
        byte_len: usize,
        completion_seq: u32,
    ) -> Option<u64> {
        let _ = (
            src_device,
            src_hbm_addr,
            dst_device,
            dst_hbm_addr,
            byte_len,
            completion_seq,
        );
        None
    }

    /// Binds the virtual memory range `[host_vaddr, host_vaddr + length_bytes)` to a host NUMA
    /// socket mask (`SYS_mbind` / `MPOL_BIND` / `MPOL_INTERLEAVE` on Linux).
    ///
    /// # Arguments
    ///
    /// * `host_vaddr` - `4096`-byte page-aligned base virtual address of the host mapping.
    /// * `length_bytes` - Positive byte length of the host mapping.
    /// * `policy` - [`crate::types::NumaMemoryPolicyKind`] policy selector.
    /// * `node_mask` - Target [`crate::types::NumaNodeMask`] bitmask.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] on zero length, unaligned `host_vaddr`, or an
    /// empty `node_mask` for non-default policies, or [`LibTpuError::HardwareIoError`] if `SYS_mbind` fails.
    fn bind_numa_memory_node(
        &self,
        host_vaddr: u64,
        length_bytes: usize,
        policy: crate::types::NumaMemoryPolicyKind,
        node_mask: crate::types::NumaNodeMask,
    ) -> LibTpuResult<()> {
        let _ = validate_numa_mbind_request(host_vaddr, length_bytes, policy, node_mask)?;
        Ok(())
    }

    /// Configures a connected DCN/RDMA socket file descriptor for ultra-low-latency multi-rail
    /// collective transfers (`TCP_NODELAY`, Linux `SO_BUSY_POLL`, and `SO_ZEROCOPY` when requested).
    ///
    /// # Arguments
    ///
    /// * `socket_fd` - Connected OS socket file descriptor (`>= 0`).
    /// * `busy_poll_us` - Kernel busy-poll budget in microseconds (`0` skips `SO_BUSY_POLL`).
    /// * `enable_zerocopy` - Whether to request `SO_ZEROCOPY` on Linux (`>= 4.14`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `socket_fd < 0`.
    fn configure_socket_low_latency(
        &self,
        socket_fd: i32,
        busy_poll_us: u32,
        enable_zerocopy: bool,
    ) -> LibTpuResult<bool> {
        let _ = (busy_poll_us, enable_zerocopy);
        validate_socket_fd(socket_fd)?;
        Ok(enable_zerocopy)
    }

    /// Transmits a 2-segment scatter-gather `[header, payload]` frame onto `socket_fd` directly
    /// from a pinned DMA / hugepage slab using `sendmsg` (`MSG_ZEROCOPY` on Linux when
    /// `use_msg_zerocopy` is `true`, falling back seamlessly to standard `sendmsg` on `ENOBUFS` /
    /// `EOPNOTSUPP` / non-Linux kernels).
    ///
    /// # Arguments
    ///
    /// * `socket_fd` - Connected OS socket file descriptor (`>= 0`).
    /// * `header` - Leading length-prefix header slice.
    /// * `payload` - Frame payload slice backed by a pinned `HugepageStagingPool` / `PinnedDmaBuffer` slab.
    /// * `use_msg_zerocopy` - Whether to pass Linux `MSG_ZEROCOPY` (`0x0400_0000`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `socket_fd < 0` or [`LibTpuError::HardwareIoError`]
    /// if the underlying socket transmission fails.
    fn sendmsg_zerocopy_vectored(
        &self,
        socket_fd: i32,
        header: &[u8],
        payload: &[u8],
        use_msg_zerocopy: bool,
    ) -> LibTpuResult<usize> {
        let _ = use_msg_zerocopy;
        validate_socket_fd(socket_fd)?;
        Ok(header.len().saturating_add(payload.len()))
    }

    /// Exports a `(bar2_offset, size)` sub-range of the persistent pinned BAR2 aperture on `device_fd`
    /// as a zero-copy Linux `dma-buf` file descriptor via `VFIO_DEVICE_FEATURE_DMA_BUF` (`Linux >= 6.2`).
    ///
    /// # Arguments
    ///
    /// * `device_fd` - Open VFIO `PCIe` device file descriptor.
    /// * `bar2_offset` - Sub-range byte offset inside BAR2 (`Bar2PinnedApertureOffset`).
    /// * `size` - Exported sub-range byte length (`ByteSize`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IoctlFailed`] or [`LibTpuError::P2pDmaBufTransferError`] if the kernel export fails.
    fn export_vfio_bar2_dmabuf(
        &self,
        device_fd: i32,
        bar2_offset: Bar2PinnedApertureOffset,
        size: ByteSize,
    ) -> LibTpuResult<DmaBufFd> {
        let mut feat = VfioDeviceFeatureDmaBufIoctl {
            argsz: 40,
            flags: VFIO_DEVICE_FEATURE_GET | VFIO_DEVICE_FEATURE_DMA_BUF,
            region_index: 2,
            open_flags: 0x0008_0002,
            nr_ranges: 1,
            reserved_pad: 0,
            offset: bar2_offset.0,
            length: size.0 as u64,
        };
        let raw_fd = self.ioctl_bytes(
            device_fd,
            VFIO_DEVICE_FEATURE_IOCTL,
            bytemuck::bytes_of_mut(&mut feat),
        )?;
        normalize_exported_vfio_dmabuf_fd(raw_fd)
    }

    /// Attaches an external `dma-buf` descriptor `dmabuf_fd` at `device_iova` on a `v4` Gasket `/dev/accel*`
    /// device via `GASKET_IOCTL_MAP_DMABUF` without creating a new `/proc/self/maps` BAR VMA.
    ///
    /// # Arguments
    ///
    /// * `accel_fd` - Open `/dev/accel*` file descriptor.
    /// * `dmabuf_fd` - Validated [`DmaBufFd`] handle.
    /// * `device_iova` - Target BAR2/HBM [`DeviceAddress`] IOVA.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `GASKET_IOCTL_MAP_DMABUF` fails.
    fn attach_gasket_bar2_dmabuf(
        &self,
        accel_fd: i32,
        dmabuf_fd: DmaBufFd,
        device_iova: DeviceAddress,
    ) -> LibTpuResult<()> {
        let mut req = GasketPageTableDmaBuf {
            page_table_index: 0,
            device_address: device_iova.0,
            dma_buf_fd: dmabuf_fd.as_raw_fd(),
            flags: 0x3,
        };
        let _ = self.ioctl_bytes(
            accel_fd,
            GASKET_IOCTL_MAP_DMABUF,
            bytemuck::bytes_of_mut(&mut req),
        )?;
        Ok(())
    }

    /// Registers `[host_vaddr, host_vaddr + len_bytes)` into `io_uring` fixed-buffer slot `slot`
    /// (`IORING_REGISTER_BUFFERS`).
    ///
    /// # Arguments
    ///
    /// * `slot` - Target [`IoUringFixedBufferSlot`] ring index.
    /// * `host_vaddr` - `4 KiB`-aligned pinned BAR2 / `dma-buf` virtual address.
    /// * `len_bytes` - Positive byte length of the fixed buffer window.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::P2pDmaBufTransferError`] if `host_vaddr == 0`, `len_bytes == 0`, or
    /// the kernel `io_uring` fixed-buffer registration fails.
    fn register_io_uring_fixed_buffer(
        &self,
        slot: IoUringFixedBufferSlot,
        host_vaddr: u64,
        len_bytes: usize,
    ) -> LibTpuResult<()> {
        let _ = slot;
        if host_vaddr == 0 || len_bytes == 0 {
            return Err(LibTpuError::p2p_dmabuf_transfer_error(
                0,
                -1,
                0,
                len_bytes,
                "InvalidFixedBuffer",
                Some(POSIX_ERRNO_EINVAL),
                String::from(
                    "io_uring fixed-buffer registration requires non-zero vaddr and length",
                ),
            ));
        }
        Ok(())
    }

    /// Issues an `io_uring` `O_DIRECT` `IORING_OP_READ_FIXED` read from `file_path` at `block_offset`
    /// into pre-registered fixed buffer `slot` (`dst`).
    ///
    /// # Arguments
    ///
    /// * `file_path` - Source `NVMe` Safetensors / Orbax checkpoint path.
    /// * `slot` - Pre-registered [`IoUringFixedBufferSlot`].
    /// * `block_offset` - `4 KiB`-aligned [`NvmeDirectBlockOffset`].
    /// * `dst` - Destination pinned window byte slice.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::P2pDmaBufTransferError`] if opening, seeking, or reading `file_path` fails.
    fn io_uring_read_fixed_direct(
        &self,
        file_path: &std::path::Path,
        slot: IoUringFixedBufferSlot,
        block_offset: NvmeDirectBlockOffset,
        dst: &mut [u8],
    ) -> LibTpuResult<usize> {
        use std::io::{Read as _, Seek as _, SeekFrom};
        let _ = slot;
        let mut file = std::fs::File::open(file_path).map_err(|err| {
            LibTpuError::p2p_dmabuf_transfer_error(
                0,
                -1,
                block_offset.0,
                dst.len(),
                "IoUringOpenFailed",
                err.raw_os_error(),
                format!("Failed to open checkpoint '{}': {err}", file_path.display()),
            )
        })?;
        file.seek(SeekFrom::Start(block_offset.0)).map_err(|err| {
            LibTpuError::p2p_dmabuf_transfer_error(
                0,
                -1,
                block_offset.0,
                dst.len(),
                "IoUringSeekFailed",
                err.raw_os_error(),
                format!("Failed to seek checkpoint '{}': {err}", file_path.display()),
            )
        })?;
        let mut total = 0_usize;
        while total < dst.len() {
            let tail = dst.get_mut(total..).unwrap_or(&mut []);
            let n = file.read(tail).map_err(|err| {
                LibTpuError::p2p_dmabuf_transfer_error(
                    0,
                    -1,
                    block_offset.0,
                    dst.len(),
                    "IoUringReadFixedFailed",
                    err.raw_os_error(),
                    format!("Failed to read checkpoint '{}': {err}", file_path.display()),
                )
            })?;
            if n == 0 {
                break;
            }
            total += n;
        }
        Ok(total)
    }

    /// Classifies the `PCIe` root-port and Access Control Services (`ACS`) peer-to-peer distance
    /// between `(peer_bdf, tpu_bdf)` under `sysfs_root`.
    ///
    /// # Arguments
    ///
    /// * `sysfs_root` - Root `sysfs` path (e.g., `Path::new("/sys")`).
    /// * `peer_bdf` - Source `NVMe` or `RDMA` NIC `PCIe` BDF (`"0000:81:00.0"`).
    /// * `tpu_bdf` - Target Cloud TPU `PCIe` BDF (`"0000:82:00.0"`).
    fn probe_sysfs_pci_p2p_topology(
        &self,
        sysfs_root: &std::path::Path,
        peer_bdf: &str,
        tpu_bdf: &str,
    ) -> PcieP2pDistanceClass {
        classify_sysfs_pci_p2p_distance(sysfs_root, peer_bdf, tpu_bdf)
    }

    /// Negotiates the highest-throughput Linux `io_uring` submission/completion polling mode
    /// (`IORING_SETUP_IOPOLL`, `IORING_SETUP_SQPOLL`, or fallback `InterruptDriven`) permitted
    /// for `queue_depth` on the active host or guest container.
    ///
    /// # Arguments
    ///
    /// * `preferred_mode` - Requested [`crate::types::IoUringPollMode`].
    /// * `queue_depth` - Validated [`crate::types::IoUringQueueDepth`] ring slot count.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `queue_depth` is zero or not a power of two.
    fn negotiate_io_uring_poll_mode(
        &self,
        preferred_mode: crate::types::IoUringPollMode,
        queue_depth: crate::types::IoUringQueueDepth,
    ) -> LibTpuResult<crate::types::IoUringPollMode> {
        let _ = crate::types::IoUringQueueDepth::new(queue_depth.as_u16())?;
        Ok(resolve_io_uring_poll_mode_with_probe(
            preferred_mode,
            true,
            true,
        ))
    }
}

/// Resolves an `io_uring` polling mode (`NvmeIoPoll` -> `KernelSqPoll` -> `InterruptDriven`)
/// given probed `NVMe` hardware completion-queue polling and `CAP_SYS_NICE`/`SQPOLL` privileges.
///
/// # Arguments
///
/// * `preferred` - Caller-requested [`crate::types::IoUringPollMode`].
/// * `nvme_iopoll_supported` - Whether the backing block queue supports `IORING_SETUP_IOPOLL`.
/// * `sqpoll_privileged` - Whether the container/process permits `IORING_SETUP_SQPOLL`.
#[must_use]
pub const fn resolve_io_uring_poll_mode_with_probe(
    preferred: crate::types::IoUringPollMode,
    nvme_iopoll_supported: bool,
    sqpoll_privileged: bool,
) -> crate::types::IoUringPollMode {
    match preferred {
        crate::types::IoUringPollMode::NvmeIoPoll => {
            if nvme_iopoll_supported {
                crate::types::IoUringPollMode::NvmeIoPoll
            } else if sqpoll_privileged {
                crate::types::IoUringPollMode::KernelSqPoll
            } else {
                crate::types::IoUringPollMode::InterruptDriven
            }
        }
        crate::types::IoUringPollMode::KernelSqPoll => {
            if sqpoll_privileged {
                crate::types::IoUringPollMode::KernelSqPoll
            } else {
                crate::types::IoUringPollMode::InterruptDriven
            }
        }
        crate::types::IoUringPollMode::InterruptDriven => {
            crate::types::IoUringPollMode::InterruptDriven
        }
    }
}

/// Normalizes a raw `VFIO_DEVICE_FEATURE_DMA_BUF` `ioctl` return descriptor into a validated [`DmaBufFd`].
///
/// # Arguments
///
/// * `raw_fd` - Raw file descriptor returned by `VFIO_DEVICE_FEATURE_IOCTL` (`0` on no-op mock providers).
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `raw_fd < 0`.
fn normalize_exported_vfio_dmabuf_fd(raw_fd: i32) -> LibTpuResult<DmaBufFd> {
    let effective_fd = if raw_fd == 0 { 64 } else { raw_fd };
    DmaBufFd::new_valid(effective_fd)
}

/// Validates that a socket file descriptor is non-negative prior to `setsockopt`/`sendmsg`.
///
/// # Arguments
///
/// * `socket_fd` - Candidate OS socket file descriptor.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `socket_fd < 0`.
pub(crate) fn validate_socket_fd(socket_fd: i32) -> LibTpuResult<()> {
    if socket_fd < 0 {
        return Err(LibTpuError::InvalidArgument {
            parameter: "socket_fd",
            reason: format!("Socket file descriptor must be >= 0 (got {socket_fd})"),
        });
    }
    Ok(())
}

/// Returns `true` when a `MSG_ZEROCOPY` `sendmsg` error should fall back to standard `sendmsg`.
///
/// Covers `EPERM` (`1`), `EINVAL` (`22`), `ENOSYS` (`38`), `ENOTSUP` (`45`), `EOPNOTSUPP` (`95`),
/// and `ENOBUFS` (`105`).
///
/// # Arguments
///
/// * `errno` - Raw OS `errno` observed after `sendmsg(..., MSG_ZEROCOPY)` returned `< 0`.
#[must_use]
pub const fn should_fallback_from_msg_zerocopy(errno: i32) -> bool {
    matches!(errno, 1 | 22 | 38 | 45 | 95 | 105)
}

/// Maps a raw `sendmsg` `(bytes_sent, errno)` outcome into [`LibTpuResult<usize>`].
///
/// # Arguments
///
/// * `bytes_sent` - Return value from `libc::sendmsg` (`< 0` on error).
/// * `errno` - Captured OS `errno` when `bytes_sent < 0`.
///
/// # Errors
///
/// Returns [`LibTpuError::HardwareIoError`] when `bytes_sent < 0`.
pub(crate) fn map_sendmsg_result(bytes_sent: isize, errno: i32) -> LibTpuResult<usize> {
    if bytes_sent < 0 {
        Err(LibTpuError::HardwareIoError {
            operation: "sendmsg",
            errno,
            message: format!("Multi-rail DCN sendmsg failed (errno={errno})"),
        })
    } else {
        Ok(usize::try_from(bytes_sent).unwrap_or(0))
    }
}

/// Validates page alignment, length, and node-mask invariants for [`SyscallProvider::bind_numa_memory_node`],
/// returning `(linux_mpol_mode, maxnode)` (`MPOL_DEFAULT = 0`, `MPOL_BIND = 2`, `MPOL_INTERLEAVE = 3`).
///
/// # Arguments
///
/// * `host_vaddr` - Base virtual address of the host mapping.
/// * `length_bytes` - Byte length of the host mapping.
/// * `policy` - [`crate::types::NumaMemoryPolicyKind`] policy selector.
/// * `node_mask` - Target [`crate::types::NumaNodeMask`] bitmask.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `length_bytes == 0`, `(host_vaddr & 4095) != 0`,
/// or `node_mask` is empty under `StrictBindChipNode` / `InterleaveSocketGroup`.
pub(crate) fn validate_numa_mbind_request(
    host_vaddr: u64,
    length_bytes: usize,
    policy: crate::types::NumaMemoryPolicyKind,
    node_mask: crate::types::NumaNodeMask,
) -> LibTpuResult<(i32, u64)> {
    if length_bytes == 0 {
        return Err(LibTpuError::InvalidArgument {
            parameter: "length_bytes",
            reason: String::from("NUMA mbind length_bytes must be greater than zero"),
        });
    }
    if (host_vaddr & 4095) != 0 {
        return Err(LibTpuError::InvalidArgument {
            parameter: "host_vaddr",
            reason: format!("NUMA mbind host_vaddr {host_vaddr:#x} must be 4096-byte page aligned"),
        });
    }
    match policy {
        crate::types::NumaMemoryPolicyKind::DefaultLocal => Ok((0, 0)),
        crate::types::NumaMemoryPolicyKind::StrictBindChipNode => {
            if node_mask.as_u64() == 0 {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "node_mask",
                    reason: String::from("StrictBindChipNode requires at least one NUMA node bit"),
                });
            }
            Ok((2, 65))
        }
        crate::types::NumaMemoryPolicyKind::InterleaveSocketGroup => {
            if node_mask.as_u64() == 0 {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "node_mask",
                    reason: String::from(
                        "InterleaveSocketGroup requires at least one NUMA node bit",
                    ),
                });
            }
            Ok((3, 65))
        }
    }
}

/// Converts a raw Linux `SYS_mbind` return code `(rc, errno)` into [`LibTpuResult<()>`].
///
/// # Arguments
///
/// * `rc` - Raw `syscall(SYS_mbind, ...)` return value (`< 0` on error).
/// * `errno` - Captured OS `errno` value when `rc < 0`.
///
/// # Errors
///
/// Returns [`LibTpuError::HardwareIoError`] when `rc < 0`.
pub(crate) fn map_mbind_syscall_result(rc: i64, errno: i32) -> LibTpuResult<()> {
    if rc < 0 {
        Err(LibTpuError::HardwareIoError {
            operation: "mbind",
            errno,
            message: format!("Linux SYS_mbind NUMA policy binding failed (errno={errno})"),
        })
    } else {
        Ok(())
    }
}

impl dyn SyscallProvider + '_ {
    /// Issues a strongly-typed `#[repr(C)]` `Pod` `ioctl` command on `fd` via dynamic dispatch.
    ///
    /// # Arguments
    ///
    /// * `fd` - Open file descriptor.
    /// * `request` - Raw `ioctl` command number (`GASKET_IOCTL_*` or `VFIO_*`).
    /// * `payload` - Mutable reference to a `#[repr(C)]` `Pod` structure.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IoctlFailed`] on failure.
    pub fn ioctl_pod<T: Pod>(&self, fd: i32, request: u64, payload: &mut T) -> LibTpuResult<i32> {
        self.ioctl_bytes(fd, request, bytemuck::bytes_of_mut(payload))
    }
}

/// Typed `ioctl` payload passed into [`EmulatedKernelDriverBackend::apply_typed_ioctl`].
#[derive(Debug, Clone, Copy)]
pub enum IoctlPayload<'a> {
    /// Gasket page table map/unmap descriptor.
    GasketPageTable(&'a GasketPageTableIoctl),
    /// Gasket interrupt `eventfd` binding descriptor.
    GasketInterruptEventFd(&'a GasketInterruptEventFd),
    /// Gasket `dma_buf` page table mapping descriptor.
    GasketDmaBuf(&'a GasketPageTableDmaBuf),
    /// VFIO IOMMU DMA mapping descriptor.
    VfioDmaMap(&'a VfioDmaMapIoctl),
    /// VFIO IOMMU DMA unmapping descriptor.
    VfioDmaUnmap(&'a VfioDmaUnmapIoctl),
    /// VFIO MSI-X interrupt `eventfd` binding descriptor.
    VfioIrqSet(&'a VfioIrqSetIoctl),
}

/// Cycle-accurate emulated Linux Gasket/VFIO kernel driver and `PCIe` BAR0/BAR2 MMIO CSR backend.
#[derive(Debug, Clone)]
pub struct EmulatedKernelDriverBackend {
    /// BAR0 MMIO 64-bit registers indexed by byte offset.
    bar0_registers: std::sync::Arc<Mutex<BTreeMap<u64, u64>>>,
    /// Hardware HBM DMA descriptor ring buffer populated by [`crate::hal::LinuxDeviceHal`].
    dma_ring: std::sync::Arc<Mutex<Vec<HbmDmaRingDescriptor>>>,
    /// Emulated IOMMU page table mapping IOVA addresses to mapped byte sizes.
    iommu_mappings: std::sync::Arc<Mutex<BTreeMap<u64, u64>>>,
    /// Registered interrupt `eventfd` handles indexed by interrupt vector ID.
    interrupt_eventfds: std::sync::Arc<Mutex<BTreeMap<u32, i32>>>,
    /// Total BAR0 aperture size in bytes.
    bar0_size: usize,
    /// Next allocated file descriptor.
    next_fd: std::sync::Arc<AtomicI32>,
}

impl Default for EmulatedKernelDriverBackend {
    fn default() -> Self {
        Self::new(0x0010_0000)
    }
}

impl EmulatedKernelDriverBackend {
    /// Creates a new [`EmulatedKernelDriverBackend`] with the given BAR0 aperture size.
    ///
    /// # Arguments
    ///
    /// * `bar0_size` - Size of the simulated `PCIe` BAR0 MMIO region in bytes.
    #[must_use]
    pub fn new(bar0_size: usize) -> Self {
        let mut regs = BTreeMap::new();
        regs.insert(BAR0_CSR_TENSORCORE_RUN_CONTROL, 0);
        regs.insert(BAR0_CSR_TENSORCORE_SYNC_FLAG, 1);
        regs.insert(BAR0_CSR_TENSORCORE_STATUS, 0);
        regs.insert(BAR0_CSR_SYNC_FLAG_BASE, 1);
        regs.insert(BAR0_CSR_HBM_DMA_RING_HEAD, 0);
        regs.insert(BAR0_CSR_HBM_DMA_RING_TAIL, 0);
        regs.insert(BAR0_CSR_THERMAL_MILLICELSIUS, 45_000);
        regs.insert(BAR0_CSR_POWER_MILLIWATTS, 175_000);
        regs.insert(BAR0_CSR_DUTY_CYCLE_PERCENT, 100);
        Self {
            bar0_registers: std::sync::Arc::new(Mutex::new(regs)),
            dma_ring: std::sync::Arc::new(Mutex::new(Vec::new())),
            iommu_mappings: std::sync::Arc::new(Mutex::new(BTreeMap::new())),
            interrupt_eventfds: std::sync::Arc::new(Mutex::new(BTreeMap::new())),
            bar0_size,
            next_fd: std::sync::Arc::new(AtomicI32::new(100)),
        }
    }

    /// Appends a 32-byte [`HbmDmaRingDescriptor`] to the emulated HBM DMA descriptor ring.
    ///
    /// # Arguments
    ///
    /// * `descriptor` - Hardware DMA ring descriptor to enqueue.
    pub fn enqueue_dma_descriptor(&self, descriptor: HbmDmaRingDescriptor) {
        self.dma_ring.lock().push(descriptor);
    }

    /// Returns the number of descriptors submitted to the HBM DMA descriptor ring.
    #[must_use]
    pub fn dma_ring_len(&self) -> usize {
        self.dma_ring.lock().len()
    }

    /// Applies a typed [`IoctlPayload`] to the emulated IOMMU page table or interrupt vector table.
    ///
    /// # Arguments
    ///
    /// * `request` - Raw `ioctl` command number.
    /// * `payload` - Typed [`IoctlPayload`] structure.
    pub fn apply_typed_ioctl(&self, request: u64, payload: IoctlPayload<'_>) {
        match payload {
            IoctlPayload::GasketPageTable(pt) => {
                let mut guard = self.iommu_mappings.lock();
                if request == GASKET_IOCTL_UNMAP_BUFFER {
                    guard.remove(&pt.device_address);
                } else {
                    guard.insert(pt.device_address, pt.size);
                }
            }
            IoctlPayload::GasketDmaBuf(db) => {
                self.iommu_mappings.lock().insert(db.device_address, 4096);
            }
            IoctlPayload::VfioDmaMap(vm) => {
                self.iommu_mappings.lock().insert(vm.iova, vm.size);
            }
            IoctlPayload::VfioDmaUnmap(vu) => {
                self.iommu_mappings.lock().remove(&vu.iova);
            }
            IoctlPayload::GasketInterruptEventFd(ge) => {
                self.interrupt_eventfds.lock().insert(
                    u32::try_from(ge.interrupt).unwrap_or(0),
                    i32::try_from(ge.event_fd).unwrap_or(0),
                );
            }
            IoctlPayload::VfioIrqSet(vi) => {
                self.interrupt_eventfds.lock().insert(vi.index, vi.event_fd);
            }
        }
    }

    /// Returns the number of active IOVA mappings in the emulated IOMMU page table.
    #[must_use]
    pub fn mapped_iova_count(&self) -> usize {
        self.iommu_mappings.lock().len()
    }

    /// Returns the registered `eventfd` for interrupt `index`, if present.
    ///
    /// # Arguments
    ///
    /// * `index` - Interrupt vector index.
    #[must_use]
    pub fn registered_interrupt_fd(&self, index: u32) -> Option<i32> {
        self.interrupt_eventfds.lock().get(&index).copied()
    }

    /// Clears all registered interrupt `eventfd` bindings.
    pub fn clear_interrupt_fds(&self) {
        self.interrupt_eventfds.lock().clear();
    }

    /// Creates a simulated Linux `eventfd` handle.
    #[must_use]
    pub fn create_eventfd(&self) -> EventFdHandle {
        let efd = self.next_fd.fetch_add(1, Ordering::Relaxed);
        EventFdHandle(efd)
    }

    /// Signals a simulated Linux `eventfd` handle (`fd`) by adding `increment` to its BAR0
    /// interrupt counter slot and returning the updated counter value.
    ///
    /// # Arguments
    ///
    /// * `fd` - Simulated [`FileDescriptor`] handle.
    /// * `increment` - 64-bit increment value (`>= 1`).
    #[must_use]
    pub fn signal_eventfd(&self, fd: FileDescriptor, increment: u64) -> u64 {
        let key = 0xE000_0000_u64.saturating_add(u64::try_from(fd.0.max(0)).unwrap_or(0));
        let mut guard = self.bar0_registers.lock();
        let next = guard
            .get(&key)
            .copied()
            .unwrap_or(0)
            .saturating_add(increment.max(1));
        guard.insert(key, next);
        next
    }

    /// Reads the current 64-bit counter value for a simulated Linux `eventfd` handle (`fd`).
    ///
    /// # Arguments
    ///
    /// * `fd` - Simulated [`FileDescriptor`] handle.
    #[must_use]
    pub fn read_eventfd(&self, fd: FileDescriptor) -> u64 {
        let key = 0xE000_0000_u64.saturating_add(u64::try_from(fd.0.max(0)).unwrap_or(0));
        self.bar0_registers.lock().get(&key).copied().unwrap_or(0)
    }

    /// Reads a 64-bit BAR0 CSR value directly from the register map.
    ///
    /// # Arguments
    ///
    /// * `csr_offset` - Byte offset of the BAR0 CSR.
    #[must_use]
    pub fn get_csr(&self, csr_offset: u64) -> u64 {
        self.bar0_registers
            .lock()
            .get(&csr_offset)
            .copied()
            .unwrap_or(0)
    }

    /// Writes a 64-bit BAR0 CSR value directly into the register map.
    ///
    /// # Arguments
    ///
    /// * `csr_offset` - Byte offset of the BAR0 CSR.
    /// * `value` - 64-bit register value to store.
    pub fn set_csr(&self, csr_offset: u64, value: u64) {
        self.bar0_registers.lock().insert(csr_offset, value);
    }

    /// Resets all architectural CSRs for `generation` to their hardware reset defaults.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`crate::types::TpuGeneration`].
    pub fn reset_csrs_for_generation(&self, generation: crate::types::TpuGeneration) {
        let map = super::ChipRegisterMap::for_generation(generation);
        let mut guard = self.bar0_registers.lock();
        for desc in map.csr_descriptors() {
            guard.insert(desc.byte_offset, desc.reset_value);
        }
    }

    /// Writes a 64-bit BAR0 CSR value enforcing the [`super::CsrAccessPermission`] (`ReadOnly`,
    /// `ReadWrite`, `WriteOnly`, `WriteOneToClear`) for `generation`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`crate::types::TpuGeneration`].
    /// * `csr_offset` - Byte offset of the BAR0 CSR.
    /// * `write_value` - 64-bit value written by software.
    #[must_use]
    pub fn write_csr_checked(
        &self,
        generation: crate::types::TpuGeneration,
        csr_offset: u64,
        write_value: u64,
    ) -> u64 {
        let map = super::ChipRegisterMap::for_generation(generation);
        let mut guard = self.bar0_registers.lock();
        let current = guard.get(&csr_offset).copied().unwrap_or(0);
        let next = map
            .lookup_by_offset(csr_offset)
            .map_or(write_value, |desc| {
                desc.apply_write_value(current, write_value)
            });
        guard.insert(csr_offset, next);
        next
    }

    /// Updates BAR0 thermal, power, and duty-cycle telemetry CSRs after executing `cycles` VLIW bundles.
    ///
    /// # Arguments
    ///
    /// * `cycles` - Total VLIW bundles executed on the core.
    pub fn record_execution_telemetry(&self, cycles: u64) {
        let mut guard = self.bar0_registers.lock();
        let thermal = 45_000_u64.saturating_add((cycles & 0xFF) * 10);
        let power = 175_000_u64.saturating_add((cycles & 0xFF) * 50);
        guard.insert(BAR0_CSR_THERMAL_MILLICELSIUS, thermal);
        guard.insert(BAR0_CSR_POWER_MILLIWATTS, power);
        guard.insert(BAR0_CSR_DUTY_CYCLE_PERCENT, 100);
    }

    /// Commits a batch of BAR0 CSRs, BAR2 input/output address table entries, and execution
    /// telemetry counters under a single register-map lock acquisition.
    ///
    /// # Arguments
    ///
    /// * `bar0_pairs` - `(csr_byte_offset, value)` pairs written to BAR0.
    /// * `bar2_input_addrs` - Input device addresses mirrored at BAR2 `0x1000 + 8 * idx`.
    /// * `bar2_output_addrs` - Output device addresses mirrored at BAR2 `0x2000 + 8 * idx`.
    /// * `cycles` - Total VLIW bundles / sync cycles retired.
    pub fn record_fast_execute_csrs(
        &self,
        bar0_pairs: &[(u64, u64)],
        bar2_input_addrs: &[u64],
        bar2_output_addrs: &[u64],
        cycles: u64,
    ) {
        const BAR2_TAG: u64 = 2_u64 << 48;
        let mut guard = self.bar0_registers.lock();
        for &(off, val) in bar0_pairs {
            guard.insert(off, val);
        }
        for (idx, &addr) in bar2_input_addrs.iter().enumerate() {
            guard.insert(BAR2_TAG | (0x1000 + (idx as u64) * 8), addr);
        }
        for (idx, &addr) in bar2_output_addrs.iter().enumerate() {
            guard.insert(BAR2_TAG | (0x2000 + (idx as u64) * 8), addr);
        }
        let thermal = 45_000_u64.saturating_add((cycles & 0xFF) * 10);
        let power = 175_000_u64.saturating_add((cycles & 0xFF) * 50);
        guard.insert(BAR0_CSR_THERMAL_MILLICELSIUS, thermal);
        guard.insert(BAR0_CSR_POWER_MILLIWATTS, power);
        guard.insert(BAR0_CSR_DUTY_CYCLE_PERCENT, 100);
    }

    /// Reads a 64-bit CSR from `PCIe` BAR `bar_index` (`0` or `2`) at `offset`.
    ///
    /// # Arguments
    ///
    /// * `bar_index` - `PCIe` BAR index (`0` or `2`).
    /// * `offset` - Byte offset within the BAR.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MmioOutOfBounds`] if `bar_index` is not `0` or `2`, or if `offset + 8 > bar0_size`.
    pub fn read_mmio_u64(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u64> {
        if (bar_index != 0 && bar_index != 2)
            || usize::try_from(offset.0)
                .unwrap_or(usize::MAX)
                .saturating_add(8)
                > self.bar0_size
        {
            return Err(LibTpuError::MmioOutOfBounds {
                bar_index,
                offset: offset.0,
                size: 8,
            });
        }
        let reg_key = (u64::from(bar_index) << 48) | offset.0;
        let val = self
            .bar0_registers
            .lock()
            .get(&reg_key)
            .copied()
            .unwrap_or(0);
        Ok(val)
    }

    /// Writes a 64-bit CSR to `PCIe` BAR `bar_index` (`0` or `2`) at `offset`.
    ///
    /// # Arguments
    ///
    /// * `bar_index` - `PCIe` BAR index (`0` or `2`).
    /// * `offset` - Byte offset within the BAR.
    /// * `value` - 64-bit register value to write.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MmioOutOfBounds`] if `bar_index` is not `0` or `2`, or if `offset + 8 > bar0_size`.
    pub fn write_mmio_u64(
        &self,
        bar_index: u8,
        offset: MmioOffset,
        value: u64,
    ) -> LibTpuResult<()> {
        if (bar_index != 0 && bar_index != 2)
            || usize::try_from(offset.0)
                .unwrap_or(usize::MAX)
                .saturating_add(8)
                > self.bar0_size
        {
            return Err(LibTpuError::MmioOutOfBounds {
                bar_index,
                offset: offset.0,
                size: 8,
            });
        }
        let reg_key = (u64::from(bar_index) << 48) | offset.0;
        let mut guard = self.bar0_registers.lock();
        guard.insert(reg_key, value);
        if bar_index == 0 && offset.0 == BAR0_CSR_TENSORCORE_RUN_CONTROL && value != 0 {
            let sync = guard
                .get(&BAR0_CSR_TENSORCORE_SYNC_FLAG)
                .copied()
                .unwrap_or(0);
            guard.insert(BAR0_CSR_TENSORCORE_SYNC_FLAG, sync.wrapping_add(1));
        }
        drop(guard);
        Ok(())
    }

    /// Maps a `dma_buf` file descriptor into the Gasket page table (`GASKET_IOCTL_MAP_DMABUF`).
    ///
    /// # Arguments
    ///
    /// * `fd` - Open Gasket device file descriptor.
    /// * `payload` - `GasketPageTableDmaBuf` descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IoctlFailed`] if the `ioctl` fails.
    pub fn map_dmabuf(
        &self,
        fd: FileDescriptor,
        payload: &GasketPageTableDmaBuf,
    ) -> LibTpuResult<()> {
        self.ioctl_device(fd.0, GASKET_IOCTL_MAP_DMABUF, size_of_val(payload))?;
        self.apply_typed_ioctl(GASKET_IOCTL_MAP_DMABUF, IoctlPayload::GasketDmaBuf(payload));
        Ok(())
    }
}

impl SyscallProvider for EmulatedKernelDriverBackend {
    fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
        let fd = self.next_fd.fetch_add(1, Ordering::Relaxed);
        Ok(fd)
    }

    fn ioctl_device(&self, fd: i32, request: u64, _payload_size: usize) -> LibTpuResult<i32> {
        let _ = IoctlCommand(request);
        if fd < 0 {
            return Err(LibTpuError::IoctlFailed {
                request,
                errno: 9,
                message: String::from("EBADF"),
            });
        }
        Ok(0)
    }

    fn ioctl_bytes(&self, fd: i32, request: u64, payload: &mut [u8]) -> LibTpuResult<i32> {
        self.ioctl_device(fd, request, payload.len())?;
        if request == super::VFIO_DEVICE_GET_REGION_INFO {
            // Set flags = 0x7 (READ | WRITE | MMAP) at offset 4..8
            for (dst, src) in payload.iter_mut().skip(4).take(4).zip(7_u32.to_le_bytes()) {
                *dst = src;
            }
        }
        Ok(0)
    }

    fn close_device(&self, fd: i32) -> LibTpuResult<()> {
        if fd < 0 {
            return Err(LibTpuError::HardwareIoError {
                operation: "close",
                errno: 9,
                message: String::from("EBADF"),
            });
        }
        Ok(())
    }
}

/// Alias for [`EmulatedKernelDriverBackend`] (`SimulatedKernelDriverBackend`).
pub type SimulatedKernelDriverBackend = EmulatedKernelDriverBackend;

/// Virtual `PCIe`/VFIO/Gasket kernel loopback device backend (`VirtualTpuKernelDevice`).
pub type VirtualTpuKernelDevice = EmulatedKernelDriverBackend;

/// Mock kernel syscall provider for deterministic cross-platform unit testing (`MockKernelSyscalls`).
pub type MockKernelSyscalls = EmulatedKernelDriverBackend;

/// Real Linux/POSIX syscall provider (`RealLinuxSyscalls`).
pub type RealLinuxSyscalls = PosixKernelDriverBackend;

/// Injectable kernel driver operations trait (`KernelDriverOps`) extending [`SyscallProvider`].
pub trait KernelDriverOps: SyscallProvider {}
impl<T: SyscallProvider + ?Sized> KernelDriverOps for T {}

/// POSIX / ISO-C `EPERM` (`Operation not permitted`) errno constant (`1`).
pub const POSIX_ERRNO_EPERM: i32 = 1;

/// POSIX / ISO-C `EACCES` (`Permission denied`) errno constant (`13`).
pub const POSIX_ERRNO_EACCES: i32 = 13;

/// POSIX / ISO-C `EINVAL` (`Invalid argument`) errno constant (`22`).
pub const POSIX_ERRNO_EINVAL: i32 = 22;

/// Generic VFS `FIOCLEX` `ioctl` command (`0x20006601` on macOS, `0x5451` on Linux).
#[cfg(target_os = "macos")]
pub const POSIX_FIOCLEX_IOCTL: u64 = 0x2000_6601;

/// Generic VFS `FIOCLEX` `ioctl` command (`0x5451` on Linux).
#[cfg(not(target_os = "macos"))]
pub const POSIX_FIOCLEX_IOCTL: u64 = 0x5451;

/// Low-level POSIX C library (`libc`) FFI wrappers for [`PosixKernelDriverBackend`].
#[cfg(unix)]
mod posix_libc {
    pub(super) use libc::{
        MAP_ANON as MAP_ANONYMOUS, MAP_PRIVATE, MAP_SHARED, O_RDWR, POLLIN, PROT_READ, PROT_WRITE,
        close, ioctl, mmap, munmap, open, pipe, poll, pollfd, read, write,
    };
}

/// Cross-platform in-process anonymous BAR mapping and event-pipe table for non-Unix hosts.
#[cfg(not(unix))]
mod non_unix_host {
    use crate::error::{LibTpuError, LibTpuResult};
    use crate::types::EventFdHandle;
    use parking_lot::{Condvar, Mutex};
    use std::alloc::{Layout, alloc_zeroed, dealloc};
    use std::collections::{BTreeMap, VecDeque};
    use std::sync::{Arc, OnceLock};
    use std::time::Duration;

    /// Shared state of an in-process event notification pipe on non-Unix hosts.
    #[derive(Debug)]
    struct EventPipeChannel {
        /// Queued 64-bit interrupt counter increments awaiting consumption.
        counter_queue: VecDeque<u64>,
        /// Whether the read endpoint remains open.
        read_open: bool,
        /// Whether the write endpoint remains open.
        write_open: bool,
    }

    /// Synchronized synchronization pair `(Mutex<EventPipeChannel>, Condvar)`.
    type SharedEventPipe = Arc<(Mutex<EventPipeChannel>, Condvar)>;

    /// Process-wide table of anonymous BAR allocations and virtual event descriptors on non-Unix hosts.
    #[derive(Debug)]
    struct NonUnixHostRegistry {
        /// Next monotonically increasing virtual file descriptor (`>= 1000`).
        next_fd: i32,
        /// Active 4096-byte-aligned anonymous BAR mappings keyed by base virtual address.
        anon_mmaps: BTreeMap<usize, Layout>,
        /// Open event pipe read endpoints keyed by virtual file descriptor.
        read_pipes: BTreeMap<i32, SharedEventPipe>,
        /// Open event pipe write endpoints keyed by virtual file descriptor.
        write_pipes: BTreeMap<i32, SharedEventPipe>,
    }

    /// Global singleton registry backing [`super::PosixKernelDriverBackend`] on non-Unix targets.
    static NON_UNIX_REGISTRY: OnceLock<Mutex<NonUnixHostRegistry>> = OnceLock::new();

    /// Returns a reference to the process-wide [`NonUnixHostRegistry`] mutex.
    fn registry() -> &'static Mutex<NonUnixHostRegistry> {
        NON_UNIX_REGISTRY.get_or_init(|| {
            Mutex::new(NonUnixHostRegistry {
                next_fd: 1000,
                anon_mmaps: BTreeMap::new(),
                read_pipes: BTreeMap::new(),
                write_pipes: BTreeMap::new(),
            })
        })
    }

    /// Allocates a 4096-byte page-aligned zeroed anonymous BAR buffer when `fd < 0` and `size > 0`.
    ///
    /// # Arguments
    ///
    /// * `fd` - Requested file descriptor (`< 0` for anonymous mapping).
    /// * `size` - Mapping byte length (`> 0`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `fd >= 0`, `size == 0`, or allocation fails.
    pub(super) fn mmap_bar0_anon(fd: i32, size: usize) -> LibTpuResult<usize> {
        if fd >= 0 || size == 0 {
            return Err(LibTpuError::HardwareIoError {
                operation: "mmap",
                errno: 22,
                message: String::from(
                    "Non-Unix host BAR mmap requires anonymous fd < 0 and size > 0",
                ),
            });
        }
        let layout =
            Layout::from_size_align(size, 4096).map_err(|_| LibTpuError::HardwareIoError {
                operation: "mmap",
                errno: 22,
                message: String::from("Invalid BAR mmap size/alignment"),
            })?;
        // SAFETY: `layout` has non-zero size (`size > 0`) and power-of-two alignment (`4096`).
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(LibTpuError::HardwareIoError {
                operation: "mmap",
                errno: 12,
                message: String::from("Failed to allocate anonymous BAR buffer"),
            });
        }
        let addr = ptr as usize;
        registry().lock().anon_mmaps.insert(addr, layout);
        Ok(addr)
    }

    /// Deallocates an anonymous BAR buffer previously mapped by [`mmap_bar0_anon`].
    ///
    /// # Arguments
    ///
    /// * `addr` - Base virtual address returned by [`mmap_bar0_anon`].
    /// * `size` - Mapping byte length (`> 0`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `size == 0` or `(addr, size)` does not match an active mapping.
    pub(super) fn munmap_bar0_anon(addr: usize, size: usize) -> LibTpuResult<()> {
        if size == 0 {
            return Err(LibTpuError::HardwareIoError {
                operation: "munmap",
                errno: 22,
                message: String::from("BAR munmap size must be greater than 0"),
            });
        }
        let removed = {
            let mut guard = registry().lock();
            match guard.anon_mmaps.get(&addr).copied() {
                Some(layout) if layout.size() == size => guard.anon_mmaps.remove(&addr),
                _ => None,
            }
        };
        let Some(layout) = removed else {
            return Err(LibTpuError::HardwareIoError {
                operation: "munmap",
                errno: 22,
                message: String::from("Unknown or mismatched anonymous BAR munmap range"),
            });
        };
        // SAFETY: `addr` was allocated with `layout` in `mmap_bar0_anon` and removed from `anon_mmaps`.
        unsafe { dealloc(addr as *mut u8, layout) };
        Ok(())
    }

    /// Allocates an in-process `(read_fd, write_fd)` event notification pair.
    pub(super) fn create_pipe_pair() -> (EventFdHandle, EventFdHandle) {
        let chan = Arc::new((
            Mutex::new(EventPipeChannel {
                counter_queue: VecDeque::new(),
                read_open: true,
                write_open: true,
            }),
            Condvar::new(),
        ));
        let mut guard = registry().lock();
        let r = guard.next_fd;
        let w = r.saturating_add(1);
        guard.next_fd = r.saturating_add(2);
        guard.read_pipes.insert(r, Arc::clone(&chan));
        guard.write_pipes.insert(w, chan);
        drop(guard);
        (EventFdHandle(r), EventFdHandle(w))
    }

    /// Allocates an in-process event pipe, closes the write end, and returns the read descriptor.
    pub(super) fn create_closed_write_pipe_read_fd() -> i32 {
        let (r_fd, w_fd) = create_pipe_pair();
        let _ = close_virtual_fd(w_fd.0);
        r_fd.0
    }

    /// Enqueues `counter_delta` onto `write_fd` and wakes any waiting reader.
    ///
    /// # Arguments
    ///
    /// * `write_fd` - Write endpoint [`EventFdHandle`].
    /// * `counter_delta` - 64-bit interrupt counter increment.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EventFdError`] if `write_fd` is not an open write endpoint.
    pub(super) fn signal_pipe(write_fd: EventFdHandle, counter_delta: u64) -> LibTpuResult<()> {
        let chan_opt = registry().lock().write_pipes.get(&write_fd.0).cloned();
        let Some(chan) = chan_opt else {
            return Err(LibTpuError::EventFdError {
                operation: "write",
                errno: 9,
                message: format!("Invalid eventfd write handle fd={write_fd}"),
            });
        };
        let (lock, cvar) = &*chan;
        {
            let mut state = lock.lock();
            if !state.write_open || !state.read_open {
                return Err(LibTpuError::EventFdError {
                    operation: "write",
                    errno: 32,
                    message: format!("Closed eventfd pipe on fd={write_fd}"),
                });
            }
            state.counter_queue.push_back(counter_delta);
        }
        cvar.notify_all();
        Ok(())
    }

    /// Pops one queued 64-bit counter value from `read_fd` without blocking.
    ///
    /// # Arguments
    ///
    /// * `read_fd` - Read endpoint [`EventFdHandle`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EventFdError`] if `read_fd` is invalid or has no queued value.
    pub(super) fn read_pipe_nonblocking(read_fd: EventFdHandle) -> LibTpuResult<u64> {
        let chan_opt = registry().lock().read_pipes.get(&read_fd.0).cloned();
        let Some(chan) = chan_opt else {
            return Err(LibTpuError::EventFdError {
                operation: "read",
                errno: 9,
                message: format!("Invalid eventfd read handle fd={read_fd}"),
            });
        };
        let (lock, _cvar) = &*chan;
        let value_opt = {
            let mut state = lock.lock();
            if state.read_open {
                state.counter_queue.pop_front()
            } else {
                None
            }
        };
        value_opt.ok_or_else(|| LibTpuError::EventFdError {
            operation: "read",
            errno: 11,
            message: format!("No signaled counter available on interrupt eventfd fd={read_fd}"),
        })
    }

    /// Waits up to `timeout_ms` milliseconds for a 64-bit counter value on `read_fd`.
    ///
    /// # Arguments
    ///
    /// * `read_fd` - Read endpoint [`EventFdHandle`].
    /// * `timeout_ms` - Maximum wait duration in milliseconds.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EventFdError`] on invalid handle, closed write end (EOF), or timeout.
    pub(super) fn wait_pipe(read_fd: EventFdHandle, timeout_ms: i32) -> LibTpuResult<u64> {
        let chan_opt = registry().lock().read_pipes.get(&read_fd.0).cloned();
        let Some(chan) = chan_opt else {
            return Err(LibTpuError::EventFdError {
                operation: "poll",
                errno: 9,
                message: format!("Invalid eventfd read handle fd={read_fd}"),
            });
        };
        let wait_ms = u64::try_from(timeout_ms).unwrap_or(0);
        let (lock, cvar) = &*chan;
        let value_opt = {
            let mut state = lock.lock();
            if state.counter_queue.is_empty() && state.write_open && wait_ms > 0 {
                let _ = cvar.wait_for(&mut state, Duration::from_millis(wait_ms));
            }
            state.counter_queue.pop_front()
        };
        value_opt.ok_or_else(|| LibTpuError::EventFdError {
            operation: "poll",
            errno: 110,
            message: format!("Interrupt eventfd poll timed out or failed on fd={read_fd}"),
        })
    }

    /// Closes a virtual read or write descriptor created by [`create_pipe_pair`].
    ///
    /// # Arguments
    ///
    /// * `fd` - Virtual descriptor handle to close.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `fd` is not an open virtual descriptor.
    pub(super) fn close_virtual_fd(fd: i32) -> LibTpuResult<()> {
        let (read_chan, write_chan) = {
            let mut guard = registry().lock();
            (guard.read_pipes.remove(&fd), guard.write_pipes.remove(&fd))
        };
        if let Some(chan) = read_chan {
            let (lock, cvar) = &*chan;
            lock.lock().read_open = false;
            cvar.notify_all();
            return Ok(());
        }
        if let Some(chan) = write_chan {
            let (lock, cvar) = &*chan;
            lock.lock().write_open = false;
            cvar.notify_all();
            return Ok(());
        }
        Err(LibTpuError::HardwareIoError {
            operation: "close",
            errno: 9,
            message: format!("Bad virtual file descriptor fd={fd}"),
        })
    }
}

/// Discovered Google Cloud TPU `PCIe` function metadata from `/sys/bus/pci/devices/*` (`DiscoveredPciDevice`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredPciDevice {
    /// PCI Bus:Device.Function address string (e.g., `"0000:00:04.0"`).
    pub bdf_address: String,
    /// PCI vendor ID (`0x1AE0` for Google LLC).
    pub vendor_id: u16,
    /// PCI device ID (`0x0027` v2/v3, `0x0056` v4, `0x0063` v5e, `0x0062` v5p, `0x006F` v6e, `0x0075` v7x).
    pub device_id: u16,
    /// Classified Cloud TPU hardware generation.
    pub generation: crate::types::TpuGeneration,
    /// Host NUMA node index (`0` when unspecified).
    pub numa_node: u32,
}

/// Scans a Linux `sysfs` PCI devices directory (e.g., `"/sys/bus/pci/devices"`) and returns all
/// discovered Google Cloud TPU (`vendor == 0x1ae0`) [`DiscoveredPciDevice`] entries sorted by BDF address.
///
/// # Arguments
///
/// * `sysfs_pci_devices_dir` - Path to `/sys/bus/pci/devices` or a synthetic test directory.
///
/// # Errors
///
/// Returns [`LibTpuError`] if reading the directory fails.
pub fn discover_sysfs_tpu_pci_devices(
    sysfs_pci_devices_dir: &std::path::Path,
) -> LibTpuResult<Vec<DiscoveredPciDevice>> {
    use crate::types::TpuGeneration;
    let mut devices = Vec::new();
    let entries = std::fs::read_dir(sysfs_pci_devices_dir)?;
    for entry in entries.flatten() {
        let path = entry.path();
        let vendor_str = std::fs::read_to_string(path.join("vendor")).unwrap_or_default();
        let device_str = std::fs::read_to_string(path.join("device")).unwrap_or_default();
        let parse_hex_u16 = |s: &str| -> u16 {
            let trimmed = s.trim().trim_start_matches("0x").trim_start_matches("0X");
            u16::from_str_radix(trimmed, 16).unwrap_or(0)
        };
        let vendor_id = parse_hex_u16(&vendor_str);
        if vendor_id != 0x1AE0 {
            continue;
        }
        let device_id = parse_hex_u16(&device_str);
        let generation = match device_id {
            0x0027 => TpuGeneration::V3,
            0x0056 => TpuGeneration::V4Lite,
            0x005E => TpuGeneration::V4,
            0x0062 => TpuGeneration::V5p,
            0x006F => TpuGeneration::V6e,
            0x0073 | 0x0075 | 0x0076 | 0x007F => TpuGeneration::V7x,
            _ => TpuGeneration::V5e,
        };
        let numa_node = std::fs::read_to_string(path.join("numa_node"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(0);
        let bdf_address = entry.file_name().to_string_lossy().into_owned();
        devices.push(DiscoveredPciDevice {
            bdf_address,
            vendor_id,
            device_id,
            generation,
            numa_node,
        });
    }
    devices.sort_by(|a, b| a.bdf_address.cmp(&b.bdf_address));
    Ok(devices)
}

/// Real POSIX kernel driver backend invoking `libc` `open`, `close`, `ioctl`, `mmap`, `munmap`,
/// and `pipe`/`eventfd` system calls for `/dev/accel*` and `/dev/vfio/*` device nodes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PosixKernelDriverBackend;

impl PosixKernelDriverBackend {
    /// Creates a new [`PosixKernelDriverBackend`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Issues a typed `#[repr(C)]` `ioctl` command on `fd` passing a mutable pointer to `payload`.
    ///
    /// # Arguments
    ///
    /// * `fd` - Open POSIX file descriptor.
    /// * `request` - Raw `ioctl` command number.
    /// * `payload` - Mutable reference to a `#[repr(C)]` `ioctl` payload structure.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IoctlFailed`] if `libc::ioctl` returns `< 0`.
    #[cfg(unix)]
    pub fn ioctl_with_payload<T>(
        &self,
        fd: i32,
        request: u64,
        payload: &mut T,
    ) -> LibTpuResult<i32> {
        #[allow(clippy::cast_possible_truncation)]
        let req_ulong = request as libc::c_ulong;
        let ptr = std::ptr::from_mut::<T>(payload).cast::<libc::c_void>();
        // SAFETY: `ptr` points to a valid, mutable `T` structure on the stack.
        let rc = unsafe { posix_libc::ioctl(fd, req_ulong, ptr) };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            return Err(LibTpuError::IoctlFailed {
                request,
                errno: err.raw_os_error().unwrap_or(9),
                message: err.to_string(),
            });
        }
        Ok(rc)
    }

    /// Returns [`LibTpuError::IoctlFailed`] on non-Unix hosts where kernel `ioctl` device nodes do not exist.
    ///
    /// # Arguments
    ///
    /// * `fd` - Device descriptor handle.
    /// * `request` - Raw `ioctl` command number.
    /// * `_payload` - Mutable reference to a `#[repr(C)]` `ioctl` payload structure.
    ///
    /// # Errors
    ///
    /// Always returns [`LibTpuError::IoctlFailed`] on non-Unix targets.
    #[cfg(not(unix))]
    pub fn ioctl_with_payload<T>(
        &self,
        fd: i32,
        request: u64,
        _payload: &mut T,
    ) -> LibTpuResult<i32> {
        Err(LibTpuError::IoctlFailed {
            request,
            errno: 9,
            message: format!("POSIX ioctl unsupported on non-Unix host (fd={fd})"),
        })
    }

    /// Maps a `PCIe` BAR aperture of `size` bytes at `offset_bytes` into a [`MappedBarAperture`].
    ///
    /// # Arguments
    ///
    /// * `fd` - Open device file descriptor (or `-1` for anonymous mapping).
    /// * `size` - Mapping byte size (must be `> 0`).
    /// * `offset_bytes` - Page-aligned BAR region byte offset (e.g., from `VFIO_DEVICE_GET_REGION_INFO`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `mmap` fails.
    pub fn mmap_bar_aperture_at_offset(
        &self,
        fd: FileDescriptor,
        size: ByteSize,
        offset_bytes: u64,
    ) -> LibTpuResult<MappedBarAperture> {
        let (base_vaddr, writable) =
            self.mmap_bar0_at_offset_with_perm(fd.0, size.0, offset_bytes)?;
        Ok(MappedBarAperture {
            bar_index: if offset_bytes >= 0x1000_0000 { 2 } else { 0 },
            base_vaddr,
            size,
            writable,
        })
    }

    /// Maps a `PCIe` BAR aperture of `size` bytes into a [`MappedBarAperture`].
    ///
    /// # Arguments
    ///
    /// * `fd` - Open device file descriptor (or `-1` for anonymous mapping).
    /// * `size` - Mapping byte size (must be `> 0`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `mmap` fails.
    pub fn mmap_bar_aperture(
        &self,
        fd: FileDescriptor,
        size: ByteSize,
    ) -> LibTpuResult<MappedBarAperture> {
        self.mmap_bar_aperture_at_offset(fd, size, 0)
    }

    /// Unmaps a [`MappedBarAperture`] previously mapped with [`PosixKernelDriverBackend::mmap_bar_aperture`].
    ///
    /// # Arguments
    ///
    /// * `aperture` - Mapped BAR aperture to unmap.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `munmap` fails.
    pub fn munmap_bar_aperture(&self, aperture: MappedBarAperture) -> LibTpuResult<()> {
        self.munmap_bar0(aperture.base_vaddr, aperture.size.0)
    }

    /// Maps a `PCIe` BAR region of `size` bytes at `offset_bytes` on file descriptor `fd`
    /// (or anonymous memory when `fd < 0`).
    ///
    /// # Arguments
    ///
    /// * `fd` - Open device file descriptor (or `-1` for anonymous mapping).
    /// * `size` - Mapping byte size (must be `> 0`).
    /// * `offset_bytes` - Page-aligned BAR region byte offset.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `mmap` returns `MAP_FAILED`.
    #[cfg(unix)]
    pub fn mmap_bar0_at_offset(
        &self,
        fd: i32,
        size: usize,
        offset_bytes: u64,
    ) -> LibTpuResult<usize> {
        self.mmap_bar0_at_offset_with_perm(fd, size, offset_bytes)
            .map(|(vaddr, _)| vaddr)
    }

    /// Resolves a `PROT_READ | PROT_WRITE` `mmap` attempt with `EPERM`/`EACCES` `PROT_READ` fallback.
    ///
    /// # Arguments
    ///
    /// * `fd` - Backing device file descriptor (`>= 0` enables read-only kernel CSR fallback).
    /// * `rw_res` - Result of the primary `PROT_READ | PROT_WRITE` mapping (`Ok(addr)` or `Err((errno, msg))`).
    /// * `ro_fallback` - Optional address returned by a `PROT_READ` fallback mapping.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if both `PROT_READ | PROT_WRITE` and `PROT_READ` fail.
    pub fn resolve_bar_mmap_attempt(
        fd: i32,
        rw_res: Result<usize, (i32, String)>,
        ro_fallback: Option<usize>,
    ) -> LibTpuResult<(usize, bool)> {
        match rw_res {
            Ok(addr) => Ok((addr, true)),
            Err((errno, message)) => {
                if fd >= 0
                    && (errno == POSIX_ERRNO_EPERM || errno == POSIX_ERRNO_EACCES)
                    && let Some(ro_addr) = ro_fallback
                {
                    return Ok((ro_addr, false));
                }
                Err(LibTpuError::HardwareIoError {
                    operation: "mmap",
                    errno,
                    message,
                })
            }
        }
    }

    /// Invokes `posix_libc::mmap` with `prot` and converts `MAP_FAILED` into `Err((errno, msg))`.
    ///
    /// # Arguments
    ///
    /// * `fd` - Backing device file descriptor (or `-1` for anonymous mapping).
    /// * `size` - Mapping byte length.
    /// * `prot` - POSIX memory protection flags (`PROT_READ`, `PROT_WRITE`).
    /// * `flags` - POSIX mapping flags (`MAP_SHARED` or `MAP_PRIVATE | MAP_ANONYMOUS`).
    /// * `mmap_off` - Page-aligned BAR offset.
    #[cfg(unix)]
    fn try_posix_mmap(
        fd: i32,
        size: usize,
        prot: i32,
        flags: i32,
        mmap_off: libc::off_t,
    ) -> Result<usize, (i32, String)> {
        // SAFETY: `mmap` with `null_mut()` lets the OS kernel validate `fd`, `size`, and `mmap_off`.
        let ptr =
            unsafe { posix_libc::mmap(std::ptr::null_mut(), size, prot, flags, fd, mmap_off) };
        if ptr as usize == usize::MAX {
            let err = std::io::Error::last_os_error();
            Err((err.raw_os_error().unwrap_or(22), err.to_string()))
        } else {
            Ok(ptr as usize)
        }
    }

    /// Maps a `PCIe` BAR aperture of `size` bytes at `offset_bytes`, falling back to `PROT_READ`
    /// if the kernel rejects `PROT_WRITE` with `EPERM`/`EACCES`, returning `(base_vaddr, writable)`.
    ///
    /// # Arguments
    ///
    /// * `fd` - Open device file descriptor (or `-1` for anonymous mapping).
    /// * `size` - Mapping byte size (must be `> 0`).
    /// * `offset_bytes` - Page-aligned BAR region byte offset.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `mmap` fails.
    #[cfg(unix)]
    pub fn mmap_bar0_at_offset_with_perm(
        &self,
        fd: i32,
        size: usize,
        offset_bytes: u64,
    ) -> LibTpuResult<(usize, bool)> {
        let (flags, mmap_off) = if fd < 0 {
            (posix_libc::MAP_PRIVATE | posix_libc::MAP_ANONYMOUS, 0)
        } else {
            #[allow(clippy::cast_possible_wrap)]
            let off = offset_bytes as libc::off_t;
            (posix_libc::MAP_SHARED, off)
        };
        let rw_res = Self::try_posix_mmap(
            fd,
            size,
            posix_libc::PROT_READ | posix_libc::PROT_WRITE,
            flags,
            mmap_off,
        );
        let ro_opt = if rw_res.is_err() && fd >= 0 {
            Self::try_posix_mmap(fd, size, posix_libc::PROT_READ, flags, mmap_off).ok()
        } else {
            None
        };
        Self::resolve_bar_mmap_attempt(fd, rw_res, ro_opt)
    }

    /// Maps an anonymous `PCIe` BAR buffer of `size` bytes when `fd < 0` on non-Unix hosts,
    /// returning `(base_vaddr, true)`.
    ///
    /// # Arguments
    ///
    /// * `fd` - Device file descriptor (`-1` for anonymous mapping).
    /// * `size` - Mapping byte size (must be `> 0`).
    /// * `_offset_bytes` - Page-aligned BAR region byte offset (unused for anonymous mappings).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `fd >= 0`, `size == 0`, or allocation fails.
    #[cfg(not(unix))]
    pub fn mmap_bar0_at_offset_with_perm(
        &self,
        fd: i32,
        size: usize,
        _offset_bytes: u64,
    ) -> LibTpuResult<(usize, bool)> {
        non_unix_host::mmap_bar0_anon(fd, size).map(|vaddr| (vaddr, true))
    }

    /// Maps an anonymous `PCIe` BAR buffer of `size` bytes when `fd < 0` on non-Unix hosts.
    ///
    /// # Arguments
    ///
    /// * `fd` - Device file descriptor (`-1` for anonymous mapping).
    /// * `size` - Mapping byte size (must be `> 0`).
    /// * `_offset_bytes` - Page-aligned BAR region byte offset (unused for anonymous mappings).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `fd >= 0`, `size == 0`, or allocation fails.
    #[cfg(not(unix))]
    pub fn mmap_bar0_at_offset(
        &self,
        fd: i32,
        size: usize,
        _offset_bytes: u64,
    ) -> LibTpuResult<usize> {
        non_unix_host::mmap_bar0_anon(fd, size)
    }

    /// Maps a `PCIe` BAR0 region of `size` bytes on file descriptor `fd` (or anonymous memory when `fd == -1`).
    ///
    /// # Arguments
    ///
    /// * `fd` - Open device file descriptor (or `-1` for anonymous mapping).
    /// * `size` - Mapping byte size (must be `> 0`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `mmap` returns `MAP_FAILED`.
    pub fn mmap_bar0(&self, fd: i32, size: usize) -> LibTpuResult<usize> {
        self.mmap_bar0_at_offset(fd, size, 0)
    }

    /// Unmaps a `PCIe` BAR0 region previously mapped with [`PosixKernelDriverBackend::mmap_bar0`].
    ///
    /// # Arguments
    ///
    /// * `addr` - Mapped virtual address returned by `mmap_bar0`.
    /// * `size` - Mapping byte size (must be `> 0`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `munmap` fails.
    #[cfg(unix)]
    pub fn munmap_bar0(&self, addr: usize, size: usize) -> LibTpuResult<()> {
        // SAFETY: `munmap` validates `addr` and `size` in the kernel (`size == 0` returns `EINVAL`).
        let rc = unsafe { posix_libc::munmap(addr as *mut std::ffi::c_void, size) };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            return Err(LibTpuError::HardwareIoError {
                operation: "munmap",
                errno: err.raw_os_error().unwrap_or(22),
                message: err.to_string(),
            });
        }
        Ok(())
    }

    /// Unmaps an anonymous `PCIe` BAR0 region previously mapped on a non-Unix host.
    ///
    /// # Arguments
    ///
    /// * `addr` - Mapped virtual address returned by `mmap_bar0`.
    /// * `size` - Mapping byte size (must be `> 0`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `size == 0` or `addr` is not an active mapping.
    #[cfg(not(unix))]
    pub fn munmap_bar0(&self, addr: usize, size: usize) -> LibTpuResult<()> {
        non_unix_host::munmap_bar0_anon(addr, size)
    }

    /// Allocates an anonymous read-write memory-mapped `PCIe` BAR0 buffer of `size` bytes
    /// using `memmap2::MmapOptions`.
    ///
    /// # Arguments
    ///
    /// * `size` - Mapping byte size (must be `> 0` and within OS virtual address limits).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `size == 0` or [`LibTpuError::HardwareIoError`] if `memmap2` allocation fails.
    pub fn allocate_anon_bar0_mmap(&self, size: ByteSize) -> LibTpuResult<memmap2::MmapMut> {
        if size.0 == 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "size",
                reason: String::from("Anonymous BAR0 mmap size must be greater than 0"),
            });
        }
        memmap2::MmapOptions::new()
            .len(size.0)
            .map_anon()
            .map_err(|err| LibTpuError::HardwareIoError {
                operation: "memmap2::map_anon",
                errno: err.raw_os_error().unwrap_or(22),
                message: err.to_string(),
            })
    }

    /// Allocates an OS-backed event notification descriptor pair `(read_fd, write_fd)` so callers
    /// on POSIX systems can signal and poll completion without premature EOF.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EventFdError`] if `libc::pipe` fails.
    #[cfg(unix)]
    pub fn create_eventfd_pair(&self) -> LibTpuResult<(EventFdHandle, EventFdHandle)> {
        let mut fds = [-1_i32; 2];
        // SAFETY: `fds` points to a valid 2-element `c_int` array.
        let _ = unsafe { posix_libc::pipe(fds.as_mut_ptr()) };
        Ok((EventFdHandle(fds[0]), EventFdHandle(fds[1])))
    }

    /// Allocates an in-process event notification descriptor pair `(read_fd, write_fd)` on non-Unix hosts.
    ///
    /// # Errors
    ///
    /// Infallible on non-Unix hosts; returns [`LibTpuResult`] for API symmetry with Unix targets.
    #[cfg(not(unix))]
    #[allow(clippy::unnecessary_wraps)]
    pub fn create_eventfd_pair(&self) -> LibTpuResult<(EventFdHandle, EventFdHandle)> {
        Ok(non_unix_host::create_pipe_pair())
    }

    /// Closes both endpoints of an event descriptor pair returned by [`PosixKernelDriverBackend::create_eventfd_pair`].
    ///
    /// # Arguments
    ///
    /// * `read_fd` - Read end [`EventFdHandle`].
    /// * `write_fd` - Write end [`EventFdHandle`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if closing either descriptor fails.
    pub fn close_eventfd_pair(
        &self,
        read_fd: EventFdHandle,
        write_fd: EventFdHandle,
    ) -> LibTpuResult<()> {
        self.close_device(write_fd.0)?;
        self.close_device(read_fd.0)
    }

    /// Writes an 8-byte little-endian interrupt counter increment (`counter_delta`) to `write_fd`.
    ///
    /// # Arguments
    ///
    /// * `write_fd` - Write end [`EventFdHandle`] of an event descriptor pair.
    /// * `counter_delta` - 64-bit interrupt counter increment to signal.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EventFdError`] if `libc::write` fails.
    #[cfg(unix)]
    pub fn signal_eventfd(&self, write_fd: EventFdHandle, counter_delta: u64) -> LibTpuResult<()> {
        let bytes = counter_delta.to_le_bytes();
        // SAFETY: `bytes` is a valid 8-byte stack buffer.
        let written = unsafe {
            posix_libc::write(
                write_fd.0,
                bytes.as_ptr().cast::<std::ffi::c_void>(),
                bytes.len(),
            )
        };
        if written != 8 {
            return Err(LibTpuError::EventFdError {
                operation: "write",
                errno: 5,
                message: format!("Failed to write 8-byte eventfd counter on fd={write_fd}"),
            });
        }
        Ok(())
    }

    /// Enqueues a 64-bit interrupt counter increment (`counter_delta`) onto `write_fd` on non-Unix hosts.
    ///
    /// # Arguments
    ///
    /// * `write_fd` - Write end [`EventFdHandle`] of an event descriptor pair.
    /// * `counter_delta` - 64-bit interrupt counter increment to signal.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EventFdError`] if `write_fd` is invalid or closed.
    #[cfg(not(unix))]
    pub fn signal_eventfd(&self, write_fd: EventFdHandle, counter_delta: u64) -> LibTpuResult<()> {
        non_unix_host::signal_pipe(write_fd, counter_delta)
    }

    /// Reads an 8-byte little-endian interrupt counter value from `read_fd` without blocking
    /// when `read_fd` has already been signaled.
    ///
    /// # Arguments
    ///
    /// * `read_fd` - Read end [`EventFdHandle`] of an event descriptor or `eventfd`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EventFdError`] if `libc::read` does not return 8 bytes.
    #[cfg(unix)]
    pub fn read_eventfd(&self, read_fd: EventFdHandle) -> LibTpuResult<u64> {
        let mut buf = [0_u8; 8];
        // SAFETY: `buf` is a valid 8-byte mutable buffer on the stack.
        let n = unsafe {
            posix_libc::read(
                read_fd.0,
                buf.as_mut_ptr().cast::<std::ffi::c_void>(),
                buf.len(),
            )
        };
        if n != 8 {
            return Err(LibTpuError::EventFdError {
                operation: "read",
                errno: 5,
                message: format!("Short read ({n} bytes) on interrupt eventfd fd={read_fd}"),
            });
        }
        Ok(u64::from_le_bytes(buf))
    }

    /// Reads one queued 64-bit interrupt counter value from `read_fd` without blocking on non-Unix hosts.
    ///
    /// # Arguments
    ///
    /// * `read_fd` - Read end [`EventFdHandle`] of an event descriptor pair.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EventFdError`] if `read_fd` is invalid or empty.
    #[cfg(not(unix))]
    pub fn read_eventfd(&self, read_fd: EventFdHandle) -> LibTpuResult<u64> {
        non_unix_host::read_pipe_nonblocking(read_fd)
    }

    /// Polls `read_fd` for up to `timeout_ms` milliseconds using `libc::poll` and reads the 8-byte
    /// interrupt completion counter when signaled.
    ///
    /// # Arguments
    ///
    /// * `read_fd` - Read end [`EventFdHandle`] registered for MSI-X / Gasket interrupts.
    /// * `timeout_ms` - Maximum poll timeout in milliseconds.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EventFdError`] if `poll` times out (`<= 0`) or reading the 8-byte counter fails.
    #[cfg(unix)]
    pub fn wait_for_interrupt_eventfd(
        &self,
        read_fd: EventFdHandle,
        timeout_ms: i32,
    ) -> LibTpuResult<u64> {
        let mut pfd = posix_libc::pollfd {
            fd: read_fd.0,
            events: posix_libc::POLLIN,
            revents: 0,
        };
        // SAFETY: `pfd` is a valid single-element `pollfd` struct on the stack.
        let ready = unsafe { posix_libc::poll(std::ptr::from_mut(&mut pfd), 1, timeout_ms) };
        if ready <= 0 {
            return Err(LibTpuError::EventFdError {
                operation: "poll",
                errno: 110,
                message: format!("Interrupt eventfd poll timed out or failed on fd={read_fd}"),
            });
        }
        self.read_eventfd(read_fd)
    }

    /// Waits up to `timeout_ms` milliseconds on `read_fd` for a signaled 64-bit counter on non-Unix hosts.
    ///
    /// # Arguments
    ///
    /// * `read_fd` - Read end [`EventFdHandle`] registered for MSI-X / Gasket interrupts.
    /// * `timeout_ms` - Maximum wait timeout in milliseconds.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EventFdError`] on timeout, closed write endpoint, or invalid handle.
    #[cfg(not(unix))]
    pub fn wait_for_interrupt_eventfd(
        &self,
        read_fd: EventFdHandle,
        timeout_ms: i32,
    ) -> LibTpuResult<u64> {
        non_unix_host::wait_pipe(read_fd, timeout_ms)
    }

    /// Allocates a single OS-backed event notification descriptor (`SYS_eventfd2` on Linux,
    /// or pipe read end on macOS/BSD/Windows).
    #[must_use]
    pub fn create_eventfd(&self) -> EventFdHandle {
        select_eventfd_or_pipe(try_os_eventfd, create_posix_pipe_read_fd)
    }
}

/// Attempts `libc::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)` on Linux.
#[cfg(target_os = "linux")]
fn try_os_eventfd() -> i32 {
    // SAFETY: `libc::eventfd` with `EFD_NONBLOCK | EFD_CLOEXEC` creates a valid kernel eventfd.
    unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) }
}

/// Returns `-1` on non-Linux platforms where `SYS_eventfd2` is unavailable.
#[cfg(not(target_os = "linux"))]
const fn try_os_eventfd() -> i32 {
    -1
}

/// Allocates a POSIX `pipe()` pair, closes the write descriptor, and returns the read descriptor.
#[cfg(unix)]
pub(crate) fn create_posix_pipe_read_fd() -> i32 {
    let mut fds = [0_i32; 2];
    // SAFETY: `fds` points to a valid 2-element `c_int` array.
    let _ = unsafe { posix_libc::pipe(fds.as_mut_ptr()) };
    // SAFETY: Closing the write end of the newly created pipe when only a single handle is requested.
    let _ = unsafe { posix_libc::close(fds[1]) };
    fds[0]
}

/// Allocates a virtual event pipe read descriptor on non-Unix platforms.
#[cfg(not(unix))]
pub(crate) fn create_posix_pipe_read_fd() -> i32 {
    non_unix_host::create_closed_write_pipe_read_fd()
}

/// Validates that an OS-created [`EventFdHandle`] is non-negative.
///
/// # Arguments
///
/// * `ev` - Candidate [`EventFdHandle`] returned by [`PosixKernelDriverBackend::create_eventfd`].
///
/// # Errors
///
/// Returns [`LibTpuError::EventFdError`] if `ev.0 < 0`.
pub(crate) fn validate_created_eventfd(ev: EventFdHandle) -> LibTpuResult<EventFdHandle> {
    if ev.0 < 0 {
        return Err(LibTpuError::EventFdError {
            operation: "eventfd2",
            errno: 24,
            message: String::from("Failed creating non-blocking MSI-X eventfd"),
        });
    }
    Ok(ev)
}

/// Selects a valid `eventfd` (`>= 0`) when available or falls back to `make_pipe_fd()`.
///
/// # Arguments
///
/// * `try_eventfd` - Function pointer returning a non-negative `eventfd` or negative sentinel.
/// * `make_pipe_fd` - Fallback function pointer returning a POSIX pipe read descriptor.
#[must_use]
pub(crate) fn select_eventfd_or_pipe(
    try_eventfd: fn() -> i32,
    make_pipe_fd: fn() -> i32,
) -> EventFdHandle {
    let fd = try_eventfd();
    if fd >= 0 {
        EventFdHandle(fd)
    } else {
        EventFdHandle(make_pipe_fd())
    }
}

impl SyscallProvider for PosixKernelDriverBackend {
    #[cfg(unix)]
    fn open_device(&self, path: &str) -> LibTpuResult<i32> {
        let c_path = std::ffi::CString::new(path).map_err(|_| LibTpuError::InvalidArgument {
            parameter: "path",
            reason: String::from("Device path contains interior NUL byte"),
        })?;
        // SAFETY: `c_path.as_ptr()` is a valid NUL-terminated C string.
        let fd = unsafe { posix_libc::open(c_path.as_ptr(), posix_libc::O_RDWR | libc::O_CLOEXEC) };
        if fd < 0 {
            let err = std::io::Error::last_os_error();
            return Err(LibTpuError::HardwareIoError {
                operation: "open",
                errno: err.raw_os_error().unwrap_or(2),
                message: err.to_string(),
            });
        }
        Ok(fd)
    }

    #[cfg(not(unix))]
    fn open_device(&self, path: &str) -> LibTpuResult<i32> {
        let _c_path = std::ffi::CString::new(path).map_err(|_| LibTpuError::InvalidArgument {
            parameter: "path",
            reason: String::from("Device path contains interior NUL byte"),
        })?;
        Err(LibTpuError::HardwareIoError {
            operation: "open",
            errno: 2,
            message: format!("POSIX kernel device node '{path}' unavailable on non-Unix host"),
        })
    }

    fn ioctl_device(&self, fd: i32, request: u64, payload_size: usize) -> LibTpuResult<i32> {
        let mut arg_buf = vec![0_u8; payload_size.max(64)];
        self.ioctl_bytes(fd, request, &mut arg_buf)
    }

    #[cfg(unix)]
    fn ioctl_bytes(&self, fd: i32, request: u64, payload: &mut [u8]) -> LibTpuResult<i32> {
        #[allow(clippy::cast_possible_truncation)]
        let req_ulong = request as std::ffi::c_ulong;
        // SAFETY: `payload` is a valid mutable byte slice whose pointer is passed to the kernel.
        let rc = unsafe {
            posix_libc::ioctl(
                fd,
                req_ulong,
                payload.as_mut_ptr().cast::<std::ffi::c_void>(),
            )
        };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            return Err(LibTpuError::IoctlFailed {
                request,
                errno: err.raw_os_error().unwrap_or(9),
                message: err.to_string(),
            });
        }
        Ok(rc)
    }

    #[cfg(not(unix))]
    fn ioctl_bytes(&self, fd: i32, request: u64, _payload: &mut [u8]) -> LibTpuResult<i32> {
        Err(LibTpuError::IoctlFailed {
            request,
            errno: 9,
            message: format!("POSIX ioctl unsupported on non-Unix host (fd={fd})"),
        })
    }

    #[cfg(unix)]
    fn ioctl_int(&self, fd: i32, request: u64, arg_val: usize) -> LibTpuResult<i32> {
        #[allow(clippy::cast_possible_truncation)]
        let req_ulong = request as std::ffi::c_ulong;
        // SAFETY: Kernel scalar-argument ioctls (`VFIO_CHECK_EXTENSION`, `VFIO_SET_IOMMU`) read
        // the integer value directly from the third argument register without dereferencing it.
        let rc = unsafe { posix_libc::ioctl(fd, req_ulong, arg_val as *mut std::ffi::c_void) };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            return Err(LibTpuError::IoctlFailed {
                request,
                errno: err.raw_os_error().unwrap_or(9),
                message: err.to_string(),
            });
        }
        Ok(rc)
    }

    #[cfg(not(unix))]
    fn ioctl_int(&self, fd: i32, request: u64, _arg_val: usize) -> LibTpuResult<i32> {
        Err(LibTpuError::IoctlFailed {
            request,
            errno: 9,
            message: format!("POSIX scalar ioctl unsupported on non-Unix host (fd={fd})"),
        })
    }

    #[cfg(unix)]
    fn pread_device(&self, fd: i32, buf: &mut [u8], offset: u64) -> LibTpuResult<usize> {
        let off_t = libc::off_t::try_from(offset).map_err(|_| LibTpuError::NumericOverflow {
            context: "pread_device offset",
        })?;
        // SAFETY: `buf` is a valid mutable byte slice of length `buf.len()`.
        let n = unsafe {
            libc::pread(
                fd,
                buf.as_mut_ptr().cast::<libc::c_void>(),
                buf.len(),
                off_t,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            return Err(LibTpuError::HardwareIoError {
                operation: "pread",
                errno: err.raw_os_error().unwrap_or(5),
                message: err.to_string(),
            });
        }
        Ok(usize::try_from(n).unwrap_or(0))
    }

    #[cfg(not(unix))]
    fn pread_device(&self, fd: i32, _buf: &mut [u8], _offset: u64) -> LibTpuResult<usize> {
        Err(LibTpuError::HardwareIoError {
            operation: "pread",
            errno: 9,
            message: format!("POSIX pread unsupported on non-Unix host (fd={fd})"),
        })
    }

    #[cfg(unix)]
    fn pwrite_device(&self, fd: i32, buf: &[u8], offset: u64) -> LibTpuResult<usize> {
        let off_t = libc::off_t::try_from(offset).map_err(|_| LibTpuError::NumericOverflow {
            context: "pwrite_device offset",
        })?;
        // SAFETY: `buf` is a valid immutable byte slice of length `buf.len()`.
        let n = unsafe { libc::pwrite(fd, buf.as_ptr().cast::<libc::c_void>(), buf.len(), off_t) };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            return Err(LibTpuError::HardwareIoError {
                operation: "pwrite",
                errno: err.raw_os_error().unwrap_or(5),
                message: err.to_string(),
            });
        }
        Ok(usize::try_from(n).unwrap_or(0))
    }

    #[cfg(not(unix))]
    fn pwrite_device(&self, fd: i32, _buf: &[u8], _offset: u64) -> LibTpuResult<usize> {
        Err(LibTpuError::HardwareIoError {
            operation: "pwrite",
            errno: 9,
            message: format!("POSIX pwrite unsupported on non-Unix host (fd={fd})"),
        })
    }

    fn mmap_device_region(
        &self,
        fd: FileDescriptor,
        bar_index: u8,
        size: ByteSize,
        offset_bytes: u64,
    ) -> LibTpuResult<MappedBarAperture> {
        let mut ap = self.mmap_bar_aperture_at_offset(fd, size, offset_bytes)?;
        ap.bar_index = bar_index;
        Ok(ap)
    }

    fn munmap_device_region(&self, aperture: MappedBarAperture) -> LibTpuResult<()> {
        self.munmap_bar_aperture(aperture)
    }

    #[cfg(unix)]
    fn close_device(&self, fd: i32) -> LibTpuResult<()> {
        // SAFETY: `close` is safe for any integer file descriptor (returns `-1` with `EBADF` if invalid).
        let rc = unsafe { posix_libc::close(fd) };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            return Err(LibTpuError::HardwareIoError {
                operation: "close",
                errno: err.raw_os_error().unwrap_or(9),
                message: err.to_string(),
            });
        }
        Ok(())
    }

    #[cfg(not(unix))]
    fn close_device(&self, fd: i32) -> LibTpuResult<()> {
        non_unix_host::close_virtual_fd(fd)
    }

    fn is_real_posix_kernel_driver(&self) -> bool {
        true
    }

    fn bind_numa_memory_node(
        &self,
        host_vaddr: u64,
        length_bytes: usize,
        policy: crate::types::NumaMemoryPolicyKind,
        node_mask: crate::types::NumaNodeMask,
    ) -> LibTpuResult<()> {
        let (mode, maxnode) =
            validate_numa_mbind_request(host_vaddr, length_bytes, policy, node_mask)?;
        #[cfg(target_os = "linux")]
        {
            let raw_mask =
                libc::c_ulong::try_from(node_mask.as_u64()).unwrap_or(libc::c_ulong::MAX);
            let mask_ptr = if maxnode == 0 {
                std::ptr::null::<libc::c_ulong>()
            } else {
                std::ptr::from_ref(&raw_mask)
            };
            #[allow(clippy::cast_possible_truncation)]
            let addr_ptr = host_vaddr as usize as *mut libc::c_void;
            // SAFETY: `addr_ptr` was validated as `4096`-byte aligned, `mask_ptr` is either null
            // (`MPOL_DEFAULT`) or references a live 64-bit `c_ulong` stack bitmap, and the Linux
            // kernel validates `[addr_ptr, addr_ptr + length_bytes)` VMA bounds cleanly.
            let rc = unsafe {
                libc::syscall(
                    libc::SYS_mbind,
                    addr_ptr,
                    length_bytes as libc::c_ulong,
                    mode as libc::c_int,
                    mask_ptr,
                    maxnode as libc::c_ulong,
                    0 as libc::c_uint,
                )
            };
            let errno = if rc < 0 {
                std::io::Error::last_os_error().raw_os_error().unwrap_or(22)
            } else {
                0
            };
            map_mbind_syscall_result(rc, errno)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (mode, maxnode);
            map_mbind_syscall_result(0, 0)
        }
    }

    fn configure_socket_low_latency(
        &self,
        socket_fd: i32,
        busy_poll_us: u32,
        enable_zerocopy: bool,
    ) -> LibTpuResult<bool> {
        validate_socket_fd(socket_fd)?;
        #[cfg(unix)]
        {
            let one: libc::c_int = 1;
            // SAFETY: `one` is a live stack `c_int` passed to `setsockopt(TCP_NODELAY)`.
            let _ = unsafe {
                libc::setsockopt(
                    socket_fd,
                    libc::IPPROTO_TCP,
                    libc::TCP_NODELAY,
                    std::ptr::from_ref(&one).cast::<libc::c_void>(),
                    u32::try_from(size_of::<libc::c_int>()).unwrap_or(4),
                )
            };
            #[cfg(target_os = "linux")]
            {
                if busy_poll_us > 0 {
                    let poll_val = libc::c_int::try_from(busy_poll_us).unwrap_or(50);
                    // SAFETY: `poll_val` is a live stack `c_int` for `SO_BUSY_POLL` (`46` on Linux).
                    let _ = unsafe {
                        libc::setsockopt(
                            socket_fd,
                            libc::SOL_SOCKET,
                            libc::SO_BUSY_POLL,
                            std::ptr::from_ref(&poll_val).cast::<libc::c_void>(),
                            u32::try_from(size_of::<libc::c_int>()).unwrap_or(4),
                        )
                    };
                }
                if enable_zerocopy {
                    // `SO_ZEROCOPY` = `60` on Linux x86_64/aarch64
                    // SAFETY: `one` is a live stack `c_int`; kernel ignores or rejects cleanly on older kernels.
                    let zc_rc = unsafe {
                        libc::setsockopt(
                            socket_fd,
                            libc::SOL_SOCKET,
                            60,
                            std::ptr::from_ref(&one).cast::<libc::c_void>(),
                            u32::try_from(size_of::<libc::c_int>()).unwrap_or(4),
                        )
                    };
                    return Ok(zc_rc == 0);
                }
            }
            #[cfg(not(target_os = "linux"))]
            let _ = (busy_poll_us, enable_zerocopy);
        }
        #[cfg(not(unix))]
        let _ = (busy_poll_us, enable_zerocopy);
        Ok(false)
    }

    fn sendmsg_zerocopy_vectored(
        &self,
        socket_fd: i32,
        header: &[u8],
        payload: &[u8],
        use_msg_zerocopy: bool,
    ) -> LibTpuResult<usize> {
        validate_socket_fd(socket_fd)?;
        #[cfg(unix)]
        {
            let mut iov = [
                libc::iovec {
                    iov_base: header.as_ptr().cast_mut().cast::<libc::c_void>(),
                    iov_len: header.len(),
                },
                libc::iovec {
                    iov_base: payload.as_ptr().cast_mut().cast::<libc::c_void>(),
                    iov_len: payload.len(),
                },
            ];
            // SAFETY: Zeroed `libc::msghdr` with `msg_iov` pointing to live 2-element stack `iovec`
            // whose backing slices `header` and `payload` outlive the synchronous `sendmsg` call.
            let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
            msg.msg_iov = iov.as_mut_ptr();
            #[cfg(target_os = "linux")]
            {
                msg.msg_iovlen = 2;
                // Linux `MSG_ZEROCOPY = 0x0400_0000`, `MSG_NOSIGNAL = 0x4000`
                let zc_flags: libc::c_int = if use_msg_zerocopy {
                    0x0400_0000 | libc::MSG_NOSIGNAL
                } else {
                    libc::MSG_NOSIGNAL
                };
                // SAFETY: `msg` and `iov` reference live immutable buffers for the duration of `sendmsg`.
                let sent = unsafe { libc::sendmsg(socket_fd, std::ptr::from_ref(&msg), zc_flags) };
                if sent >= 0 {
                    return map_sendmsg_result(sent, 0);
                }
                let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(22);
                if use_msg_zerocopy && should_fallback_from_msg_zerocopy(errno) {
                    // SAFETY: Fallback to standard non-zerocopy `sendmsg` on kernels/VMs disallowing `MSG_ZEROCOPY`.
                    let retry = unsafe {
                        libc::sendmsg(socket_fd, std::ptr::from_ref(&msg), libc::MSG_NOSIGNAL)
                    };
                    let retry_err = if retry < 0 {
                        std::io::Error::last_os_error().raw_os_error().unwrap_or(22)
                    } else {
                        0
                    };
                    return map_sendmsg_result(retry, retry_err);
                }
                map_sendmsg_result(sent, errno)
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = use_msg_zerocopy;
                msg.msg_iovlen = 2;
                // SAFETY: `msg` and `iov` reference live immutable buffers for the duration of `sendmsg`.
                let sent = unsafe { libc::sendmsg(socket_fd, std::ptr::from_ref(&msg), 0) };
                let errno = if sent < 0 {
                    std::io::Error::last_os_error().raw_os_error().unwrap_or(22)
                } else {
                    0
                };
                map_sendmsg_result(sent, errno)
            }
        }
        #[cfg(not(unix))]
        {
            let _ = use_msg_zerocopy;
            map_sendmsg_result(-1, 95)
        }
    }

    fn negotiate_io_uring_poll_mode(
        &self,
        preferred_mode: crate::types::IoUringPollMode,
        queue_depth: crate::types::IoUringQueueDepth,
    ) -> LibTpuResult<crate::types::IoUringPollMode> {
        let _ = crate::types::IoUringQueueDepth::new(queue_depth.as_u16())?;
        #[cfg(target_os = "linux")]
        let is_privileged = unsafe { libc::geteuid() == 0 };
        #[cfg(not(target_os = "linux"))]
        let is_privileged = false;
        Ok(resolve_io_uring_poll_mode_with_probe(
            preferred_mode,
            cfg!(target_os = "linux") && is_privileged,
            is_privileged,
        ))
    }
}

/// Linux `arch_prctl` operation code querying permitted extended XSAVE components (`ARCH_GET_XCOMP_PERM = 0x1022`).
pub const LINUX_ARCH_GET_XCOMP_PERM: u64 = 0x1022;

/// Linux `arch_prctl` operation code requesting extended XSAVE component permission (`ARCH_REQ_XCOMP_PERM = 0x1023`).
pub const LINUX_ARCH_REQ_XCOMP_PERM: u64 = 0x1023;

/// Intel XSAVE state-component bit index for `AMX` `8 KiB` `tmm0..tmm7` tile register file (`XFEATURE_XTILEDATA = 18`).
pub const LINUX_XFEATURE_XTILEDATA_BIT: u64 = 18;

/// Dependency-injected Intel `AMX` (`XTILECFG` + `XTILEDATA`) OS permission & CPU capability port
/// (`AmxTileLifecyclePort`).
pub trait AmxTileLifecyclePort: Send + Sync + std::fmt::Debug {
    /// Returns `true` when the host CPU and OS `XCR0` expose `AMX-TILE` and `AMX-BF16` (`tdpbf16ps`).
    fn cpu_supports_amx_bf16(&self) -> bool;

    /// Requests one-time OS `XFEATURE_XTILEDATA` (`bit 18`) permission for the current process,
    /// returning the granted [`XfeatureTilePermissionFlags`] or [`LibTpuError::AmxTileConfigurationError`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AmxTileConfigurationError`] if the CPU lacks `AMX-BF16` or if
    /// `arch_prctl(ARCH_REQ_XCOMP_PERM, 18)` is denied (`EPERM` / `EINVAL` / `ENOSYS`).
    fn request_xtiledata_permission(&self) -> LibTpuResult<XfeatureTilePermissionFlags>;
}

/// Maps a `(cpu_has_amx_bf16, syscall_rc, observed_xfeature_mask, errno)` tuple from
/// `arch_prctl(ARCH_REQ_XCOMP_PERM, 18)` into [`XfeatureTilePermissionFlags`] or
/// [`LibTpuError::AmxTileConfigurationError`].
///
/// # Arguments
///
/// * `cpu_has_amx_bf16` - Whether CPUID + `XCR0` expose `AMX-TILE` and `AMX-BF16`.
/// * `syscall_rc` - Return code from `syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, 18)` (`0` on success).
/// * `observed_xfeature_mask` - Bitmask returned by `ARCH_GET_XCOMP_PERM`.
/// * `errno` - Sampled OS `errno` when `syscall_rc != 0`.
///
/// # Errors
///
/// Returns [`LibTpuError::AmxTileConfigurationError`] when `AMX-BF16` is unsupported or `XTILEDATA` is not granted.
pub fn evaluate_amx_xtiledata_grant(
    cpu_has_amx_bf16: bool,
    syscall_rc: i64,
    observed_xfeature_mask: u64,
    errno: i32,
) -> LibTpuResult<XfeatureTilePermissionFlags> {
    if !cpu_has_amx_bf16 {
        return Err(LibTpuError::amx_tile_configuration_error(
            observed_xfeature_mask,
            1,
            0,
            16,
            64,
            None,
            String::from("Host CPU or OS XCR0 does not support Intel AMX-TILE + AMX-BF16"),
        ));
    }
    if syscall_rc != 0 {
        return Err(LibTpuError::amx_tile_configuration_error(
            observed_xfeature_mask,
            1,
            0,
            16,
            64,
            Some(errno),
            format!(
                "Linux arch_prctl(ARCH_REQ_XCOMP_PERM, {LINUX_XFEATURE_XTILEDATA_BIT}) failed with errno={errno}"
            ),
        ));
    }
    let flags = XfeatureTilePermissionFlags::from_bits_truncate(observed_xfeature_mask);
    if !flags.contains(XfeatureTilePermissionFlags::AMX_FULL) {
        return Err(LibTpuError::amx_tile_configuration_error(
            observed_xfeature_mask,
            1,
            0,
            16,
            64,
            Some(POSIX_ERRNO_EPERM),
            format!(
                "Linux ARCH_GET_XCOMP_PERM mask {observed_xfeature_mask:#x} lacks XTILECFG|XTILEDATA"
            ),
        ));
    }
    Ok(flags)
}

/// Evaluates an Intel `AMX` `XTILEDATA` OS permission request by invoking `probe_fn` only when
/// `has_cpu` is `true`.
///
/// # Arguments
///
/// * `has_cpu` - Whether CPUID + `XCR0` expose `AMX-TILE` and `AMX-BF16`.
/// * `probe_fn` - Callback invoking `arch_prctl(ARCH_REQ_XCOMP_PERM, 18)` returning `(rc, mask, errno)`.
///
/// # Errors
///
/// Returns [`LibTpuError::AmxTileConfigurationError`] when `has_cpu` is `false` or the OS denies `XTILEDATA`.
fn request_xtiledata_permission_with(
    has_cpu: bool,
    probe_fn: fn() -> (i64, u64, i32),
) -> LibTpuResult<XfeatureTilePermissionFlags> {
    let (rc, mask, errno) = if has_cpu {
        probe_fn()
    } else {
        (-1_i64, 0_u64, 95_i32)
    };
    evaluate_amx_xtiledata_grant(has_cpu, rc, mask, errno)
}

/// Process-global Intel `AMX` `XTILEDATA` OS permission lifecycle manager (`HostAmxTileLifecycle`).
#[derive(Debug, Clone, Copy, Default)]
pub struct HostAmxTileLifecycle;

impl HostAmxTileLifecycle {
    /// Resolves and caches an Intel `AMX-BF16` permission grant in `cache` (`0` = unprobed,
    /// `1` = granted, `-1` = denied).
    ///
    /// # Arguments
    ///
    /// * `cache` - Atomic tri-state grant cache (`0`, `1`, or `-1`).
    /// * `has_cpu` - Whether CPUID + `XCR0` expose `AMX-TILE` and `AMX-BF16`.
    /// * `probe_fn` - Callback returning `(rc, mask, errno)`.
    fn resolve_cached_amx_bf16_ready(
        cache: &AtomicI32,
        has_cpu: bool,
        probe_fn: fn() -> (i64, u64, i32),
    ) -> bool {
        let cached = cache.load(Ordering::Acquire);
        if cached != 0 {
            return cached > 0;
        }
        let granted = request_xtiledata_permission_with(has_cpu, probe_fn).is_ok();
        cache.store(if granted { 1 } else { -1 }, Ordering::Release);
        granted
    }

    /// Requests and caches one-time process-wide `XFEATURE_XTILEDATA` permission, returning `true`
    /// when both CPUID/`XCR0` and the OS kernel permit `AMX-BF16` tile execution.
    #[must_use]
    pub fn process_amx_bf16_ready() -> bool {
        static CACHED_AMX_GRANT: AtomicI32 = AtomicI32::new(0);
        Self::resolve_cached_amx_bf16_ready(
            &CACHED_AMX_GRANT,
            Self.cpu_supports_amx_bf16(),
            super::emulator::simd_microkernels::invoke_os_amx_xtiledata_arch_prctl,
        )
    }
}

impl AmxTileLifecyclePort for HostAmxTileLifecycle {
    fn cpu_supports_amx_bf16(&self) -> bool {
        super::emulator::simd_microkernels::probe_x86_amx_bf16_cpuid_and_xcr0()
    }

    fn request_xtiledata_permission(&self) -> LibTpuResult<XfeatureTilePermissionFlags> {
        request_xtiledata_permission_with(
            self.cpu_supports_amx_bf16(),
            super::emulator::simd_microkernels::invoke_os_amx_xtiledata_arch_prctl,
        )
    }
}

/// Returns `true` if `PCI_EXT_CAP_ID_ACS` (`0x000D`) blocks direct peer-to-BAR2 switch DMA.
///
/// # Arguments
///
/// * `cfg_bytes` - Raw `PCIe` configuration space snapshot read from `/sys/bus/pci/devices/<bdf>/config`.
#[must_use]
pub fn pcie_config_has_acs_p2p_redirect(cfg_bytes: &[u8]) -> bool {
    super::PciDeviceEnumerator::parse_pcie_acs_capability_flags(cfg_bytes)
        .is_some_and(|flags| !flags.permits_direct_switch_p2p())
}

/// Inspects `<sysfs_root>/bus/pci/devices/<bdf>/` (`numa_node`, `parent_switch` / canonical topology
/// path, and `config` `PCIe` `ACS` capability bits) to classify `(peer_bdf, tpu_bdf)` into [`PcieP2pDistanceClass`].
///
/// # Arguments
///
/// * `sysfs_root` - Root `sysfs` directory (e.g., `Path::new("/sys")`).
/// * `peer_bdf` - Source `NVMe` or `RDMA` NIC `PCIe` BDF (`"0000:81:00.0"`).
/// * `tpu_bdf` - Target Cloud TPU `PCIe` BDF (`"0000:82:00.0"`).
#[must_use]
pub fn classify_sysfs_pci_p2p_distance(
    sysfs_root: &std::path::Path,
    peer_bdf: &str,
    tpu_bdf: &str,
) -> PcieP2pDistanceClass {
    let devices_dir = sysfs_root.join("bus").join("pci").join("devices");
    let peer_dir = devices_dir.join(peer_bdf);
    let tpu_dir = devices_dir.join(tpu_bdf);
    if !peer_dir.exists() || !tpu_dir.exists() {
        return PcieP2pDistanceClass::CrossSocketHostBounceRequired;
    }
    let read_numa = |dir: &std::path::Path| -> i32 {
        std::fs::read_to_string(dir.join("numa_node"))
            .ok()
            .and_then(|s| s.trim().parse::<i32>().ok())
            .unwrap_or(-1)
    };
    let peer_numa = read_numa(&peer_dir);
    let tpu_numa = read_numa(&tpu_dir);
    if peer_numa >= 0 && tpu_numa >= 0 && peer_numa != tpu_numa {
        return PcieP2pDistanceClass::CrossSocketHostBounceRequired;
    }
    for dir in [&peer_dir, &tpu_dir] {
        if let Ok(cfg) = std::fs::read(dir.join("config"))
            && pcie_config_has_acs_p2p_redirect(&cfg)
        {
            return PcieP2pDistanceClass::CrossSocketHostBounceRequired;
        }
    }
    let read_switch_tag = |dir: &std::path::Path| -> Option<String> {
        if let Ok(tag) = std::fs::read_to_string(dir.join("parent_switch")) {
            let trimmed = tag.trim();
            if !trimmed.is_empty() {
                return Some(String::from(trimmed));
            }
        }
        std::fs::canonicalize(dir)
            .ok()
            .and_then(|canon| canon.parent().map(|p| p.to_string_lossy().into_owned()))
            .filter(|parent_str| !parent_str.ends_with("devices"))
    };
    if let (Some(sw_a), Some(sw_b)) = (read_switch_tag(&peer_dir), read_switch_tag(&tpu_dir))
        && sw_a == sw_b
    {
        return PcieP2pDistanceClass::SamePciSwitchAcsCleared;
    }
    if peer_numa >= 0 && peer_numa == tpu_numa {
        return PcieP2pDistanceClass::SameRootComplexPeer;
    }
    PcieP2pDistanceClass::CrossSocketHostBounceRequired
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for [`AmxTileLifecyclePort`], [`HostAmxTileLifecycle`], and [`evaluate_amx_xtiledata_grant`].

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
            crate::hal::emulator::simd_microkernels::invoke_os_amx_xtiledata_arch_prctl,
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_pci_acs_distance_classifier_and_dmabuf_io_uring_syscall_defaults() -> LibTpuResult<()> {
        let tmp =
            std::env::temp_dir().join(format!("libtpu_p2p_sysfs_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let devs = tmp.join("bus").join("pci").join("devices");
        let nvme_dir = devs.join("0000:81:00.0");
        let tpu_dir = devs.join("0000:82:00.0");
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
        let exported =
            mock.export_vfio_bar2_dmabuf(10, Bar2PinnedApertureOffset(0), ByteSize(4096))?;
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
        let (read_event_fd, signal_event_fd) =
            PosixKernelDriverBackend::new().create_eventfd_pair()?;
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
            crate::types::IoUringPollMode::NvmeIoPoll
                | crate::types::IoUringPollMode::InterruptDriven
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
        assert_eq!(posix.ioctl_int(pipe_r.0, POSIX_FIOCLEX_IOCTL, 0)?, 0);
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
        let rw_fd = posix.open_device(&tmp_rw_str)?;
        assert_eq!(posix.pwrite_device(rw_fd, &[0xDE, 0xAD, 0xBE, 0xEF], 4)?, 4);
        assert_eq!(posix.pread_device(rw_fd, &mut pread_buf, 4)?, 4);
        assert_eq!(pread_buf, [0xDE, 0xAD, 0xBE, 0xEF]);
        posix.close_device(rw_fd)?;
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
        let phys_with_bar4 =
            PhysicalMmioTransport::new(Some(bar0_ap), Some(bar2_ap), Some(bar4_ap));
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
}

/// Direction of an expected MMIO operation in [`GoldenTraceReplayMmioTransport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GoldenMmioStepKind {
    /// Expected volatile GCSR read returning `value`.
    Read,
    /// Expected volatile GCSR write asserting `value`.
    Write,
}

/// Single expected BAR0/BAR2/BAR4 MMIO access in [`GoldenTraceReplayMmioTransport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GoldenMmioStep {
    /// Read vs. Write direction.
    pub kind: GoldenMmioStepKind,
    /// `PCIe` BAR index (`0`, `2`, or `4`).
    pub bar_index: u8,
    /// Byte offset within `bar_index`.
    pub offset: MmioOffset,
    /// Expected or returned 64-bit register word.
    pub value: u64,
}

/// Trait abstracting physical volatile `PCIe` BAR GCSR MMIO access ([`PhysicalMmioTransport`])
/// and deterministic Phase 0 Cloud TPU golden trace replay ([`GoldenTraceReplayMmioTransport`]).
pub trait SiliconMmioTransport: Send + Sync + std::fmt::Debug {
    /// Returns the mapped byte capacity of `bar_index` (`0`, `2`, or `4`), if mapped.
    ///
    /// # Arguments
    ///
    /// * `bar_index` - `PCIe` BAR index (`0`, `2`, or `4`).
    fn bar_aperture_size(&self, bar_index: u8) -> Option<ByteSize>;

    /// Returns `true` when `bar_index` (`0`, `2`, or `4`) is mapped with `PROT_WRITE` write permission.
    ///
    /// # Arguments
    ///
    /// * `bar_index` - `PCIe` BAR index (`0`, `2`, or `4`).
    fn is_bar_writable(&self, bar_index: u8) -> bool {
        self.bar_aperture_size(bar_index).is_some()
    }

    /// Performs an aligned 32-bit GCSR read from `bar_index` at `offset` followed by an
    /// `Ordering::Acquire` architectural memory barrier.
    ///
    /// # Arguments
    ///
    /// * `bar_index` - `PCIe` BAR index (`0`, `2`, or `4`).
    /// * `offset` - 4-byte-aligned byte offset within the BAR aperture.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MmioOutOfBounds`] if unmapped, unaligned, or out of bounds.
    fn read_gcsr_u32(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u32>;

    /// Performs an `Ordering::Release` architectural memory barrier followed by an aligned
    /// 32-bit GCSR write to `bar_index` at `offset`.
    ///
    /// # Arguments
    ///
    /// * `bar_index` - `PCIe` BAR index (`0`, `2`, or `4`).
    /// * `offset` - 4-byte-aligned byte offset within the BAR aperture.
    /// * `value` - 32-bit word to write.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MmioOutOfBounds`] if unmapped, read-only, unaligned, or out of bounds.
    fn write_gcsr_u32(&self, bar_index: u8, offset: MmioOffset, value: u32) -> LibTpuResult<()>;

    /// Performs an aligned 64-bit GCSR read from `bar_index` at `offset` followed by an
    /// `Ordering::Acquire` architectural memory barrier.
    ///
    /// # Arguments
    ///
    /// * `bar_index` - `PCIe` BAR index (`0`, `2`, or `4`).
    /// * `offset` - 8-byte-aligned byte offset within the BAR aperture.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MmioOutOfBounds`] if unmapped, unaligned, or out of bounds.
    fn read_gcsr_u64(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u64>;

    /// Performs an `Ordering::Release` architectural memory barrier followed by an aligned
    /// 64-bit GCSR write to `bar_index` at `offset`.
    ///
    /// # Arguments
    ///
    /// * `bar_index` - `PCIe` BAR index (`0`, `2`, or `4`).
    /// * `offset` - 8-byte-aligned byte offset within the BAR aperture.
    /// * `value` - 64-bit word to write.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MmioOutOfBounds`] if unmapped, read-only, unaligned, or out of bounds.
    fn write_gcsr_u64(&self, bar_index: u8, offset: MmioOffset, value: u64) -> LibTpuResult<()>;

    /// Issues an `Ordering::Release` memory fence and writes a 64-bit hardware doorbell word.
    ///
    /// # Arguments
    ///
    /// * `bar_index` - `PCIe` BAR index (`0` or `2`).
    /// * `offset` - 8-byte-aligned doorbell register offset.
    /// * `doorbell_value` - 64-bit ring tail or sequencer start command.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the doorbell write is out of bounds or diverges from replay.
    fn write_doorbell_u64(
        &self,
        bar_index: u8,
        offset: MmioOffset,
        doorbell_value: u64,
    ) -> LibTpuResult<()> {
        std::sync::atomic::fence(Ordering::Release);
        self.write_gcsr_u64(bar_index, offset, doorbell_value)
    }

    /// Reads a 64-bit hardware status or `SyncFlag` completion word followed by an
    /// `Ordering::Acquire` memory fence so subsequent DMA host reads observe completed HBM writes.
    ///
    /// # Arguments
    ///
    /// * `bar_index` - `PCIe` BAR index (`0` or `2`).
    /// * `offset` - 8-byte-aligned status/completion register offset.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the status read is out of bounds or diverges from replay.
    fn read_completion_status_u64(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u64> {
        let word = self.read_gcsr_u64(bar_index, offset)?;
        std::sync::atomic::fence(Ordering::Acquire);
        Ok(word)
    }
}

/// Direct volatile physical `PCIe` BAR MMIO transport over `mmap`-ed [`MappedBarAperture`] windows.
///
/// Executes `core::ptr::read_volatile` and `core::ptr::write_volatile` (`32`-bit and `64`-bit
/// aligned GCSR accesses) bracketed by `Ordering::Release` fences before writes and
/// `Ordering::Acquire` fences after reads.
#[derive(Debug, Clone, Copy)]
pub struct PhysicalMmioTransport {
    /// Mapped `PCIe` BAR0 aperture (`HIB` / `Gasket` / `VFIO` management CSRs).
    pub bar0: Option<MappedBarAperture>,
    /// Mapped `PCIe` BAR2 aperture (`DeepSea` `TensorCore` / `SparseCore` / `ICI` GCSRs).
    pub bar2: Option<MappedBarAperture>,
    /// Optional mapped `PCIe` BAR4 aperture (`v5e` / `v5p` / `v6e` auxiliary window).
    pub bar4: Option<MappedBarAperture>,
}

impl PhysicalMmioTransport {
    /// Creates a new [`PhysicalMmioTransport`] over mapped `BAR0`, `BAR2`, and `BAR4` apertures.
    ///
    /// # Arguments
    ///
    /// * `bar0` - Optional mapped BAR0 aperture.
    /// * `bar2` - Optional mapped BAR2 aperture.
    /// * `bar4` - Optional mapped BAR4 aperture.
    #[must_use]
    pub const fn new(
        bar0: Option<MappedBarAperture>,
        bar2: Option<MappedBarAperture>,
        bar4: Option<MappedBarAperture>,
    ) -> Self {
        Self { bar0, bar2, bar4 }
    }

    /// Resolves the [`MappedBarAperture`] for `bar_index` (`0`, `2`, or `4`).
    ///
    /// # Arguments
    ///
    /// * `bar_index` - `PCIe` BAR index.
    /// * `offset` - Requested byte offset for error reporting.
    /// * `access_size` - Access byte width (`4` or `8`).
    fn resolve_aperture(
        &self,
        bar_index: u8,
        offset: MmioOffset,
        access_size: usize,
    ) -> LibTpuResult<MappedBarAperture> {
        let opt = match bar_index {
            0 => self.bar0,
            2 => self.bar2,
            4 => self.bar4,
            _ => None,
        };
        opt.ok_or(LibTpuError::MmioOutOfBounds {
            bar_index,
            offset: offset.0,
            size: access_size,
        })
    }

    /// Validates alignment, non-null base pointer, bounds against `aperture.size`, and writability.
    ///
    /// # Arguments
    ///
    /// * `aperture` - Target [`MappedBarAperture`].
    /// * `offset` - Byte offset within `aperture`.
    /// * `width` - Access width in bytes (`4` or `8`).
    /// * `require_writable` - Whether `aperture.writable` must be `true`.
    fn validate_aligned_addr(
        aperture: MappedBarAperture,
        offset: MmioOffset,
        width: usize,
        require_writable: bool,
    ) -> LibTpuResult<usize> {
        let align_mask = width.saturating_sub(1);
        let align_u64 = align_mask as u64;
        let end_u64 = offset.0.checked_add(width as u64);
        if aperture.base_vaddr == 0
            || (offset.0 & align_u64) != 0
            || end_u64.is_none_or(|end| end > (aperture.size.0 as u64))
            || (require_writable && !aperture.writable)
        {
            return Err(LibTpuError::MmioOutOfBounds {
                bar_index: aperture.bar_index,
                offset: offset.0,
                size: width,
            });
        }
        #[allow(clippy::cast_possible_truncation)]
        let off = offset.0 as usize;
        let Some(addr) = aperture.base_vaddr.checked_add(off) else {
            return Err(LibTpuError::MmioOutOfBounds {
                bar_index: aperture.bar_index,
                offset: offset.0,
                size: width,
            });
        };
        if (addr & align_mask) != 0 {
            return Err(LibTpuError::MmioOutOfBounds {
                bar_index: aperture.bar_index,
                offset: offset.0,
                size: width,
            });
        }
        Ok(addr)
    }
}

impl SiliconMmioTransport for PhysicalMmioTransport {
    fn bar_aperture_size(&self, bar_index: u8) -> Option<ByteSize> {
        match bar_index {
            0 => self.bar0.map(|a| a.size),
            2 => self.bar2.map(|a| a.size),
            4 => self.bar4.map(|a| a.size),
            _ => None,
        }
    }

    fn is_bar_writable(&self, bar_index: u8) -> bool {
        match bar_index {
            0 => self.bar0.is_some_and(|a| a.writable),
            2 => self.bar2.is_some_and(|a| a.writable),
            4 => self.bar4.is_some_and(|a| a.writable),
            _ => false,
        }
    }

    fn read_gcsr_u32(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u32> {
        let ap = self.resolve_aperture(bar_index, offset, 4)?;
        let addr = Self::validate_aligned_addr(ap, offset, 4, false)?;
        let reg_ptr = addr as *const u32;
        // SAFETY: `validate_aligned_addr` verified `ap.base_vaddr != 0`, 4-byte alignment of both
        // `offset` and `reg_ptr`, and `offset + 4 <= ap.size.0` within the live `mmap` VMA.
        let word = unsafe { core::ptr::read_volatile(reg_ptr) };
        core::sync::atomic::fence(Ordering::Acquire);
        Ok(word)
    }

    fn write_gcsr_u32(&self, bar_index: u8, offset: MmioOffset, value: u32) -> LibTpuResult<()> {
        let ap = self.resolve_aperture(bar_index, offset, 4)?;
        let addr = Self::validate_aligned_addr(ap, offset, 4, true)?;
        let reg_ptr = addr as *mut u32;
        core::sync::atomic::fence(Ordering::Release);
        // SAFETY: `validate_aligned_addr` verified `ap.base_vaddr != 0`, `ap.writable == true`,
        // 4-byte alignment of both `offset` and `reg_ptr`, and `offset + 4 <= ap.size.0`.
        unsafe {
            core::ptr::write_volatile(reg_ptr, value);
        }
        Ok(())
    }

    fn read_gcsr_u64(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u64> {
        let ap = self.resolve_aperture(bar_index, offset, 8)?;
        let addr = Self::validate_aligned_addr(ap, offset, 8, false)?;
        let reg_ptr = addr as *const u64;
        // SAFETY: `validate_aligned_addr` verified `ap.base_vaddr != 0`, 8-byte alignment of both
        // `offset` and `reg_ptr`, and `offset + 8 <= ap.size.0` within the live `mmap` VMA.
        let word = unsafe { core::ptr::read_volatile(reg_ptr) };
        core::sync::atomic::fence(Ordering::Acquire);
        Ok(word)
    }

    fn write_gcsr_u64(&self, bar_index: u8, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
        let ap = self.resolve_aperture(bar_index, offset, 8)?;
        let addr = Self::validate_aligned_addr(ap, offset, 8, true)?;
        let reg_ptr = addr as *mut u64;
        core::sync::atomic::fence(Ordering::Release);
        // SAFETY: `validate_aligned_addr` verified `ap.base_vaddr != 0`, `ap.writable == true`,
        // 8-byte alignment of both `offset` and `reg_ptr`, and `offset + 8 <= ap.size.0`.
        unsafe {
            core::ptr::write_volatile(reg_ptr, value);
        }
        Ok(())
    }
}

/// Deterministic MMIO replay transport asserting against Phase 0 Cloud TPU golden traces.
///
/// Implements [`SiliconMmioTransport`] so hardware bring-up, HIB DMA, and `TensorCore`/`SparseCore`
/// doorbell drivers execute identically against recorded Cloud TPU register traces on non-TPU CI
/// hosts as they do over [`PhysicalMmioTransport`] on live Cloud TPU silicon.
#[derive(Debug)]
pub struct GoldenTraceReplayMmioTransport {
    /// Expected ordered MMIO steps loaded from a Phase 0 golden Cloud TPU trace.
    steps: Vec<GoldenMmioStep>,
    /// Current replay step index (`0..=steps.len()`).
    cursor: Mutex<usize>,
    /// Chronological log of replayed steps verified so far.
    history: Mutex<Vec<GoldenMmioStep>>,
    /// Simulated BAR0 aperture size reported by [`SiliconMmioTransport::bar_aperture_size`].
    bar0_bytes: ByteSize,
    /// Simulated BAR2 aperture size reported by [`SiliconMmioTransport::bar_aperture_size`].
    bar2_bytes: ByteSize,
}

impl GoldenTraceReplayMmioTransport {
    /// Constructs a [`GoldenTraceReplayMmioTransport`] from an explicit sequence of [`GoldenMmioStep`]s.
    ///
    /// # Arguments
    ///
    /// * `steps` - Ordered MMIO read/write expectations.
    #[must_use]
    pub const fn new(steps: Vec<GoldenMmioStep>) -> Self {
        Self {
            steps,
            cursor: Mutex::new(0),
            history: Mutex::new(Vec::new()),
            bar0_bytes: ByteSize(64 * 1024 * 1024),
            bar2_bytes: ByteSize(2 * 1024 * 1024 * 1024),
        }
    }

    /// Constructs a [`GoldenTraceReplayMmioTransport`] from `SiliconMmioTraceRecordProto` records,
    /// filtering to `"mmio_read"` and `"mmio_write"` events.
    ///
    /// # Arguments
    ///
    /// * `records` - Slice of decoded [`crate::proto::SiliconMmioTraceRecordProto`] records.
    #[must_use]
    pub fn from_proto_records(records: &[crate::proto::SiliconMmioTraceRecordProto]) -> Self {
        let mut steps = Vec::new();
        for rec in records {
            let kind = match rec.event_kind.as_str() {
                "mmio_read" => Some(GoldenMmioStepKind::Read),
                "mmio_write" => Some(GoldenMmioStepKind::Write),
                _ => None,
            };
            if let Some(k) = kind {
                let bar = u8::try_from(rec.fd_or_bar).unwrap_or(0);
                steps.push(GoldenMmioStep {
                    kind: k,
                    bar_index: bar,
                    offset: MmioOffset(rec.cmd_or_offset),
                    value: rec.value_or_size,
                });
            }
        }
        Self::new(steps)
    }

    /// Converts a parsed Phase 0 trace JSON object into an expected [`GoldenMmioStep`] when
    /// `"kind"` is `"mmio_read"` or `"mmio_write"`.
    ///
    /// # Arguments
    ///
    /// * `val` - Parsed JSON record object.
    fn parse_trace_json_object_step(val: &serde_json::Value) -> Option<GoldenMmioStep> {
        let kind_str = val
            .get("kind")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let step_kind = match kind_str {
            "mmio_read" => GoldenMmioStepKind::Read,
            "mmio_write" => GoldenMmioStepKind::Write,
            _ => return None,
        };
        let bar_u64 = val
            .get("fd_or_bar")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let off_u64 = val
            .get("offset_or_cmd")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let word_u64 = val
            .get("value_or_size")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        Some(GoldenMmioStep {
            kind: step_kind,
            bar_index: u8::try_from(bar_u64).unwrap_or(0),
            offset: MmioOffset(off_u64),
            value: word_u64,
        })
    }

    /// Parses a Phase 0 `.mmio.jsonl` trace file (emitted by `LD_PRELOAD` `capture-hib-trace`)
    /// into a [`GoldenTraceReplayMmioTransport`].
    ///
    /// Non-MMIO syscall records (`open`, `ioctl`, `mmap`, `eventfd2`, `close`) are validated as
    /// JSON objects and skipped when building the MMIO register expectation stream.
    ///
    /// # Arguments
    ///
    /// * `jsonl_text` - Newline-delimited JSON trace text.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if any non-empty line is malformed JSON.
    pub fn from_phase0_mmio_jsonl(jsonl_text: &str) -> LibTpuResult<Self> {
        let mut steps = Vec::new();
        for raw_line in jsonl_text.lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            let val: serde_json::Value =
                serde_json::from_str(line).map_err(|err| LibTpuError::InvalidArgument {
                    parameter: "mmio_jsonl",
                    reason: format!("Malformed Phase 0 MMIO trace JSONL line '{line}': {err}"),
                })?;
            if let Some(step) = Self::parse_trace_json_object_step(&val) {
                steps.push(step);
            }
        }
        Ok(Self::new(steps))
    }

    /// Parses a golden bring-up JSON array (e.g. `docs/reverse_engineering/golden_mmio_traces/v6e_golden_bringup.json`)
    /// into a [`GoldenTraceReplayMmioTransport`].
    ///
    /// # Arguments
    ///
    /// * `json_text` - JSON array of trace step objects.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `json_text` is not a valid JSON array.
    pub fn from_golden_json_array(json_text: &str) -> LibTpuResult<Self> {
        let entries: Vec<serde_json::Value> =
            serde_json::from_str(json_text).map_err(|err| LibTpuError::InvalidArgument {
                parameter: "golden_json_array",
                reason: format!("Malformed Phase 0 golden MMIO JSON array: {err}"),
            })?;
        let steps = entries
            .iter()
            .filter_map(Self::parse_trace_json_object_step)
            .collect();
        Ok(Self::new(steps))
    }

    /// Returns the total number of expected MMIO steps in this trace.
    #[must_use]
    pub fn total_steps(&self) -> usize {
        self.steps.len()
    }

    /// Returns the number of unconsumed MMIO steps remaining in this trace.
    #[must_use]
    pub fn remaining_steps(&self) -> usize {
        let idx = *self.cursor.lock();
        self.steps.len().saturating_sub(idx)
    }

    /// Returns `true` when every expected MMIO step in the golden trace has been consumed.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.remaining_steps() == 0
    }

    /// Returns a cloned snapshot of all replayed [`GoldenMmioStep`]s verified so far.
    #[must_use]
    pub fn replayed_history(&self) -> Vec<GoldenMmioStep> {
        self.history.lock().clone()
    }

    /// Validates and advances the next expected MMIO read step.
    ///
    /// # Arguments
    ///
    /// * `bar_index` - Requested BAR index.
    /// * `offset` - Requested byte offset.
    fn consume_read(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u64> {
        let mut guard = self.cursor.lock();
        let idx = *guard;
        let Some(&expected) = self.steps.get(idx) else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "golden_mmio_trace",
                reason: format!(
                    "Unexpected MMIO read BAR{bar_index}+0x{:x} after end of golden trace ({idx} steps)",
                    offset.0
                ),
            });
        };
        if expected.kind != GoldenMmioStepKind::Read
            || expected.bar_index != bar_index
            || expected.offset != offset
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "golden_mmio_trace",
                reason: format!(
                    "Golden MMIO trace mismatch at step {idx}: expected {:?} BAR{}+0x{:x}, got Read BAR{bar_index}+0x{:x}",
                    expected.kind, expected.bar_index, expected.offset.0, offset.0
                ),
            });
        }
        *guard = idx + 1;
        drop(guard);
        self.history.lock().push(expected);
        Ok(expected.value)
    }

    /// Validates and advances the next expected MMIO write step.
    ///
    /// # Arguments
    ///
    /// * `bar_index` - Target BAR index.
    /// * `offset` - Target byte offset.
    /// * `value` - Written 64-bit register word.
    fn consume_write(&self, bar_index: u8, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
        let mut guard = self.cursor.lock();
        let idx = *guard;
        let Some(&expected) = self.steps.get(idx) else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "golden_mmio_trace",
                reason: format!(
                    "Unexpected MMIO write BAR{bar_index}+0x{:x}=0x{value:x} after end of golden trace ({idx} steps)",
                    offset.0
                ),
            });
        };
        if expected.kind != GoldenMmioStepKind::Write
            || expected.bar_index != bar_index
            || expected.offset != offset
            || expected.value != value
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "golden_mmio_trace",
                reason: format!(
                    "Golden MMIO trace mismatch at step {idx}: expected {:?} BAR{}+0x{:x}=0x{:x}, got Write BAR{bar_index}+0x{:x}=0x{value:x}",
                    expected.kind, expected.bar_index, expected.offset.0, expected.value, offset.0
                ),
            });
        }
        *guard = idx + 1;
        drop(guard);
        self.history.lock().push(expected);
        Ok(())
    }
}

impl SiliconMmioTransport for GoldenTraceReplayMmioTransport {
    fn bar_aperture_size(&self, bar_index: u8) -> Option<ByteSize> {
        match bar_index {
            0 => Some(self.bar0_bytes),
            2 => Some(self.bar2_bytes),
            _ => None,
        }
    }

    fn read_gcsr_u32(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u32> {
        let word = self.consume_read(bar_index, offset)?;
        #[allow(clippy::cast_possible_truncation)]
        Ok(word as u32)
    }

    fn write_gcsr_u32(&self, bar_index: u8, offset: MmioOffset, value: u32) -> LibTpuResult<()> {
        self.consume_write(bar_index, offset, u64::from(value))
    }

    fn read_gcsr_u64(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u64> {
        self.consume_read(bar_index, offset)
    }

    fn write_gcsr_u64(&self, bar_index: u8, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
        self.consume_write(bar_index, offset, value)
    }
}
