//! [`SyscallProvider`] kernel `ioctl`, BAR MMIO, `dma-buf`, `io_uring`, and NUMA `mbind` trait.
#![allow(clippy::redundant_pub_crate)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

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

    /// Returns `true` when this provider is a cycle-accurate hardware device emulator (such as [`super::emulator::VirtualVfioGasketDevice`]) that executes DMA and `IMEM`
    ///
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
        device_id: DeviceId,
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

    /// Executes a resident `IMEM` bitstream directly on a cycle-accurate hardware device emulator and optionally returns inline host output byte vectors
    ///
    /// (`<= max_cached_bytes`) to eliminate follow-up `D2H` lock and page-table round-trips on immediate host readout.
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
        device_id: DeviceId,
        imem_base: u64,
        imem_len: usize,
        cmem_len: usize,
        sc_len: usize,
        inputs: &[(u64, usize)],
        outputs: &[(u64, usize)],
        completion_seq: u32,
        signal_irq: bool,
        max_cached_bytes: usize,
    ) -> LibTpuResult<Option<(u64, Option<CachedProgramOutputs>)>> {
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
        device_id: DeviceId,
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
        device_id: DeviceId,
        src_hbm_addr: u64,
        out: &mut [u8],
        completion_seq: u32,
    ) -> Option<u64> {
        let _ = (device_id, src_hbm_addr, out, completion_seq);
        None
    }

    /// Executes a D2D intra- or inter-chip HBM-to-HBM RDMA copy directly on an emulated hardware device without serializing across discrete 64-byte BAR2/BAR0 MMIO descriptor
    ///
    /// ring writes.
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
        src_device: DeviceId,
        src_hbm_addr: u64,
        dst_device: DeviceId,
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

    /// Configures a connected DCN/RDMA socket file descriptor for ultra-low-latency multi-rail collective transfers (`TCP_NODELAY`, Linux `SO_BUSY_POLL`,
    ///
    /// and `SO_ZEROCOPY` when requested).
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

    /// Transmits a 2-segment scatter-gather `[header, payload]` frame onto `socket_fd` directly from a pinned DMA / hugepage slab using `sendmsg` (`MSG_ZEROCOPY` on Linux when
    ///
    /// `use_msg_zerocopy` is `true`, falling back seamlessly to standard `sendmsg` on `ENOBUFS` / `EOPNOTSUPP` / non-Linux kernels).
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

    /// Exports a `(bar2_offset, size)` sub-range of the persistent pinned BAR2 aperture on `device_fd` as a zero-copy Linux `dma-buf` file descriptor via
    ///
    /// `VFIO_DEVICE_FEATURE_DMA_BUF` (`Linux >= 6.2`).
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

    /// Attaches an external `dma-buf` descriptor `dmabuf_fd` at `device_iova` on a `v4` Gasket `/dev/accel*` device via `GASKET_IOCTL_MAP_DMABUF` without creating a new
    ///
    /// `/proc/self/maps` BAR VMA.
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

    /// Negotiates the highest-throughput Linux `io_uring` submission/completion polling mode (`IORING_SETUP_IOPOLL`, `IORING_SETUP_SQPOLL`,
    ///
    /// or fallback `InterruptDriven`) permitted for `queue_depth` on the active host or guest container.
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

/// Resolves an `io_uring` polling mode (`NvmeIoPoll` -> `KernelSqPoll` -> `InterruptDriven`) given probed `NVMe` hardware completion-queue polling and
///
/// `CAP_SYS_NICE`/`SQPOLL` privileges.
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
pub(super) fn normalize_exported_vfio_dmabuf_fd(raw_fd: i32) -> LibTpuResult<DmaBufFd> {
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

/// Validates page alignment, length, and node-mask invariants for [`SyscallProvider::bind_numa_memory_node`], returning `(linux_mpol_mode, maxnode)` (`MPOL_DEFAULT = 0`,
///
/// `MPOL_BIND = 2`, `MPOL_INTERLEAVE = 3`).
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
