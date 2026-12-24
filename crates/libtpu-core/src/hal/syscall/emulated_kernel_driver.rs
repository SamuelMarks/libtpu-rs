//! [`IoctlPayload`], [`EmulatedKernelDriverBackend`], [`KernelDriverOps`], and POSIX errno constants.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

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
        let map = ChipRegisterMap::for_generation(generation);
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
        let map = ChipRegisterMap::for_generation(generation);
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

    /// Fast-path warm `Execute` CSR update when `IMEM` program location and `BAR2` address tables are unchanged.
    ///
    /// # Arguments
    ///
    /// * `vwait_csr` - Generation `tc0_vwait_sync_flag_state_csr` byte offset.
    /// * `cycles` - Retired sync sequence / cycle counter.
    pub fn record_fast_execute_sync_only(&self, vwait_csr: u64, cycles: u64) {
        let thermal = 45_000_u64.saturating_add((cycles & 0xFF) * 10);
        let power = 175_000_u64.saturating_add((cycles & 0xFF) * 50);
        let mut guard = self.bar0_registers.lock();
        for (off, val) in [
            (vwait_csr, cycles),
            (BAR0_CSR_SYNC_FLAG_BASE, cycles),
            (BAR0_CSR_THERMAL_MILLICELSIUS, thermal),
            (BAR0_CSR_POWER_MILLIWATTS, power),
        ] {
            guard.insert(off, val);
        }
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
        if request == VFIO_DEVICE_GET_REGION_INFO {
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
