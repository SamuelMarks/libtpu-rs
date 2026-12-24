//! Deterministic mock CSR readers, fault-injecting syscall providers, and sequencer ports.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Mock `Bar0CsrReader` capable of injecting CSR values or read errors.
#[derive(Debug)]
pub(super) struct TestCsrReader {
    /// Map of CSR byte offset to 64-bit value.
    pub(super) csrs: BTreeMap<u64, u64>,
    /// Optional offset that triggers a simulated hardware read error.
    pub(super) fail_on_offset: Option<u64>,
}

impl Bar0CsrReader for TestCsrReader {
    fn read_chip_csr_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
        if self.fail_on_offset == Some(offset.0) {
            return Err(LibTpuError::HardwareIoError {
                operation: "TestCsrReader::read_chip_csr_u64",
                errno: 5,
                message: String::from("Injected BAR0 CSR read error"),
            });
        }
        Ok(self.csrs.get(&offset.0).copied().unwrap_or(0))
    }
}

/// Mock `SyscallProvider` returning `0` from `VFIO_GROUP_GET_DEVICE_FD` to cover fallback branch.
#[derive(Debug)]
pub(super) struct ZeroDevFdSyscalls;

impl SyscallProvider for ZeroDevFdSyscalls {
    fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
        Ok(42)
    }

    fn ioctl_device(&self, _fd: i32, _request: u64, _payload_size: usize) -> LibTpuResult<i32> {
        Ok(0)
    }

    fn ioctl_bytes(&self, _fd: i32, _request: u64, _payload: &mut [u8]) -> LibTpuResult<i32> {
        Ok(0)
    }

    fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
        Ok(())
    }
}

/// Programmable fault-injecting `SyscallProvider` wrapping `VirtualVfioGasketDevice` and failing
/// on the `fail_at_step`-th syscall/MMIO operation (`1`-indexed).
#[derive(Debug)]
pub(super) struct StepFaultSyscalls {
    /// Backing `VirtualVfioGasketDevice`.
    pub(super) inner: VirtualVfioGasketDevice,
    /// Monotonic operation counter.
    pub(super) step: std::sync::atomic::AtomicU32,
    /// 1-based step index at which to inject an error (`0` = never fail).
    pub(super) fail_at_step: u32,
}

impl StepFaultSyscalls {
    /// Creates a new `StepFaultSyscalls` failing at `fail_at_step`.
    ///
    /// # Arguments
    ///
    /// * `fail_at_step` - 1-based operation index at which to fail.
    pub(super) fn new(fail_at_step: u32) -> Self {
        Self {
            inner: VirtualVfioGasketDevice::default(),
            step: std::sync::atomic::AtomicU32::new(0),
            fail_at_step,
        }
    }

    /// Increments the step counter and returns `true` when `step == fail_at_step`.
    fn should_fail(&self) -> bool {
        let cur = self.step.fetch_add(1, Ordering::Relaxed) + 1;
        self.fail_at_step != 0 && cur == self.fail_at_step
    }
}

impl SyscallProvider for StepFaultSyscalls {
    fn open_device(&self, path: &str) -> LibTpuResult<i32> {
        if self.should_fail() {
            return Err(LibTpuError::HardwareIoError {
                operation: "StepFaultSyscalls::open_device",
                errno: 13,
                message: String::from("injected open fault"),
            });
        }
        self.inner.open_device(path)
    }

    fn ioctl_device(&self, fd: i32, request: u64, payload_size: usize) -> LibTpuResult<i32> {
        if self.should_fail() {
            return Err(LibTpuError::IoctlFailed {
                request,
                errno: 5,
                message: String::from("injected ioctl_device fault"),
            });
        }
        self.inner.ioctl_device(fd, request, payload_size)
    }

    fn ioctl_bytes(&self, fd: i32, request: u64, payload: &mut [u8]) -> LibTpuResult<i32> {
        if self.should_fail() {
            return Err(LibTpuError::IoctlFailed {
                request,
                errno: 5,
                message: String::from("injected ioctl_bytes fault"),
            });
        }
        self.inner.ioctl_bytes(fd, request, payload)
    }

    fn close_device(&self, fd: i32) -> LibTpuResult<()> {
        if self.should_fail() {
            return Err(LibTpuError::HardwareIoError {
                operation: "StepFaultSyscalls::close_device",
                errno: 9,
                message: String::from("injected close fault"),
            });
        }
        self.inner.close_device(fd)
    }

    fn mmio_read_u64(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u64> {
        if self.should_fail() {
            return Err(LibTpuError::MmioOutOfBounds {
                bar_index,
                offset: offset.0,
                size: 8,
            });
        }
        self.inner.mmio_read_u64(bar_index, offset)
    }

    fn mmio_write_u64(&self, bar_index: u8, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
        if self.should_fail() {
            return Err(LibTpuError::MmioOutOfBounds {
                bar_index,
                offset: offset.0,
                size: 8,
            });
        }
        self.inner.mmio_write_u64(bar_index, offset, value)
    }

    fn is_hardware_emulated_device(&self) -> bool {
        true
    }

    fn is_real_posix_kernel_driver(&self) -> bool {
        self.fail_at_step == 0
    }
}

#[derive(Debug)]
pub(super) struct MockRealPosixDriver {
    pub(super) fail_pt_size: bool,
    pub(super) fail_map: bool,
}

#[allow(unused_qualifications)]
impl SyscallProvider for MockRealPosixDriver {
    fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
        Ok(42)
    }

    fn ioctl_device(&self, _fd: i32, _request: u64, _payload_size: usize) -> LibTpuResult<i32> {
        Ok(0)
    }

    fn ioctl_bytes(&self, _fd: i32, request: u64, payload: &mut [u8]) -> LibTpuResult<i32> {
        if request == super::GASKET_IOCTL_NUMBER_PAGE_TABLES && payload.len() == 8 {
            payload.copy_from_slice(&1_u64.to_le_bytes());
            return Ok(0);
        }
        if request == super::GASKET_IOCTL_PAGE_TABLE_SIZE
            && payload.len() == size_of::<super::GasketPageTableIoctl>()
        {
            if self.fail_pt_size {
                return Err(LibTpuError::IoctlFailed {
                    request,
                    errno: 22,
                    message: String::from("mock pt size err"),
                });
            }
            let out = super::GasketPageTableIoctl {
                page_table_index: 0,
                size: 1 << 30,
                host_address: 0,
                device_address: 0,
            };
            payload.copy_from_slice(bytemuck::bytes_of(&out));
            return Ok(0);
        }
        if request == super::GASKET_IOCTL_MAP_BUFFER && self.fail_map {
            return Err(LibTpuError::IoctlFailed {
                request,
                errno: 22,
                message: String::from("mock map err"),
            });
        }
        Ok(0)
    }

    fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
        Ok(())
    }

    fn is_real_posix_kernel_driver(&self) -> bool {
        true
    }
}

/// Deterministic mock [`super::SequencerBringUpPort`] driving every success, backoff, and fault
/// branch of [`super::AsicSequencerBringUpMachine`].
pub(super) struct MockSequencerBringUpPort {
    /// Value or error returned by `read_reset_on_open`.
    pub(super) reset_on_open: LibTpuResult<bool>,
    /// Synthetic BAR0 CSR register bank.
    pub(super) bar0: BTreeMap<u64, u64>,
    /// Synthetic BAR2 CSR register bank.
    pub(super) bar2: BTreeMap<u64, u64>,
    /// Optional BAR0 offset on which reads fail.
    pub(super) fail_read_bar0_offset: Option<u64>,
    /// Optional BAR0 offset on which writes fail.
    pub(super) fail_write_bar0_offset: Option<u64>,
    /// Optional BAR2 offset on which reads fail.
    pub(super) fail_read_bar2_offset: Option<u64>,
    /// Optional BAR2 offset on which writes fail.
    pub(super) fail_write_bar2_offset: Option<u64>,
    /// Whether `partition_gasket_page_tables` returns an error.
    pub(super) fail_partition: bool,
    /// Page-table count returned by `partition_gasket_page_tables`.
    pub(super) partition_return_count: u64,
    /// Number of initial PLL status reads that return `0` before settling.
    pub(super) pll_stall_reads: std::cell::Cell<u32>,
    /// Target PLL status CSR offset for `pll_stall_reads`.
    pub(super) pll_status_offset: u64,
    /// Number of initial clock-island status reads that return `0` before settling.
    pub(super) island_stall_reads: std::cell::Cell<u32>,
    /// Target clock-island status CSR offset for `island_stall_reads`.
    pub(super) island_status_offset: u64,
    /// Cumulative sleep calls recorded by `sleep_backoff_us`.
    pub(super) sleep_calls: Vec<u64>,
}

impl MockSequencerBringUpPort {
    /// Builds a healthy [`MockSequencerBringUpPort`] pre-seeded for `generation`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    /// * `reset_on_open` - Simulated `reset_on_open` attribute value.
    pub(super) fn healthy(generation: TpuGeneration, reset_on_open: bool) -> Self {
        let rmap = ChipRegisterMap::for_generation(generation);
        let mut bar0 = BTreeMap::new();
        bar0.insert(
            rmap.hib_revision_csr,
            (u64::from(generation.pcie_device_id()) << 16) | 0x0101,
        );
        bar0.insert(
            rmap.global_chip_id_csr,
            u64::from(generation.pcie_device_id()) << 48,
        );
        bar0.insert(
            rmap.pll_lock_status_csr,
            PllLockStatusFlags::required_for_generation(generation).bits(),
        );
        bar0.insert(
            rmap.clock_island_status_csr,
            ClockIslandPowerFlags::required_for_generation(generation).bits(),
        );
        let mut bar2 = BTreeMap::new();
        bar2.insert(rmap.tc0_run_status_csr, 1);
        Self {
            reset_on_open: Ok(reset_on_open),
            bar0,
            bar2,
            fail_read_bar0_offset: None,
            fail_write_bar0_offset: None,
            fail_read_bar2_offset: None,
            fail_write_bar2_offset: None,
            fail_partition: false,
            partition_return_count: 2,
            pll_stall_reads: std::cell::Cell::new(0),
            pll_status_offset: rmap.pll_lock_status_csr,
            island_stall_reads: std::cell::Cell::new(0),
            island_status_offset: rmap.clock_island_status_csr,
            sleep_calls: Vec::new(),
        }
    }
}

impl SequencerBringUpPort for MockSequencerBringUpPort {
    fn read_reset_on_open(&self) -> LibTpuResult<bool> {
        self.reset_on_open.clone()
    }

    fn read_bar0_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
        if self.fail_read_bar0_offset == Some(offset.0) {
            return Err(LibTpuError::HardwareIoError {
                operation: "read_bar0_u64",
                errno: 5,
                message: String::from("injected BAR0 read fault"),
            });
        }
        if offset.0 == self.pll_status_offset && self.pll_stall_reads.get() > 0 {
            self.pll_stall_reads.set(self.pll_stall_reads.get() - 1);
            return Ok(0);
        }
        if offset.0 == self.island_status_offset && self.island_stall_reads.get() > 0 {
            self.island_stall_reads
                .set(self.island_stall_reads.get() - 1);
            return Ok(0);
        }
        Ok(self.bar0.get(&offset.0).copied().unwrap_or(0))
    }

    fn write_bar0_u64(&mut self, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
        if self.fail_write_bar0_offset == Some(offset.0) {
            return Err(LibTpuError::HardwareIoError {
                operation: "write_bar0_u64",
                errno: 5,
                message: String::from("injected BAR0 write fault"),
            });
        }
        self.bar0.insert(offset.0, value);
        Ok(())
    }

    fn read_bar2_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
        if self.fail_read_bar2_offset == Some(offset.0) {
            return Err(LibTpuError::HardwareIoError {
                operation: "read_bar2_u64",
                errno: 5,
                message: String::from("injected BAR2 read fault"),
            });
        }
        Ok(self.bar2.get(&offset.0).copied().unwrap_or(0))
    }

    fn write_bar2_u64(&mut self, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
        if self.fail_write_bar2_offset == Some(offset.0) {
            return Err(LibTpuError::HardwareIoError {
                operation: "write_bar2_u64",
                errno: 5,
                message: String::from("injected BAR2 write fault"),
            });
        }
        self.bar2.insert(offset.0, value);
        Ok(())
    }

    fn partition_gasket_page_tables(
        &mut self,
        _total_entries: u64,
        _simple_entries: u64,
    ) -> LibTpuResult<u64> {
        if self.fail_partition {
            return Err(LibTpuError::HardwareIoError {
                operation: "partition_gasket_page_tables",
                errno: 22,
                message: String::from("injected partition fault"),
            });
        }
        Ok(self.partition_return_count)
    }

    fn sleep_backoff_us(&mut self, delay_us: u64) {
        self.sleep_calls.push(delay_us);
    }
}
