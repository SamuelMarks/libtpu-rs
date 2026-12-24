//! Intel `AMX` `XTILEDATA` lifecycle, `PCIe` ACS P2P distance classifier, and [`SiliconMmioTransport`].

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Dependency-injected Intel `AMX` (`XTILECFG` + `XTILEDATA`) OS permission & CPU capability port
/// (`AmxTileLifecyclePort`).
pub trait AmxTileLifecyclePort: Send + Sync + std::fmt::Debug {
    /// Returns `true` when the host CPU and OS `XCR0` expose `AMX-TILE` and `AMX-BF16` (`tdpbf16ps`).
    fn cpu_supports_amx_bf16(&self) -> bool;

    /// Requests one-time OS `XFEATURE_XTILEDATA` (`bit 18`) permission for the current process,
    ///
    /// returning the granted [`XfeatureTilePermissionFlags`] or [`LibTpuError::AmxTileConfigurationError`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AmxTileConfigurationError`] if the CPU lacks `AMX-BF16` or if
    /// `arch_prctl(ARCH_REQ_XCOMP_PERM, 18)` is denied (`EPERM` / `EINVAL` / `ENOSYS`).
    fn request_xtiledata_permission(&self) -> LibTpuResult<XfeatureTilePermissionFlags>;
}

/// Maps a `(cpu_has_amx_bf16, syscall_rc, observed_xfeature_mask, errno)` tuple from `arch_prctl(ARCH_REQ_XCOMP_PERM, 18)` into [`XfeatureTilePermissionFlags`] or
///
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
pub(super) fn request_xtiledata_permission_with(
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
    pub(super) fn resolve_cached_amx_bf16_ready(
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
            emulator::simd_microkernels::invoke_os_amx_xtiledata_arch_prctl,
        )
    }

    /// Evaluates an explicit `--xla_tpu_require_amx_bf16` activation request via `probe_fn`,
    /// returning [`LibTpuError::HostSimdPermissionActivationError`] if CPUID/`XCR0` or Linux
    /// `ARCH_REQ_XCOMP_PERM` (`0x1023`) denies `XTILEDATA` (`bit 18`).
    ///
    /// # Arguments
    ///
    /// * `has_cpu` - Whether CPUID + `XCR0` expose `AMX-TILE` and `AMX-BF16`.
    /// * `probe_fn` - Callback invoking `arch_prctl(0x1023, 18)` returning `(rc, mask, errno)`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HostSimdPermissionActivationError`] when `has_cpu` is `false`,
    /// `rc != 0`, or `(mask & AMX_FULL) != AMX_FULL`.
    pub fn activate_required_amx_bf16_with(
        has_cpu: bool,
        probe_fn: fn() -> (i64, u64, i32),
    ) -> LibTpuResult<XfeatureTilePermissionFlags> {
        if !has_cpu {
            return Err(LibTpuError::host_simd_permission_activation_error(
                "x86_amx_bf16",
                0,
                0x1023,
                95,
                String::from(
                    "Host CPU / hypervisor does not advertise CPUID AMX-TILE + AMX-BF16 or XCR0[18:17]",
                ),
            ));
        }
        let (rc, mask, errno) = probe_fn();
        let req_bits = XfeatureTilePermissionFlags::AMX_FULL.bits();
        if rc != 0 || (mask & req_bits) != req_bits {
            return Err(LibTpuError::host_simd_permission_activation_error(
                "x86_amx_bf16",
                mask,
                0x1023,
                errno,
                format!(
                    "Linux arch_prctl(ARCH_REQ_XCOMP_PERM, 18) denied XTILEDATA (rc={rc}, mask={mask:#x}, errno={errno})"
                ),
            ));
        }
        Ok(XfeatureTilePermissionFlags::from_bits_truncate(mask))
    }

    /// Activates OS `XFEATURE_XTILEDATA` permission when `--xla_tpu_require_amx_bf16` is enforced.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HostSimdPermissionActivationError`] if `AMX-BF16` cannot be activated.
    pub fn activate_required_amx_bf16() -> LibTpuResult<XfeatureTilePermissionFlags> {
        Self::activate_required_amx_bf16_with(
            Self.cpu_supports_amx_bf16(),
            emulator::simd_microkernels::invoke_os_amx_xtiledata_arch_prctl,
        )
    }
}

impl AmxTileLifecyclePort for HostAmxTileLifecycle {
    fn cpu_supports_amx_bf16(&self) -> bool {
        emulator::simd_microkernels::probe_x86_amx_bf16_cpuid_and_xcr0()
    }

    fn request_xtiledata_permission(&self) -> LibTpuResult<XfeatureTilePermissionFlags> {
        request_xtiledata_permission_with(
            self.cpu_supports_amx_bf16(),
            emulator::simd_microkernels::invoke_os_amx_xtiledata_arch_prctl,
        )
    }
}

pub use libtpu_hal::pci::{classify_sysfs_pci_p2p_distance, pcie_config_has_acs_p2p_redirect};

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

/// Trait abstracting physical volatile `PCIe` BAR GCSR MMIO access ([`PhysicalMmioTransport`]) and deterministic Phase 0 Cloud TPU golden trace replay
///
/// ([`GoldenTraceReplayMmioTransport`]).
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
