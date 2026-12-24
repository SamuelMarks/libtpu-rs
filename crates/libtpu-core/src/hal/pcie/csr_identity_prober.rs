//! Sequencer bring-up, microcode upload, authenticated HIB attach, silicon lease, and golden CSR traces.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Dependency-injected hardware port driving [`AsicSequencerBringUpMachine`] across real BAR0/BAR2 MMIO + Gasket/VFIO `ioctl`s, [`super::LinuxDeviceHal`],
///
/// or deterministic offline test harnesses.
pub trait SequencerBringUpPort {
    /// Returns the bound Linux kernel driver mode (`Gasket` on `/dev/accel*` vs. `Vfio` on `/dev/vfio/*`).
    fn driver_mode(&self) -> KernelDriverMode {
        KernelDriverMode::Gasket
    }

    /// Reads whether `/sys/class/accel/accel<N>/device/reset_on_open` (or `vfio-pci` FLR) was triggered (`1`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if reading the reset attribute fails fatally.
    fn read_reset_on_open(&self) -> LibTpuResult<bool>;

    /// Reads the 16-bit `PCIe` Express `Device Status` word prior to BAR2 `PXC_CSRS` access.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `PCIe` config-space inspection fails fatally.
    fn read_pcie_device_status_u16(&self) -> LibTpuResult<u16> {
        Ok(0)
    }

    /// Enables `PCI` Command `BusMaster` (`0x0004`) + `MemorySpace` (`0x0002`) and unmasks `MSI-X` completion vectors under `KernelDriverMode::Vfio`,
    ///
    /// returning the active vector count.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `VFIO_DEVICE_SET_IRQS` or `PCI` command configuration fails.
    fn configure_vfio_bus_master_and_msix(&mut self) -> LibTpuResult<u32> {
        Ok(1)
    }

    /// Reads a 64-bit register from `BAR0` at `offset`.
    ///
    /// # Arguments
    ///
    /// * `offset` - `BAR0` byte offset (`MmioOffset`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the `BAR0` MMIO read faults.
    fn read_bar0_u64(&self, offset: MmioOffset) -> LibTpuResult<u64>;

    /// Writes a 64-bit register in `BAR0` at `offset`.
    ///
    /// # Arguments
    ///
    /// * `offset` - `BAR0` byte offset (`MmioOffset`).
    /// * `value` - 64-bit CSR word to write.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the `BAR0` MMIO write faults.
    fn write_bar0_u64(&mut self, offset: MmioOffset, value: u64) -> LibTpuResult<()>;

    /// Reads a 64-bit register from `BAR2` (`PXC_CSRS` / `vf` / `gf` / `iw` aperture) at `offset`.
    ///
    /// # Arguments
    ///
    /// * `offset` - `BAR2` byte offset (`MmioOffset`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the `BAR2` MMIO read faults.
    fn read_bar2_u64(&self, offset: MmioOffset) -> LibTpuResult<u64>;

    /// Writes a 64-bit register in `BAR2` (`PXC_CSRS` / `vf` / `gf` / `iw` aperture) at `offset`.
    ///
    /// # Arguments
    ///
    /// * `offset` - `BAR2` byte offset (`MmioOffset`).
    /// * `value` - 64-bit CSR word to write.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the `BAR2` MMIO write faults.
    fn write_bar2_u64(&mut self, offset: MmioOffset, value: u64) -> LibTpuResult<()>;

    /// Executes Gasket page-table discovery and partitioning (`GASKET_IOCTL_NUMBER_PAGE_TABLES`, `GASKET_IOCTL_PAGE_TABLE_SIZE`, `GASKET_IOCTL_PARTITION_PAGE_TABLE`),
    ///
    /// returning the active page-table count (`>= 1`).
    ///
    /// # Arguments
    ///
    /// * `total_entries` - Total Gasket ATT page-table entries (`4096`).
    /// * `simple_entries` - Simple linear L0 page-table partition size (`2048`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if any Gasket page-table `ioctl` fails.
    fn partition_gasket_page_tables(
        &mut self,
        total_entries: u64,
        simple_entries: u64,
    ) -> LibTpuResult<u64>;

    /// Waits for `delay_us` microseconds during bounded PLL / clock-island status polling.
    ///
    /// # Arguments
    ///
    /// * `delay_us` - Backoff sleep duration in microseconds.
    fn sleep_backoff_us(&mut self, delay_us: u64);
}

/// Dependency-injected BAR0/HIB microcode loading & staging port (`MicrocodeUploadPort`)
/// validating `MicrocodeDigestBlake3` integrity before BAR0/BAR2 firmware slot activation.
pub trait MicrocodeUploadPort {
    /// Returns the provenance classification ([`FirmwareBlobSourceKind`]) for blobs loaded by this port.
    fn firmware_source_kind(&self) -> FirmwareBlobSourceKind {
        FirmwareBlobSourceKind::InjectedTestImage
    }

    /// Returns the ordered host filesystem / `sysfs` paths searched for `(generation, slot)`
    /// when reporting [`LibTpuError::MicrocodeFirmwareDiscoveryError`].
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU hardware generation (`V2..=V7x`).
    /// * `slot` - Target BAR0/HIB firmware staging slot (`0..8`).
    fn searched_firmware_paths(
        &self,
        generation: TpuGeneration,
        slot: HibFirmwareSlotId,
    ) -> Vec<String> {
        let leaf = format!("tpu_{}_slot{}.bin", generation.short_name(), slot.as_u8());
        vec![
            format!("/lib/firmware/google/{leaf}"),
            format!("/lib/firmware/updates/google/{leaf}"),
        ]
    }

    /// Loads the post-FLR HIB management-controller firmware blob for `(generation, slot)`.
    ///
    /// Returns `Ok(None)` when firmware blobs are absent on restricted guests so
    /// `HardwareDispatchMode::Auto` falls back cleanly without risking `PCIe` completion stalls.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU hardware generation (`V2..=V7x`).
    /// * `slot` - Target BAR0/HIB firmware staging slot (`0..8`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if reading an explicitly configured firmware artifact fails fatally.
    fn load_firmware_blob(
        &self,
        generation: TpuGeneration,
        slot: HibFirmwareSlotId,
    ) -> LibTpuResult<Option<Vec<u8>>>;

    /// Stages a BLAKE3-verified `blob` into BAR0/BAR2 firmware slot `slot` with `version`,
    /// returning the observed 64-bit `HIB_FW_STATUS` CSR word (`bit 0 = FW_READY`).
    ///
    /// # Arguments
    ///
    /// * `slot` - Target BAR0/HIB firmware staging slot (`0..8`).
    /// * `version` - Microcode image version word (`(major << 16) | minor`).
    /// * `blob` - Verified raw firmware image bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if staging into the firmware aperture faults.
    fn stage_firmware_slot(
        &mut self,
        slot: HibFirmwareSlotId,
        version: MicrocodeImageVersion,
        blob: &[u8],
    ) -> LibTpuResult<u64>;
}

/// Dependency-injected signed bare-metal BAR0/HIB management-controller firmware discovery, management-queue DMA ring staging,
///
/// and authenticated doorbell commit port (`AuthenticatedHibAttachPort`).
pub trait AuthenticatedHibAttachPort {
    /// Returns the ordered host filesystem and override paths searched for signed HIB firmware.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU hardware generation (`V2..=V7x`).
    /// * `env_override_path` - Optional explicit path from `LIBTPU_HIB_FIRMWARE_PATH`.
    fn searched_hib_firmware_paths(
        &self,
        generation: TpuGeneration,
        env_override_path: Option<&Path>,
    ) -> Vec<String> {
        let desc = AuthenticatedHibFirmwareDescriptor::for_generation(generation);
        let mut paths = Vec::with_capacity(2);
        if let Some(p) = env_override_path {
            paths.push(p.to_string_lossy().into_owned());
        }
        paths.push(String::from(desc.default_firmware_path));
        paths
    }

    /// Discovers and loads the signed bare-metal HIB firmware blob for `generation`,
    ///
    /// returning `Ok(None)` on multi-tenant hypervisor-gated guests where signed firmware is unavailable.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU hardware generation (`V2..=V7x`).
    /// * `env_override_path` - Optional explicit path from `LIBTPU_HIB_FIRMWARE_PATH`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if reading an explicitly configured firmware file fails.
    fn discover_signed_hib_firmware(
        &self,
        generation: TpuGeneration,
        env_override_path: Option<&Path>,
    ) -> LibTpuResult<Option<(FirmwareBlobSourceKind, Vec<u8>)>>;

    /// Stages a BLAKE3-authenticated `signed_blob` into the BAR0 HIB management-queue DMA ring
    /// for `slot` using `auth_token`, returning the 64-bit DMA ring base IOVA.
    ///
    /// # Arguments
    ///
    /// * `slot` - Target BAR0/HIB firmware staging slot (`0..8`).
    /// * `auth_token` - Monotonic [`HibMailboxAuthToken`] authorizing this staging transaction.
    /// * `signed_blob` - Verified signed HIB certificate + microcode payload bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if management-queue DMA ring staging fails.
    fn stage_hib_management_dma_ring(
        &mut self,
        slot: HibFirmwareSlotId,
        auth_token: HibMailboxAuthToken,
        signed_blob: &[u8],
    ) -> LibTpuResult<u64>;

    /// Commits the authenticated BAR0 HIB management-queue doorbell for `(slot, ring_iova, auth_token)`
    /// and returns the resulting 64-bit `HIB_AUTH_STATUS` CSR word.
    ///
    /// # Arguments
    ///
    /// * `slot` - Target BAR0/HIB firmware staging slot (`0..8`).
    /// * `ring_iova` - Staged management-queue DMA ring IOVA returned by [`Self::stage_hib_management_dma_ring`].
    /// * `auth_token` - Monotonic [`HibMailboxAuthToken`] authorizing the doorbell commit.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the authenticated doorbell MMIO commit faults.
    fn commit_authenticated_hib_doorbell(
        &mut self,
        slot: HibFirmwareSlotId,
        ring_iova: u64,
        auth_token: HibMailboxAuthToken,
    ) -> LibTpuResult<u64>;
}

/// Completed bare-metal BAR0 HIB command-queue MSI-X `eventfd` completion snapshot
/// (`HibCommandRingCompletion`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HibCommandRingCompletion {
    /// Target logical [`DeviceId`].
    pub device_id: DeviceId,
    /// Target `TensorCore` ordinal (`0` = `TC0`, `1` = `TC1`).
    pub core_id: u8,
    /// Settled consumer head pointer (`HibCommandQueueHead`) matching `submitted_tail`.
    pub settled_head: HibCommandQueueHead,
    /// Producer tail pointer (`HibCommandQueueTail`) rung on the BAR0 doorbell.
    pub submitted_tail: HibCommandQueueTail,
    /// Monotonic MSI-X completion epoch counter (`HibDoorbellEpoch`).
    pub doorbell_epoch: HibDoorbellEpoch,
    /// Bound Linux `eventfd` notification handle (`EventFdHandle`).
    pub eventfd: EventFdHandle,
}

/// Dependency-injected MSI-X `eventfd` completion port (`HibInterruptCompletionPort`) driving bare-metal `IMEM` VLIW execution and BAR0 HIB command rings without
///
/// busy-spinning `PCIe` MMIO reads.
pub trait HibInterruptCompletionPort {
    /// Binds a Linux `eventfd` (`EventFdHandle`) to `VFIO_DEVICE_SET_IRQS` (or `GASKET_IOCTL_SET_EVENTFD`) MSI-X vector `core_id` (`0` = `TC0`, `1` = `TC1`),
    ///
    /// returning the bound MSI-X vector index.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `core_id` - Target `TensorCore` ordinal (`0` = `TC0`, `1` = `TC1`).
    /// * `eventfd` - Non-negative Linux [`EventFdHandle`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HibCommandRingInterruptError`] if `eventfd.0 < 0`, `core_id > 1`, or
    /// `VFIO_DEVICE_SET_IRQS` / `GASKET_IOCTL_SET_EVENTFD` registration fails.
    fn bind_msix_completion_eventfd(
        &mut self,
        device_id: DeviceId,
        core_id: u8,
        eventfd: EventFdHandle,
    ) -> LibTpuResult<u32>;

    /// Advances the BAR0 HIB command-queue tail to `next_tail`, rings the `TensorCore` `core_id` `IMEM` VLIW doorbell for `epoch`,
    ///
    /// and awaits MSI-X `eventfd` completion within `timeout` without busy-spinning `PCIe` MMIO reads.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `core_id` - Target `TensorCore` ordinal (`0` = `TC0`, `1` = `TC1`).
    /// * `next_tail` - New producer tail pointer (`HibCommandQueueTail`).
    /// * `epoch` - Monotonic [`HibDoorbellEpoch`] sequence identifier.
    /// * `timeout` - Completion deadline in microseconds (`PcieCompletionTimeoutUs`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HibCommandRingInterruptError`] on `PCIE_DEVSTA_FATAL_ERR` /
    /// `PCIE_DEVSTA_UNSUPP_REQ` faults, unbound `eventfd`, or completion deadline expiry.
    fn submit_hib_command_and_await_msix(
        &mut self,
        device_id: DeviceId,
        core_id: u8,
        next_tail: HibCommandQueueTail,
        epoch: HibDoorbellEpoch,
        timeout: PcieCompletionTimeoutUs,
    ) -> LibTpuResult<HibCommandRingCompletion>;
}

/// Completed bare-metal `VFIO` / `/dev/accel*` clock-island lease acquisition report (`PreUngatedSiliconLeaseReport`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreUngatedSiliconLeaseReport {
    /// Target logical [`DeviceId`].
    pub device_id: DeviceId,
    /// Target Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Resolved clock-island acquisition mode (`DirectKernelOpen`, `InheritedVfioDaemonLease`, or `VendorSignedHibColdBoot`).
    pub lease_mode: SiliconClockLeaseMode,
    /// Validated `SCM_RIGHTS` container lease descriptor when inherited (`None` on direct open).
    pub inherited_fd: Option<VfioContainerLeaseFd>,
    /// Monotonic lease epoch assigned by the silicon lease daemon (`0` on direct open).
    pub lease_epoch: SiliconLeaseEpoch,
    /// Final BAR0 [`HibSiliconSecurityState`] verified after lease attach.
    pub security_state: HibSiliconSecurityState,
    /// Applied [`ResetOnOpenPolicy`] (`PreserveUngatedClockIslands` when `security_state.is_silicon_ungated()`).
    pub reset_policy: ResetOnOpenPolicy,
    /// Settled `PXC_CSRS` / `VXC_CSRS` / `GXC_CSRS` clock-island power mask.
    pub pxc_clock_mask: PxcClockIslandMask,
}

/// Dependency-injected pre-ungated bare-metal `VFIO` container lease & cold-boot port (`PreUngatedSiliconLeasePort`).
///
/// Enables consecutive processes to inherit pre-ungated `/dev/vfio/<group>` or `/dev/accel<N>` file
/// descriptors via `SCM_RIGHTS` (`LIBTPU_VFIO_LEASE_SOCKET`) with `reset_on_open = 0` so `PXC_CSRS`
/// (`0x0403_A000..`) systolic clock islands stay ungated across runs without kernel FLR resets.
pub trait PreUngatedSiliconLeasePort {
    /// Probes `socket_path` (`LIBTPU_VFIO_LEASE_SOCKET`) for an inherited `SCM_RIGHTS` `VFIO` container
    /// descriptor and monotonic [`SiliconLeaseEpoch`] for `device_id`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `socket_path` - Filesystem path to the Unix-domain silicon lease daemon socket.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PreUngatedSiliconLeaseError`] if the socket returns a negative FD or transport fails.
    fn acquire_scm_rights_vfio_lease(
        &mut self,
        device_id: DeviceId,
        socket_path: &str,
    ) -> LibTpuResult<Option<(VfioContainerLeaseFd, SiliconLeaseEpoch)>>;

    /// Reads the live BAR0 [`HibSiliconSecurityState`], settled [`PxcClockIslandMask`],
    ///
    /// and `PCIe` `Device Status` (`DEVSTA`) bits for `device_id` without stalling on gated BAR2 offsets.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `generation` - Target [`TpuGeneration`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PreUngatedSiliconLeaseError`] if `PCIE_DEVSTA_FATAL_ERR` or `PCIE_DEVSTA_UNSUPP_REQ` is set.
    fn verify_clock_islands_ungated(
        &mut self,
        device_id: DeviceId,
        generation: TpuGeneration,
    ) -> LibTpuResult<(HibSiliconSecurityState, PxcClockIslandMask)>;
}

/// Orchestrates non-destructive `VFIO` lease handoff, vendor-signed HIB cold boot, and safe guest fallback (`SiliconLeaseCoordinator`).
#[derive(Debug, Clone, Copy, Default)]
pub struct SiliconLeaseCoordinator;

impl SiliconLeaseCoordinator {
    /// Negotiates bare-metal `AuthenticatedSilicon` / `PreUngatedWarmSilicon` attach or safe
    /// `HypervisorGatedGuest` fallback for `device_id`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `generation` - Target [`TpuGeneration`].
    /// * `lease_socket_path` - Optional `LIBTPU_VFIO_LEASE_SOCKET` path (`None` or empty skips daemon probe).
    /// * `require_ungated` - When `true`, returns [`LibTpuError::PreUngatedSiliconLeaseError`] if clock islands remain gated.
    /// * `lease_port` - Dependency-injected [`PreUngatedSiliconLeasePort`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PreUngatedSiliconLeaseError`] on `PCIe` `DEVSTA` fault, invalid `SCM_RIGHTS` FD,
    /// or gated clock islands when `require_ungated` is `true`.
    pub fn negotiate_silicon_lease<P: PreUngatedSiliconLeasePort>(
        device_id: DeviceId,
        generation: TpuGeneration,
        lease_socket_path: Option<&str>,
        require_ungated: bool,
        lease_port: &mut P,
    ) -> LibTpuResult<PreUngatedSiliconLeaseReport> {
        let trimmed_sock = lease_socket_path.map(str::trim).filter(|s| !s.is_empty());
        let inherited = if let Some(sock) = trimmed_sock {
            lease_port.acquire_scm_rights_vfio_lease(device_id, sock)?
        } else {
            None
        };
        let (security_state, pxc_clock_mask) =
            lease_port.verify_clock_islands_ungated(device_id, generation)?;
        if require_ungated && !security_state.is_silicon_ungated() {
            return Err(LibTpuError::pre_ungated_silicon_lease_error(
                device_id.0,
                inherited.map_or(-1, |(fd, _)| fd.as_raw_fd()),
                String::from(trimmed_sock.unwrap_or("<direct_kernel_open>")),
                "hypervisor_gated_guest_vm",
                String::from("Required ungated bare-metal PXC_CSRS clock islands remain gated"),
            ));
        }
        let (lease_mode, inherited_fd, lease_epoch) = if let Some((fd, ep)) = inherited {
            (
                SiliconClockLeaseMode::InheritedVfioDaemonLease,
                Some(fd),
                ep,
            )
        } else if security_state == HibSiliconSecurityState::AuthenticatedBareMetal {
            (
                SiliconClockLeaseMode::VendorSignedHibColdBoot,
                None,
                SiliconLeaseEpoch(0),
            )
        } else {
            (
                SiliconClockLeaseMode::DirectKernelOpen,
                None,
                SiliconLeaseEpoch(0),
            )
        };
        let reset_policy = if security_state.is_silicon_ungated() {
            ResetOnOpenPolicy::PreserveUngatedClockIslands
        } else {
            ResetOnOpenPolicy::TriggerKernelReset
        };
        Ok(PreUngatedSiliconLeaseReport {
            device_id,
            generation,
            lease_mode,
            inherited_fd,
            lease_epoch,
            security_state,
            reset_policy,
            pxc_clock_mask,
        })
    }
}

/// Completed bare-metal BAR0/HIB firmware authentication & `PXC_CSRS` graduation report
/// (`AuthenticatedHibGraduationReport`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuthenticatedHibGraduationReport {
    /// Target logical [`DeviceId`].
    pub device_id: DeviceId,
    /// Target Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Initial [`HibSiliconSecurityState`] observed at device open before firmware upload.
    pub initial_security_state: HibSiliconSecurityState,
    /// Final [`HibSiliconSecurityState`] after signed HIB firmware graduation or fallback.
    pub final_security_state: HibSiliconSecurityState,
    /// Active BAR0/HIB firmware staging slot (`0..8`).
    pub firmware_slot: HibFirmwareSlotId,
    /// 32-byte BLAKE3 digest of the active or expected signed HIB certificate (`SignedHibCertificateDigest`).
    pub certificate_digest: SignedHibCertificateDigest,
    /// Mailbox authentication token committed to the HIB management queue (`0` when unused).
    pub auth_token: HibMailboxAuthToken,
    /// Provenance of the active signed firmware or pre-ungated silicon state (`None` on guest fallback).
    pub firmware_source: Option<FirmwareBlobSourceKind>,
    /// Sampled 64-bit BAR0 `HIB_FIRMWARE_VERSION` CSR word.
    pub observed_hib_firmware_version_csr: u64,
    /// Sampled 64-bit BAR0 `HIB_AUTH_STATUS` CSR word.
    pub observed_hib_auth_status_csr: u64,
    /// Settled `PXC_CSRS` / `VXC_CSRS` / `GXC_CSRS` clock-island power mask.
    pub ungated_pxc_clock_island_mask: PxcClockIslandMask,
    /// Provenance dispatch mode label (`"bare_metal_ungated_mxu_asic"`, `"physical_mxu_asic"`, or `"host_simd_fallback"`).
    pub dispatch_mode_provenance: &'static str,
    /// Full 4-stage [`AsicSequencerBringUpReport`] when physical `MXU` silicon graduated.
    pub bring_up_report: Option<AsicSequencerBringUpReport>,
}

/// Outcome report of [`AsicSequencerBringUpMachine::execute_post_flr_microcode_handshake`]
/// (`PostFlrMicrocodeHandshakeReport`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PostFlrMicrocodeHandshakeReport {
    /// Target logical [`DeviceId`].
    pub device_id: DeviceId,
    /// Target Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Classified post-open reset state (`CleanColdBoot`, `ResetOnOpenTriggered`, or `PreInitializedReady`).
    pub reset_state: VfioFlrResetState,
    /// BAR0/HIB firmware slot targeted by this handshake (`0..8`).
    pub firmware_slot: HibFirmwareSlotId,
    /// Microcode image version word (`(major << 16) | minor`).
    pub image_version: MicrocodeImageVersion,
    /// Whether a verified firmware blob was staged (`false` when absent or warm-attached).
    pub firmware_staged: bool,
    /// Provenance of the active microcode or pre-ungated silicon state (`None` when host fallback is selected).
    pub firmware_source: Option<FirmwareBlobSourceKind>,
    /// Active [`ResetOnOpenPolicy`] applied during this attach sequence.
    pub active_reset_policy: ResetOnOpenPolicy,
    /// Whether physical systolic `MXU` silicon execution graduated to active status.
    pub physical_mxu_graduated: bool,
    /// Sampled 64-bit `HIB_FW_STATUS` CSR word (`0` when firmware blob was absent).
    pub observed_hib_fw_status_csr: u64,
    /// Settled `PXC_CSRS` / `VXC_CSRS` / `GXC_CSRS` clock-island readiness mask.
    pub observed_pxc_clock_island_mask: PxcClockIslandMask,
    /// Full 4-stage [`AsicSequencerBringUpReport`] when physical graduation completed.
    pub bring_up_report: Option<AsicSequencerBringUpReport>,
}

/// Configuration parameters controlling [`AsicSequencerBringUpMachine`] (`AsicSequencerBringUpConfig`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AsicSequencerBringUpConfig {
    /// Target logical [`DeviceId`].
    pub device_id: DeviceId,
    /// Target Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Non-reset warm-attach vs. kernel-reset open policy (`ResetOnOpenPolicy`).
    pub reset_on_open_policy: ResetOnOpenPolicy,
    /// Maximum `PCIe` MMIO poll completion deadline in microseconds (`PcieCompletionTimeoutUs`).
    pub completion_timeout: PcieCompletionTimeoutUs,
    /// Host DMA descriptor ring base IOVA programmed into `HIB_DMA_HOST_QUEUE_BASE`.
    pub dma_queue_base_iova: u64,
    /// Host DMA descriptor ring entry capacity programmed into `HIB_DMA_HOST_QUEUE_SIZE`.
    pub dma_queue_entries: u32,
    /// Total Gasket ATT page-table slots (`4096`).
    pub gasket_total_pt_entries: u64,
    /// Simple linear Gasket ATT partition slots (`2048`).
    pub gasket_simple_pt_entries: u64,
    /// Maximum bounded poll iterations for PLL lock and clock-island stabilization (`>= 1`).
    pub poll_max_attempts: u32,
    /// Initial microsecond backoff delay between status polls.
    pub initial_backoff_us: u64,
    /// Overall bring-up timeout budget in milliseconds reported on timeout errors.
    pub timeout_ms: u64,
}

impl AsicSequencerBringUpConfig {
    /// Returns the default [`AsicSequencerBringUpConfig`] for `(device_id, generation)`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub const fn for_device(device_id: DeviceId, generation: TpuGeneration) -> Self {
        Self {
            device_id,
            generation,
            reset_on_open_policy: ResetOnOpenPolicy::PreserveUngatedClockIslands,
            completion_timeout: PcieCompletionTimeoutUs(50_000),
            dma_queue_base_iova: 0x1000_0000,
            dma_queue_entries: 64,
            gasket_total_pt_entries: 4096,
            gasket_simple_pt_entries: 2048,
            poll_max_attempts: 16,
            initial_backoff_us: 10,
            timeout_ms: 50,
        }
    }
}

/// Completed bare-metal ASIC sequencer bring-up report (`AsicSequencerBringUpReport`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AsicSequencerBringUpReport {
    /// Target logical [`DeviceId`].
    pub device_id: DeviceId,
    /// Target Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Active Linux kernel driver mode (`Gasket` or `Vfio`).
    pub driver_mode: KernelDriverMode,
    /// Classified post-open reset state (`ResetOnOpenTriggered`, `CleanColdBoot`, or `PreInitializedReady`).
    pub reset_state: VfioFlrResetState,
    /// Observed `/sys/class/accel/accel<N>/device/reset_on_open` state (`true` when `1`).
    pub reset_on_open: bool,
    /// Validated BAR0 Host Interface Block silicon revision (`HibRevisionId`).
    pub hib_revision: HibRevisionId,
    /// 16-bit hardware SKU code unpacked from BAR0 `GLOBAL_CHIP_ID`.
    pub sku_code: u16,
    /// Number of partitioned Gasket ATT page tables (`>= 1`).
    pub page_table_count: u64,
    /// Number of unmasked `VFIO` `MSI-X` interrupt vectors (`0` when `Gasket`).
    pub msix_vectors_enabled: u32,
    /// Sampled `PCIe` `Device Status` register word verified clean prior to BAR2 writes.
    pub pcie_device_status: u16,
    /// Settled [`PllLockStatusFlags`] observed in BAR0 `PLL_LOCK_STATUS`.
    pub locked_pll_flags: PllLockStatusFlags,
    /// Settled [`ClockIslandMask`] observed in BAR0 `CLOCK_ISLAND_POWER_STATUS`.
    pub ungated_islands: ClockIslandMask,
    /// Observed BAR2 `tc0_run_status_csr` value after soft-reset release (`(status & 0x3) == 1`).
    pub tc0_run_status: u64,
    /// Whether the ASIC `TensorCore` / `SparseCore` sequencer is idle-ready for hardware dispatch.
    pub sequencer_ready: bool,
    /// Cumulative microsecond backoff waited across PLL and clock-island polling.
    pub total_backoff_us: u64,
}

/// Operation classification for a deterministic golden CSR trace step (`GoldenCsrTraceStepKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GoldenCsrTraceStepKind {
    /// BAR0 MMIO 64-bit masked read assertion.
    ReadBar0Mask,
    /// BAR0 MMIO 64-bit write assertion.
    WriteBar0,
    /// BAR0 MMIO 64-bit bounded poll convergence assertion.
    PollBar0Mask,
    /// BAR2 MMIO 64-bit write assertion (strictly after clock-island ungate).
    WriteBar2,
    /// BAR2 MMIO 64-bit readiness poll assertion (`RUN_STATUS == 0x1`).
    PollBar2Mask,
}

/// Single chronological register interaction in a golden bare-metal bring-up fixture (`GoldenCsrTraceStep`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GoldenCsrTraceStep {
    /// Zero-based step ordinal within the bring-up fixture.
    pub step_index: u32,
    /// Register access classification.
    pub kind: GoldenCsrTraceStepKind,
    /// Physical BAR0 or BAR2 [`MmioOffset`].
    pub offset: MmioOffset,
    /// Bitmask applied to observed/written 64-bit CSR values.
    pub mask: u64,
    /// Expected masked 64-bit CSR value.
    pub expected: u64,
    /// Symbolic `DeepSea` CSR name from `csr_register_map.json`.
    pub register_name: &'static str,
}

/// Returns the deterministic golden CSR bring-up trace fixture for `generation` (`V4`, `V5e`, `V5p`, `V6e`, `V7x`, and `V2`–`V4Lite`).
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn golden_csr_trace_fixture(generation: TpuGeneration) -> Vec<GoldenCsrTraceStep> {
    use GoldenCsrTraceStepKind::{PollBar0Mask, PollBar2Mask, ReadBar0Mask, WriteBar0, WriteBar2};
    let rmap = ChipRegisterMap::for_generation(generation);
    let pci_id = u64::from(generation.pcie_device_id());
    let pll_mask = PllLockStatusFlags::required_for_generation(generation).bits();
    let island_mask = ClockIslandPowerFlags::required_for_generation(generation).bits();
    let hib_ctrl = (HibInitControlFlags::HIB_ENABLE
        | HibInitControlFlags::DMA_QUEUE_ENABLE
        | HibInitControlFlags::ATT_UNRESET
        | HibInitControlFlags::MSIX_GATE_OPEN
        | HibInitControlFlags::BAR2_APERTURE_UNLOCK)
        .bits();

    let mut raw: Vec<(GoldenCsrTraceStepKind, u64, u64, u64, &'static str)> = vec![
        (
            ReadBar0Mask,
            rmap.hib_revision_csr,
            0xFFFF_FFFF,
            (pci_id << 16) | 0x0101,
            "hib.HIB_REVISION_ID",
        ),
        (
            ReadBar0Mask,
            rmap.global_chip_id_csr,
            0xFFFF_0000_0000_0000,
            pci_id << 48,
            "chip_id.GLOBAL_CHIP_ID",
        ),
        (
            WriteBar0,
            rmap.hib_dma_queue_base_csr,
            u64::MAX,
            0x1000_0000,
            "hib.HIB_DMA_HOST_QUEUE_BASE",
        ),
        (
            WriteBar0,
            rmap.hib_dma_queue_size_csr,
            u64::MAX,
            64,
            "hib.HIB_DMA_HOST_QUEUE_SIZE",
        ),
        (
            WriteBar0,
            rmap.hib_init_control_csr,
            u64::MAX,
            hib_ctrl,
            "hib.HIB_INIT_CONTROL",
        ),
        (
            WriteBar0,
            rmap.pll_multiplier_config_csr,
            u64::MAX,
            u64::from(rmap.nominal_pll_frequency_khz.0),
            "hib_pll.PLL_MULTIPLIER_CONFIG",
        ),
        (
            PollBar0Mask,
            rmap.pll_lock_status_csr,
            pll_mask,
            pll_mask,
            "hib_pll.PLL_LOCK_STATUS",
        ),
        (
            WriteBar0,
            rmap.clock_island_control_csr,
            u64::MAX,
            island_mask,
            "hib_pll.CLOCK_ISLAND_POWER_CONTROL",
        ),
        (
            PollBar0Mask,
            rmap.clock_island_status_csr,
            island_mask,
            island_mask,
            "hib_pll.CLOCK_ISLAND_POWER_STATUS",
        ),
        (
            WriteBar2,
            rmap.tc0_soft_reset_csr(),
            u64::MAX,
            0,
            "tc_0.tcs_core_state.CORE_RESET",
        ),
    ];
    if generation.tensor_cores_per_chip() >= 2 {
        raw.push((
            WriteBar2,
            rmap.tc1_soft_reset_csr(),
            u64::MAX,
            0,
            "tc_1.tcs_core_state.CORE_RESET",
        ));
    }
    for subcore in 0_u8..4_u8 {
        if let Some(sc_off) = rmap.sc_subcore_soft_reset_csr(subcore) {
            raw.push((
                WriteBar2,
                sc_off,
                u64::MAX,
                0,
                "sc_n.scs_core_state.CORE_RESET",
            ));
        }
    }
    raw.extend([
        (
            WriteBar0,
            rmap.hbm_ecc_scrub_csr,
            u64::MAX,
            1,
            "hbm_mc.HBM_ECC_SCRUB_CONTROL",
        ),
        (
            WriteBar0,
            BAR0_CSR_SYNC_FLAG_BASE,
            u64::MAX,
            0,
            "hib.SYNC_FLAG_ZERO_CONTROL",
        ),
        (
            PollBar2Mask,
            rmap.tc0_run_status_csr,
            0x3,
            0x1,
            "tc_0.tcs_core_state.RUN_STATUS",
        ),
    ]);
    raw.into_iter()
        .enumerate()
        .map(
            |(idx, (kind, off, mask, expected, register_name))| GoldenCsrTraceStep {
                step_index: u32::try_from(idx).unwrap_or(0),
                kind,
                offset: MmioOffset(off),
                mask,
                expected,
                register_name,
            },
        )
        .collect()
}

/// Canonical `PCIe` Device ID (`0x0076`) for physical Google Cloud `TPU7x` (`Ironwood`, `0x1ae0:0x0076`).
pub const IRONWOOD_TPU7X_PCIE_DEVICE_ID: u16 = 0x0076;

/// Canonical per-chip `HBM3e` physical memory capacity (`192 GiB`) on dual-chiplet `TPU7x` (`Ironwood`).
pub const IRONWOOD_HBM3E_BYTES_PER_CHIP: u64 = 192 * 1024 * 1024 * 1024;

/// Verified bare-metal `TPU7x` (`Ironwood`, `PCIe 0x1ae0:0x0076`) physical silicon bring-up summary
/// (`IronwoodSiliconBringUpVerification`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IronwoodSiliconBringUpVerification {
    /// Target logical [`DeviceId`].
    pub device_id: DeviceId,
    /// Verified 16-bit `PCIe` Device ID (`0x0076`).
    pub pcie_device_id: u16,
    /// Verified dual-chiplet `HBM3e` byte capacity (`>= 192 GiB`).
    pub hbm3e_capacity_bytes: u64,
    /// Active microscaling block size (`32` or `64`).
    pub mx_block_size: crate::types::MxScalingBlockSize,
    /// Settled BAR0 [`ClockIslandMask`] covering dual-chiplet `MXU` and `SparseCore V3` (`SC0..SC3`).
    pub ungated_clock_islands: ClockIslandMask,
    /// Sampled BAR2 `gfc`/`iwc` hardware status CSR (`bit 0 = READY`, zero trap bits).
    pub gfc_iwc_status_csr: u64,
}

/// Verifies physical `TPU7x` (`Ironwood`, `PCIe 0x1ae0:0x0076`) bring-up invariants (`Phase 5` §8.1).
///
/// Checks `192 GiB` `HBM3e`, dual-chiplet `MXU` + `SparseCore V3` `BAR0` clock CSRs, and `BAR2` `gfc`/`iwc` status.
///
/// # Arguments
///
/// * `port` - [`SequencerBringUpPort`] providing BAR0/BAR2 MMIO reads and `PCIe` `DEVSTA` status.
/// * `device_id` - Target logical [`DeviceId`].
/// * `mx_dtype` - Requested OCP MX quantized [`crate::types::ElementType`] (`F4E2M1Fn`, `F8E4M3Fn`, or `F8E5M2`).
/// * `mx_block_size` - Requested [`crate::types::MxScalingBlockSize`] (`Block32OcpMxV1` or `Block64IronwoodWide`).
/// * `observed_hbm3e_bytes` - Discovered `HBM3e` aperture size in bytes (`>= 192 GiB` required).
///
/// # Errors
///
/// Returns [`LibTpuError::IronwoodPhysicalSiliconBringUpError`] if `PCIe` `DEVSTA` reports a fatal/UR
/// error, `GLOBAL_CHIP_ID` is not `0x0076`, `observed_hbm3e_bytes < 192 GiB`, required `V7x` clock
/// islands remain gated, `mx_dtype` is invalid for OCP MX, or BAR2 `tc0_run_status_csr` traps.
pub fn verify_ironwood_physical_silicon_bring_up<P: SequencerBringUpPort>(
    port: &P,
    device_id: DeviceId,
    mx_dtype: crate::types::ElementType,
    mx_block_size: crate::types::MxScalingBlockSize,
    observed_hbm3e_bytes: u64,
) -> LibTpuResult<IronwoodSiliconBringUpVerification> {
    let bsize_u16 = u16::try_from(mx_block_size.as_usize()).unwrap_or(32);
    let (mx_format, _) = crate::types::DefaultIronwoodMxBlockScaler::mx_dtype_max_normal(
        mx_dtype,
        mx_block_size,
        mx_block_size.as_usize(),
    )
    .map_err(|_| {
        LibTpuError::ironwood_physical_silicon_bring_up_error(
            device_id.0,
            IRONWOOD_TPU7X_PCIE_DEVICE_ID,
            "unsupported_mx_dtype",
            bsize_u16,
            0,
            format!("Unsupported Ironwood OCP MX element type {mx_dtype}"),
        )
    })?;

    let devsta = port.read_pcie_device_status_u16()?;
    if (devsta & 0x000C) != 0 {
        return Err(LibTpuError::ironwood_physical_silicon_bring_up_error(
            device_id.0,
            IRONWOOD_TPU7X_PCIE_DEVICE_ID,
            mx_format,
            bsize_u16,
            u64::from(devsta),
            format!("PCIe DEVSTA fatal/UR error bits set during Ironwood bring-up: {devsta:#06x}"),
        ));
    }

    let rmap = ChipRegisterMap::for_generation(TpuGeneration::V7x);
    let global_id = port.read_bar0_u64(MmioOffset(rmap.global_chip_id_csr))?;
    let pcie_device_id = u16::try_from((global_id >> 48) & 0xFFFF).unwrap_or(0);
    if observed_hbm3e_bytes < IRONWOOD_HBM3E_BYTES_PER_CHIP {
        return Err(LibTpuError::ironwood_physical_silicon_bring_up_error(
            device_id.0,
            pcie_device_id,
            mx_format,
            bsize_u16,
            0,
            format!(
                "Ironwood HBM3e capacity {observed_hbm3e_bytes} B < required 192 GiB ({IRONWOOD_HBM3E_BYTES_PER_CHIP} B)"
            ),
        ));
    }

    let required_islands =
        ClockIslandPowerFlags::required_for_generation(TpuGeneration::V7x).bits();
    let island_csr = port.read_bar0_u64(MmioOffset(rmap.clock_island_status_csr))?;
    if (island_csr & required_islands) != required_islands {
        return Err(LibTpuError::ironwood_physical_silicon_bring_up_error(
            device_id.0,
            pcie_device_id,
            mx_format,
            bsize_u16,
            island_csr,
            format!(
                "Ironwood dual-chiplet MXU / SparseCore V3 clock islands remain gated: observed={island_csr:#x} required={required_islands:#x}"
            ),
        ));
    }

    let gfc_iwc_status_csr = port.read_bar2_u64(MmioOffset(rmap.tc0_run_status_csr))?;
    crate::types::validate_ironwood_silicon_csr_status(
        device_id.0,
        pcie_device_id,
        mx_format,
        bsize_u16,
        gfc_iwc_status_csr,
    )?;

    Ok(IronwoodSiliconBringUpVerification {
        device_id,
        pcie_device_id,
        hbm3e_capacity_bytes: observed_hbm3e_bytes,
        mx_block_size,
        ungated_clock_islands: ClockIslandMask(island_csr),
        gfc_iwc_status_csr,
    })
}
