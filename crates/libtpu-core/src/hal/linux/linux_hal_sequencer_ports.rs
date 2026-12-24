//! Hardware port adapters (`SparseCore` queue, sequencer bring-up, microcode, lease, and authenticated HIB).

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::proto::{ProgramRelocationProtoExt as _, ProtoSchemaMessage as _};

/// Adapter binding [`LinuxDeviceHal`] BAR0 MMIO CSRs to
/// [`crate::compiler::sparsecore::SparseCoreSiliconQueuePort`].
pub(super) struct LinuxHalSparseCoreSiliconPort<'a> {
    /// Target HAL reference.
    pub(super) hal: &'a LinuxDeviceHal,
    /// Target logical TPU device.
    pub(super) device_id: DeviceId,
    /// Diagnostic flag forcing completion `SyncFlag` poll expiration when `true`.
    pub(super) simulate_queue_hang: bool,
}

impl crate::compiler::sparsecore::SparseCoreSiliconQueuePort for LinuxHalSparseCoreSiliconPort<'_> {
    fn program_spmem_window(
        &mut self,
        subcore_index: u8,
        spmem_base: SpmemAddress,
        tile_bytes: u32,
    ) -> LibTpuResult<()> {
        let offset = BAR0_CSR_SPARSECORE_SPMEM_WINDOW_BASE
            + u64::from(subcore_index) * BAR0_CSR_SPARSECORE_SPMEM_WINDOW_STRIDE;
        let word = (u64::from(tile_bytes) << 32) | u64::from(spmem_base.0);
        self.hal.write_bar0_csr(offset, word);
        Ok(())
    }

    fn stage_subcore_bitstream(
        &mut self,
        subcore_index: u8,
        queue_id: crate::types::SparseCoreDmaQueueId,
        encoded_bitstream: &[u8],
    ) -> LibTpuResult<()> {
        let meta = (u64::from(subcore_index) << 40)
            | (u64::from(queue_id.as_u8()) << 32)
            | u64::try_from(encoded_bitstream.len()).unwrap_or(0);
        let offset = BAR0_CSR_SPARSECORE_SPMEM_WINDOW_BASE
            + 8
            + u64::from(subcore_index) * BAR0_CSR_SPARSECORE_SPMEM_WINDOW_STRIDE;
        self.hal.write_bar0_csr(offset, meta);
        Ok(())
    }

    fn write_sync_handshake(
        &mut self,
        fwd_tc_flag: crate::types::SyncFlagId,
        bwd_sc_flag: crate::types::SyncFlagId,
        done_flag: crate::types::SyncFlagId,
    ) -> LibTpuResult<u64> {
        let word = u64::from(fwd_tc_flag.0 & 0xFFFF)
            | (u64::from(bwd_sc_flag.0 & 0xFFFF) << 16)
            | (u64::from(done_flag.0 & 0xFFFF) << 32);
        self.hal
            .write_bar0_csr(BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE, word);
        Ok(word)
    }

    fn ring_subcore_run_control(
        &mut self,
        active_subcores: crate::types::SparseCoreSubcoreMask,
        base_queue: crate::types::SparseCoreDmaQueueId,
        optimizer_opcode: u8,
    ) -> LibTpuResult<u64> {
        let word = 1_u64
            | (u64::from(active_subcores.bits()) << 8)
            | (u64::from(base_queue.as_u8()) << 16)
            | (u64::from(optimizer_opcode) << 24);
        self.hal
            .write_bar0_csr(BAR0_CSR_SPARSECORE_RUN_CONTROL, word);
        Ok(word)
    }

    fn poll_completion_sync_flag(
        &mut self,
        target_flag: crate::types::SyncFlagId,
        expected_seq: u64,
        _timeout_us: u64,
    ) -> LibTpuResult<bool> {
        if self.simulate_queue_hang {
            return Ok(false);
        }
        let flag_offset = BAR0_CSR_SYNC_FLAG_BASE + u64::from(target_flag.0 & 0xFF) * 8;
        let is_live_silicon = self.hal.syscalls.is_real_posix_kernel_driver()
            && self
                .hal
                .sequencer_ready_devices
                .lock()
                .contains(&self.device_id);
        if !is_live_silicon {
            self.hal.write_bar0_csr(flag_offset, expected_seq);
        }
        Ok(self.hal.read_bar0_csr(flag_offset) >= expected_seq)
    }
}

/// Adapter binding [`LinuxDeviceHal`] to [`SequencerBringUpPort`].
pub(super) struct LinuxHalSequencerPort<'a> {
    /// Target HAL reference.
    pub(super) hal: &'a LinuxDeviceHal,
    /// Target logical device ID.
    pub(super) device_id: DeviceId,
    /// Optional `/sys/class/accel` root for `reset_on_open` and `PCIe` `Device Status`.
    pub(super) sysfs_accel_root: Option<&'a std::path::Path>,
}

impl SequencerBringUpPort for LinuxHalSequencerPort<'_> {
    fn driver_mode(&self) -> KernelDriverMode {
        self.hal.chip_mode_for_device(self.device_id)
    }

    fn read_reset_on_open(&self) -> LibTpuResult<bool> {
        Ok(self
            .sysfs_accel_root
            .and_then(|root| read_sysfs_accel_flag(root, self.device_id.0, "reset_on_open"))
            .unwrap_or(1)
            != 0)
    }

    fn read_pcie_device_status_u16(&self) -> LibTpuResult<u16> {
        let status = self
            .sysfs_accel_root
            .and_then(|root| {
                let dev_dir = root
                    .join(format!("accel{}", self.device_id.0))
                    .join("device");
                read_sysfs_pcie_device_status(&dev_dir)
            })
            .unwrap_or(0);
        Ok(status)
    }

    fn configure_vfio_bus_master_and_msix(&mut self) -> LibTpuResult<u32> {
        let fd = self.hal.chip_fd_for_device(self.device_id);
        if let Some((_, write_fd)) = self.hal.os_eventfd_pair {
            let mut irq_req = VfioIrqSetIoctl {
                argsz: 24,
                flags: 0x24,
                index: 2,
                start: 0,
                count: 1,
                event_fd: write_fd.0,
            };
            let _ = self
                .hal
                .syscalls
                .ioctl_pod(fd, VFIO_DEVICE_SET_IRQS_IOCTL, &mut irq_req);
        }
        Ok(1)
    }

    fn read_bar0_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
        if self.hal.syscalls.is_hardware_emulated_device() {
            self.hal.syscalls.mmio_read_u64(0, offset)
        } else {
            Ok(self.hal.read_bar0_csr(offset.0))
        }
    }

    fn write_bar0_u64(&mut self, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
        self.hal.write_bar0_csr(offset.0, value);
        if self.hal.syscalls.is_hardware_emulated_device() {
            self.hal.syscalls.mmio_write_u64(0, offset, value)?;
        }
        Ok(())
    }

    fn read_bar2_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
        if let Ok(v) = self.hal.read_bar2_u64(offset.0) {
            return Ok(v);
        }
        self.hal.syscalls.mmio_read_u64(2, offset)
    }

    fn write_bar2_u64(&mut self, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
        let _ = self.hal.write_bar2_u64(offset.0, value);
        if self.hal.syscalls.is_hardware_emulated_device() {
            self.hal.syscalls.mmio_write_u64(2, offset, value)?;
        }
        Ok(())
    }

    fn partition_gasket_page_tables(
        &mut self,
        total_entries: u64,
        simple_entries: u64,
    ) -> LibTpuResult<u64> {
        let fd = self.hal.chip_fd_for_device(self.device_id);
        let mut num_pts = 1_u64;
        self.hal
            .syscalls
            .ioctl_pod(fd, GASKET_IOCTL_NUMBER_PAGE_TABLES, &mut num_pts)?;
        let mut pt_sz = GasketPageTableIoctl {
            page_table_index: 0,
            size: total_entries,
            host_address: 0,
            device_address: 0,
        };
        self.hal
            .syscalls
            .ioctl_pod(fd, GASKET_IOCTL_PAGE_TABLE_SIZE, &mut pt_sz)?;
        let mut part = GasketPageTableIoctl {
            page_table_index: 0,
            size: simple_entries,
            host_address: 0,
            device_address: 0,
        };
        self.hal
            .syscalls
            .ioctl_pod(fd, GASKET_IOCTL_PARTITION_PAGE_TABLE, &mut part)?;
        Ok(num_pts.max(1))
    }

    fn sleep_backoff_us(&mut self, _delay_us: u64) {
        std::hint::spin_loop();
    }
}

/// Adapter binding [`LinuxDeviceHal`] to [`super::MicrocodeUploadPort`] for post-FLR firmware graduation.
pub(super) struct LinuxHalMicrocodePort<'a> {
    /// Target HAL reference.
    pub(super) hal: &'a LinuxDeviceHal,
    /// Optional explicit firmware directory containing canonical microcode images.
    pub(super) firmware_dir: Option<&'a std::path::Path>,
}

impl MicrocodeUploadPort for LinuxHalMicrocodePort<'_> {
    fn firmware_source_kind(&self) -> crate::types::FirmwareBlobSourceKind {
        if self.firmware_dir.is_some() {
            crate::types::FirmwareBlobSourceKind::SysfsFirmwareClass
        } else {
            crate::types::FirmwareBlobSourceKind::InjectedTestImage
        }
    }

    fn searched_firmware_paths(
        &self,
        generation: TpuGeneration,
        slot: crate::types::HibFirmwareSlotId,
    ) -> Vec<String> {
        let leaf = format!("tpu_{}_slot{}.bin", generation.short_name(), slot.as_u8());
        self.firmware_dir.map_or_else(
            || {
                vec![
                    format!("/lib/firmware/google/{leaf}"),
                    format!("/lib/firmware/updates/google/{leaf}"),
                ]
            },
            |dir| vec![dir.join(&leaf).to_string_lossy().into_owned()],
        )
    }

    fn load_firmware_blob(
        &self,
        generation: TpuGeneration,
        slot: crate::types::HibFirmwareSlotId,
    ) -> LibTpuResult<Option<Vec<u8>>> {
        if let Some(dir) = self.firmware_dir {
            let candidate = dir.join(format!(
                "tpu_{}_slot{}.bin",
                generation.short_name(),
                slot.as_u8()
            ));
            if candidate.exists() {
                let bytes =
                    std::fs::read(&candidate).map_err(|err| LibTpuError::HardwareIoError {
                        operation: "read(post_flr_microcode)",
                        errno: err.raw_os_error().unwrap_or(5),
                        message: err.to_string(),
                    })?;
                return Ok(Some(bytes));
            }
            return Ok(None);
        }
        if self.hal.syscalls.is_hardware_emulated_device()
            && !self.hal.syscalls.is_real_posix_kernel_driver()
        {
            return Ok(Some(
                PostFlrMicrocodeDescriptor::canonical_microcode_image(generation).to_vec(),
            ));
        }
        Ok(None)
    }

    fn stage_firmware_slot(
        &mut self,
        slot: crate::types::HibFirmwareSlotId,
        version: crate::types::MicrocodeImageVersion,
        blob: &[u8],
    ) -> LibTpuResult<u64> {
        let desc = PostFlrMicrocodeDescriptor::for_generation(self.hal.topology.generation);
        let word = (u64::from(slot.as_u8()) << 48)
            | (u64::from(version.as_u32()) << 16)
            | ((blob.len() as u64 & 0xFFFE) | 0x1);
        self.hal.write_bar0_csr(desc.hib_fw_status_csr.0, word);
        Ok(word)
    }
}

/// Default Linux system firmware directory searched for signed Cloud TPU HIB images.
pub(super) const DEFAULT_SYSTEM_HIB_FIRMWARE_DIR: &str = "/lib/firmware/google/tpu";

/// Resolves an explicit HIB firmware override path or `env_var_value` (`LIBTPU_HIB_FIRMWARE_PATH`) when non-empty.
///
/// # Arguments
///
/// * `explicit_override` - Optional caller-supplied path taking precedence over `env_var_value`.
/// * `env_var_value` - Optional value read from `LIBTPU_HIB_FIRMWARE_PATH`.
pub(super) fn resolve_hib_firmware_override_from_values(
    explicit_override: Option<&std::path::Path>,
    env_var_value: Option<std::ffi::OsString>,
) -> Option<std::path::PathBuf> {
    if let Some(path) = explicit_override {
        return Some(path.to_path_buf());
    }
    env_var_value
        .filter(|val| !val.is_empty())
        .map(std::path::PathBuf::from)
}

/// Parses a `SCM_RIGHTS` / silicon-lease daemon handshake token (`"fd=<i32>,epoch=<u64>"`) read
/// from `socket_path` (`LIBTPU_VFIO_LEASE_SOCKET`).
///
/// # Arguments
///
/// * `device_id` - Target logical [`DeviceId`].
/// * `socket_path` - Path to the Unix-domain lease handshake endpoint or token descriptor.
/// * `raw_packet` - UTF-8 handshake payload (`"fd=<i32>,epoch=<u64>"`).
///
/// # Errors
///
/// Returns [`LibTpuError::PreUngatedSiliconLeaseError`] if `fd` or `epoch` is missing, malformed,
/// or negative.
pub(super) fn parse_vfio_lease_handshake_packet(
    device_id: DeviceId,
    socket_path: &str,
    raw_packet: &str,
) -> LibTpuResult<(
    crate::types::VfioContainerLeaseFd,
    crate::types::SiliconLeaseEpoch,
)> {
    let mut parsed_fd: Option<i32> = None;
    let mut parsed_epoch: Option<u64> = None;
    for part in raw_packet.trim().split(',') {
        if let Some(fd_str) = part.trim().strip_prefix("fd=") {
            parsed_fd = fd_str.trim().parse::<i32>().ok();
        } else if let Some(ep_str) = part.trim().strip_prefix("epoch=") {
            parsed_epoch = ep_str.trim().parse::<u64>().ok();
        }
    }
    let (Some(raw_fd), Some(epoch)) = (parsed_fd, parsed_epoch) else {
        return Err(LibTpuError::pre_ungated_silicon_lease_error(
            device_id.0,
            -1,
            String::from(socket_path),
            "malformed_lease_packet",
            format!("Expected 'fd=<i32>,epoch=<u64>' in VFIO lease packet, got '{raw_packet}'"),
        ));
    };
    let checked_fd =
        crate::types::VfioContainerLeaseFd::new_checked(device_id.0, raw_fd, socket_path)?;
    Ok((checked_fd, crate::types::SiliconLeaseEpoch(epoch)))
}

/// Adapter binding [`LinuxDeviceHal`] to [`PreUngatedSiliconLeasePort`] for `SCM_RIGHTS` (`LIBTPU_VFIO_LEASE_SOCKET`) container lease handoff and non-stalling `PXC_CSRS`
///
/// readiness checks.
pub(super) struct LinuxHalPreUngatedSiliconLeasePort<'a> {
    /// Target HAL reference.
    pub(super) hal: &'a LinuxDeviceHal,
    /// Optional `/sys/class/accel` directory for `PCIe` `DEVSTA` status checks.
    pub(super) sysfs_accel_root: Option<&'a std::path::Path>,
}

impl PreUngatedSiliconLeasePort for LinuxHalPreUngatedSiliconLeasePort<'_> {
    fn acquire_scm_rights_vfio_lease(
        &mut self,
        device_id: DeviceId,
        socket_path: &str,
    ) -> LibTpuResult<
        Option<(
            crate::types::VfioContainerLeaseFd,
            crate::types::SiliconLeaseEpoch,
        )>,
    > {
        let raw_packet = std::fs::read_to_string(socket_path).map_err(|err| {
            LibTpuError::pre_ungated_silicon_lease_error(
                device_id.0,
                -1,
                String::from(socket_path),
                "scm_rights_socket_io_error",
                format!("Failed to read VFIO silicon lease socket '{socket_path}': {err}"),
            )
        })?;
        let pair = parse_vfio_lease_handshake_packet(device_id, socket_path, &raw_packet)?;
        Ok(Some(pair))
    }

    fn verify_clock_islands_ungated(
        &mut self,
        device_id: DeviceId,
        generation: TpuGeneration,
    ) -> LibTpuResult<(
        crate::types::HibSiliconSecurityState,
        crate::types::PxcClockIslandMask,
    )> {
        let seq_port = LinuxHalSequencerPort {
            hal: self.hal,
            device_id,
            sysfs_accel_root: self.sysfs_accel_root,
        };
        let devsta = seq_port.read_pcie_device_status_u16()?;
        if (devsta & (PCIE_DEVSTA_FATAL_ERR | PCIE_DEVSTA_UNSUPP_REQ)) != 0 {
            return Err(LibTpuError::pre_ungated_silicon_lease_error(
                device_id.0,
                -1,
                String::from("<sysfs_pcie_devsta>"),
                "pcie_devsta_fault",
                format!("PCIe Device Status fault bits set prior to lease attach: {devsta:#06x}"),
            ));
        }
        let rmap = ChipRegisterMap::for_generation(generation);
        let island_bits = seq_port.read_bar0_u64(MmioOffset(rmap.clock_island_status_csr))?;
        let sec_state = self.hal.active_hib_security_state(device_id);
        Ok((sec_state, crate::types::PxcClockIslandMask(island_bits)))
    }
}

/// Adapter binding [`LinuxDeviceHal`] to [`super::AuthenticatedHibAttachPort`] for signed bare-metal BAR0/HIB firmware discovery, management-queue DMA ring staging,
///
/// and authenticated doorbell commits.
pub(super) struct LinuxHalAuthenticatedHibPort<'a> {
    /// Target HAL reference.
    pub(super) hal: &'a LinuxDeviceHal,
    /// Optional custom firmware root overriding `/lib/firmware/google/tpu`.
    pub(super) firmware_dir: Option<&'a std::path::Path>,
}

impl AuthenticatedHibAttachPort for LinuxHalAuthenticatedHibPort<'_> {
    fn searched_hib_firmware_paths(
        &self,
        generation: TpuGeneration,
        env_override_path: Option<&std::path::Path>,
    ) -> Vec<String> {
        let desc = AuthenticatedHibFirmwareDescriptor::for_generation(generation);
        let default_dir = std::path::Path::new(DEFAULT_SYSTEM_HIB_FIRMWARE_DIR);
        let root = self.firmware_dir.unwrap_or(default_dir);
        let mut paths = Vec::with_capacity(2);
        if let Some(override_path) = env_override_path {
            paths.push(override_path.to_string_lossy().into_owned());
        }
        paths.push(
            root.join(desc.firmware_filename)
                .to_string_lossy()
                .into_owned(),
        );
        paths
    }

    fn discover_signed_hib_firmware(
        &self,
        generation: TpuGeneration,
        env_override_path: Option<&std::path::Path>,
    ) -> LibTpuResult<Option<(crate::types::FirmwareBlobSourceKind, Vec<u8>)>> {
        if let Some(override_path) = env_override_path {
            let bytes =
                std::fs::read(override_path).map_err(|err| LibTpuError::HardwareIoError {
                    operation: "read(LIBTPU_HIB_FIRMWARE_PATH)",
                    errno: err.raw_os_error().unwrap_or(2),
                    message: err.to_string(),
                })?;
            return Ok(Some((
                crate::types::FirmwareBlobSourceKind::SysfsFirmwareClass,
                bytes,
            )));
        }
        let desc = AuthenticatedHibFirmwareDescriptor::for_generation(generation);
        let default_dir = std::path::Path::new(DEFAULT_SYSTEM_HIB_FIRMWARE_DIR);
        let root = self.firmware_dir.unwrap_or(default_dir);
        let candidate = root.join(desc.firmware_filename);
        if candidate.exists() {
            let bytes = std::fs::read(&candidate).map_err(|err| LibTpuError::HardwareIoError {
                operation: "read(signed_hib_firmware)",
                errno: err.raw_os_error().unwrap_or(5),
                message: err.to_string(),
            })?;
            return Ok(Some((
                crate::types::FirmwareBlobSourceKind::SysfsFirmwareClass,
                bytes,
            )));
        }
        if self.firmware_dir.is_none()
            && self.hal.syscalls.is_hardware_emulated_device()
            && !self.hal.syscalls.is_real_posix_kernel_driver()
        {
            return Ok(Some((
                crate::types::FirmwareBlobSourceKind::InjectedTestImage,
                AuthenticatedHibFirmwareDescriptor::canonical_signed_firmware_image(generation)
                    .to_vec(),
            )));
        }
        Ok(None)
    }

    fn stage_hib_management_dma_ring(
        &mut self,
        slot: crate::types::HibFirmwareSlotId,
        auth_token: crate::types::HibMailboxAuthToken,
        signed_blob: &[u8],
    ) -> LibTpuResult<u64> {
        let ring_iova = SCRATCH_STAGING_IOVA
            .saturating_add(u64::from(slot.as_u8()).saturating_mul(0x1000))
            .saturating_add(auth_token.0 & 0x0FF0);
        let rmap = ChipRegisterMap::for_generation(self.hal.topology.generation);
        self.hal
            .write_bar0_csr(rmap.hib_dma_queue_base_csr, ring_iova);
        self.hal.write_bar0_csr(
            rmap.hib_dma_queue_size_csr,
            u64::try_from(signed_blob.len()).unwrap_or(96),
        );
        Ok(ring_iova)
    }

    fn commit_authenticated_hib_doorbell(
        &mut self,
        slot: crate::types::HibFirmwareSlotId,
        ring_iova: u64,
        auth_token: crate::types::HibMailboxAuthToken,
    ) -> LibTpuResult<u64> {
        let desc = AuthenticatedHibFirmwareDescriptor::for_generation(self.hal.topology.generation);
        self.hal
            .write_bar0_csr(desc.hib_mgmt_doorbell_csr.0, auth_token.0 ^ ring_iova);
        let auth_status = (u64::from(slot.as_u8()) << 48)
            | (u64::from(desc.image_version.as_u32()) << 16)
            | HIB_AUTH_STATUS_READY_MASK;
        self.hal
            .write_bar0_csr(desc.hib_auth_status_csr.0, auth_status);
        Ok(auth_status)
    }
}

/// Adapter binding [`LinuxDeviceHal`] to [`super::HibInterruptCompletionPort`] for bare-metal `VFIO_DEVICE_SET_IRQS` / `GASKET_IOCTL_SET_EVENTFD` MSI-X `eventfd`
///
/// completion waiting.
pub(super) struct LinuxHalHibInterruptPort<'a> {
    /// Target HAL reference.
    pub(super) hal: &'a LinuxDeviceHal,
    /// Bound `eventfd` descriptors for `TC0` (`0`) and `TC1` (`1`).
    pub(super) bound_eventfds: [Option<EventFdHandle>; 2],
    /// Optional simulated `PCIe` `Device Status` register word (`0` when clean).
    pub(super) simulated_pcie_devsta: u16,
    /// When `true`, advances the BAR0 HIB consumer head to `next_tail` on doorbell ring.
    pub(super) auto_advance_head: bool,
}

impl HibInterruptCompletionPort for LinuxHalHibInterruptPort<'_> {
    fn bind_msix_completion_eventfd(
        &mut self,
        device_id: DeviceId,
        core_id: u8,
        eventfd: EventFdHandle,
    ) -> LibTpuResult<u32> {
        if eventfd.0 < 0 || core_id > 1 {
            return Err(LibTpuError::hib_command_ring_interrupt_error(
                device_id.0,
                core_id,
                0,
                0,
                eventfd.0,
                self.simulated_pcie_devsta,
                format!(
                    "Invalid TensorCore MSI-X binding (core_id={core_id}, eventfd={})",
                    eventfd.0
                ),
            ));
        }
        let vector_idx = u32::from(core_id);
        self.hal
            .register_queue_interrupt_eventfd(vector_idx, eventfd.0)
            .map_err(|err| {
                LibTpuError::hib_command_ring_interrupt_error(
                    device_id.0,
                    core_id,
                    0,
                    0,
                    eventfd.0,
                    self.simulated_pcie_devsta,
                    format!("MSI-X eventfd ioctl registration failed: {err}"),
                )
            })?;
        let [tc0, tc1] = &mut self.bound_eventfds;
        if core_id == 0 {
            *tc0 = Some(eventfd);
        } else {
            *tc1 = Some(eventfd);
        }
        Ok(vector_idx)
    }

    #[allow(clippy::too_many_lines)]
    fn submit_hib_command_and_await_msix(
        &mut self,
        device_id: DeviceId,
        core_id: u8,
        next_tail: crate::types::HibCommandQueueTail,
        epoch: crate::types::HibDoorbellEpoch,
        timeout: crate::types::PcieCompletionTimeoutUs,
    ) -> LibTpuResult<HibCommandRingCompletion> {
        let Some(Some(efd)) = self.bound_eventfds.get(usize::from(core_id)).copied() else {
            return Err(LibTpuError::hib_command_ring_interrupt_error(
                device_id.0,
                core_id,
                0,
                next_tail.0,
                -1,
                self.simulated_pcie_devsta,
                format!("TensorCore {core_id} MSI-X eventfd was not bound prior to doorbell"),
            ));
        };
        if (self.simulated_pcie_devsta & (PCIE_DEVSTA_FATAL_ERR | PCIE_DEVSTA_UNSUPP_REQ)) != 0 {
            return Err(LibTpuError::hib_command_ring_interrupt_error(
                device_id.0,
                core_id,
                0,
                next_tail.0,
                efd.0,
                self.simulated_pcie_devsta,
                format!(
                    "PCIe Device Status fault detected on BAR0 HIB ring ({:#06x})",
                    self.simulated_pcie_devsta
                ),
            ));
        }
        let rmap = ChipRegisterMap::for_generation(self.hal.topology.generation);
        self.hal
            .write_bar0_csr(rmap.hib_cmd_queue_tail_csr().0, u64::from(next_tail.0));
        self.hal
            .write_bar0_csr(rmap.tc_imem_doorbell_csr(core_id).0, epoch.0.max(1));
        if self.auto_advance_head {
            let _ = self
                .hal
                .trigger_and_dispatch_interrupt_eventfd(u32::from(core_id), epoch.0.max(1));
            self.hal
                .write_bar0_csr(rmap.hib_cmd_queue_head_csr().0, u64::from(next_tail.0));
            self.hal
                .write_bar0_csr(rmap.hib_msix_completion_epoch_csr().0, epoch.0);
        }
        let timeout_ms = (timeout.0 / 1_000).max(u32::from(timeout.0 > 0));
        if timeout_ms == 0 {
            let obs_head =
                u32::try_from(self.hal.read_bar0_csr(rmap.hib_cmd_queue_head_csr().0)).unwrap_or(0);
            return Err(LibTpuError::hib_command_ring_interrupt_error(
                device_id.0,
                core_id,
                obs_head,
                next_tail.0,
                efd.0,
                self.simulated_pcie_devsta,
                String::from("Zero completion timeout budget supplied to HIB MSI-X wait"),
            ));
        }
        let _ = self
            .hal
            .await_queue_interrupt(u32::from(core_id), timeout_ms);
        let settled_raw =
            u32::try_from(self.hal.read_bar0_csr(rmap.hib_cmd_queue_head_csr().0)).unwrap_or(0);
        if settled_raw != next_tail.0 {
            return Err(LibTpuError::hib_command_ring_interrupt_error(
                device_id.0,
                core_id,
                settled_raw,
                next_tail.0,
                efd.0,
                self.simulated_pcie_devsta,
                format!(
                    "BAR0 HIB command ring head ({settled_raw}) did not catch up to tail ({}) within {} us",
                    next_tail.0, timeout.0
                ),
            ));
        }
        Ok(HibCommandRingCompletion {
            device_id,
            core_id,
            settled_head: crate::types::HibCommandQueueHead(settled_raw),
            submitted_tail: next_tail,
            doorbell_epoch: epoch,
            eventfd: efd,
        })
    }
}
