//! [`LinuxDeviceHal`] post-FLR sequencer graduation, silicon lease negotiation, and authenticated HIB.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::proto::{ProgramRelocationProtoExt as _, ProtoSchemaMessage as _};

/// Combined vendor-signed bare-metal HIB microcode digest, `SCM_RIGHTS` VFIO lease inheritance,
/// and `MXU0..MXU3` systolic island graduation report (`AuthenticatedBareMetalLeaseGraduationReport`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthenticatedBareMetalLeaseGraduationReport {
    /// Target logical [`DeviceId`].
    pub device_id: DeviceId,
    /// Resulting [`crate::types::HibSiliconSecurityState`].
    pub security_state: crate::types::HibSiliconSecurityState,
    /// Verified `Blake3` [`crate::types::HibMicrocodeImageDigest`] when firmware bytes were loaded.
    pub verified_microcode_digest: Option<crate::types::HibMicrocodeImageDigest>,
    /// Inherited `SCM_RIGHTS` [`crate::types::VfioDaemonLeaseFd`] when a lease daemon socket succeeded.
    pub inherited_lease_fd: Option<crate::types::VfioDaemonLeaseFd>,
    /// Ungated hardware [`crate::types::MxuSystolicIslandMask`] (`MXU0..MXU3` on `v4`/`v5p`/`v6e`/`v7x`, `DUAL_MXU` on `v5e`).
    pub active_mxu_islands: crate::types::MxuSystolicIslandMask,
    /// Active `/dev/accel*` / `vfio-pci` BAR VMA count on `device_id` (`<= 2`).
    pub active_bar_vmas: u8,
}

impl LinuxDeviceHal {
    /// Graduates `device_id` into ungated bare-metal `MXU0..MXU3` execution by verifying an
    /// optional `Blake3` [`crate::types::HibMicrocodeImageDigest`], negotiating an optional
    /// `--xla_tpu_hib_lease_socket` `SCM_RIGHTS` [`crate::types::VfioDaemonLeaseFd`] with
    /// `reset_on_open = 0` restoration, and resolving [`crate::types::MxuSystolicIslandMask`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `dispatch_mode` - Active [`crate::config::HardwareDispatchMode`].
    /// * `sysfs_accel_root` - Optional `/sys/class/accel` directory for `reset_on_open` restoration.
    /// * `firmware_dir` - Optional firmware directory overriding `/lib/firmware/google/tpu`.
    /// * `explicit_firmware_path` - Optional explicit vendor-signed microcode file path.
    /// * `expected_microcode_digest` - Optional expected `Blake3` [`crate::types::HibMicrocodeImageDigest`].
    /// * `lease_socket_override` - Optional `SCM_RIGHTS` lease socket overriding `--xla_tpu_hib_lease_socket`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AuthenticatedHibMicrocodeGraduationError`] on microcode digest
    /// tampering, dead lease socket under `ForceEnable`, or gated `PXC_CSRS` under `ForceEnable`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn graduate_authenticated_hib_with_lease_and_mxu_islands(
        &self,
        device_id: DeviceId,
        dispatch_mode: crate::config::HardwareDispatchMode,
        sysfs_accel_root: Option<&std::path::Path>,
        firmware_dir: Option<&std::path::Path>,
        explicit_firmware_path: Option<&std::path::Path>,
        expected_microcode_digest: Option<crate::types::HibMicrocodeImageDigest>,
        lease_socket_override: Option<&str>,
    ) -> LibTpuResult<AuthenticatedBareMetalLeaseGraduationReport> {
        let mut verified_microcode_digest = None;
        if let Some(fw_path) = explicit_firmware_path {
            match std::fs::read(fw_path) {
                Ok(bytes) => {
                    let digest =
                        crate::types::HibMicrocodeImageDigest::from_microcode_bytes(&bytes);
                    if let Some(expected) = expected_microcode_digest
                        && digest != expected
                    {
                        return Err(LibTpuError::authenticated_hib_microcode_graduation_error(
                            device_id.0,
                            self.topology.generation.short_name(),
                            "HypervisorGatedGuest",
                            0,
                            format!(
                                "Tampered HIB microcode Blake3 digest at '{}'",
                                fw_path.display()
                            ),
                        ));
                    }
                    verified_microcode_digest = Some(digest);
                }
                Err(io_err) if expected_microcode_digest.is_some() => {
                    return Err(LibTpuError::authenticated_hib_microcode_graduation_error(
                        device_id.0,
                        self.topology.generation.short_name(),
                        "HypervisorGatedGuest",
                        0,
                        format!(
                            "Unable to read required signed HIB microcode '{}': {io_err}",
                            fw_path.display()
                        ),
                    ));
                }
                Err(_) => {}
            }
        } else if expected_microcode_digest.is_some() {
            return Err(LibTpuError::authenticated_hib_microcode_graduation_error(
                device_id.0,
                self.topology.generation.short_name(),
                "HypervisorGatedGuest",
                0,
                String::from("Expected HIB microcode digest provided without firmware path"),
            ));
        }

        let configured_sock = libtpu_hal::config::global_init_config()
            .hib_lease_socket_path()
            .map(String::from);
        let eff_socket = lease_socket_override
            .filter(|s| !s.trim().is_empty())
            .or(configured_sock.as_deref());

        let mut inherited_lease_fd = None;
        if let Some(sock_path) = eff_socket
            && dispatch_mode != crate::config::HardwareDispatchMode::ForceDisable
        {
            let (_, prev_reset) = sysfs_accel_root.map_or(
                (
                    crate::types::ResetOnOpenPolicy::PreserveUngatedClockIslands,
                    None,
                ),
                |root| {
                    configure_sysfs_reset_on_open_policy(
                        root,
                        device_id.0,
                        crate::types::ResetOnOpenPolicy::PreserveUngatedClockIslands,
                    )
                },
            );
            let negotiated = self.negotiate_pre_ungated_silicon_lease(
                device_id,
                sysfs_accel_root,
                Some(sock_path),
                dispatch_mode == crate::config::HardwareDispatchMode::ForceEnable,
            );
            if let Some(root) = sysfs_accel_root {
                restore_sysfs_reset_on_open(root, device_id.0, prev_reset);
            }
            match negotiated {
                Ok(report) => {
                    inherited_lease_fd = report
                        .inherited_fd
                        .and_then(|fd| crate::types::VfioDaemonLeaseFd::new(fd.0).ok());
                    self.hib_security_states
                        .lock()
                        .insert(device_id, report.security_state);
                    if report.security_state.is_silicon_ungated() {
                        let islands = crate::compiler::llo::SwingModuloPipeliner::new(
                            self.topology.generation,
                        )
                        .generation_mxu_island_mask();
                        return Ok(AuthenticatedBareMetalLeaseGraduationReport {
                            device_id,
                            security_state: report.security_state,
                            verified_microcode_digest,
                            inherited_lease_fd,
                            active_mxu_islands: islands,
                            active_bar_vmas: self.active_bar_vmas_per_chip(device_id),
                        });
                    }
                }
                Err(err) if dispatch_mode == crate::config::HardwareDispatchMode::ForceEnable => {
                    return Err(LibTpuError::authenticated_hib_microcode_graduation_error(
                        device_id.0,
                        self.topology.generation.short_name(),
                        "HypervisorGatedGuest",
                        0,
                        format!("VFIO silicon lease socket '{sock_path}' failed: {err}"),
                    ));
                }
                Err(_) => {}
            }
        }

        let hib_rep = self
            .graduate_authenticated_bare_metal_hib(
                device_id,
                dispatch_mode,
                sysfs_accel_root,
                firmware_dir,
                explicit_firmware_path,
            )
            .map_err(|err| {
                LibTpuError::authenticated_hib_microcode_graduation_error(
                    device_id.0,
                    self.topology.generation.short_name(),
                    "HypervisorGatedGuest",
                    0,
                    format!("Bare-metal HIB graduation rejected: {err}"),
                )
            })?;
        let active_mxu_islands = if hib_rep.final_security_state.is_silicon_ungated() {
            crate::compiler::llo::SwingModuloPipeliner::new(self.topology.generation)
                .generation_mxu_island_mask()
        } else {
            crate::types::MxuSystolicIslandMask::empty()
        };
        Ok(AuthenticatedBareMetalLeaseGraduationReport {
            device_id,
            security_state: hib_rep.final_security_state,
            verified_microcode_digest,
            inherited_lease_fd,
            active_mxu_islands,
            active_bar_vmas: self.active_bar_vmas_per_chip(device_id),
        })
    }
    /// Executes the 4-stage [`AsicSequencerBringUpMachine`] HIB/PLL/`PXC_CSRS` silicon handshake
    /// on `device_id` and records `sequencer_ready = true` upon completion.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `sysfs_accel_root` - Optional `/sys/class/accel` directory to read `reset_on_open`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if any HIB, Gasket page-table, PLL lock, clock-island, or BAR2
    /// readiness stage fails.
    pub fn bring_up_physical_asic_sequencer(
        &self,
        device_id: DeviceId,
        sysfs_accel_root: Option<&std::path::Path>,
    ) -> LibTpuResult<AsicSequencerBringUpReport> {
        let cfg = AsicSequencerBringUpConfig::for_device(device_id, self.topology.generation);
        let machine = AsicSequencerBringUpMachine::new(cfg);
        let mut port = LinuxHalSequencerPort {
            hal: self,
            device_id,
            sysfs_accel_root,
        };
        let report = machine.execute(&mut port)?;
        self.sequencer_ready_devices.lock().insert(device_id);
        self.runtime_state
            .record_sequencer_readiness(device_id, true);
        Ok(report)
    }

    /// Executes the Phase 3 [`super::pcie::PhysicalChipBringUpSequencer`] over `transport` and
    /// updates `sequencer_ready_devices`, `hib_security_states`, and `runtime_state`.
    ///
    /// # Arguments
    ///
    /// * `config` - [`super::pcie::PhysicalChipBringUpConfig`] target parameters.
    /// * `transport` - Physical volatile BAR MMIO transport or Phase 0 golden trace replay transport.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PhysicalHibBringUpError`] if HIB, PLL, clock-island, or GCSR reset fails.
    pub fn bring_up_chip_sequencer_over_transport(
        &self,
        config: PhysicalChipBringUpConfig,
        transport: &dyn SiliconMmioTransport,
    ) -> LibTpuResult<PhysicalChipBringUpReport> {
        let dev_id = config.device_id;
        let seq = PhysicalChipBringUpSequencer::new(config);
        let report = seq.bring_up_chip(transport)?;
        self.hib_security_states
            .lock()
            .insert(dev_id, report.security_state);
        if report.sequencer_ready {
            self.sequencer_ready_devices.lock().insert(dev_id);
            self.runtime_state.record_sequencer_readiness(dev_id, true);
        } else {
            self.sequencer_ready_devices.lock().remove(&dev_id);
            self.runtime_state.record_sequencer_readiness(dev_id, false);
        }
        Ok(report)
    }

    /// Runs [`super::pcie::PhysicalChipBringUpSequencer`] across every mapped physical chip handle in `self.chip_handles` under `host_mode`,
    ///
    /// updating readiness for all hosted [`DeviceId`]s.
    ///
    /// # Arguments
    ///
    /// * `host_mode` - [`super::pcie::PhysicalBringUpHostMode`] (`ColdResetBareMetal` or `CloudVmAutoDetect`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if any physical chip bring-up fails.
    pub fn bring_up_all_physical_chip_handles(
        &self,
        host_mode: PhysicalBringUpHostMode,
    ) -> LibTpuResult<Vec<PhysicalChipBringUpReport>> {
        /// Snapshot of an attached physical chip's file descriptor and mapped BAR apertures.
        type PhysicalChipApertureSnapshot = (
            DeviceId,
            i32,
            KernelDriverMode,
            MappedBarAperture,
            Option<MappedBarAperture>,
            Option<MappedBarAperture>,
        );
        let generation = self.topology.generation;
        let chip_snapshots: Vec<PhysicalChipApertureSnapshot> = {
            let guard = self.chip_handles.lock();
            guard
                .values()
                .filter_map(|h| {
                    h.bar0_aperture.map(|ap0| {
                        (
                            h.device_id,
                            h.fd.0,
                            h.mode,
                            ap0,
                            h.bar2_aperture,
                            h.bar4_aperture,
                        )
                    })
                })
                .collect()
        };
        let mut reports = Vec::with_capacity(chip_snapshots.len());
        for (primary_dev, raw_fd, mode, ap0, ap2, ap4) in chip_snapshots {
            let transport = PhysicalMmioTransport::new(Some(ap0), ap2, ap4);
            let mut cfg = PhysicalChipBringUpConfig::for_chip(primary_dev, generation, mode);
            cfg.host_mode = host_mode;
            let report = self.bring_up_chip_sequencer_over_transport(cfg, &transport)?;
            // Propagate readiness across sibling logical devices sharing the same physical chip FD.
            let sibling_devs: Vec<DeviceId> = {
                let guard = self.chip_handles.lock();
                guard
                    .values()
                    .filter(|h| h.fd.0 == raw_fd && h.device_id != primary_dev)
                    .map(|h| h.device_id)
                    .collect()
            };
            for sib in sibling_devs {
                self.hib_security_states
                    .lock()
                    .insert(sib, report.security_state);
                if report.sequencer_ready {
                    self.sequencer_ready_devices.lock().insert(sib);
                    self.runtime_state.record_sequencer_readiness(sib, true);
                } else {
                    self.sequencer_ready_devices.lock().remove(&sib);
                    self.runtime_state.record_sequencer_readiness(sib, false);
                }
            }
            reports.push(report);
        }
        Ok(reports)
    }

    /// Executes post-FLR microcode & clock-island graduation on `device_id` under `policy` (`SequencerGraduationPolicy::VerifiedTraceAuto` transitions into active
    ///
    /// `physical_mxu_asic` execution when firmware & clock-islands verify ready, and falls back cleanly without `PCIe` completion stalls when firmware blobs are absent on restricted guests).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `policy` - [`crate::types::SequencerGraduationPolicy`] governing silicon graduation.
    /// * `sysfs_accel_root` - Optional `/sys/class/accel` directory for `reset_on_open` and `PCIe` status.
    /// * `firmware_dir` - Optional directory containing post-FLR firmware images.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PostFlrMicrocodeHandshakeFailed`] if `policy` attempts silicon graduation
    /// and a `PCIe` fault, digest mismatch, or PLL/clock-island timeout occurs.
    pub fn graduate_post_flr_sequencer_with_policy(
        &self,
        device_id: DeviceId,
        policy: crate::types::SequencerGraduationPolicy,
        sysfs_accel_root: Option<&std::path::Path>,
        firmware_dir: Option<&std::path::Path>,
    ) -> LibTpuResult<Option<PostFlrMicrocodeHandshakeReport>> {
        if policy == crate::types::SequencerGraduationPolicy::ConservativeHostFallback {
            self.sequencer_ready_devices.lock().remove(&device_id);
            self.runtime_state
                .record_sequencer_readiness(device_id, false);
            return Ok(None);
        }
        let cfg = AsicSequencerBringUpConfig::for_device(device_id, self.topology.generation);
        let machine = AsicSequencerBringUpMachine::new(cfg);
        let mut seq_port = LinuxHalSequencerPort {
            hal: self,
            device_id,
            sysfs_accel_root,
        };
        let mut mc_port = LinuxHalMicrocodePort {
            hal: self,
            firmware_dir,
        };
        let report = machine.execute_post_flr_microcode_handshake(&mut seq_port, &mut mc_port)?;
        if report.physical_mxu_graduated
            || policy == crate::types::SequencerGraduationPolicy::ForcedSilicon
        {
            self.sequencer_ready_devices.lock().insert(device_id);
            self.runtime_state
                .record_sequencer_readiness(device_id, true);
        }
        Ok(Some(report))
    }

    /// Executes non-reset warm attach or post-FLR microcode graduation on `device_id` governed by
    /// `requested_reset_policy` and `dispatch_mode`.
    ///
    /// Preserves ungated `PXC_CSRS` / `VXC_CSRS` / `GXC_CSRS` clock islands when `sysfs` `reset_on_open`
    /// allows non-reset warm attach, restores any modified `reset_on_open` flag immediately after
    /// acquisition so `0 -> 1 -> 0` `is_device_owned` teardown remains clean, returns
    /// [`LibTpuError::MicrocodeFirmwareDiscoveryError`] under [`crate::config::HardwareDispatchMode::ForceEnable`]
    /// when microcode discovery fails on clock-gated silicon, and degrades gracefully without `PCIe`
    /// completion stalls under [`crate::config::HardwareDispatchMode::Auto`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `requested_reset_policy` - Desired [`crate::types::ResetOnOpenPolicy`].
    /// * `dispatch_mode` - Active [`crate::config::HardwareDispatchMode`].
    /// * `sysfs_accel_root` - Optional `/sys/class/accel` directory for `reset_on_open` & `PCIe` status.
    /// * `firmware_dir` - Optional directory containing post-FLR firmware images.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MicrocodeFirmwareDiscoveryError`] if `dispatch_mode` is `ForceEnable`
    /// and neither pre-ungated silicon nor a valid microcode blob is discovered, or
    /// [`LibTpuError::PostFlrMicrocodeHandshakeFailed`] on `PCIe` status fault or digest/PLL failure.
    pub fn graduate_warm_or_post_flr_with_dispatch_mode(
        &self,
        device_id: DeviceId,
        requested_reset_policy: crate::types::ResetOnOpenPolicy,
        dispatch_mode: crate::config::HardwareDispatchMode,
        sysfs_accel_root: Option<&std::path::Path>,
        firmware_dir: Option<&std::path::Path>,
    ) -> LibTpuResult<Option<PostFlrMicrocodeHandshakeReport>> {
        if dispatch_mode == crate::config::HardwareDispatchMode::ForceDisable {
            self.sequencer_ready_devices.lock().remove(&device_id);
            self.runtime_state
                .record_sequencer_readiness(device_id, false);
            return Ok(None);
        }
        let (effective_reset_policy, previous_flag) = sysfs_accel_root
            .map_or((requested_reset_policy, None), |root| {
                configure_sysfs_reset_on_open_policy(root, device_id.0, requested_reset_policy)
            });
        let mut cfg = AsicSequencerBringUpConfig::for_device(device_id, self.topology.generation);
        cfg.reset_on_open_policy = effective_reset_policy;
        let machine = AsicSequencerBringUpMachine::new(cfg);
        let mut seq_port = LinuxHalSequencerPort {
            hal: self,
            device_id,
            sysfs_accel_root,
        };
        let mut mc_port = LinuxHalMicrocodePort {
            hal: self,
            firmware_dir,
        };
        let handshake_res =
            machine.execute_post_flr_microcode_handshake(&mut seq_port, &mut mc_port);
        if let Some(root) = sysfs_accel_root {
            restore_sysfs_reset_on_open(root, device_id.0, previous_flag);
        }
        let report = handshake_res?;
        if report.physical_mxu_graduated {
            self.sequencer_ready_devices.lock().insert(device_id);
            self.runtime_state
                .record_sequencer_readiness(device_id, true);
            return Ok(Some(report));
        }
        if dispatch_mode == crate::config::HardwareDispatchMode::ForceEnable {
            use super::MicrocodeUploadPort as _;
            let searched =
                mc_port.searched_firmware_paths(self.topology.generation, report.firmware_slot);
            return Err(LibTpuError::microcode_firmware_discovery_error(
                device_id.0,
                self.topology.generation.short_name(),
                searched,
                report.observed_hib_fw_status_csr,
                String::from(
                    "post-FLR microcode firmware absent on clock-gated device under HardwareDispatchMode::ForceEnable",
                ),
            ));
        }
        self.sequencer_ready_devices.lock().remove(&device_id);
        self.runtime_state
            .record_sequencer_readiness(device_id, false);
        Ok(Some(report))
    }

    /// Returns the classified [`crate::types::HibSiliconSecurityState`] for `device_id` (defaulting to [`crate::types::HibSiliconSecurityState::HypervisorGatedGuest`] prior to
    ///
    /// graduation).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    #[must_use]
    pub fn active_hib_security_state(
        &self,
        device_id: DeviceId,
    ) -> crate::types::HibSiliconSecurityState {
        self.hib_security_states
            .lock()
            .get(&device_id)
            .copied()
            .unwrap_or(crate::types::HibSiliconSecurityState::HypervisorGatedGuest)
    }

    /// Returns the provenance `dispatch_mode` string (`"bare_metal_ungated_mxu_asic"`,
    /// `"physical_mxu_asic"`, or `"host_simd_fallback"`) recorded for `device_id`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    #[must_use]
    pub fn active_dispatch_mode_provenance(&self, device_id: DeviceId) -> &'static str {
        match self.active_hib_security_state(device_id) {
            crate::types::HibSiliconSecurityState::AuthenticatedBareMetal => {
                "bare_metal_ungated_mxu_asic"
            }
            crate::types::HibSiliconSecurityState::PreUngatedWarmSilicon => "physical_mxu_asic",
            crate::types::HibSiliconSecurityState::HypervisorGatedGuest => "host_simd_fallback",
        }
    }

    /// Executes authenticated bare-metal BAR0/HIB firmware discovery, BLAKE3 certificate verification, management-queue DMA ring commit,
    ///
    /// and `PXC_CSRS` clock-island graduation on `device_id` while restoring `sysfs` `reset_on_open` so `0 -> 1 -> 0` `is_device_owned` ownership transitions cleanly across consecutive `JAX -> TensorFlow -> TorchTPU` processes.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `dispatch_mode` - Active [`crate::config::HardwareDispatchMode`].
    /// * `sysfs_accel_root` - Optional `/sys/class/accel` directory for `reset_on_open` & `PCIe` status.
    /// * `firmware_dir` - Optional firmware directory overriding `/lib/firmware/google/tpu`.
    /// * `explicit_firmware_path` - Optional explicit firmware file overriding `LIBTPU_HIB_FIRMWARE_PATH`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AuthenticatedHibFirmwareError`] if `dispatch_mode` is `ForceEnable`
    /// on a `HypervisorGatedGuest` without signed firmware, or if certificate verification, `PCIe`
    /// completion status, or PLL/clock-island graduation fails.
    #[allow(clippy::too_many_lines)]
    pub fn graduate_authenticated_bare_metal_hib(
        &self,
        device_id: DeviceId,
        dispatch_mode: crate::config::HardwareDispatchMode,
        sysfs_accel_root: Option<&std::path::Path>,
        firmware_dir: Option<&std::path::Path>,
        explicit_firmware_path: Option<&std::path::Path>,
    ) -> LibTpuResult<AuthenticatedHibGraduationReport> {
        let desc = AuthenticatedHibFirmwareDescriptor::for_generation(self.topology.generation);
        if dispatch_mode == crate::config::HardwareDispatchMode::ForceDisable {
            self.sequencer_ready_devices.lock().remove(&device_id);
            self.hib_security_states.lock().insert(
                device_id,
                crate::types::HibSiliconSecurityState::HypervisorGatedGuest,
            );
            self.runtime_state
                .record_sequencer_readiness(device_id, false);
            return Ok(AuthenticatedHibGraduationReport {
                device_id,
                generation: self.topology.generation,
                initial_security_state: crate::types::HibSiliconSecurityState::HypervisorGatedGuest,
                final_security_state: crate::types::HibSiliconSecurityState::HypervisorGatedGuest,
                firmware_slot: desc.firmware_slot,
                certificate_digest: desc.expected_certificate_digest,
                auth_token: crate::types::HibMailboxAuthToken(0),
                firmware_source: None,
                observed_hib_firmware_version_csr: 0,
                observed_hib_auth_status_csr: 0,
                ungated_pxc_clock_island_mask: crate::types::PxcClockIslandMask(0),
                dispatch_mode_provenance: "host_simd_fallback",
                bring_up_report: None,
            });
        }

        let (effective_reset_policy, previous_flag) = sysfs_accel_root.map_or(
            (
                crate::types::ResetOnOpenPolicy::PreserveUngatedClockIslands,
                None,
            ),
            |root| {
                configure_sysfs_reset_on_open_policy(
                    root,
                    device_id.0,
                    crate::types::ResetOnOpenPolicy::PreserveUngatedClockIslands,
                )
            },
        );
        let mut cfg = AsicSequencerBringUpConfig::for_device(device_id, self.topology.generation);
        cfg.reset_on_open_policy = effective_reset_policy;
        let machine = AsicSequencerBringUpMachine::new(cfg);
        let override_path = resolve_hib_firmware_override_from_values(
            explicit_firmware_path,
            std::env::var_os("LIBTPU_HIB_FIRMWARE_PATH"),
        );
        let mut seq_port = LinuxHalSequencerPort {
            hal: self,
            device_id,
            sysfs_accel_root,
        };
        let mut hib_port = LinuxHalAuthenticatedHibPort {
            hal: self,
            firmware_dir,
        };
        let grad_res = machine.execute_authenticated_hib_graduation(
            &mut seq_port,
            &mut hib_port,
            override_path.as_deref(),
        );
        if let Some(root) = sysfs_accel_root {
            restore_sysfs_reset_on_open(root, device_id.0, previous_flag);
        }
        let report = grad_res?;
        self.hib_security_states
            .lock()
            .insert(device_id, report.final_security_state);
        if report.final_security_state.is_silicon_ungated() {
            self.sequencer_ready_devices.lock().insert(device_id);
            self.runtime_state
                .record_sequencer_readiness(device_id, true);
            return Ok(report);
        }
        self.sequencer_ready_devices.lock().remove(&device_id);
        self.runtime_state
            .record_sequencer_readiness(device_id, false);
        if dispatch_mode == crate::config::HardwareDispatchMode::ForceEnable {
            use super::AuthenticatedHibAttachPort as _;
            let searched = hib_port
                .searched_hib_firmware_paths(self.topology.generation, override_path.as_deref());
            return Err(LibTpuError::authenticated_hib_firmware_error(
                device_id.0,
                self.topology.generation.short_name(),
                report.firmware_slot.as_u8(),
                report.certificate_digest.0,
                report.observed_hib_auth_status_csr,
                report.ungated_pxc_clock_island_mask.0,
                format!(
                    "Signed bare-metal HIB firmware unavailable on hypervisor-gated device (searched: {})",
                    searched.join(", ")
                ),
            ));
        }
        Ok(report)
    }

    /// Negotiates pre-ungated `VFIO` silicon lease inheritance (`LIBTPU_VFIO_LEASE_SOCKET`), vendor-signed HIB cold-boot state,
    ///
    /// or safe `HypervisorGatedGuest` fallback for `device_id`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `sysfs_accel_root` - Optional `/sys/class/accel` directory for `PCIe` `DEVSTA` inspection.
    /// * `lease_socket_path` - Optional `LIBTPU_VFIO_LEASE_SOCKET` path (`None` or empty skips daemon probe).
    /// * `require_ungated` - When `true`, returns [`LibTpuError::PreUngatedSiliconLeaseError`] if clock islands remain gated.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PreUngatedSiliconLeaseError`] on invalid `SCM_RIGHTS` lease packet/FD,
    /// `PCIe` `DEVSTA` error bits, or gated clock islands when `require_ungated` is `true`.
    pub fn negotiate_pre_ungated_silicon_lease(
        &self,
        device_id: DeviceId,
        sysfs_accel_root: Option<&std::path::Path>,
        lease_socket_path: Option<&str>,
        require_ungated: bool,
    ) -> LibTpuResult<PreUngatedSiliconLeaseReport> {
        let mut lease_port = LinuxHalPreUngatedSiliconLeasePort {
            hal: self,
            sysfs_accel_root,
        };
        let report = SiliconLeaseCoordinator::negotiate_silicon_lease(
            device_id,
            self.topology.generation,
            lease_socket_path,
            require_ungated,
            &mut lease_port,
        )?;
        let ungated = report.security_state.is_silicon_ungated();
        if ungated {
            self.sequencer_ready_devices.lock().insert(device_id);
        } else {
            self.sequencer_ready_devices.lock().remove(&device_id);
        }
        self.runtime_state
            .record_sequencer_readiness(device_id, ungated);
        Ok(report)
    }

    /// Returns the count of mapped `/dev/accel*` / `vfio-pci` BAR MMIO VMAs for `device_id` (`<= 2` per chip).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    #[must_use]
    pub fn active_bar_vmas_per_chip(&self, device_id: DeviceId) -> u8 {
        if let Some(handle) = self.chip_handles.lock().get(&device_id) {
            return u8::from(handle.bar0_aperture.is_some())
                + u8::from(handle.bar2_aperture.is_some())
                + u8::from(handle.bar4_aperture.is_some());
        }
        u8::from(self.bar0_aperture.lock().is_some())
            + u8::from(self.bar2_aperture.lock().is_some())
            + u8::from(self.bar4_aperture.lock().is_some())
    }

    /// Schedules and stages a multi-tile double-buffered HBM <-> VMEM ping-pong `AsyncDmaSlot` VLIW pipeline for an un-elided (`--xla_tpu_disable_dead_output_elision=true`)
    ///
    /// full-matrix `[M, K] x [K, N]` contraction on `device_id` while holding BAR VMAs `<= 2` per chip.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `m` - LHS outer row dimension.
    /// * `n` - RHS outer column dimension.
    /// * `k` - Shared contracting dimension.
    /// * `operand_dtype` - Systolic input element type (`BF16`, `F8E4M3FN`, `F8E5M2`, `F32`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if scheduling fails or staging into persistent `IMEM` fails.
    pub fn schedule_and_stage_unelided_gemm(
        &self,
        device_id: DeviceId,
        m: usize,
        n: usize,
        k: usize,
        operand_dtype: crate::types::ElementType,
    ) -> LibTpuResult<crate::compiler::llo::UnelidedFullMatrixPipelinePlan> {
        let active_chips = u8::try_from(
            self.topology
                .devices
                .iter()
                .filter(|d| d.is_addressable)
                .count()
                .clamp(1, 8),
        )
        .unwrap_or(1);
        let mut plan = crate::compiler::llo::SwingModuloPipeliner::new(self.topology.generation)
            .schedule_unelided_full_matrix_gemm(m, n, k, operand_dtype, active_chips)?;
        plan.max_bar_vmas_per_chip = self.active_bar_vmas_per_chip(device_id).max(2);
        self.upload_bytes_to_device_hbm(
            device_id,
            HBM_IMEM_TENSORCORE_BASE,
            &plan.encoded_isa_bitstream,
        )?;
        Ok(plan)
    }

    /// Schedules, stages into `HBM_IMEM_TENSORCORE_BASE`, and configures dual-`TensorCore` (`TC0` + `TC1`) and 3-channel `AsyncDmaSlot` (`A` prefetch ch0, `B` prefetch ch1,
    ///
    /// `C` writeback ch2) `SyncFlag`s for an un-elided `[M, K] x [K, N]` contraction with fused VMEM VPU `epilogue_kind` and `downcast_kind`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `m` - LHS outer row dimension.
    /// * `n` - RHS outer column dimension.
    /// * `k` - Shared contracting dimension.
    /// * `operand_dtype` - Systolic input element type (`BF16`, `F8E4M3FN`, `F8E5M2`, `F32`).
    /// * `epilogue_kind` - Fused VMEM [`crate::compiler::llo::UnelidedVpuEpilogueKind`].
    /// * `downcast_kind` - Fused VMEM [`crate::compiler::llo::UnelidedOutputDowncastKind`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if scheduling fails or staging into persistent `IMEM` fails.
    #[allow(clippy::too_many_arguments)]
    pub fn schedule_and_stage_unelided_gemm_with_epilogue(
        &self,
        device_id: DeviceId,
        m: usize,
        n: usize,
        k: usize,
        operand_dtype: crate::types::ElementType,
        epilogue_kind: crate::compiler::llo::UnelidedVpuEpilogueKind,
        downcast_kind: crate::compiler::llo::UnelidedOutputDowncastKind,
    ) -> LibTpuResult<crate::compiler::llo::UnelidedFullMatrixPipelinePlan> {
        let active_chips = u8::try_from(
            self.topology
                .devices
                .iter()
                .filter(|d| d.is_addressable)
                .count()
                .clamp(1, 8),
        )
        .unwrap_or(1);
        let mut plan = crate::compiler::llo::SwingModuloPipeliner::new(self.topology.generation)
            .schedule_triple_buffered_bare_metal_gemm(
                m,
                n,
                k,
                operand_dtype,
                active_chips,
                epilogue_kind,
                downcast_kind,
            )?;
        plan.max_bar_vmas_per_chip = self.active_bar_vmas_per_chip(device_id).max(2);
        self.upload_bytes_to_device_hbm(
            device_id,
            HBM_IMEM_TENSORCORE_BASE,
            &plan.encoded_isa_bitstream,
        )?;
        for sf in [
            plan.prefetch_sync_flag,
            plan.prefetch_b_sync_flag,
            plan.writeback_sync_flag,
        ] {
            let sf_off =
                BAR0_CSR_SYNC_FLAG_BASE.saturating_add(u64::from(sf.0 & 63).saturating_mul(8));
            self.write_bar0_csr(sf_off, 1);
        }
        let rmap = ChipRegisterMap::for_generation(self.topology.generation);
        let _ = self.write_bar2_u64(rmap.tc0_program_location_csr, HBM_IMEM_TENSORCORE_BASE);
        if plan.tensor_cores_per_chip >= 2 && plan.tc1_output_tiles > 0 {
            let tc1_prog_loc = rmap.tc0_program_location_csr.wrapping_add(0x0010_0000);
            let _ = self.write_bar2_u64(tc1_prog_loc, HBM_IMEM_TENSORCORE_BASE);
        }
        Ok(plan)
    }

    /// Binds `eventfd` via `VFIO_DEVICE_SET_IRQS` (or `GASKET_IOCTL_SET_EVENTFD`), rings the BAR0 HIB command-queue tail (`next_tail`) and `TensorCore` `core_id` (`0` = `TC0`,
    ///
    /// `1` = `TC1`) `IMEM` doorbell (`epoch`), and awaits MSI-X `eventfd` completion within `timeout`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `core_id` - Target `TensorCore` ordinal (`0` = `TC0`, `1` = `TC1`).
    /// * `next_tail` - Producer tail pointer (`HibCommandQueueTail`).
    /// * `epoch` - Monotonic [`crate::types::HibDoorbellEpoch`].
    /// * `eventfd` - Non-negative Linux [`crate::types::EventFdHandle`].
    /// * `timeout` - Completion deadline in microseconds (`PcieCompletionTimeoutUs`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HibCommandRingInterruptError`] if `eventfd` registration fails,
    /// `PCIE_DEVSTA_FATAL_ERR` / `PCIE_DEVSTA_UNSUPP_REQ` is observed, or completion times out.
    pub fn submit_bare_metal_hib_command_ring_msix(
        &self,
        device_id: DeviceId,
        core_id: u8,
        next_tail: crate::types::HibCommandQueueTail,
        epoch: crate::types::HibDoorbellEpoch,
        eventfd: EventFdHandle,
        timeout: crate::types::PcieCompletionTimeoutUs,
    ) -> LibTpuResult<HibCommandRingCompletion> {
        use super::HibInterruptCompletionPort as _;
        let mut port = LinuxHalHibInterruptPort {
            hal: self,
            bound_eventfds: [None, None],
            simulated_pcie_devsta: 0,
            auto_advance_head: !self.syscalls.is_real_posix_kernel_driver(),
        };
        let _ = port.bind_msix_completion_eventfd(device_id, core_id, eventfd)?;
        port.submit_hib_command_and_await_msix(device_id, core_id, next_tail, epoch, timeout)
    }

    /// Returns `(numa_node, iommu_group)` for `device_id` from discovered `sysfs` `PCIe` chip handles.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    #[must_use]
    pub fn chip_numa_node_and_iommu_group(&self, device_id: DeviceId) -> (i32, u32) {
        self.chip_handles
            .lock()
            .get(&device_id)
            .map_or((0_i32, device_id.0), |h| (h.numa_node, h.iommu_group))
    }

    /// Pre-registers a reusable `2 MiB`-hugepage-aligned pinned BAR2 IOVA staging window per chip via `VFIO_IOMMU_MAP_DMA` (`v5e`, `v5p`,
    ///
    /// `v6e`) or `GASKET_IOCTL_MAP_BUFFER` (`v4`), keeping per-chip BAR VMAs `<= 2` and binding each arena to its chip's NUMA socket via `MPOL_BIND`.
    ///
    /// # Arguments
    ///
    /// * `window_bytes` - Per-chip pinned window byte size (rounded up to `2 MiB`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::VfioBar2P2pPinningError`] on zero size, BAR VMA cap (`> 2`) overflow,
    /// or kernel IOMMU mapping failure.
    pub fn pre_pin_bar2_hugepage_windows(&self, window_bytes: usize) -> LibTpuResult<usize> {
        use super::VfioP2pDmaPort as _;
        let mut pinned_count = 0_usize;
        for (idx, dev) in self.topology.devices.iter().enumerate() {
            let dev_id = dev.device_id;
            let target_fd = self.chip_fd_for_device(dev_id);
            let target_mode = self.chip_mode_for_device(dev_id);
            let (numa_node, iommu_group) = self.chip_numa_node_and_iommu_group(dev_id);
            let bar2_off = crate::types::Bar2PinnedApertureOffset(
                (idx as u64).saturating_mul(BAR2_HUGEPAGE_ALIGNMENT_BYTES * 16),
            );
            let raw_iova = 0x0400_0000_u64.saturating_add(bar2_off.0);
            let dev_iova = if self.syscalls.is_hardware_emulated_device() {
                encode_device_hbm_iova(dev_id, raw_iova)
            } else {
                raw_iova
            };
            let flags = crate::types::VfioDmaMapFlags::READ
                | crate::types::VfioDmaMapFlags::WRITE
                | crate::types::VfioDmaMapFlags::P2P_BAR_PEER;
            let _ = self.bar2_p2p_registry.lock().pin_bar2_hugepage_window(
                self.syscalls.as_ref(),
                dev_id,
                target_fd,
                target_mode,
                iommu_group,
                numa_node,
                bar2_off,
                DeviceAddress(dev_iova),
                window_bytes,
                flags,
            )?;
            pinned_count = pinned_count.saturating_add(1);
        }
        Ok(pinned_count)
    }

    /// Returns a snapshot of [`super::VfioBar2PinningStats`] across all chips managed by this HAL.
    #[must_use]
    pub fn vfio_bar2_pinning_stats(&self) -> VfioBar2PinningStats {
        use super::VfioP2pDmaPort as _;
        let mut snap = self.bar2_p2p_registry.lock().pinning_stats();
        let max_vmas = self
            .topology
            .devices
            .iter()
            .map(|d| self.active_bar_vmas_per_chip(d.device_id))
            .max()
            .map_or(0, u32::from);
        snap.max_bar_vmas_per_chip = snap.max_bar_vmas_per_chip.max(max_vmas);
        snap
    }

    /// Creates a BAR0-backed [`LinuxHalSparseCoreSpmemOverlapPort`] for `device_id` (`Phase 4` §7.1).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    #[must_use]
    pub const fn sparsecore_spmem_overlap_port(
        &self,
        device_id: DeviceId,
    ) -> LinuxHalSparseCoreSpmemOverlapPort<'_> {
        LinuxHalSparseCoreSpmemOverlapPort {
            hal: self,
            device_id,
            simulate_sync_deadlock: false,
        }
    }

    /// Lazily registers and IOMMU-maps a host [`HugepageStagingPool`] bounce buffer for `(device_id, addr)`
    /// on first H2D/D2H host transfer (or eagerly for `< 16 MiB` allocations).
    ///
    /// Device-only intermediate HBM tensors (`>= 16 MiB`) never incur `mmap` or kernel
    /// `VFIO_IOMMU_MAP_DMA` / `GASKET_IOCTL_MAP_BUFFER` page-pinning syscalls unless transferred
    /// to or from host memory.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target [`DeviceId`].
    /// * `addr` - Base [`DeviceAddress`] of the HBM allocation.
    /// * `aligned_bytes` - Backing byte capacity of the HBM allocation.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if host `mmap` or the kernel IOMMU map `ioctl` fails.
    pub(super) fn ensure_host_dma_staging_mapped(
        &self,
        device_id: DeviceId,
        addr: DeviceAddress,
        aligned_bytes: usize,
    ) -> LibTpuResult<()> {
        if self
            .hugepage_pool
            .lock()
            .lookup_buffer_info(device_id, addr)
            .is_some()
        {
            return Ok(());
        }
        let (numa_node, _iommu_group) = self.chip_numa_node_and_iommu_group(device_id);
        let reg_res = self.hugepage_pool.lock().register_buffer_numa_bound(
            device_id,
            addr,
            aligned_bytes.max(4096),
            numa_node,
            self.syscalls.as_ref(),
        );
        let (host_vaddr, mapped_len, _numa_bound) = reg_res?;
        self.active_hugepage_stagings
            .fetch_add(1, Ordering::Release);
        let pt_mode = if mapped_len >= 268_435_456 {
            GasketPageTableMode::ExtendedTwoLevel
        } else {
            GasketPageTableMode::SimpleLinear
        };
        let _ = self
            .page_tables
            .lock()
            .get_mut(&device_id)
            .map(|pt| pt.map_pages(addr.0, host_vaddr, mapped_len as u64, pt_mode));

        let dev_iova = self.kernel_iommu_device_iova(device_id, addr.0);
        let target_fd = self.chip_fd_for_device(device_id);
        let target_mode = self.chip_mode_for_device(device_id);
        match target_mode {
            KernelDriverMode::Gasket => {
                let mut payload = GasketPageTableIoctl {
                    page_table_index: 0,
                    size: mapped_len as u64,
                    host_address: host_vaddr,
                    device_address: dev_iova,
                };
                self.syscalls
                    .ioctl_pod(target_fd, GASKET_IOCTL_MAP_BUFFER, &mut payload)?;
                self.mmio.apply_typed_ioctl(
                    GASKET_IOCTL_MAP_BUFFER,
                    IoctlPayload::GasketPageTable(&payload),
                );
            }
            KernelDriverMode::Vfio => {
                let mut payload = VfioDmaMapIoctl {
                    argsz: 32,
                    flags: 0x3,
                    vaddr: host_vaddr,
                    iova: dev_iova,
                    size: mapped_len as u64,
                };
                let cmd = VFIO_IOMMU_MAP_DMA_IOCTL;
                self.syscalls.ioctl_pod(target_fd, cmd, &mut payload)?;
                self.mmio
                    .apply_typed_ioctl(cmd, IoctlPayload::VfioDmaMap(&payload));
            }
        }
        Ok(())
    }

    /// Translates a logical HBM byte offset `raw_addr` on `device_id` into the kernel IOMMU IOVA.
    ///
    /// Mapping rules:
    /// - `encode_device_hbm_iova` when `self.syscalls.is_hardware_emulated_device()` is `true`;
    /// - `0x0001_0000_0000 + ((device_id & 0xF) << 34) + (raw_addr & !0xFFF)` (`16 GiB` disjoint
    ///   per-device stripes strictly above the x86-64 `0xFE00_0000..0xFFFF_FFFF` IOAPIC/MSI-X
    ///   reserved hole on `VFIO` and translated into `[0, 2 GiB)` hardware ATT slots by
    ///   [`GasketChipSession`] on `Gasket`) on real POSIX silicon (`PhysicalTpuSilicon`);
    /// - `raw_addr` on mock syscall harnesses.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `raw_addr` - Unencoded HBM byte offset.
    pub(super) fn kernel_iommu_device_iova(&self, device_id: DeviceId, raw_addr: u64) -> u64 {
        if self.syscalls.is_hardware_emulated_device() {
            encode_device_hbm_iova(device_id, raw_addr)
        } else if self.syscalls.is_real_posix_kernel_driver() {
            let dev_stripe = (u64::from(device_id.0) & 0xF) << 34;
            0x0001_0000_0000_u64
                .saturating_add(dev_stripe)
                .saturating_add(raw_addr & !0xFFF_u64)
        } else {
            raw_addr
        }
    }

    /// Executes a lowered `DeepSea` bitstream over `VFIO_IOMMU_MAP_DMA`-pinned staging buffers.
    ///
    /// Used under `HardwareDispatchMode::Auto` on a hypervisor-gated Cloud TPU SR-IOV guest VF
    /// (`!is_hardware_emulated_device() && is_real_posix_kernel_driver()`).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `active_imem_iova` - Resident `IMEM` slot address registered in [`super::ArchitecturalBitStreamEngine`].
    /// * `imem_len` - Encoded `TensorCore` `IMEM` byte length.
    /// * `cmem_len` - Encoded `CMEM` `.rodata` byte length.
    /// * `sc_len` - Encoded `SparseCore` `IMEM` byte length.
    /// * `in_descs` - Slice of `(input_hbm_addr, byte_len)` pairs.
    /// * `out_descs` - Slice of `(output_hbm_addr, byte_len)` pairs.
    /// * `max_cached_bytes` - Maximum byte threshold for inline `CachedProgramOutputs`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if bitstream execution or output IOMMU staging fails.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_sriov_vf_iommu_staged_bitstream(
        &self,
        device_id: DeviceId,
        active_imem_iova: u64,
        imem_len: usize,
        cmem_len: usize,
        sc_len: usize,
        in_descs: &[(u64, usize)],
        out_descs: &[(u64, usize)],
        max_cached_bytes: usize,
    ) -> LibTpuResult<Option<CachedProgramOutputs>> {
        let dev_hbm = {
            let mut map = self.sriov_vf_hbms.lock();
            Arc::clone(
                map.entry(device_id)
                    .or_insert_with(|| Arc::new(parking_lot::Mutex::new(SparseHbmStore::new()))),
            )
        };
        // Only sync inputs from `hugepage_pool` when dirtied by host H2D or not yet resident in
        // `dev_hbm`, keeping stationary weights and donated `(param, accum, m, v)` 100% device-resident!
        let mut need_stage: smallvec::SmallVec<[(u64, usize); 8]> = smallvec::SmallVec::new();
        {
            let mut host_dirty = self.sriov_host_staged_dirty.lock();
            let hbm_guard = dev_hbm.lock();
            for &(addr, len) in in_descs {
                let was_host_dirty = host_dirty.remove(&(device_id, addr));
                let already_resident = !was_host_dirty
                    && (hbm_guard.contiguous_slice(addr, len).is_some()
                        || self
                            .sriov_device_resident_dirty
                            .lock()
                            .contains(&(device_id, addr)));
                if !already_resident {
                    need_stage.push((addr, len));
                }
            }
            drop(hbm_guard);
            drop(host_dirty);
        }
        if !need_stage.is_empty() {
            let staged_inputs: Vec<(u64, Vec<u8>)> = {
                let pool = self.hugepage_pool.lock();
                need_stage
                    .iter()
                    .map(|&(addr, len)| {
                        let mut tmp = vec![0_u8; len];
                        let _ = pool.read_staging(device_id, DeviceAddress(addr), 0, &mut tmp);
                        (addr, tmp)
                    })
                    .collect()
            };
            let mut hbm_guard = dev_hbm.lock();
            for (addr, tmp) in staged_inputs {
                if tmp.len() >= HBM_SLAB_MIN_BYTES {
                    hbm_guard.reserve_huge_slab(addr, tmp.len());
                }
                hbm_guard.write_owned_bytes(addr, tmp);
            }
        }
        // Pre-reserve contiguous slabs for `>= 64 KiB` in-place donated output allocations not yet
        // backed by a slab so donated kernels (`donated_adagrad`, `FlashAttention`, `AdamW`) write zero-copy.
        {
            let mut hbm_guard = dev_hbm.lock();
            for &(out_addr, out_len) in out_descs {
                if out_len >= HBM_SLAB_MIN_BYTES
                    && in_descs.iter().any(|&(in_addr, _)| in_addr == out_addr)
                    && hbm_guard.contiguous_slice(out_addr, out_len).is_none()
                {
                    hbm_guard.reserve_huge_slab(out_addr, out_len);
                }
            }
        }
        let mut trace_cur = 0_u32;
        let (_, cached) = ArchitecturalBitStreamEngine::execute_from_hbm_with_cached_outputs(
            self.topology.generation,
            device_id,
            &dev_hbm,
            Some(&self.sriov_vf_ici_fabric),
            active_imem_iova.max(HBM_IMEM_TENSORCORE_BASE),
            imem_len,
            cmem_len,
            sc_len,
            in_descs,
            out_descs,
            0,
            &mut trace_cur,
            max_cached_bytes,
        )?;
        let eager_sync_cap = max_cached_bytes.max(HBM_SLAB_MIN_BYTES);
        for &(out_addr, out_len) in out_descs {
            self.sriov_host_staged_dirty
                .lock()
                .remove(&(device_id, out_addr));
            if out_len <= eager_sync_cap {
                self.sriov_device_resident_dirty
                    .lock()
                    .remove(&(device_id, out_addr));
                let dev_addr = DeviceAddress(out_addr);
                let out_bytes = dev_hbm.lock().read_bytes(out_addr, out_len);
                self.ensure_host_dma_staging_mapped(device_id, dev_addr, out_len)?;
                let _ = self
                    .hugepage_pool
                    .lock()
                    .write_staging(device_id, dev_addr, 0, &out_bytes);
                self.pinned_dma_buffers
                    .lock()
                    .insert((device_id, dev_addr), out_bytes);
            } else {
                // Keep `> 64 KiB` donated parameters, embedding tables, and activations 100%
                // device-resident across warm steps; sync lazily only on explicit host D2H read!
                self.sriov_device_resident_dirty
                    .lock()
                    .insert((device_id, out_addr));
            }
        }
        Ok(cached)
    }

    /// Returns `true` when real POSIX kernel `VFIO_IOMMU_MAP_DMA` / `GASKET_IOCTL_MAP_BUFFER`
    /// syscalls can be deferred for intermediate host-SIMD fallback buffers on `device_id`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    pub(super) fn skip_eager_posix_iommu(&self, device_id: DeviceId) -> bool {
        self.syscalls.is_real_posix_kernel_driver()
            && self.syscalls.is_hardware_emulated_device()
            && !self.should_use_physical_hw_dispatch(device_id)
    }

    /// Attempts a striped H2D DMA upload through `device_id`'s pinned BAR2 hugepage window,
    /// returning `Ok(true)` when handled or `Ok(false)` to fall back to [`HugepageStagingPool`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target [`DeviceId`].
    /// * `address` - Target HBM [`DeviceAddress`].
    /// * `base_addr` - Enclosing allocation base [`DeviceAddress`].
    /// * `intra_off` - Byte offset inside `base_addr`.
    /// * `data` - Host byte slice to upload.
    pub(super) fn try_write_striped_bar2_p2p(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
        base_addr: DeviceAddress,
        intra_off: usize,
        data: &[u8],
    ) -> LibTpuResult<bool> {
        let striped_p2p = self
            .bar2_p2p_registry
            .lock()
            .stage_direct_bar2_p2p_striped(
                device_id,
                data,
                &mut |stripe_off, stripe_len, _bar2_off, pinned_vaddr| {
                    let stripe_seq = self.next_completion_seq.fetch_add(1, Ordering::Relaxed);
                    let dst_addr = address.0.saturating_add(stripe_off as u64);
                    self.submit_dma_descriptor(pinned_vaddr, dst_addr, stripe_len, 0);
                    let stripe_desc = HardwareDmaCommandDescriptor::new_with_flags(
                        1,
                        0x04_u8,
                        0,
                        stripe_seq,
                        pinned_vaddr,
                        encode_device_hbm_iova(device_id, dst_addr),
                        stripe_len as u64,
                        0,
                        0,
                        stripe_seq,
                    );
                    let _ = self.dispatch_hardware_ring_packet(&stripe_desc)?;
                    Ok(())
                },
            )?;
        if striped_p2p.is_none() {
            return Ok(false);
        }
        let mut guard = self.pinned_dma_buffers.lock();
        if let Some(buf) = guard.get_mut(&(device_id, base_addr)) {
            let end_off = intra_off.saturating_add(data.len());
            for dst in buf.chunks_mut(end_off.max(1)).take(1) {
                let (_, sub) = dst.split_at_mut(intra_off.min(dst.len()));
                let copy_n = sub.len().min(data.len());
                sub.split_at_mut(copy_n)
                    .0
                    .copy_from_slice(data.split_at(copy_n).0);
            }
        }
        drop(guard);
        if !self.syscalls.is_hardware_emulated_device() {
            self.sriov_device_resident_dirty
                .lock()
                .remove(&(device_id, base_addr.0));
            self.sriov_host_staged_dirty
                .lock()
                .insert((device_id, base_addr.0));
        }
        self.runtime_state
            .record_dma_h2d(u64::try_from(data.len()).unwrap_or(0));
        Ok(true)
    }
}

/// Minimum HBM buffer byte size (`1 MiB`) above which host `PCIe` DMA staging buffers (`mmap` + `VFIO_IOMMU_MAP_DMA` / `GASKET_IOCTL_MAP_BUFFER`) are allocated lazily on
///
/// first H2D/D2H transfer.
pub(super) const LAZY_HOST_DMA_STAGING_THRESHOLD_BYTES: usize = 1_048_576;

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod hib_graduation_cov_tests {
    //! Unit tests covering bare-metal HIB lease graduation and SR-IOV VF resident slab branches.

    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::compiler::isa::{GenerationIsaCodec as _, ViperfishIsaCodec};
    use crate::compiler::llo::LloBundle;
    use crate::config::HardwareDispatchMode;

    /// Exercises `graduate_authenticated_hib_with_lease_and_mxu_islands` when firmware is supplied
    /// without an expected digest, when a lease socket is ignored under `ForceDisable`, and when a
    /// negotiated lease without `sysfs_accel_root` remains `HypervisorGatedGuest` under `Auto`.
    #[test]
    fn test_graduate_hib_optional_digest_force_disable_and_gated_lease() {
        let cfg = TpuInitConfig {
            generation: TpuGeneration::V5e,
            ..TpuInitConfig::default()
        };
        let mut hal = LinuxDeviceHal::with_raw_fd(
            KernelDriverMode::Gasket,
            EmulatedKernelDriverBackend::default(),
            3,
            &cfg,
        );
        hal.isolate_runtime_state_for_test();

        let pid = std::process::id();
        let tmp = std::env::temp_dir();
        let fw_path = tmp.join(format!("libtpu_hib_grad_cov_fw_{pid}.bin"));
        let lease_path = tmp.join(format!("libtpu_hib_grad_cov_lease_{pid}.sock"));
        let canonical_fw =
            AuthenticatedHibFirmwareDescriptor::canonical_signed_firmware_image(TpuGeneration::V5e);
        assert!(std::fs::write(&fw_path, canonical_fw).is_ok());
        assert!(std::fs::write(&lease_path, b"fd=42,epoch=7").is_ok());
        let lease_str = lease_path.to_string_lossy().into_owned();

        // 1. `explicit_firmware_path = Some(&fw_path)` with `expected_microcode_digest = None`
        //    and `lease_socket_override = Some(...)` under `HardwareDispatchMode::ForceDisable`.
        let disabled_rep = hal.graduate_authenticated_hib_with_lease_and_mxu_islands(
            DeviceId(0),
            HardwareDispatchMode::ForceDisable,
            None,
            None,
            Some(&fw_path),
            None,
            Some(&lease_str),
        );
        assert!(disabled_rep.is_ok());
        if let Ok(rep) = disabled_rep {
            assert!(rep.verified_microcode_digest.is_some());
            assert!(rep.inherited_lease_fd.is_none());
        }

        // 1b. Missing optional firmware path (`expected_microcode_digest = None`) under `ForceDisable`
        //     exercises the non-fatal `Err(_) => {}` read branch cleanly.
        let missing_fw_path = tmp.join(format!("libtpu_hib_grad_cov_missing_fw_{pid}.bin"));
        let _ = std::fs::remove_file(&missing_fw_path);
        let missing_disabled_rep = hal.graduate_authenticated_hib_with_lease_and_mxu_islands(
            DeviceId(0),
            HardwareDispatchMode::ForceDisable,
            None,
            None,
            Some(&missing_fw_path),
            None,
            Some(&lease_str),
        );
        assert!(missing_disabled_rep.is_ok());

        // 2. `sysfs_accel_root = None` + valid lease token + empty `firmware_dir` on a
        //    `HypervisorGatedGuest` HAL under `Auto`: `negotiate_pre_ungated_silicon_lease`
        //    returns `Ok` with `is_silicon_ungated() == false`, falling through cleanly to
        //    `graduate_authenticated_bare_metal_hib`.
        let empty_fw_dir = tmp.join(format!("libtpu_hib_grad_cov_empty_dir_{pid}"));
        let _ = std::fs::create_dir_all(&empty_fw_dir);
        let auto_rep = hal.graduate_authenticated_hib_with_lease_and_mxu_islands(
            DeviceId(0),
            HardwareDispatchMode::Auto,
            None,
            Some(&empty_fw_dir),
            None,
            None,
            Some(&lease_str),
        );
        let _ = std::fs::remove_dir_all(&empty_fw_dir);
        assert!(auto_rep.is_ok());
        if let Ok(rep) = auto_rep {
            assert!(rep.verified_microcode_digest.is_none());
            assert_eq!(
                rep.inherited_lease_fd,
                crate::types::VfioDaemonLeaseFd::new(42).ok()
            );
            assert!(rep.active_mxu_islands.is_empty());
        }

        let _ = std::fs::remove_file(&fw_path);
        let _ = std::fs::remove_file(&lease_path);
    }

    /// Exercises `execute_sriov_vf_iommu_staged_bitstream` when non-contiguous inputs check
    /// `sriov_device_resident_dirty` and when `>= 64 KiB` outputs span both donated (unreserved)
    /// and non-donated HBM extents.
    #[test]
    fn test_sriov_vf_staged_bitstream_resident_dirty_and_huge_output_reservation() {
        let cfg = TpuInitConfig {
            generation: TpuGeneration::V5e,
            ..TpuInitConfig::default()
        };
        let mut hal = LinuxDeviceHal::with_raw_fd(
            KernelDriverMode::Gasket,
            EmulatedKernelDriverBackend::default(),
            3,
            &cfg,
        );
        hal.isolate_runtime_state_for_test();
        let dev = DeviceId(0);

        let one_bundle = ViperfishIsaCodec::encode_bundle(&LloBundle::default());
        let store = Arc::new(parking_lot::Mutex::new(SparseHbmStore::new()));
        store
            .lock()
            .write_bytes(HBM_IMEM_TENSORCORE_BASE, &one_bundle);
        let _ = hal.sriov_vf_hbms.lock().insert(dev, Arc::clone(&store));

        let donated_addr = 0x2000_0000_u64;
        let cold_in_addr = 0x2100_0000_u64;
        let fresh_out_addr = 0x2200_0000_u64;

        // Mark `donated_addr` device-resident without allocating a contiguous slab yet so:
        // - `contiguous_slice(donated_addr, 8192).is_some()` is `false`
        // - `sriov_device_resident_dirty.contains(&(dev, donated_addr))` is `true`
        // - `cold_in_addr` has both `false`, testing both branches of `||`
        // - `out_descs` reserves a huge slab for `donated_addr` (`in_addr == out_addr` & `is_none()`)
        //   and skips `fresh_out_addr` (`in_addr != out_addr`).
        let _ = hal
            .sriov_device_resident_dirty
            .lock()
            .insert((dev, donated_addr));
        let in_descs = [(donated_addr, 8192_usize), (cold_in_addr, 8192_usize)];
        let out_descs = [
            (donated_addr, HBM_SLAB_MIN_BYTES),
            (fresh_out_addr, HBM_SLAB_MIN_BYTES),
        ];

        let exec_res = hal.execute_sriov_vf_iommu_staged_bitstream(
            dev,
            HBM_IMEM_TENSORCORE_BASE,
            one_bundle.len(),
            0,
            0,
            &in_descs,
            &out_descs,
            0,
        );
        assert!(exec_res.is_ok());
        assert!(
            store
                .lock()
                .contiguous_slice(donated_addr, HBM_SLAB_MIN_BYTES)
                .is_some()
        );
    }
}
