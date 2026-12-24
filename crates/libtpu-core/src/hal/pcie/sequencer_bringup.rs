//! [`AsicSequencerBringUpMachine`] hardware PLL, clock-island, microcode, and HIB bring-up state machine.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Four-stage bare-metal HIB, PLL, and `PXC_CSRS` clock-island bring-up state machine
/// (`AsicSequencerBringUpMachine`).
#[derive(Debug, Clone, Copy)]
pub struct AsicSequencerBringUpMachine {
    /// Bring-up configuration and polling deadlines.
    pub config: AsicSequencerBringUpConfig,
}

impl AsicSequencerBringUpMachine {
    /// Constructs a new [`AsicSequencerBringUpMachine`] from `config`.
    ///
    /// # Arguments
    ///
    /// * `config` - [`AsicSequencerBringUpConfig`] specifying target device, generation, and timeouts.
    #[must_use]
    pub const fn new(config: AsicSequencerBringUpConfig) -> Self {
        Self { config }
    }

    /// Polls a BAR0 status CSR with bounded exponential microsecond backoff until all `required_mask`
    /// bits settle, or returns [`LibTpuError::ClockIslandUngateTimeout`].
    ///
    /// # Arguments
    ///
    /// * `port` - Mutable [`SequencerBringUpPort`] implementation.
    /// * `status_csr` - BAR0 [`MmioOffset`] to poll.
    /// * `required_mask` - Bitmask that must be completely set in the read value.
    /// * `total_backoff_us` - Accumulator incremented by each backoff sleep duration.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::ClockIslandUngateTimeout`] if `required_mask` does not settle within
    /// `poll_max_attempts`, or [`LibTpuError`] if BAR0 MMIO fails.
    fn poll_bar0_mask_with_backoff(
        &self,
        port: &mut dyn SequencerBringUpPort,
        status_csr: MmioOffset,
        required_mask: u64,
        total_backoff_us: &mut u64,
    ) -> LibTpuResult<u64> {
        let cfg = self.config;
        let max_attempts = cfg.poll_max_attempts.max(1);
        let max_budget_us = u64::from(cfg.completion_timeout.as_u32()).max(1);
        let mut backoff_us = cfg.initial_backoff_us.max(1);
        let mut observed_raw = 0_u64;
        for attempt in 0..max_attempts {
            let devsta = port.read_pcie_device_status_u16()?;
            if (devsta & (PCIE_DEVSTA_FATAL_ERR | PCIE_DEVSTA_UNSUPP_REQ)) != 0 {
                return Err(LibTpuError::HibSequencerHandshakeFailed {
                    device_id: cfg.device_id.0,
                    generation: cfg.generation.short_name(),
                    hib_status_csr: u64::from(devsta),
                    pll_lock_csr: observed_raw,
                    reason: format!(
                        "Aborted BAR0 CSR poll at {:#x} due to PCIe Device Status fault ({devsta:#06x})",
                        status_csr.0
                    ),
                });
            }
            observed_raw = port.read_bar0_u64(status_csr)?;
            if (observed_raw & required_mask) == required_mask {
                return Ok(observed_raw);
            }
            if *total_backoff_us >= max_budget_us {
                break;
            }
            if attempt + 1 < max_attempts {
                let step_us = backoff_us.min(max_budget_us.saturating_sub(*total_backoff_us));
                port.sleep_backoff_us(step_us);
                *total_backoff_us = total_backoff_us.saturating_add(step_us);
                backoff_us = (backoff_us.saturating_mul(2)).min(1_000);
            }
        }
        Err(LibTpuError::ClockIslandUngateTimeout {
            device_id: cfg.device_id.0,
            island_mask: required_mask,
            observed_mask: observed_raw,
            timeout_ms: cfg.timeout_ms.max(1),
        })
    }

    /// Executes Stage 4 of bare-metal bring-up:
    ///
    /// de-asserts `TC0`/`TC1` and `SC0..SC3` soft resets, triggers HBM ECC scrub and `SyncFlag` zeroing, and verifies `tc0_run_status_csr` is ready.
    ///
    /// # Arguments
    ///
    /// * `port` - Mutable [`SequencerBringUpPort`] implementation.
    /// * `rmap` - Generation [`ChipRegisterMap`].
    /// * `hib_ctrl_bits` - Programmed `HIB_INIT_CONTROL` value for diagnostic reporting.
    /// * `observed_pll_raw` - Observed `PLL_LOCK_STATUS` value for diagnostic reporting.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HibSequencerHandshakeFailed`] if `tc0_run_status_csr` is not `0x1`,
    /// or [`LibTpuError`] if BAR0/BAR2 MMIO fails.
    fn deassert_resets_and_verify_ready(
        &self,
        port: &mut dyn SequencerBringUpPort,
        rmap: &ChipRegisterMap,
        hib_ctrl_bits: u64,
        observed_pll_raw: u64,
    ) -> LibTpuResult<u64> {
        let cfg = self.config;
        port.write_bar2_u64(MmioOffset(rmap.tc0_soft_reset_csr()), 0)?;
        if cfg.generation.tensor_cores_per_chip() >= 2 {
            port.write_bar2_u64(MmioOffset(rmap.tc1_soft_reset_csr()), 0)?;
        }
        for subcore in 0_u8..4_u8 {
            if let Some(sc_rst_off) = rmap.sc_subcore_soft_reset_csr(subcore) {
                port.write_bar2_u64(MmioOffset(sc_rst_off), 0)?;
            }
        }
        port.write_bar0_u64(MmioOffset(rmap.hbm_ecc_scrub_csr), 1)?;
        port.write_bar0_u64(MmioOffset(BAR0_CSR_SYNC_FLAG_BASE), 0)?;

        let tc0_run_status = port.read_bar2_u64(MmioOffset(rmap.tc0_run_status_csr))?;
        if (tc0_run_status & 0x3) != 0x1 {
            return Err(LibTpuError::HibSequencerHandshakeFailed {
                device_id: cfg.device_id.0,
                generation: cfg.generation.short_name(),
                hib_status_csr: hib_ctrl_bits,
                pll_lock_csr: observed_pll_raw,
                reason: format!(
                    "BAR2 tc0_run_status_csr did not enter idle-ready state 0x1 (observed {tc0_run_status:#018x})"
                ),
            });
        }
        Ok(tc0_run_status)
    }

    /// Executes the ordered 4-stage bare-metal HIB/PLL/`PXC_CSRS` bring-up sequence over `port`.
    ///
    /// # Arguments
    ///
    /// * `port` - Mutable [`SequencerBringUpPort`] abstracting BAR0/BAR2 MMIO and Gasket `ioctl`s.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HibSequencerHandshakeFailed`] on invalid BAR0 HIB revision or
    /// non-ready `TensorCore` `RUN_STATUS`, [`LibTpuError::ClockIslandUngateTimeout`] if PLL lock
    /// or clock-island power bits fail to settle within budget, or [`LibTpuError`] on MMIO/`ioctl` fault.
    pub fn execute<P: SequencerBringUpPort>(
        &self,
        port: &mut P,
    ) -> LibTpuResult<AsicSequencerBringUpReport> {
        self.execute_dyn(port)
    }

    /// Non-generic 4-stage bring-up state machine invoked by [`Self::execute`].
    ///
    /// # Arguments
    ///
    /// * `port` - Dynamic [`SequencerBringUpPort`] implementation.
    #[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
    fn execute_dyn(
        &self,
        port: &mut dyn SequencerBringUpPort,
    ) -> LibTpuResult<AsicSequencerBringUpReport> {
        let cfg = self.config;
        let rmap = ChipRegisterMap::for_generation(cfg.generation);

        // Stage 1: Probe driver mode, `reset_on_open`, and BAR0 `HIB_REVISION_ID` + `GLOBAL_CHIP_ID` before BAR2
        let active_driver_mode = port.driver_mode();
        let reset_on_open = port.read_reset_on_open()?;
        let reset_state = if reset_on_open {
            VfioFlrResetState::ResetOnOpenTriggered
        } else {
            VfioFlrResetState::PreInitializedReady
        };
        let raw_hib_rev = port.read_bar0_u64(MmioOffset(rmap.hib_revision_csr))?;
        let hib_rev_u32 = (raw_hib_rev & 0xFFFF_FFFF) as u32;
        let hib_revision = HibRevisionId::new(hib_rev_u32).map_err(|_| {
            LibTpuError::HibSequencerHandshakeFailed {
                device_id: cfg.device_id.0,
                generation: cfg.generation.short_name(),
                hib_status_csr: raw_hib_rev,
                pll_lock_csr: 0,
                reason: format!(
                    "BAR0 HIB_REVISION_ID returned invalid value {raw_hib_rev:#018x} (reset_on_open={reset_on_open})"
                ),
            }
        })?;
        let raw_chip_id = port.read_bar0_u64(MmioOffset(rmap.global_chip_id_csr))?;
        let parsed_sku = ((raw_chip_id >> 48) & 0xFFFF) as u16;
        let sku_code = if parsed_sku == 0 {
            cfg.generation.pcie_device_id()
        } else {
            parsed_sku
        };

        // Stage 2: Gasket page-table partitioning or VFIO BusMaster + MSI-X unmasking, plus HIB DMA queue & BAR2 unlock
        let (page_table_count, msix_vectors_enabled) = match active_driver_mode {
            KernelDriverMode::Gasket => {
                let pts = port
                    .partition_gasket_page_tables(
                        cfg.gasket_total_pt_entries,
                        cfg.gasket_simple_pt_entries,
                    )?
                    .max(1);
                (pts, 0_u32)
            }
            KernelDriverMode::Vfio => {
                let vecs = port.configure_vfio_bus_master_and_msix()?.max(1);
                (1_u64, vecs)
            }
        };
        port.write_bar0_u64(
            MmioOffset(rmap.hib_dma_queue_base_csr),
            cfg.dma_queue_base_iova,
        )?;
        port.write_bar0_u64(
            MmioOffset(rmap.hib_dma_queue_size_csr),
            u64::from(cfg.dma_queue_entries.max(1)),
        )?;
        let mut hib_ctrl = HibInitControlFlags::HIB_ENABLE
            | HibInitControlFlags::DMA_QUEUE_ENABLE
            | HibInitControlFlags::ATT_UNRESET
            | HibInitControlFlags::MSIX_GATE_OPEN;
        if reset_on_open || active_driver_mode == KernelDriverMode::Vfio {
            hib_ctrl |= HibInitControlFlags::BAR2_APERTURE_UNLOCK;
        }
        port.write_bar0_u64(MmioOffset(rmap.hib_init_control_csr), hib_ctrl.bits())?;

        // Stage 3: Trigger PLL lock and clock-island un-gating with bounded microsecond backoff
        port.write_bar0_u64(
            MmioOffset(rmap.pll_multiplier_config_csr),
            u64::from(rmap.nominal_pll_frequency_khz.0),
        )?;
        let required_pll = PllLockStatusFlags::required_for_generation(cfg.generation);
        let mut total_backoff_us = 0_u64;
        let observed_pll_raw = self.poll_bar0_mask_with_backoff(
            port,
            MmioOffset(rmap.pll_lock_status_csr),
            required_pll.bits(),
            &mut total_backoff_us,
        )?;

        let required_islands = ClockIslandPowerFlags::required_for_generation(cfg.generation);
        port.write_bar0_u64(
            MmioOffset(rmap.clock_island_control_csr),
            required_islands.bits(),
        )?;
        let observed_islands_raw = self.poll_bar0_mask_with_backoff(
            port,
            MmioOffset(rmap.clock_island_status_csr),
            required_islands.bits(),
            &mut total_backoff_us,
        )?;

        // Non-destructive PCIe Device Status guard prior to BAR2 `PXC_CSRS` writes
        let pcie_device_status = port.read_pcie_device_status_u16()?;
        if (pcie_device_status & (PCIE_DEVSTA_FATAL_ERR | PCIE_DEVSTA_UNSUPP_REQ)) != 0 {
            return Err(LibTpuError::HibSequencerHandshakeFailed {
                device_id: cfg.device_id.0,
                generation: cfg.generation.short_name(),
                hib_status_csr: hib_ctrl.bits(),
                pll_lock_csr: observed_pll_raw,
                reason: format!(
                    "Aborted BAR2 PXC_CSRS access due to PCIe Device Status fault bits ({pcie_device_status:#06x})"
                ),
            });
        }

        // Stage 4: De-assert TC0/TC1 & SC0..SC3 soft resets, scrub HBM ECC / zero SyncFlags, verify RUN_STATUS
        let tc0_run_status =
            self.deassert_resets_and_verify_ready(port, &rmap, hib_ctrl.bits(), observed_pll_raw)?;

        let fallback_islands = ClockIslandMask(required_islands.bits());
        let ungated_islands =
            ClockIslandMask::new(observed_islands_raw).unwrap_or(fallback_islands);
        let locked_pll_flags = PllLockStatusFlags::from_bits_retain(observed_pll_raw);
        Ok(AsicSequencerBringUpReport {
            device_id: cfg.device_id,
            generation: cfg.generation,
            driver_mode: active_driver_mode,
            reset_state,
            reset_on_open,
            hib_revision,
            sku_code,
            page_table_count,
            msix_vectors_enabled,
            pcie_device_status,
            locked_pll_flags,
            ungated_islands,
            tc0_run_status,
            sequencer_ready: true,
            total_backoff_us,
        })
    }

    /// Replays and verifies an observed [`GoldenCsrTraceStep`] sequence against `expected_steps`.
    ///
    /// # Arguments
    ///
    /// * `observed_steps` - Recorded chronological CSR steps from bring-up execution.
    /// * `expected_steps` - Golden reference steps from [`golden_csr_trace_fixture`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::FirmwareTraceReplayMismatch`] on step-count, offset, access-kind, or
    /// masked register value divergence.
    pub fn verify_against_golden_trace(
        &self,
        observed_steps: &[GoldenCsrTraceStep],
        expected_steps: &[GoldenCsrTraceStep],
    ) -> LibTpuResult<()> {
        let cfg = self.config;
        for (idx, exp) in expected_steps.iter().enumerate() {
            let step_u32 = u32::try_from(idx).unwrap_or(exp.step_index);
            let Some(obs) = observed_steps.get(idx) else {
                return Err(LibTpuError::firmware_trace_replay_mismatch(
                    cfg.device_id.0,
                    cfg.generation.short_name(),
                    step_u32,
                    exp.offset.0,
                    exp.expected,
                    0,
                    format!(
                        "Trace truncated at step {step_u32} ('{}')",
                        exp.register_name
                    ),
                ));
            };
            if obs.kind != exp.kind || obs.offset != exp.offset {
                return Err(LibTpuError::firmware_trace_replay_mismatch(
                    cfg.device_id.0,
                    cfg.generation.short_name(),
                    step_u32,
                    exp.offset.0,
                    exp.expected,
                    obs.expected,
                    format!(
                        "Step {step_u32} ('{}') expected {:?}@{:#x}, observed {:?}@{:#x}",
                        exp.register_name, exp.kind, exp.offset.0, obs.kind, obs.offset.0
                    ),
                ));
            }
            let mask_val = exp.mask;
            let obs_masked = obs.expected & mask_val;
            let exp_masked = exp.expected & mask_val;
            if obs_masked != exp_masked {
                return Err(LibTpuError::firmware_trace_replay_mismatch(
                    cfg.device_id.0,
                    cfg.generation.short_name(),
                    step_u32,
                    exp.offset.0,
                    exp_masked,
                    obs_masked,
                    format!(
                        "Step {step_u32} ('{}') masked CSR value mismatch",
                        exp.register_name
                    ),
                ));
            }
        }
        if observed_steps.len() != expected_steps.len() {
            let extra_idx = u32::try_from(expected_steps.len()).unwrap_or(0);
            let extra_off = observed_steps
                .get(expected_steps.len())
                .map_or(0, |s| s.offset.0);
            return Err(LibTpuError::firmware_trace_replay_mismatch(
                cfg.device_id.0,
                cfg.generation.short_name(),
                extra_idx,
                extra_off,
                0,
                observed_steps.len() as u64,
                format!(
                    "Observed {} steps vs {} expected golden steps",
                    observed_steps.len(),
                    expected_steps.len()
                ),
            ));
        }
        Ok(())
    }

    /// Executes the post-FLR BAR0/HIB microcode & clock-island graduation handshake over `port`
    /// and `microcode_port`, validating `MicrocodeDigestBlake3` before firmware slot staging.
    ///
    /// # Arguments
    ///
    /// * `port` - Mutable [`SequencerBringUpPort`] abstracting BAR0/BAR2 MMIO and Gasket/VFIO `ioctl`s.
    /// * `microcode_port` - Mutable [`MicrocodeUploadPort`] loading and staging post-FLR firmware blobs.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PostFlrMicrocodeHandshakeFailed`] on `PCIe` `Unsupported Request` /
    /// `Fatal Error` status bits, `MicrocodeDigestBlake3` checksum mismatch, non-ready `HIB_FW_STATUS`,
    /// or PLL / clock-island ungate timeout.
    pub fn execute_post_flr_microcode_handshake<P: SequencerBringUpPort, M: MicrocodeUploadPort>(
        &self,
        port: &mut P,
        microcode_port: &mut M,
    ) -> LibTpuResult<PostFlrMicrocodeHandshakeReport> {
        self.execute_post_flr_microcode_handshake_dyn(port, microcode_port)
    }

    /// Non-generic implementation backing [`Self::execute_post_flr_microcode_handshake`].
    ///
    /// # Arguments
    ///
    /// * `port` - Dynamic [`SequencerBringUpPort`].
    /// * `microcode_port` - Dynamic [`MicrocodeUploadPort`].
    #[allow(clippy::too_many_lines)]
    fn execute_post_flr_microcode_handshake_dyn(
        &self,
        port: &mut dyn SequencerBringUpPort,
        microcode_port: &mut dyn MicrocodeUploadPort,
    ) -> LibTpuResult<PostFlrMicrocodeHandshakeReport> {
        let cfg = self.config;
        let desc = PostFlrMicrocodeDescriptor::for_generation(cfg.generation);
        let rmap = ChipRegisterMap::for_generation(cfg.generation);
        let expected_hex = desc.expected_digest.to_lower_hex();

        let reset_on_open = port.read_reset_on_open()?;
        let pre_islands = port.read_bar0_u64(MmioOffset(rmap.clock_island_status_csr))?;
        let (reset_state, flr_label) = if reset_on_open {
            (
                VfioFlrResetState::ResetOnOpenTriggered,
                "reset_on_open_triggered",
            )
        } else if PxcClockIslandMask(pre_islands).contains_all(desc.pxc_clock_island_mask) {
            (
                VfioFlrResetState::PreInitializedReady,
                "pre_initialized_ready",
            )
        } else {
            (VfioFlrResetState::CleanColdBoot, "clean_cold_boot")
        };

        let devsta = port.read_pcie_device_status_u16()?;
        if (devsta & (PCIE_DEVSTA_UNSUPP_REQ | PCIE_DEVSTA_FATAL_ERR)) != 0 {
            return Err(LibTpuError::post_flr_microcode_handshake_failed(
                cfg.device_id.0,
                desc.chip_family,
                flr_label,
                u64::from(devsta),
                pre_islands,
                expected_hex,
                format!(
                    "Aborted post-FLR microcode handshake due to PCIe Device Status fault ({devsta:#06x})"
                ),
            ));
        }

        let Some(blob) = microcode_port.load_firmware_blob(cfg.generation, desc.firmware_slot)?
        else {
            let resident_fw_status = port.read_bar0_u64(desc.hib_fw_status_csr)?;
            let expected_ver = u64::from(desc.image_version.as_u32());
            let mailbox_fw_ready = (resident_fw_status & 0x1) != 0
                && ((resident_fw_status >> 16) & 0xFFFF_FFFF) == expected_ver;
            let warm_preserve_ready = cfg.reset_on_open_policy
                == ResetOnOpenPolicy::PreserveUngatedClockIslands
                && reset_state == VfioFlrResetState::PreInitializedReady;
            if warm_preserve_ready || mailbox_fw_ready {
                let source_kind = if mailbox_fw_ready {
                    FirmwareBlobSourceKind::HibMailboxResident
                } else {
                    FirmwareBlobSourceKind::PreUngatedHardware
                };
                let mut report = self.execute_dyn(port).map_err(|err| {
                    let observed_islands = port
                        .read_bar0_u64(MmioOffset(rmap.clock_island_status_csr))
                        .unwrap_or(pre_islands);
                    LibTpuError::post_flr_microcode_handshake_failed(
                        cfg.device_id.0,
                        desc.chip_family,
                        flr_label,
                        resident_fw_status,
                        observed_islands,
                        expected_hex.clone(),
                        format!("Warm/mailbox sequencer graduation failed: {err}"),
                    )
                })?;
                report.reset_state = reset_state;
                return Ok(PostFlrMicrocodeHandshakeReport {
                    device_id: cfg.device_id,
                    generation: cfg.generation,
                    reset_state,
                    firmware_slot: desc.firmware_slot,
                    image_version: desc.image_version,
                    firmware_staged: false,
                    firmware_source: Some(source_kind),
                    active_reset_policy: cfg.reset_on_open_policy,
                    physical_mxu_graduated: report.sequencer_ready,
                    observed_hib_fw_status_csr: resident_fw_status,
                    observed_pxc_clock_island_mask: PxcClockIslandMask(report.ungated_islands.0),
                    bring_up_report: Some(report),
                });
            }
            return Ok(PostFlrMicrocodeHandshakeReport {
                device_id: cfg.device_id,
                generation: cfg.generation,
                reset_state,
                firmware_slot: desc.firmware_slot,
                image_version: desc.image_version,
                firmware_staged: false,
                firmware_source: None,
                active_reset_policy: cfg.reset_on_open_policy,
                physical_mxu_graduated: false,
                observed_hib_fw_status_csr: resident_fw_status,
                observed_pxc_clock_island_mask: PxcClockIslandMask(pre_islands),
                bring_up_report: None,
            });
        };

        let actual_digest = PostFlrMicrocodeDescriptor::compute_blake3_digest(&blob);
        if actual_digest != desc.expected_digest {
            return Err(LibTpuError::post_flr_microcode_handshake_failed(
                cfg.device_id.0,
                desc.chip_family,
                flr_label,
                0,
                pre_islands,
                expected_hex,
                format!(
                    "Microcode BLAKE3 digest mismatch for slot {} (observed {})",
                    desc.firmware_slot,
                    actual_digest.to_lower_hex()
                ),
            ));
        }

        let unlock_word = 0x5450_5530_0000_u64 | u64::from(desc.pci_device_id);
        port.write_bar0_u64(desc.hib_mailbox_unlock_csr, unlock_word)?;
        let slot_word =
            (u64::from(desc.firmware_slot.as_u8()) << 32) | u64::from(desc.image_version.as_u32());
        port.write_bar0_u64(desc.hib_fw_slot_base_csr, slot_word)?;
        let fw_status =
            microcode_port.stage_firmware_slot(desc.firmware_slot, desc.image_version, &blob)?;
        port.write_bar0_u64(desc.hib_fw_status_csr, fw_status)?;
        if (fw_status & 0x1) == 0 {
            return Err(LibTpuError::post_flr_microcode_handshake_failed(
                cfg.device_id.0,
                desc.chip_family,
                flr_label,
                fw_status,
                pre_islands,
                expected_hex,
                format!(
                    "HIB firmware slot {} status CSR did not assert FW_READY ({fw_status:#018x})",
                    desc.firmware_slot
                ),
            ));
        }

        let mut report = self.execute_dyn(port).map_err(|err| {
            let observed_islands = port
                .read_bar0_u64(MmioOffset(rmap.clock_island_status_csr))
                .unwrap_or(pre_islands);
            LibTpuError::post_flr_microcode_handshake_failed(
                cfg.device_id.0,
                desc.chip_family,
                flr_label,
                fw_status,
                observed_islands,
                expected_hex,
                format!("Post-FLR sequencer graduation failed: {err}"),
            )
        })?;
        report.reset_state = reset_state;

        Ok(PostFlrMicrocodeHandshakeReport {
            device_id: cfg.device_id,
            generation: cfg.generation,
            reset_state,
            firmware_slot: desc.firmware_slot,
            image_version: desc.image_version,
            firmware_staged: true,
            firmware_source: Some(microcode_port.firmware_source_kind()),
            active_reset_policy: cfg.reset_on_open_policy,
            physical_mxu_graduated: report.sequencer_ready,
            observed_hib_fw_status_csr: fw_status,
            observed_pxc_clock_island_mask: PxcClockIslandMask(report.ungated_islands.0),
            bring_up_report: Some(report),
        })
    }

    /// Classifies silicon security and clock-island state at device open into [`HibSiliconSecurityState`] by probing `reset_on_open`, BAR0 `HIB_FIRMWARE_VERSION`,
    ///
    /// BAR0 `HIB_AUTH_STATUS`, and `PXC_CSRS` (`0x0403_A000..`) under `PCIE_DEVSTA_UNSUPP_REQ` / `PCIE_DEVSTA_FATAL_ERR` completion-timeout guards.
    ///
    /// Returns `(security_state, hib_fw_version_csr, hib_auth_status_csr, pxc_clock_islands)`.
    ///
    /// # Arguments
    ///
    /// * `port` - [`SequencerBringUpPort`] providing BAR0/BAR2 MMIO and `PCIe` Device Status reads.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AuthenticatedHibFirmwareError`] if `PCIe` `Device Status` asserts
    /// `PCIE_DEVSTA_UNSUPP_REQ` or `PCIE_DEVSTA_FATAL_ERR`, or [`LibTpuError`] on MMIO read failure.
    pub fn classify_hib_silicon_security_state<P: SequencerBringUpPort>(
        &self,
        port: &P,
    ) -> LibTpuResult<(HibSiliconSecurityState, u64, u64, u64)> {
        self.classify_hib_silicon_security_state_dyn(port)
    }

    /// Non-generic implementation backing [`Self::classify_hib_silicon_security_state`].
    ///
    /// # Arguments
    ///
    /// * `port` - Dynamic [`SequencerBringUpPort`].
    fn classify_hib_silicon_security_state_dyn(
        &self,
        port: &dyn SequencerBringUpPort,
    ) -> LibTpuResult<(HibSiliconSecurityState, u64, u64, u64)> {
        let cfg = self.config;
        let desc = AuthenticatedHibFirmwareDescriptor::for_generation(cfg.generation);
        let rmap = ChipRegisterMap::for_generation(cfg.generation);
        let pre_devsta = port.read_pcie_device_status_u16()?;
        if (pre_devsta & (PCIE_DEVSTA_UNSUPP_REQ | PCIE_DEVSTA_FATAL_ERR)) != 0 {
            return Err(LibTpuError::authenticated_hib_firmware_error(
                cfg.device_id.0,
                cfg.generation.short_name(),
                desc.firmware_slot.as_u8(),
                desc.expected_certificate_digest.0,
                u64::from(pre_devsta),
                0,
                format!(
                    "Aborted HIB security state probe due to PCIe Device Status fault ({pre_devsta:#06x})"
                ),
            ));
        }
        let reset_on_open = port.read_reset_on_open()?;
        let fw_version_csr = port.read_bar0_u64(desc.hib_firmware_version_csr)?;
        let auth_status_csr = port.read_bar0_u64(desc.hib_auth_status_csr)?;
        let clock_islands = port.read_bar0_u64(MmioOffset(rmap.clock_island_status_csr))?;
        let islands_ungated =
            PxcClockIslandMask(clock_islands).contains_all(desc.required_clock_islands);
        if islands_ungated {
            let pxc_probe = port.read_bar2_u64(MmioOffset(rmap.tc0_run_status_csr))?;
            let post_devsta = port.read_pcie_device_status_u16()?;
            if (post_devsta & (PCIE_DEVSTA_UNSUPP_REQ | PCIE_DEVSTA_FATAL_ERR)) != 0 {
                return Err(LibTpuError::authenticated_hib_firmware_error(
                    cfg.device_id.0,
                    cfg.generation.short_name(),
                    desc.firmware_slot.as_u8(),
                    desc.expected_certificate_digest.0,
                    auth_status_csr,
                    clock_islands,
                    format!(
                        "BAR2 PXC_CSRS probe triggered PCIe Device Status fault ({post_devsta:#06x})"
                    ),
                ));
            }
            let auth_ready = (auth_status_csr & HIB_AUTH_STATUS_READY_MASK)
                == HIB_AUTH_STATUS_READY_MASK
                && fw_version_csr != 0
                && pxc_probe != u64::MAX;
            if auth_ready {
                return Ok((
                    HibSiliconSecurityState::AuthenticatedBareMetal,
                    fw_version_csr,
                    auth_status_csr,
                    clock_islands,
                ));
            }
            if !reset_on_open && pxc_probe != u64::MAX {
                return Ok((
                    HibSiliconSecurityState::PreUngatedWarmSilicon,
                    fw_version_csr,
                    auth_status_csr,
                    clock_islands,
                ));
            }
        }
        Ok((
            HibSiliconSecurityState::HypervisorGatedGuest,
            fw_version_csr,
            auth_status_csr,
            clock_islands,
        ))
    }

    /// Executes authenticated bare-metal BAR0/HIB firmware graduation over `port` and `hib_port`, verifying [`SignedHibCertificateDigest`] BLAKE3 integrity,
    ///
    /// staging the HIB management-queue DMA ring, committing the authenticated doorbell, and ungating `TC0`, `TC1` (`v4`/`v5p`/`v7x`), `MXU0..3`, `VMEM`, `CMEM`, `SMEM`, and `SC0..SC3` clock islands.
    ///
    /// # Arguments
    ///
    /// * `port` - Mutable [`SequencerBringUpPort`] abstracting BAR0/BAR2 MMIO and Gasket/VFIO `ioctl`s.
    /// * `hib_port` - Mutable [`AuthenticatedHibAttachPort`] discovering and staging signed HIB firmware.
    /// * `env_override_path` - Optional explicit firmware path from `LIBTPU_HIB_FIRMWARE_PATH`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AuthenticatedHibFirmwareError`] on `PCIe` completion-timeout faults,
    /// `SignedHibCertificateDigest` BLAKE3 mismatch, non-authenticated `HIB_AUTH_STATUS`, or
    /// PLL / `PXC_CSRS` clock-island ungate failure.
    pub fn execute_authenticated_hib_graduation<
        P: SequencerBringUpPort,
        A: AuthenticatedHibAttachPort,
    >(
        &self,
        port: &mut P,
        hib_port: &mut A,
        env_override_path: Option<&Path>,
    ) -> LibTpuResult<AuthenticatedHibGraduationReport> {
        self.execute_authenticated_hib_graduation_dyn(port, hib_port, env_override_path)
    }

    /// Non-generic implementation backing [`Self::execute_authenticated_hib_graduation`].
    ///
    /// # Arguments
    ///
    /// * `port` - Dynamic [`SequencerBringUpPort`].
    /// * `hib_port` - Dynamic [`AuthenticatedHibAttachPort`].
    /// * `env_override_path` - Optional explicit firmware path.
    #[allow(clippy::too_many_lines)]
    fn execute_authenticated_hib_graduation_dyn(
        &self,
        port: &mut dyn SequencerBringUpPort,
        hib_port: &mut dyn AuthenticatedHibAttachPort,
        env_override_path: Option<&Path>,
    ) -> LibTpuResult<AuthenticatedHibGraduationReport> {
        let cfg = self.config;
        let desc = AuthenticatedHibFirmwareDescriptor::for_generation(cfg.generation);
        let rmap = ChipRegisterMap::for_generation(cfg.generation);
        let (initial_state, init_fw_ver, init_auth_status, init_islands) =
            self.classify_hib_silicon_security_state_dyn(port)?;

        if initial_state == HibSiliconSecurityState::AuthenticatedBareMetal {
            let report = self.execute_dyn(port).map_err(|err| {
                LibTpuError::authenticated_hib_firmware_error(
                    cfg.device_id.0,
                    cfg.generation.short_name(),
                    desc.firmware_slot.as_u8(),
                    desc.expected_certificate_digest.0,
                    init_auth_status,
                    init_islands,
                    format!("Pre-authenticated bare-metal sequencer bring-up failed: {err}"),
                )
            })?;
            return Ok(AuthenticatedHibGraduationReport {
                device_id: cfg.device_id,
                generation: cfg.generation,
                initial_security_state: initial_state,
                final_security_state: HibSiliconSecurityState::AuthenticatedBareMetal,
                firmware_slot: desc.firmware_slot,
                certificate_digest: desc.expected_certificate_digest,
                auth_token: HibMailboxAuthToken(init_auth_status),
                firmware_source: Some(FirmwareBlobSourceKind::HibMailboxResident),
                observed_hib_firmware_version_csr: init_fw_ver,
                observed_hib_auth_status_csr: init_auth_status,
                ungated_pxc_clock_island_mask: PxcClockIslandMask(report.ungated_islands.0),
                dispatch_mode_provenance: "bare_metal_ungated_mxu_asic",
                bring_up_report: Some(report),
            });
        }

        if let Some((source_kind, signed_blob)) =
            hib_port.discover_signed_hib_firmware(cfg.generation, env_override_path)?
        {
            let actual_digest = match desc
                .verify_signed_hib_manifest_bytes(cfg.device_id, &signed_blob)
            {
                Ok(verified) => verified,
                Err(err) => {
                    let raw_digest = AuthenticatedHibFirmwareDescriptor::compute_certificate_digest(
                        &signed_blob,
                    );
                    return Err(LibTpuError::authenticated_hib_firmware_error(
                        cfg.device_id.0,
                        cfg.generation.short_name(),
                        desc.firmware_slot.as_u8(),
                        raw_digest.0,
                        init_auth_status,
                        init_islands,
                        err.to_string(),
                    ));
                }
            };
            let ver_word = u64::from(desc.image_version.as_u32());
            let token_word = 0x4849_4241_0000_0000_u64
                | (u64::from(desc.pci_device_id) << 16)
                | u64::from(desc.firmware_slot.as_u8());
            let auth_token = HibMailboxAuthToken(token_word);
            port.write_bar0_u64(desc.hib_firmware_version_csr, ver_word)?;
            let ring_iova = hib_port.stage_hib_management_dma_ring(
                desc.firmware_slot,
                auth_token,
                &signed_blob,
            )?;
            port.write_bar0_u64(MmioOffset(rmap.hib_dma_queue_base_csr), ring_iova)?;
            port.write_bar0_u64(desc.hib_mgmt_doorbell_csr, auth_token.0)?;
            let committed_auth = hib_port.commit_authenticated_hib_doorbell(
                desc.firmware_slot,
                ring_iova,
                auth_token,
            )?;
            port.write_bar0_u64(desc.hib_auth_status_csr, committed_auth)?;
            if (committed_auth & HIB_AUTH_STATUS_READY_MASK) != HIB_AUTH_STATUS_READY_MASK {
                return Err(LibTpuError::authenticated_hib_firmware_error(
                    cfg.device_id.0,
                    cfg.generation.short_name(),
                    desc.firmware_slot.as_u8(),
                    actual_digest.0,
                    committed_auth,
                    init_islands,
                    format!(
                        "BAR0 HIB_AUTH_STATUS did not assert ready mask {HIB_AUTH_STATUS_READY_MASK:#x} (observed {committed_auth:#018x})"
                    ),
                ));
            }
            let report = self.execute_dyn(port).map_err(|err| {
                let obs_islands = port
                    .read_bar0_u64(MmioOffset(rmap.clock_island_status_csr))
                    .unwrap_or(init_islands);
                LibTpuError::authenticated_hib_firmware_error(
                    cfg.device_id.0,
                    cfg.generation.short_name(),
                    desc.firmware_slot.as_u8(),
                    actual_digest.0,
                    committed_auth,
                    obs_islands,
                    format!("Authenticated HIB clock-island graduation failed: {err}"),
                )
            })?;
            return Ok(AuthenticatedHibGraduationReport {
                device_id: cfg.device_id,
                generation: cfg.generation,
                initial_security_state: initial_state,
                final_security_state: HibSiliconSecurityState::AuthenticatedBareMetal,
                firmware_slot: desc.firmware_slot,
                certificate_digest: actual_digest,
                auth_token,
                firmware_source: Some(source_kind),
                observed_hib_firmware_version_csr: ver_word,
                observed_hib_auth_status_csr: committed_auth,
                ungated_pxc_clock_island_mask: PxcClockIslandMask(report.ungated_islands.0),
                dispatch_mode_provenance: "bare_metal_ungated_mxu_asic",
                bring_up_report: Some(report),
            });
        }

        if initial_state == HibSiliconSecurityState::PreUngatedWarmSilicon {
            let report = self.execute_dyn(port).map_err(|err| {
                LibTpuError::authenticated_hib_firmware_error(
                    cfg.device_id.0,
                    cfg.generation.short_name(),
                    desc.firmware_slot.as_u8(),
                    desc.expected_certificate_digest.0,
                    init_auth_status,
                    init_islands,
                    format!("Pre-ungated warm silicon bring-up failed: {err}"),
                )
            })?;
            return Ok(AuthenticatedHibGraduationReport {
                device_id: cfg.device_id,
                generation: cfg.generation,
                initial_security_state: initial_state,
                final_security_state: HibSiliconSecurityState::PreUngatedWarmSilicon,
                firmware_slot: desc.firmware_slot,
                certificate_digest: desc.expected_certificate_digest,
                auth_token: HibMailboxAuthToken(0),
                firmware_source: Some(FirmwareBlobSourceKind::PreUngatedHardware),
                observed_hib_firmware_version_csr: init_fw_ver,
                observed_hib_auth_status_csr: init_auth_status,
                ungated_pxc_clock_island_mask: PxcClockIslandMask(report.ungated_islands.0),
                dispatch_mode_provenance: "physical_mxu_asic",
                bring_up_report: Some(report),
            });
        }

        Ok(AuthenticatedHibGraduationReport {
            device_id: cfg.device_id,
            generation: cfg.generation,
            initial_security_state: initial_state,
            final_security_state: HibSiliconSecurityState::HypervisorGatedGuest,
            firmware_slot: desc.firmware_slot,
            certificate_digest: desc.expected_certificate_digest,
            auth_token: HibMailboxAuthToken(0),
            firmware_source: None,
            observed_hib_firmware_version_csr: init_fw_ver,
            observed_hib_auth_status_csr: init_auth_status,
            ungated_pxc_clock_island_mask: PxcClockIslandMask(init_islands),
            dispatch_mode_provenance: "host_simd_fallback",
            bring_up_report: None,
        })
    }
}
