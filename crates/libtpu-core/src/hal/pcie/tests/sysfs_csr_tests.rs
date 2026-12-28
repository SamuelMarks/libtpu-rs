//! `PCIe` capability bounds, post-FLR microcode handshake, BAR0 PMU sampler, and authenticated HIB tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[allow(clippy::wildcard_imports)]
use super::*;

/// Minimal [`SequencerBringUpPort`] stub exercising default trait methods and `read_pcie_device_status_u16` error propagation.
struct FailingPcieStatusPort;

impl SequencerBringUpPort for FailingPcieStatusPort {
    fn read_reset_on_open(&self) -> LibTpuResult<bool> {
        Ok(false)
    }

    fn read_pcie_device_status_u16(&self) -> LibTpuResult<u16> {
        Err(LibTpuError::DeviceNotFound { device_id: 0 })
    }

    fn read_bar0_u64(&self, _offset: MmioOffset) -> LibTpuResult<u64> {
        Ok(u64::MAX)
    }

    fn write_bar0_u64(&mut self, _offset: MmioOffset, _value: u64) -> LibTpuResult<()> {
        Ok(())
    }

    fn read_bar2_u64(&self, _offset: MmioOffset) -> LibTpuResult<u64> {
        Ok(u64::MAX)
    }

    fn write_bar2_u64(&mut self, _offset: MmioOffset, _value: u64) -> LibTpuResult<()> {
        Ok(())
    }

    fn partition_gasket_page_tables(
        &mut self,
        _total_entries: u64,
        _simple_entries: u64,
    ) -> LibTpuResult<u64> {
        Ok(1)
    }

    fn sleep_backoff_us(&mut self, _delay_us: u64) {}
}

/// Verifies capability-pointer bounds in [`read_sysfs_pcie_device_status`], default `SequencerBringUpPort` methods,
///
/// and `read_pcie_device_status_u16` error propagation in [`AsicSequencerBringUpMachine::execute`].
#[test]
fn test_pcie_cap_bounds_and_port_error_propagation() {
    let dir = std::env::temp_dir().join(format!("libtpu_pcie_unit_bounds_{}", std::process::id()));
    std::fs::create_dir_all(&dir).ok();

    // 1. `cap_ptr < 0x40` (`0x20`) -> breaks and returns `None`
    let mut low_cap = vec![0_u8; 96];
    if let Some(st) = low_cap.get_mut(0x06..0x08) {
        st.copy_from_slice(&0x0010_u16.to_le_bytes());
    }
    if let Some(p) = low_cap.get_mut(0x34) {
        *p = 0x20;
    }
    std::fs::write(dir.join("config"), &low_cap).ok();
    assert_eq!(read_sysfs_pcie_device_status(&dir), None);

    // 2. Out-of-bounds cap pointer and 1-byte truncated `PCI_CAP_ID_EXP` `Device Status`
    if let Some(p) = low_cap.get_mut(0x34) {
        *p = 0x70;
    }
    std::fs::write(dir.join("config"), &low_cap).ok();
    assert_eq!(read_sysfs_pcie_device_status(&dir), None);
    let mut trunc_exp = vec![0_u8; 0x4B];
    if let Some(st) = trunc_exp.get_mut(0x06..0x08) {
        st.copy_from_slice(&0x0010_u16.to_le_bytes());
    }
    if let Some(p) = trunc_exp.get_mut(0x34) {
        *p = 0x40;
    }
    if let Some(cid) = trunc_exp.get_mut(0x40) {
        *cid = PCI_CAP_ID_EXP;
    }
    std::fs::write(dir.join("config"), &trunc_exp).ok();
    assert_eq!(read_sysfs_pcie_device_status(&dir), None);
    std::fs::remove_dir_all(&dir).ok();

    // 3. Default `configure_vfio_bus_master_and_msix`, `read_pcie_device_status_u16` `Err` propagation,
    //    and `verify_against_golden_trace` `obs.kind != exp.kind` mismatch
    let mut port = FailingPcieStatusPort;
    assert_eq!(port.driver_mode(), KernelDriverMode::Gasket);
    assert_eq!(port.configure_vfio_bus_master_and_msix().ok(), Some(1));
    let machine = AsicSequencerBringUpMachine::new(AsicSequencerBringUpConfig::for_device(
        DeviceId(0),
        TpuGeneration::V5e,
    ));
    assert!(machine.execute(&mut port).is_err());
    let expected_trace = golden_csr_trace_fixture(TpuGeneration::V5e);
    let mut bad_kind_trace = expected_trace.clone();
    if let Some(first) = bad_kind_trace.first_mut() {
        first.kind = GoldenCsrTraceStepKind::WriteBar2;
    }
    assert!(
        machine
            .verify_against_golden_trace(&bad_kind_trace, &expected_trace)
            .is_err()
    );
}

/// Configurable mock hardware & microcode bring-up harness for 100%-branch-covered post-FLR tests.
struct MockPostFlrHarness {
    /// Target generation.
    generation: TpuGeneration,
    /// Driver mode (`Gasket` or `Vfio`).
    driver_mode: KernelDriverMode,
    /// Simulated `reset_on_open` flag (`Err` when `fail_reset_read` is true).
    reset_on_open: bool,
    /// Simulated initial `clock_island_status_csr` value before bring-up.
    initial_islands: u64,
    /// Simulated `PCIe` `Device Status` word.
    pcie_devsta: u16,
    /// Simulated PLL lock status (`0` simulates PLL timeout).
    pll_locked_bits: u64,
    /// Optional firmware payload returned by `load_firmware_blob`.
    firmware_blob: Option<Vec<u8>>,
    /// Simulated `HIB_FW_STATUS` returned by `stage_firmware_slot`.
    staged_fw_status: u64,
    /// Fault injection selector (`0 = none`, `1..=8 = specific failure sites`).
    fault_site: u8,
    /// Count of BAR0 writes observed so far.
    bar0_write_count: u8,
    /// Whether stage 3 `execute_dyn` has started.
    in_bring_up: bool,
}

impl MockPostFlrHarness {
    /// Constructs a healthy [`MockPostFlrHarness`] for `generation`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    fn healthy(generation: TpuGeneration) -> Self {
        let rmap = ChipRegisterMap::for_generation(generation);
        let blob = PostFlrMicrocodeDescriptor::canonical_microcode_image(generation).to_vec();
        Self {
            generation,
            driver_mode: rmap.expected_driver_mode(),
            reset_on_open: true,
            initial_islands: 0,
            pcie_devsta: 0,
            pll_locked_bits: PllLockStatusFlags::required_for_generation(generation).bits(),
            firmware_blob: Some(blob),
            staged_fw_status: 0x1,
            fault_site: 0,
            bar0_write_count: 0,
            in_bring_up: false,
        }
    }
}

impl SequencerBringUpPort for MockPostFlrHarness {
    fn driver_mode(&self) -> KernelDriverMode {
        self.driver_mode
    }

    fn read_reset_on_open(&self) -> LibTpuResult<bool> {
        if self.fault_site == 1 {
            return Err(LibTpuError::DeviceNotFound { device_id: 0 });
        }
        Ok(self.reset_on_open)
    }

    fn read_pcie_device_status_u16(&self) -> LibTpuResult<u16> {
        if self.fault_site == 3 {
            return Err(LibTpuError::DeviceNotFound { device_id: 0 });
        }
        Ok(self.pcie_devsta)
    }

    fn read_bar0_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
        let rmap = ChipRegisterMap::for_generation(self.generation);
        if self.fault_site == 2 && offset.0 == rmap.clock_island_status_csr {
            return Err(LibTpuError::DeviceNotFound { device_id: 0 });
        }
        if offset.0 == rmap.hib_revision_csr {
            return Ok((u64::from(self.generation.pcie_device_id()) << 16) | 0x0101);
        }
        if offset.0 == rmap.global_chip_id_csr {
            return Ok(u64::from(self.generation.pcie_device_id()) << 48);
        }
        if offset.0 == rmap.pll_lock_status_csr {
            return Ok(self.pll_locked_bits);
        }
        if offset.0 == rmap.clock_island_status_csr {
            if self.fault_site == 9 && self.in_bring_up {
                return Err(LibTpuError::DeviceNotFound { device_id: 0 });
            }
            if self.in_bring_up {
                return Ok(ClockIslandPowerFlags::required_for_generation(self.generation).bits());
            }
            return Ok(self.initial_islands);
        }
        if self.fault_site == 10 {
            return Err(LibTpuError::DeviceNotFound { device_id: 0 });
        }
        Ok(0)
    }

    fn write_bar0_u64(&mut self, offset: MmioOffset, _value: u64) -> LibTpuResult<()> {
        let rmap = ChipRegisterMap::for_generation(self.generation);
        self.bar0_write_count = self.bar0_write_count.saturating_add(1);
        if (self.fault_site == 5 && self.bar0_write_count == 1)
            || (self.fault_site == 6 && self.bar0_write_count == 2)
            || (self.fault_site == 8 && self.bar0_write_count == 3)
        {
            return Err(LibTpuError::DeviceNotFound { device_id: 0 });
        }
        if offset.0 == rmap.hib_dma_queue_base_csr {
            self.in_bring_up = true;
        }
        Ok(())
    }

    fn read_bar2_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
        let rmap = ChipRegisterMap::for_generation(self.generation);
        if offset.0 == rmap.tc0_run_status_csr {
            return Ok(0x1);
        }
        Ok(0)
    }

    fn write_bar2_u64(&mut self, _offset: MmioOffset, _value: u64) -> LibTpuResult<()> {
        Ok(())
    }

    fn partition_gasket_page_tables(
        &mut self,
        _total_entries: u64,
        _simple_entries: u64,
    ) -> LibTpuResult<u64> {
        Ok(2)
    }

    fn sleep_backoff_us(&mut self, _delay_us: u64) {}
}

impl MicrocodeUploadPort for MockPostFlrHarness {
    fn load_firmware_blob(
        &self,
        _generation: TpuGeneration,
        _slot: HibFirmwareSlotId,
    ) -> LibTpuResult<Option<Vec<u8>>> {
        if self.fault_site == 4 {
            return Err(LibTpuError::DeviceNotFound { device_id: 0 });
        }
        Ok(self.firmware_blob.clone())
    }

    fn stage_firmware_slot(
        &mut self,
        _slot: HibFirmwareSlotId,
        _version: MicrocodeImageVersion,
        _blob: &[u8],
    ) -> LibTpuResult<u64> {
        if self.fault_site == 7 {
            return Err(LibTpuError::DeviceNotFound { device_id: 0 });
        }
        Ok(self.staged_fw_status)
    }
}

/// Mock bring-up port simulating pre-loaded HIB mailbox firmware (`HibMailboxResident`).
struct MailboxReadyHarness(MockPostFlrHarness);

impl SequencerBringUpPort for MailboxReadyHarness {
    fn driver_mode(&self) -> KernelDriverMode {
        self.0.driver_mode()
    }
    fn read_reset_on_open(&self) -> LibTpuResult<bool> {
        self.0.read_reset_on_open()
    }
    fn read_pcie_device_status_u16(&self) -> LibTpuResult<u16> {
        if self.0.in_bring_up && self.0.pcie_devsta != 0 {
            return Ok(self.0.pcie_devsta);
        }
        Ok(0)
    }
    fn read_bar0_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
        let desc = PostFlrMicrocodeDescriptor::for_generation(self.0.generation);
        if offset == desc.hib_fw_status_csr {
            return Ok((u64::from(desc.image_version.as_u32()) << 16) | 0x1);
        }
        self.0.read_bar0_u64(offset)
    }
    fn write_bar0_u64(&mut self, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
        self.0.write_bar0_u64(offset, value)
    }
    fn read_bar2_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
        self.0.read_bar2_u64(offset)
    }
    fn write_bar2_u64(&mut self, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
        self.0.write_bar2_u64(offset, value)
    }
    fn partition_gasket_page_tables(
        &mut self,
        total_entries: u64,
        simple_entries: u64,
    ) -> LibTpuResult<u64> {
        self.0
            .partition_gasket_page_tables(total_entries, simple_entries)
    }
    fn sleep_backoff_us(&mut self, delay_us: u64) {
        self.0.sleep_backoff_us(delay_us);
    }
}

/// Exercises `CleanColdBoot`, `ResetOnOpenTriggered`, `PreInitializedReady`, `Unsupported Request`, digest mismatch, missing-firmware fallback, firmware status error,
///
/// and PLL timeout across `V4`, `V5e`, `V5p`, `V6e`, and `V7x`.
#[test]
#[allow(clippy::too_many_lines)]
fn test_post_flr_microcode_handshake_all_generations_and_faults() {
    for generation in [
        TpuGeneration::V4,
        TpuGeneration::V5e,
        TpuGeneration::V5p,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        let mut cfg = AsicSequencerBringUpConfig::for_device(DeviceId(0), generation);
        cfg.poll_max_attempts = 2;
        let machine = AsicSequencerBringUpMachine::new(cfg);

        // 1. ResetOnOpenTriggered graduation
        let mut p1 = MockPostFlrHarness::healthy(generation);
        let mut m1 = MockPostFlrHarness::healthy(generation);
        let r1 = machine.execute_post_flr_microcode_handshake(&mut p1, &mut m1);
        assert!(r1.is_ok());
        if let Ok(rep) = r1 {
            assert_eq!(rep.reset_state, VfioFlrResetState::ResetOnOpenTriggered);
            assert!(rep.firmware_staged);
            assert!(rep.physical_mxu_graduated);
            assert!(rep.bring_up_report.is_some());
        }

        // 2. CleanColdBoot graduation (`reset_on_open == false`, `initial_islands == 0`)
        let mut p2 = MockPostFlrHarness::healthy(generation);
        p2.reset_on_open = false;
        p2.initial_islands = 0;
        let mut m2 = MockPostFlrHarness::healthy(generation);
        let r2 = machine.execute_post_flr_microcode_handshake(&mut p2, &mut m2);
        assert_eq!(
            r2.ok().map(|r| r.reset_state),
            Some(VfioFlrResetState::CleanColdBoot)
        );

        // 3. PreInitializedReady graduation (`reset_on_open == false`, `initial_islands == required`)
        let mut p3 = MockPostFlrHarness::healthy(generation);
        p3.reset_on_open = false;
        p3.initial_islands = ClockIslandPowerFlags::required_for_generation(generation).bits();
        let mut m3 = MockPostFlrHarness::healthy(generation);
        let r3 = machine.execute_post_flr_microcode_handshake(&mut p3, &mut m3);
        assert_eq!(
            r3.ok().map(|r| r.reset_state),
            Some(VfioFlrResetState::PreInitializedReady)
        );

        // 4. Absent firmware blob on restricted guest -> graceful fallback (`Ok`, not staged)
        let mut p4 = MockPostFlrHarness::healthy(generation);
        let mut m4 = MockPostFlrHarness::healthy(generation);
        m4.firmware_blob = None;
        let r4 = machine.execute_post_flr_microcode_handshake(&mut p4, &mut m4);
        assert_eq!(r4.ok().map(|r| r.physical_mxu_graduated), Some(false));

        // 5. Unsupported Request (`PCIE_DEVSTA_UNSUPP_REQ`) / Fatal Error (`PCIE_DEVSTA_FATAL_ERR`)
        for bad_devsta in [PCIE_DEVSTA_UNSUPP_REQ, PCIE_DEVSTA_FATAL_ERR] {
            let mut p_ur = MockPostFlrHarness::healthy(generation);
            p_ur.pcie_devsta = bad_devsta;
            let mut m_ur = MockPostFlrHarness::healthy(generation);
            assert!(matches!(
                machine.execute_post_flr_microcode_handshake(&mut p_ur, &mut m_ur),
                Err(LibTpuError::PostFlrMicrocodeHandshakeFailed(_))
            ));
        }

        // 6. BLAKE3 digest mismatch
        let mut p_dig = MockPostFlrHarness::healthy(generation);
        let mut m_dig = MockPostFlrHarness::healthy(generation);
        m_dig.firmware_blob = Some(vec![0xAA_u8; 64]);
        assert!(matches!(
            machine.execute_post_flr_microcode_handshake(&mut p_dig, &mut m_dig),
            Err(LibTpuError::PostFlrMicrocodeHandshakeFailed(_))
        ));

        // 7. Firmware status CSR missing `FW_READY`
        let mut p_fw = MockPostFlrHarness::healthy(generation);
        let mut m_fw = MockPostFlrHarness::healthy(generation);
        m_fw.staged_fw_status = 0x2;
        assert!(matches!(
            machine.execute_post_flr_microcode_handshake(&mut p_fw, &mut m_fw),
            Err(LibTpuError::PostFlrMicrocodeHandshakeFailed(_))
        ));

        // 8. PLL lock timeout -> wrapped in `PostFlrMicrocodeHandshakeFailed`
        let mut p_pll = MockPostFlrHarness::healthy(generation);
        p_pll.pll_locked_bits = 0;
        let mut m_pll = MockPostFlrHarness::healthy(generation);
        assert!(matches!(
            machine.execute_post_flr_microcode_handshake(&mut p_pll, &mut m_pll),
            Err(LibTpuError::PostFlrMicrocodeHandshakeFailed(_))
        ));
    }

    // 9. Exercise all remaining I/O error propagation sites (`fault_site` 1..=10)
    let machine = AsicSequencerBringUpMachine::new(AsicSequencerBringUpConfig::for_device(
        DeviceId(0),
        TpuGeneration::V5e,
    ));
    for site in 1_u8..=10_u8 {
        let mut p_err = MockPostFlrHarness::healthy(TpuGeneration::V5e);
        let mut m_err = MockPostFlrHarness::healthy(TpuGeneration::V5e);
        p_err.fault_site = site;
        m_err.fault_site = site;
        if site == 9 {
            p_err.pll_locked_bits = 0;
        }
        if site == 10 {
            m_err.firmware_blob = None;
        }
        assert!(
            machine
                .execute_post_flr_microcode_handshake(&mut p_err, &mut m_err)
                .is_err()
        );
    }

    // 10. Warm non-reset (`PreUngatedHardware`), mailbox-resident (`HibMailboxResident`),
    //     bounded `PcieCompletionTimeoutUs` poll deadline, and `configure_sysfs_reset_on_open_policy`
    let v6_islands = ClockIslandPowerFlags::required_for_generation(TpuGeneration::V6e).bits();
    let mut warm_cfg = AsicSequencerBringUpConfig::for_device(DeviceId(0), TpuGeneration::V6e);
    warm_cfg.poll_max_attempts = 4;
    warm_cfg.completion_timeout = PcieCompletionTimeoutUs(5);
    let warm_machine = AsicSequencerBringUpMachine::new(warm_cfg);

    let mut p_warm = MockPostFlrHarness::healthy(TpuGeneration::V6e);
    p_warm.reset_on_open = false;
    p_warm.initial_islands = v6_islands;
    let mut m_warm = MockPostFlrHarness::healthy(TpuGeneration::V6e);
    m_warm.firmware_blob = None;
    assert_eq!(
        m_warm.firmware_source_kind(),
        FirmwareBlobSourceKind::InjectedTestImage
    );
    assert_eq!(
        m_warm
            .searched_firmware_paths(TpuGeneration::V6e, HibFirmwareSlotId(4))
            .len(),
        2
    );
    let warm_rep = warm_machine.execute_post_flr_microcode_handshake(&mut p_warm, &mut m_warm);
    assert_eq!(
        warm_rep.ok().and_then(|r| r.firmware_source),
        Some(FirmwareBlobSourceKind::PreUngatedHardware)
    );

    // Warm graduation failure inside `execute_dyn` (`pll_locked_bits = 0` + `completion_timeout = 5 us`)
    let mut p_warm_fail = MockPostFlrHarness::healthy(TpuGeneration::V6e);
    p_warm_fail.reset_on_open = false;
    p_warm_fail.initial_islands = v6_islands;
    p_warm_fail.pll_locked_bits = 0;
    let mut m_warm_fail = MockPostFlrHarness::healthy(TpuGeneration::V6e);
    m_warm_fail.firmware_blob = None;
    assert!(matches!(
        warm_machine.execute_post_flr_microcode_handshake(&mut p_warm_fail, &mut m_warm_fail),
        Err(LibTpuError::PostFlrMicrocodeHandshakeFailed(_))
    ));

    // Mailbox-resident microcode (`HibMailboxResident`)
    let mut p_mb = MailboxReadyHarness(MockPostFlrHarness::healthy(TpuGeneration::V6e));
    let mut m_mb = MockPostFlrHarness::healthy(TpuGeneration::V6e);
    m_mb.firmware_blob = None;
    let mb_rep = warm_machine.execute_post_flr_microcode_handshake(&mut p_mb, &mut m_mb);
    assert_eq!(
        mb_rep.ok().and_then(|r| r.firmware_source),
        Some(FirmwareBlobSourceKind::HibMailboxResident)
    );

    // Mid-poll `PCIE_DEVSTA_UNSUPP_REQ` inside `poll_bar0_mask_with_backoff`
    let mut p_mid_ur = MailboxReadyHarness(MockPostFlrHarness::healthy(TpuGeneration::V6e));
    p_mid_ur.0.pcie_devsta = PCIE_DEVSTA_UNSUPP_REQ;
    let mut m_mid_ur = MockPostFlrHarness::healthy(TpuGeneration::V6e);
    m_mid_ur.firmware_blob = None;
    assert!(matches!(
        warm_machine.execute_post_flr_microcode_handshake(&mut p_mid_ur, &mut m_mid_ur),
        Err(LibTpuError::PostFlrMicrocodeHandshakeFailed(_))
    ));

    // `configure_sysfs_reset_on_open_policy` & `restore_sysfs_reset_on_open` across all policy/sysfs branches
    let sysfs_dir =
        std::env::temp_dir().join(format!("libtpu_reset_policy_{}", std::process::id()));
    let dev0_dir = sysfs_dir.join("accel0").join("device");
    std::fs::create_dir_all(&dev0_dir).ok();

    // Absent file
    assert_eq!(
        configure_sysfs_reset_on_open_policy(
            &sysfs_dir,
            0,
            ResetOnOpenPolicy::PreserveUngatedClockIslands
        ),
        (ResetOnOpenPolicy::PreserveUngatedClockIslands, None)
    );
    assert_eq!(
        configure_sysfs_reset_on_open_policy(&sysfs_dir, 0, ResetOnOpenPolicy::TriggerKernelReset),
        (ResetOnOpenPolicy::TriggerKernelReset, None)
    );
    restore_sysfs_reset_on_open(&sysfs_dir, 0, None);

    // Present `1` -> `PreserveUngatedClockIslands` clears to `0`, then `TriggerKernelReset` sets to `1`
    let rst_file = dev0_dir.join("reset_on_open");
    std::fs::write(&rst_file, b"1\n").ok();
    assert_eq!(
        configure_sysfs_reset_on_open_policy(&sysfs_dir, 0, ResetOnOpenPolicy::ReadOnlySysfsLocked),
        (ResetOnOpenPolicy::ReadOnlySysfsLocked, Some(1))
    );
    assert_eq!(
        configure_sysfs_reset_on_open_policy(
            &sysfs_dir,
            0,
            ResetOnOpenPolicy::PreserveUngatedClockIslands
        ),
        (ResetOnOpenPolicy::PreserveUngatedClockIslands, Some(1))
    );
    assert_eq!(
        configure_sysfs_reset_on_open_policy(
            &sysfs_dir,
            0,
            ResetOnOpenPolicy::PreserveUngatedClockIslands
        ),
        (ResetOnOpenPolicy::PreserveUngatedClockIslands, Some(0))
    );
    assert_eq!(
        configure_sysfs_reset_on_open_policy(&sysfs_dir, 0, ResetOnOpenPolicy::TriggerKernelReset),
        (ResetOnOpenPolicy::TriggerKernelReset, Some(0))
    );
    assert_eq!(
        configure_sysfs_reset_on_open_policy(&sysfs_dir, 0, ResetOnOpenPolicy::TriggerKernelReset),
        (ResetOnOpenPolicy::TriggerKernelReset, Some(1))
    );
    restore_sysfs_reset_on_open(&sysfs_dir, 0, Some(0));
    assert_eq!(
        read_sysfs_accel_flag(&sysfs_dir, 0, "reset_on_open"),
        Some(0)
    );
    restore_sysfs_reset_on_open(&sysfs_dir, 0, Some(1));
    assert_eq!(
        read_sysfs_accel_flag(&sysfs_dir, 0, "reset_on_open"),
        Some(1)
    );

    // Directory masquerading as `reset_on_open` forces `std::fs::write` error (even under root) -> `ReadOnlySysfsLocked`
    // Wait: `read_sysfs_accel_flag` needs `Some(1)` or `Some(0)` first, so use read-only permissions on Unix!
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&rst_file, std::fs::Permissions::from_mode(0o444)).ok();
        let (pol_ro_1, prev_ro_1) = configure_sysfs_reset_on_open_policy(
            &sysfs_dir,
            0,
            ResetOnOpenPolicy::PreserveUngatedClockIslands,
        );
        assert_eq!(prev_ro_1, Some(1));
        assert!(matches!(
            pol_ro_1,
            ResetOnOpenPolicy::ReadOnlySysfsLocked | ResetOnOpenPolicy::PreserveUngatedClockIslands
        ));
        std::fs::set_permissions(&rst_file, std::fs::Permissions::from_mode(0o644)).ok();
        std::fs::write(&rst_file, b"0\n").ok();
        std::fs::set_permissions(&rst_file, std::fs::Permissions::from_mode(0o444)).ok();
        let (pol_ro_0, prev_ro_0) = configure_sysfs_reset_on_open_policy(
            &sysfs_dir,
            0,
            ResetOnOpenPolicy::TriggerKernelReset,
        );
        assert_eq!(prev_ro_0, Some(0));
        assert!(matches!(
            pol_ro_0,
            ResetOnOpenPolicy::ReadOnlySysfsLocked | ResetOnOpenPolicy::TriggerKernelReset
        ));
        std::fs::set_permissions(&rst_file, std::fs::Permissions::from_mode(0o644)).ok();
    }
    std::fs::remove_dir_all(&sysfs_dir).ok();
}

/// Mock [`Bar0CsrReader`] backing deterministic unit tests of [`Bar0PmuCounterSampler`].
#[derive(Debug, Default)]
struct MockBar0PmuCsrReader {
    /// Map of BAR0 CSR offsets to 64-bit register values.
    registers: std::collections::BTreeMap<u64, u64>,
    /// Optional CSR offset forced to fail with [`LibTpuError::DeviceNotFound`].
    fail_offset: Option<u64>,
}

impl Bar0CsrReader for MockBar0PmuCsrReader {
    fn read_chip_csr_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
        if self.fail_offset == Some(offset.0) {
            return Err(LibTpuError::DeviceNotFound { device_id: 0 });
        }
        Ok(self.registers.get(&offset.0).copied().unwrap_or(0))
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_bar0_pmu_counter_sampler_all_domains_fallback_and_errors() -> LibTpuResult<()> {
    let state = SharedTpuRuntimeState::new();

    // 1. All-zero BAR0 PMU registers fall back to deterministic architectural synthesis
    let zero_sampler = Bar0PmuCounterSampler::new(MockBar0PmuCsrReader::default());
    assert!(
        zero_sampler
            .sample_chip_pmu_telemetry(DeviceId(64), TpuGeneration::V6e, &state)
            .is_err()
    );
    let fallback_snap =
        zero_sampler.sample_chip_pmu_telemetry(DeviceId(0), TpuGeneration::V6e, &state)?;
    assert_eq!(fallback_snap.device_id, 0);
    assert!(fallback_snap.total_step_cycles >= 1_000);

    // 2. Populated BAR0 PMU CSRs across all 6 `PmuCounterDomain` planes
    let mut regs = std::collections::BTreeMap::new();
    regs.insert(BAR0_CSR_PMU_MXU_BUSY_CYCLES.0, 9_600);
    regs.insert(BAR0_CSR_PMU_VPU_BUSY_CYCLES.0, 2_400);
    regs.insert(BAR0_CSR_PMU_TOTAL_STEP_CYCLES.0, 10_000);
    regs.insert(BAR0_CSR_PMU_HBM_READ_BYTES.0, 8_200_000);
    regs.insert(BAR0_CSR_PMU_HBM_WRITE_BYTES.0, 8_200_000);
    regs.insert(BAR0_CSR_PMU_VMEM_CONFLICT_STALLS.0, 17);
    regs.insert(BAR0_CSR_PMU_VMEM_PEAK_BYTES.0, 16_777_216);
    regs.insert(BAR0_CSR_PMU_SC_UNIQUE_IDS.0, 4_096);
    regs.insert(BAR0_CSR_PMU_SC_COALESCED_UPDATES.0, 16_384);
    regs.insert(BAR0_CSR_PMU_SC_SPMEM_DMA_CYCLES.0, 1_200);
    regs.insert(BAR0_CSR_PMU_ICI_TX_BYTES.0, 33_554_432);
    regs.insert(BAR0_CSR_PMU_ICI_RX_BYTES.0, 33_554_432);
    regs.insert(BAR0_CSR_PMU_ICI_CREDIT_STALLS.0, 25);
    regs.insert(BAR0_CSR_PMU_ICI_FEC_CORRECTED.0, 2);
    let hw_sampler = Bar0PmuCounterSampler::new(MockBar0PmuCsrReader {
        registers: regs.clone(),
        fail_offset: None,
    });
    let hw_snap = hw_sampler.sample_chip_pmu_telemetry(DeviceId(0), TpuGeneration::V6e, &state)?;
    assert_eq!(hw_snap.mxu_utilization_bps, 9_600);
    assert_eq!(hw_snap.vpu_busy_cycles, 2_400);
    assert_eq!(hw_snap.vmem_bank_conflict_stalls, 17);
    assert_eq!(hw_snap.sc_unique_ids, 4_096);
    assert_eq!(hw_snap.ici_credit_stall_cycles, 25);
    assert_eq!(hw_snap.ici_fec_corrected, 2);

    // 3. Every CSR read failure and `0xFFFF_FFFF_FFFF_FFFF` completion-abort branch returns `HardwarePmuTelemetryError`
    for csr in [
        BAR0_CSR_PMU_MXU_BUSY_CYCLES,
        BAR0_CSR_PMU_VPU_BUSY_CYCLES,
        BAR0_CSR_PMU_TOTAL_STEP_CYCLES,
        BAR0_CSR_PMU_HBM_READ_BYTES,
        BAR0_CSR_PMU_HBM_WRITE_BYTES,
        BAR0_CSR_PMU_VMEM_CONFLICT_STALLS,
        BAR0_CSR_PMU_VMEM_PEAK_BYTES,
        BAR0_CSR_PMU_SC_UNIQUE_IDS,
        BAR0_CSR_PMU_SC_COALESCED_UPDATES,
        BAR0_CSR_PMU_SC_SPMEM_DMA_CYCLES,
        BAR0_CSR_PMU_ICI_TX_BYTES,
        BAR0_CSR_PMU_ICI_RX_BYTES,
        BAR0_CSR_PMU_ICI_CREDIT_STALLS,
        BAR0_CSR_PMU_ICI_FEC_CORRECTED,
    ] {
        let err_sampler = Bar0PmuCounterSampler::new(MockBar0PmuCsrReader {
            registers: regs.clone(),
            fail_offset: Some(csr.0),
        });
        assert!(matches!(
            err_sampler.sample_chip_pmu_telemetry(DeviceId(0), TpuGeneration::V6e, &state),
            Err(LibTpuError::HardwarePmuTelemetryError(_))
        ));
    }
    let mut abort_regs = regs;
    abort_regs.insert(BAR0_CSR_PMU_MXU_BUSY_CYCLES.0, u64::MAX);
    let abort_sampler = Bar0PmuCounterSampler::new(MockBar0PmuCsrReader {
        registers: abort_regs,
        fail_offset: None,
    });
    assert!(matches!(
        abort_sampler.sample_chip_pmu_telemetry(DeviceId(0), TpuGeneration::V6e, &state),
        Err(LibTpuError::HardwarePmuTelemetryError(_))
    ));

    // 4. Short-circuit branches of `total_cycles == 0 && hbm_read == 0 && hbm_write == 0 && mxu_busy == 0`
    for single_csr in [
        BAR0_CSR_PMU_HBM_READ_BYTES,
        BAR0_CSR_PMU_HBM_WRITE_BYTES,
        BAR0_CSR_PMU_MXU_BUSY_CYCLES,
    ] {
        let mut one_reg = std::collections::BTreeMap::new();
        one_reg.insert(single_csr.0, 512);
        let s = Bar0PmuCounterSampler::new(MockBar0PmuCsrReader {
            registers: one_reg,
            fail_offset: None,
        });
        let snap = s.sample_chip_pmu_telemetry(DeviceId(0), TpuGeneration::V6e, &state)?;
        assert_eq!(snap.device_id, 0);
    }

    // 5. Read-only `sysfs` `reset_on_open` write failure fallback + `execute` PCIe Device Status fault guard
    let ro_root = std::env::temp_dir().join(format!("libtpu_pcie_ro_sysfs_{}", std::process::id()));
    let dev_dir = ro_root.join("accel0").join("device");
    std::fs::create_dir_all(&dev_dir).ok();
    let attr_p = dev_dir.join("reset_on_open");
    std::fs::write(&attr_p, b"1\n").ok();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&attr_p, std::fs::Permissions::from_mode(0o444)).ok();
    }
    #[cfg(not(unix))]
    if let Ok(meta) = std::fs::metadata(&attr_p) {
        let mut perms = meta.permissions();
        perms.set_readonly(true);
        std::fs::set_permissions(&attr_p, perms).ok();
    }
    let (pol0, _) = configure_sysfs_reset_on_open_policy(
        &ro_root,
        0,
        ResetOnOpenPolicy::PreserveUngatedClockIslands,
    );
    assert_eq!(pol0, ResetOnOpenPolicy::ReadOnlySysfsLocked);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&attr_p, std::fs::Permissions::from_mode(0o644)).ok();
    }
    #[cfg(not(unix))]
    if let Ok(meta) = std::fs::metadata(&attr_p) {
        let mut perms = meta.permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        perms.set_readonly(false);
        std::fs::set_permissions(&attr_p, perms).ok();
    }
    std::fs::write(&attr_p, b"0\n").ok();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&attr_p, std::fs::Permissions::from_mode(0o444)).ok();
    }
    #[cfg(not(unix))]
    if let Ok(meta) = std::fs::metadata(&attr_p) {
        let mut perms = meta.permissions();
        perms.set_readonly(true);
        std::fs::set_permissions(&attr_p, perms).ok();
    }
    let (pol1, _) =
        configure_sysfs_reset_on_open_policy(&ro_root, 0, ResetOnOpenPolicy::TriggerKernelReset);
    assert_eq!(pol1, ResetOnOpenPolicy::ReadOnlySysfsLocked);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&attr_p, std::fs::Permissions::from_mode(0o644)).ok();
    }
    #[cfg(not(unix))]
    if let Ok(meta) = std::fs::metadata(&attr_p) {
        let mut perms = meta.permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        perms.set_readonly(false);
        std::fs::set_permissions(&attr_p, perms).ok();
    }
    std::fs::remove_dir_all(&ro_root).ok();

    {
        /// Mock sequencer bring-up port that triggers a `PCIe` `DEVSTA` fault on the pre-BAR2 guard (`call >= 2`).
        struct PcieFaultOnExecutePort {
            /// Monotonic `read_pcie_device_status_u16` invocation counter.
            devsta_calls: std::cell::Cell<u32>,
        }
        impl SequencerBringUpPort for PcieFaultOnExecutePort {
            fn read_reset_on_open(&self) -> LibTpuResult<bool> {
                Ok(false)
            }
            fn read_bar0_u64(&self, _offset: MmioOffset) -> LibTpuResult<u64> {
                Ok(0x7FFF_FFFF_7FFF_FFFF)
            }
            fn write_bar0_u64(&mut self, _offset: MmioOffset, _value: u64) -> LibTpuResult<()> {
                Ok(())
            }
            fn read_bar2_u64(&self, _offset: MmioOffset) -> LibTpuResult<u64> {
                Ok(1)
            }
            fn write_bar2_u64(&mut self, _offset: MmioOffset, _value: u64) -> LibTpuResult<()> {
                Ok(())
            }
            fn partition_gasket_page_tables(
                &mut self,
                _total: u64,
                _simple: u64,
            ) -> LibTpuResult<u64> {
                Ok(0)
            }
            fn sleep_backoff_us(&mut self, _delay_us: u64) {}
            fn read_pcie_device_status_u16(&self) -> LibTpuResult<u16> {
                let n = self.devsta_calls.get();
                self.devsta_calls.set(n + 1);
                Ok(if n >= 2 { PCIE_DEVSTA_UNSUPP_REQ } else { 0 })
            }
        }
        let seq_machine = AsicSequencerBringUpMachine::new(AsicSequencerBringUpConfig::for_device(
            DeviceId(0),
            TpuGeneration::V6e,
        ));
        let mut fault_port = PcieFaultOnExecutePort {
            devsta_calls: std::cell::Cell::new(0),
        };
        assert!(matches!(
            seq_machine.execute(&mut fault_port),
            Err(LibTpuError::HibSequencerHandshakeFailed { .. })
        ));
    }
    Ok(())
}

/// Mock [`AuthenticatedHibAttachPort`] covering signed HIB discovery, certificate mismatch,
/// DMA ring staging, doorbell commit, and guest fallback branches.
struct MockAuthenticatedHibPort {
    /// Optional signed firmware payload returned by `discover_signed_hib_firmware`.
    signed_blob: Option<(FirmwareBlobSourceKind, Vec<u8>)>,
    /// Value returned by `commit_authenticated_hib_doorbell`.
    committed_auth_status: u64,
}

impl AuthenticatedHibAttachPort for MockAuthenticatedHibPort {
    fn discover_signed_hib_firmware(
        &self,
        _generation: TpuGeneration,
        _env_override_path: Option<&Path>,
    ) -> LibTpuResult<Option<(FirmwareBlobSourceKind, Vec<u8>)>> {
        Ok(self.signed_blob.clone())
    }

    fn stage_hib_management_dma_ring(
        &mut self,
        slot: HibFirmwareSlotId,
        auth_token: HibMailboxAuthToken,
        signed_blob: &[u8],
    ) -> LibTpuResult<u64> {
        Ok(0x2000_0000
            | (u64::from(slot.as_u8()) << 16)
            | (auth_token.0 & 0xFF)
            | (signed_blob.len() as u64))
    }

    fn commit_authenticated_hib_doorbell(
        &mut self,
        _slot: HibFirmwareSlotId,
        _ring_iova: u64,
        _auth_token: HibMailboxAuthToken,
    ) -> LibTpuResult<u64> {
        Ok(self.committed_auth_status)
    }
}

/// Wrapper over [`MockPostFlrHarness`] providing configurable BAR0 `HIB_FIRMWARE_VERSION`, `HIB_AUTH_STATUS`,
///
/// and BAR2 `tc0_run_status_csr` values for security classification tests.
struct AuthStateHarness {
    /// Wrapped base harness.
    inner: MockPostFlrHarness,
    /// Simulated BAR0 `HIB_FIRMWARE_VERSION`.
    fw_version: u64,
    /// Simulated BAR0 `HIB_AUTH_STATUS`.
    auth_status: u64,
    /// Simulated BAR2 `tc0_run_status_csr` (`u64::MAX` simulates `PCIe` completion abort).
    bar2_tc0_status: u64,
}

impl SequencerBringUpPort for AuthStateHarness {
    fn read_reset_on_open(&self) -> LibTpuResult<bool> {
        self.inner.read_reset_on_open()
    }
    fn read_bar0_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
        let desc = AuthenticatedHibFirmwareDescriptor::for_generation(self.inner.generation);
        if offset == desc.hib_firmware_version_csr {
            return Ok(self.fw_version);
        }
        if offset == desc.hib_auth_status_csr {
            return Ok(self.auth_status);
        }
        self.inner.read_bar0_u64(offset)
    }
    fn write_bar0_u64(&mut self, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
        self.inner.write_bar0_u64(offset, value)
    }
    fn read_bar2_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
        let rmap = ChipRegisterMap::for_generation(self.inner.generation);
        if offset.0 == rmap.tc0_run_status_csr {
            return Ok(self.bar2_tc0_status);
        }
        self.inner.read_bar2_u64(offset)
    }
    fn write_bar2_u64(&mut self, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
        self.inner.write_bar2_u64(offset, value)
    }
    fn partition_gasket_page_tables(
        &mut self,
        total_entries: u64,
        simple_entries: u64,
    ) -> LibTpuResult<u64> {
        self.inner
            .partition_gasket_page_tables(total_entries, simple_entries)
    }
    fn sleep_backoff_us(&mut self, delay_us: u64) {
        self.inner.sleep_backoff_us(delay_us);
    }
    fn read_pcie_device_status_u16(&self) -> LibTpuResult<u16> {
        self.inner.read_pcie_device_status_u16()
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_authenticated_hib_attach_port_all_generations_and_fault_branches() -> LibTpuResult<()> {
    for generation in [
        TpuGeneration::V2,
        TpuGeneration::V3,
        TpuGeneration::V4,
        TpuGeneration::V4Lite,
        TpuGeneration::V5e,
        TpuGeneration::V5p,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        let cfg = AsicSequencerBringUpConfig::for_device(DeviceId(0), generation);
        let machine = AsicSequencerBringUpMachine::new(cfg);
        let signed =
            AuthenticatedHibFirmwareDescriptor::canonical_signed_firmware_image(generation)
                .to_vec();
        let mut seq_port = MockPostFlrHarness::healthy(generation);
        let mut hib_port = MockAuthenticatedHibPort {
            signed_blob: Some((FirmwareBlobSourceKind::SysfsFirmwareClass, signed)),
            committed_auth_status: HIB_AUTH_STATUS_READY_MASK | 0x0005_0000,
        };
        let searched_default = hib_port.searched_hib_firmware_paths(generation, None);
        assert_eq!(searched_default.len(), 1);
        let searched_override =
            hib_port.searched_hib_firmware_paths(generation, Some(Path::new("/tmp/custom_hib.fw")));
        assert_eq!(searched_override.len(), 2);

        let rep =
            machine.execute_authenticated_hib_graduation(&mut seq_port, &mut hib_port, None)?;
        assert_eq!(
            rep.initial_security_state,
            HibSiliconSecurityState::HypervisorGatedGuest
        );
        assert_eq!(
            rep.final_security_state,
            HibSiliconSecurityState::AuthenticatedBareMetal
        );
        assert_eq!(rep.dispatch_mode_provenance, "bare_metal_ungated_mxu_asic");
        assert!(rep.final_security_state.is_silicon_ungated());
        assert!(rep.bring_up_report.is_some());
    }

    let v6_cfg = AsicSequencerBringUpConfig {
        completion_timeout: PcieCompletionTimeoutUs(5),
        ..AsicSequencerBringUpConfig::for_device(DeviceId(0), TpuGeneration::V6e)
    };
    let machine = AsicSequencerBringUpMachine::new(v6_cfg);
    let v6_desc = AuthenticatedHibFirmwareDescriptor::for_generation(TpuGeneration::V6e);
    let v6_rmap = ChipRegisterMap::for_generation(TpuGeneration::V6e);
    let v6_islands = v6_desc.required_clock_islands.0;

    // 1. Pre-authenticated bare-metal silicon (`AuthenticatedBareMetal` at open: Ok + bring-up Err)
    let mut pre_auth_inner = MockPostFlrHarness::healthy(TpuGeneration::V6e);
    pre_auth_inner.reset_on_open = false;
    pre_auth_inner.initial_islands = v6_islands;
    let mut pre_auth = AuthStateHarness {
        inner: pre_auth_inner,
        fw_version: 0x0006_0036,
        auth_status: HIB_AUTH_STATUS_READY_MASK,
        bar2_tc0_status: 0x1,
    };
    let mut no_fw_port = MockAuthenticatedHibPort {
        signed_blob: None,
        committed_auth_status: 0,
    };
    let pre_auth_rep =
        machine.execute_authenticated_hib_graduation(&mut pre_auth, &mut no_fw_port, None)?;
    assert_eq!(
        pre_auth_rep.initial_security_state,
        HibSiliconSecurityState::AuthenticatedBareMetal
    );
    assert_eq!(
        pre_auth_rep.firmware_source,
        Some(FirmwareBlobSourceKind::HibMailboxResident)
    );
    pre_auth.inner.pll_locked_bits = 0;
    assert!(matches!(
        machine.execute_authenticated_hib_graduation(&mut pre_auth, &mut no_fw_port, None),
        Err(LibTpuError::AuthenticatedHibFirmwareError(_))
    ));

    // 2. Pre-ungated warm silicon (`PreUngatedWarmSilicon` without firmware: Ok + bring-up Err + `reset_on_open=true` gated fallback + `pxc_probe == u64::MAX`)
    let mut warm_port = MockPostFlrHarness::healthy(TpuGeneration::V6e);
    warm_port.reset_on_open = false;
    warm_port.initial_islands = v6_islands;
    let warm_rep =
        machine.execute_authenticated_hib_graduation(&mut warm_port, &mut no_fw_port, None)?;
    assert_eq!(
        warm_rep.final_security_state,
        HibSiliconSecurityState::PreUngatedWarmSilicon
    );
    assert_eq!(warm_rep.dispatch_mode_provenance, "physical_mxu_asic");

    let mut warm_fail = MockPostFlrHarness::healthy(TpuGeneration::V6e);
    warm_fail.reset_on_open = false;
    warm_fail.initial_islands = v6_islands;
    warm_fail.pll_locked_bits = 0;
    assert!(matches!(
        machine.execute_authenticated_hib_graduation(&mut warm_fail, &mut no_fw_port, None),
        Err(LibTpuError::AuthenticatedHibFirmwareError(_))
    ));

    let mut reset_gated = MockPostFlrHarness::healthy(TpuGeneration::V6e);
    reset_gated.reset_on_open = true;
    reset_gated.initial_islands = v6_islands;
    let gated_rep =
        machine.execute_authenticated_hib_graduation(&mut reset_gated, &mut no_fw_port, None)?;
    assert_eq!(
        gated_rep.final_security_state,
        HibSiliconSecurityState::HypervisorGatedGuest
    );
    assert_eq!(gated_rep.dispatch_mode_provenance, "host_simd_fallback");

    let mut sentinel_inner = MockPostFlrHarness::healthy(TpuGeneration::V6e);
    sentinel_inner.reset_on_open = false;
    sentinel_inner.initial_islands = v6_islands;
    let pxc_sentinel = AuthStateHarness {
        inner: sentinel_inner,
        fw_version: 0x0006_0036,
        auth_status: HIB_AUTH_STATUS_READY_MASK,
        bar2_tc0_status: u64::MAX,
    };
    let (sentinel_state, _, _, _) = machine.classify_hib_silicon_security_state(&pxc_sentinel)?;
    assert_eq!(
        sentinel_state,
        HibSiliconSecurityState::HypervisorGatedGuest
    );

    let mut zero_fw_inner = MockPostFlrHarness::healthy(TpuGeneration::V6e);
    zero_fw_inner.reset_on_open = true;
    zero_fw_inner.initial_islands = v6_islands;
    let zero_fw_harness = AuthStateHarness {
        inner: zero_fw_inner,
        fw_version: 0,
        auth_status: HIB_AUTH_STATUS_READY_MASK,
        bar2_tc0_status: 0x1,
    };
    let (zero_fw_state, observed_fw_ver, _, _) =
        machine.classify_hib_silicon_security_state(&zero_fw_harness)?;
    assert_eq!(zero_fw_state, HibSiliconSecurityState::HypervisorGatedGuest);
    assert_eq!(observed_fw_ver, 0);

    // 3. Fault branches: initial PCIe DEVSTA fault, post-BAR2 PCIe DEVSTA fault, digest mismatch, auth_status not ready, bring-up failure after auth
    let mut devsta_pre = MockPostFlrHarness::healthy(TpuGeneration::V6e);
    devsta_pre.pcie_devsta = PCIE_DEVSTA_FATAL_ERR;
    assert!(matches!(
        machine.classify_hib_silicon_security_state(&devsta_pre),
        Err(LibTpuError::AuthenticatedHibFirmwareError(_))
    ));

    {
        /// Port asserting `PCIE_DEVSTA_UNSUPP_REQ` on the second `read_pcie_device_status_u16` call (after BAR2 probe).
        struct PostBar2DevstaFaultPort {
            /// Wrapped harness.
            inner: MockPostFlrHarness,
            /// Call counter.
            calls: std::cell::Cell<u32>,
        }
        impl SequencerBringUpPort for PostBar2DevstaFaultPort {
            fn read_reset_on_open(&self) -> LibTpuResult<bool> {
                self.inner.read_reset_on_open()
            }
            fn read_bar0_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
                self.inner.read_bar0_u64(offset)
            }
            fn write_bar0_u64(&mut self, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
                self.inner.write_bar0_u64(offset, value)
            }
            fn read_bar2_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
                self.inner.read_bar2_u64(offset)
            }
            fn write_bar2_u64(&mut self, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
                self.inner.write_bar2_u64(offset, value)
            }
            fn partition_gasket_page_tables(
                &mut self,
                total_entries: u64,
                simple_entries: u64,
            ) -> LibTpuResult<u64> {
                self.inner
                    .partition_gasket_page_tables(total_entries, simple_entries)
            }
            fn sleep_backoff_us(&mut self, delay_us: u64) {
                self.inner.sleep_backoff_us(delay_us);
            }
            fn read_pcie_device_status_u16(&self) -> LibTpuResult<u16> {
                let n = self.calls.get();
                self.calls.set(n + 1);
                Ok(if n >= 1 { PCIE_DEVSTA_UNSUPP_REQ } else { 0 })
            }
        }
        let mut inner = MockPostFlrHarness::healthy(TpuGeneration::V6e);
        inner.initial_islands = v6_islands;
        let post_fault = PostBar2DevstaFaultPort {
            inner,
            calls: std::cell::Cell::new(0),
        };
        assert!(matches!(
            machine.classify_hib_silicon_security_state(&post_fault),
            Err(LibTpuError::AuthenticatedHibFirmwareError(_))
        ));
    }

    let mut bad_digest_seq = MockPostFlrHarness::healthy(TpuGeneration::V6e);
    let mut bad_digest_hib = MockAuthenticatedHibPort {
        signed_blob: Some((FirmwareBlobSourceKind::SysfsFirmwareClass, vec![0xAA; 96])),
        committed_auth_status: HIB_AUTH_STATUS_READY_MASK,
    };
    assert!(matches!(
        machine.execute_authenticated_hib_graduation(
            &mut bad_digest_seq,
            &mut bad_digest_hib,
            None
        ),
        Err(LibTpuError::AuthenticatedHibFirmwareError(_))
    ));

    let valid_v6 =
        AuthenticatedHibFirmwareDescriptor::canonical_signed_firmware_image(TpuGeneration::V6e)
            .to_vec();
    let mut unauth_seq = MockPostFlrHarness::healthy(TpuGeneration::V6e);
    let mut unauth_hib = MockAuthenticatedHibPort {
        signed_blob: Some((FirmwareBlobSourceKind::SysfsFirmwareClass, valid_v6.clone())),
        committed_auth_status: 0x1,
    };
    assert!(matches!(
        machine.execute_authenticated_hib_graduation(&mut unauth_seq, &mut unauth_hib, None),
        Err(LibTpuError::AuthenticatedHibFirmwareError(_))
    ));

    let mut pll_fail_seq = MockPostFlrHarness::healthy(TpuGeneration::V6e);
    pll_fail_seq.pll_locked_bits = 0;
    let mut ok_hib = MockAuthenticatedHibPort {
        signed_blob: Some((FirmwareBlobSourceKind::SysfsFirmwareClass, valid_v6)),
        committed_auth_status: HIB_AUTH_STATUS_READY_MASK,
    };
    let _ = v6_rmap;
    assert!(matches!(
        machine.execute_authenticated_hib_graduation(&mut pll_fail_seq, &mut ok_hib, None),
        Err(LibTpuError::AuthenticatedHibFirmwareError(_))
    ));

    // Verify X.509 / Ed25519 + Blake3 `"TPUHIBX5"` manifest graduation
    let valid_x509 = AuthenticatedHibFirmwareDescriptor::canonical_x509_ed25519_signed_manifest(
        TpuGeneration::V7x,
    )
    .to_vec();
    let v7_machine = AsicSequencerBringUpMachine::new(AsicSequencerBringUpConfig::for_device(
        DeviceId(0),
        TpuGeneration::V7x,
    ));
    let mut v7_seq = MockPostFlrHarness::healthy(TpuGeneration::V7x);
    let mut v7_hib = MockAuthenticatedHibPort {
        signed_blob: Some((FirmwareBlobSourceKind::SysfsFirmwareClass, valid_x509)),
        committed_auth_status: HIB_AUTH_STATUS_READY_MASK,
    };
    let v7_rep = v7_machine.execute_authenticated_hib_graduation(&mut v7_seq, &mut v7_hib, None)?;
    assert_eq!(
        v7_rep.final_security_state,
        HibSiliconSecurityState::AuthenticatedBareMetal
    );
    Ok(())
}
