//! HIB interrupt completion, pre-ungated silicon lease, and physical chip bring-up sequencer tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Deterministic mock [`HibInterruptCompletionPort`] exercising `Ok`, invalid `eventfd`,
/// `PCIE_DEVSTA_FATAL_ERR`, and completion-timeout branches.
struct MockHibInterruptPort {
    /// Bound `(core_id, eventfd)` vector table.
    bound_efds: [Option<EventFdHandle>; 2],
    /// Simulated `PCIe` `Device Status` register word.
    pcie_devsta: u16,
    /// Simulated current consumer head (`None` auto-advances to `next_tail`).
    forced_head: Option<u32>,
}

impl HibInterruptCompletionPort for MockHibInterruptPort {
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
                self.pcie_devsta,
                String::from("Invalid eventfd or TensorCore ordinal for MSI-X bind"),
            ));
        }
        if let Some(slot) = self.bound_efds.get_mut(usize::from(core_id)) {
            *slot = Some(eventfd);
        }
        Ok(u32::from(core_id))
    }

    fn submit_hib_command_and_await_msix(
        &mut self,
        device_id: DeviceId,
        core_id: u8,
        next_tail: HibCommandQueueTail,
        epoch: HibDoorbellEpoch,
        timeout: PcieCompletionTimeoutUs,
    ) -> LibTpuResult<HibCommandRingCompletion> {
        let Some(Some(efd)) = self.bound_efds.get(usize::from(core_id)).copied() else {
            return Err(LibTpuError::hib_command_ring_interrupt_error(
                device_id.0,
                core_id,
                0,
                next_tail.0,
                -1,
                self.pcie_devsta,
                String::from("MSI-X completion eventfd not bound for TensorCore"),
            ));
        };
        if (self.pcie_devsta & (PCIE_DEVSTA_FATAL_ERR | PCIE_DEVSTA_UNSUPP_REQ)) != 0 {
            return Err(LibTpuError::hib_command_ring_interrupt_error(
                device_id.0,
                core_id,
                0,
                next_tail.0,
                efd.0,
                self.pcie_devsta,
                format!(
                    "PCIe Device Status fault during HIB MSI-X completion ({:#06x})",
                    self.pcie_devsta
                ),
            ));
        }
        let head = self.forced_head.unwrap_or(next_tail.0);
        if timeout.0 == 0 || head != next_tail.0 {
            return Err(LibTpuError::hib_command_ring_interrupt_error(
                device_id.0,
                core_id,
                head,
                next_tail.0,
                efd.0,
                self.pcie_devsta,
                format!(
                    "HIB command ring MSI-X completion timed out after {} us",
                    timeout.0
                ),
            ));
        }
        Ok(HibCommandRingCompletion {
            device_id,
            core_id,
            settled_head: HibCommandQueueHead(head),
            submitted_tail: next_tail,
            doorbell_epoch: epoch,
            eventfd: efd,
        })
    }
}

#[test]
fn test_hib_interrupt_completion_port_all_branches() -> LibTpuResult<()> {
    let mut port = MockHibInterruptPort {
        bound_efds: [None, None],
        pcie_devsta: 0,
        forced_head: None,
    };
    assert!(matches!(
        port.bind_msix_completion_eventfd(DeviceId(0), 0, EventFdHandle(-1)),
        Err(LibTpuError::HibCommandRingInterruptError(_))
    ));
    assert!(matches!(
        port.bind_msix_completion_eventfd(DeviceId(0), 2, EventFdHandle(7)),
        Err(LibTpuError::HibCommandRingInterruptError(_))
    ));
    assert!(matches!(
        port.submit_hib_command_and_await_msix(
            DeviceId(0),
            0,
            HibCommandQueueTail(1),
            HibDoorbellEpoch(1),
            PcieCompletionTimeoutUs(5_000),
        ),
        Err(LibTpuError::HibCommandRingInterruptError(_))
    ));
    assert_eq!(
        port.bind_msix_completion_eventfd(DeviceId(0), 0, EventFdHandle(11))?,
        0
    );
    assert_eq!(
        port.bind_msix_completion_eventfd(DeviceId(0), 1, EventFdHandle(12))?,
        1
    );
    let done0 = port.submit_hib_command_and_await_msix(
        DeviceId(0),
        0,
        HibCommandQueueTail(4),
        HibDoorbellEpoch(9),
        PcieCompletionTimeoutUs(10_000),
    )?;
    assert_eq!(done0.settled_head, HibCommandQueueHead(4));
    assert_eq!(done0.doorbell_epoch, HibDoorbellEpoch(9));
    let done1 = port.submit_hib_command_and_await_msix(
        DeviceId(0),
        1,
        HibCommandQueueTail(5),
        HibDoorbellEpoch(10),
        PcieCompletionTimeoutUs(10_000),
    )?;
    assert_eq!(done1.core_id, 1);
    assert_eq!(done1.eventfd, EventFdHandle(12));

    port.forced_head = Some(2);
    assert!(matches!(
        port.submit_hib_command_and_await_msix(
            DeviceId(0),
            0,
            HibCommandQueueTail(5),
            HibDoorbellEpoch(11),
            PcieCompletionTimeoutUs(5_000),
        ),
        Err(LibTpuError::HibCommandRingInterruptError(_))
    ));
    port.forced_head = None;
    assert!(matches!(
        port.submit_hib_command_and_await_msix(
            DeviceId(0),
            0,
            HibCommandQueueTail(5),
            HibDoorbellEpoch(11),
            PcieCompletionTimeoutUs(0),
        ),
        Err(LibTpuError::HibCommandRingInterruptError(_))
    ));
    port.pcie_devsta = PCIE_DEVSTA_FATAL_ERR;
    assert!(matches!(
        port.submit_hib_command_and_await_msix(
            DeviceId(0),
            0,
            HibCommandQueueTail(5),
            HibDoorbellEpoch(12),
            PcieCompletionTimeoutUs(5_000),
        ),
        Err(LibTpuError::HibCommandRingInterruptError(_))
    ));
    Ok(())
}

/// Deterministic mock [`PreUngatedSiliconLeasePort`] exercising `SCM_RIGHTS` lease handoff,
/// vendor-signed cold boot, guest fallback, invalid FD, and `DEVSTA` fault branches.
struct MockPreUngatedLeasePort {
    /// Optional raw FD returned from `acquire_scm_rights_vfio_lease`.
    raw_lease_fd: Option<i32>,
    /// Monotonic lease epoch returned alongside `raw_lease_fd`.
    epoch: SiliconLeaseEpoch,
    /// Simulated BAR0 [`HibSiliconSecurityState`].
    sec_state: HibSiliconSecurityState,
    /// Simulated `PCIe` `Device Status` register word.
    devsta: u16,
}

impl PreUngatedSiliconLeasePort for MockPreUngatedLeasePort {
    fn acquire_scm_rights_vfio_lease(
        &mut self,
        device_id: DeviceId,
        socket_path: &str,
    ) -> LibTpuResult<Option<(VfioContainerLeaseFd, SiliconLeaseEpoch)>> {
        match self.raw_lease_fd {
            Some(raw_fd) => {
                let fd = VfioContainerLeaseFd::new_checked(device_id.0, raw_fd, socket_path)?;
                Ok(Some((fd, self.epoch)))
            }
            None => Ok(None),
        }
    }

    fn verify_clock_islands_ungated(
        &mut self,
        device_id: DeviceId,
        _generation: TpuGeneration,
    ) -> LibTpuResult<(HibSiliconSecurityState, PxcClockIslandMask)> {
        if (self.devsta & (PCIE_DEVSTA_FATAL_ERR | PCIE_DEVSTA_UNSUPP_REQ)) != 0 {
            return Err(LibTpuError::pre_ungated_silicon_lease_error(
                device_id.0,
                self.raw_lease_fd.unwrap_or(-1),
                String::from("/var/run/libtpu/vfio.sock"),
                "pcie_devsta_fault",
                format!("PCIe DEVSTA fault {:#06x}", self.devsta),
            ));
        }
        Ok((self.sec_state, PxcClockIslandMask(0x0F)))
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_pre_ungated_silicon_lease_coordinator_all_branches() -> LibTpuResult<()> {
    let mut port = MockPreUngatedLeasePort {
        raw_lease_fd: Some(17),
        epoch: SiliconLeaseEpoch(42),
        sec_state: HibSiliconSecurityState::PreUngatedWarmSilicon,
        devsta: 0,
    };
    let leased = SiliconLeaseCoordinator::negotiate_silicon_lease(
        DeviceId(0),
        TpuGeneration::V6e,
        Some(" /var/run/libtpu/vfio.sock "),
        true,
        &mut port,
    )?;
    assert_eq!(
        leased.lease_mode,
        SiliconClockLeaseMode::InheritedVfioDaemonLease
    );
    assert_eq!(leased.inherited_fd, Some(VfioContainerLeaseFd(17)));
    assert_eq!(leased.lease_epoch, SiliconLeaseEpoch(42));
    assert_eq!(
        leased.reset_policy,
        ResetOnOpenPolicy::PreserveUngatedClockIslands
    );
    assert_eq!(leased, leased.clone());
    assert_ne!(format!("{leased:?}"), "");
    assert_ne!(format!("{SiliconLeaseCoordinator:?}"), "");

    port.raw_lease_fd = None;
    port.sec_state = HibSiliconSecurityState::AuthenticatedBareMetal;
    let cold_signed = SiliconLeaseCoordinator::negotiate_silicon_lease(
        DeviceId(1),
        TpuGeneration::V5p,
        Some("   "),
        true,
        &mut port,
    )?;
    assert_eq!(
        cold_signed.lease_mode,
        SiliconClockLeaseMode::VendorSignedHibColdBoot
    );
    assert!(cold_signed.inherited_fd.is_none());

    port.sec_state = HibSiliconSecurityState::HypervisorGatedGuest;
    let guest_ok = SiliconLeaseCoordinator::negotiate_silicon_lease(
        DeviceId(2),
        TpuGeneration::V4,
        None,
        false,
        &mut port,
    )?;
    assert_eq!(guest_ok.lease_mode, SiliconClockLeaseMode::DirectKernelOpen);
    assert_eq!(guest_ok.reset_policy, ResetOnOpenPolicy::TriggerKernelReset);

    assert!(matches!(
        SiliconLeaseCoordinator::negotiate_silicon_lease(
            DeviceId(2),
            TpuGeneration::V4,
            None,
            true,
            &mut port,
        ),
        Err(LibTpuError::PreUngatedSiliconLeaseError(_))
    ));

    port.raw_lease_fd = Some(19);
    assert!(matches!(
        SiliconLeaseCoordinator::negotiate_silicon_lease(
            DeviceId(2),
            TpuGeneration::V4,
            Some("/var/run/libtpu/vfio.sock"),
            true,
            &mut port,
        ),
        Err(LibTpuError::PreUngatedSiliconLeaseError(_))
    ));

    port.raw_lease_fd = Some(-3);
    assert!(matches!(
        SiliconLeaseCoordinator::negotiate_silicon_lease(
            DeviceId(0),
            TpuGeneration::V6e,
            Some("/var/run/libtpu/vfio.sock"),
            false,
            &mut port,
        ),
        Err(LibTpuError::PreUngatedSiliconLeaseError(_))
    ));

    port.raw_lease_fd = None;
    port.devsta = PCIE_DEVSTA_UNSUPP_REQ;
    assert!(matches!(
        SiliconLeaseCoordinator::negotiate_silicon_lease(
            DeviceId(0),
            TpuGeneration::V6e,
            None,
            false,
            &mut port,
        ),
        Err(LibTpuError::PreUngatedSiliconLeaseError(_))
    ));
    Ok(())
}

/// Fault-injecting [`super::super::syscall::SiliconMmioTransport`] wrapper that fails on the exact `fail_at_call` MMIO operation to achieve 100% branch coverage across
///
/// every `?` in [`PhysicalChipBringUpSequencer::bring_up_chip`].
#[derive(Debug)]
struct FailAtMmioCallTransport {
    /// Underlying golden trace replay transport.
    inner: GoldenTraceReplayMmioTransport,
    /// Monotonic MMIO 64-bit access counter.
    calls: std::sync::atomic::AtomicUsize,
    /// Zero-based MMIO call index at which to inject an error (`usize::MAX` disables injection).
    fail_at_call: usize,
    /// Whether `bar_aperture_size(2)` reports `Some` (`Gasket`) or `None` (unified `BAR0` `VFIO`).
    expose_bar2: bool,
}

impl SiliconMmioTransport for FailAtMmioCallTransport {
    fn bar_aperture_size(&self, bar_index: u8) -> Option<ByteSize> {
        if bar_index == 2 && !self.expose_bar2 {
            return None;
        }
        self.inner.bar_aperture_size(bar_index)
    }

    fn read_gcsr_u32(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u32> {
        self.inner.read_gcsr_u32(bar_index, offset)
    }

    fn write_gcsr_u32(&self, bar_index: u8, offset: MmioOffset, value: u32) -> LibTpuResult<()> {
        self.inner.write_gcsr_u32(bar_index, offset, value)
    }

    fn read_gcsr_u64(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u64> {
        let idx = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if idx == self.fail_at_call {
            return Err(LibTpuError::InvalidArgument {
                parameter: "injected_mmio_read_fault",
                reason: format!("Fault at MMIO call {idx}"),
            });
        }
        let effective_bar =
            if !self.expose_bar2 && offset.0 >= 0x0400_0000 && offset.0 != 0xA106_7000 {
                2
            } else {
                bar_index
            };
        self.inner.read_gcsr_u64(effective_bar, offset)
    }

    fn write_gcsr_u64(&self, bar_index: u8, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
        let idx = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if idx == self.fail_at_call {
            return Err(LibTpuError::InvalidArgument {
                parameter: "injected_mmio_write_fault",
                reason: format!("Fault at MMIO call {idx}"),
            });
        }
        let effective_bar = if !self.expose_bar2 && offset.0 >= 0x0400_0000 {
            2
        } else {
            bar_index
        };
        self.inner.write_gcsr_u64(effective_bar, offset, value)
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_physical_chip_bringup_sequencer_golden_traces_and_all_error_branches() -> LibTpuResult<()> {
    use super::super::syscall::{
        GoldenMmioStep, GoldenMmioStepKind, GoldenTraceReplayMmioTransport, PhysicalMmioTransport,
    };

    // 1. Replay all 5 checked-in Phase 0 golden bring-up traces (`v4`, `v5e`, `v5p`, `v6e`, `v7x`)!
    let golden_traces: &[(TpuGeneration, KernelDriverMode, &str)] = &[
        (
            TpuGeneration::V4,
            KernelDriverMode::Gasket,
            include_str!(
                "../../../../../../docs/reverse_engineering/golden_mmio_traces/v4_golden_bringup.json"
            ),
        ),
        (
            TpuGeneration::V5e,
            KernelDriverMode::Vfio,
            include_str!(
                "../../../../../../docs/reverse_engineering/golden_mmio_traces/v5e_golden_bringup.json"
            ),
        ),
        (
            TpuGeneration::V5p,
            KernelDriverMode::Vfio,
            include_str!(
                "../../../../../../docs/reverse_engineering/golden_mmio_traces/v5p_golden_bringup.json"
            ),
        ),
        (
            TpuGeneration::V6e,
            KernelDriverMode::Vfio,
            include_str!(
                "../../../../../../docs/reverse_engineering/golden_mmio_traces/v6e_golden_bringup.json"
            ),
        ),
        (
            TpuGeneration::V7x,
            KernelDriverMode::Vfio,
            include_str!(
                "../../../../../../docs/reverse_engineering/golden_mmio_traces/v7x_golden_bringup.json"
            ),
        ),
    ];

    for &(generation, mode, json_text) in golden_traces {
        let replay = GoldenTraceReplayMmioTransport::from_golden_json_array(json_text)?;
        let cfg = PhysicalChipBringUpConfig::for_chip(DeviceId(0), generation, mode);
        let seq = PhysicalChipBringUpSequencer::new(cfg);
        let rep = seq.bring_up_chip(&replay)?;
        assert!(replay.is_complete());
        assert!(rep.sequencer_ready);
        assert_eq!(rep.runtime_base_abi_version, 167);
        assert!(rep.chip_config_version > 0);
        assert_eq!(rep.sku_code, generation.pcie_device_id());
        assert_eq!(
            rep.security_state,
            HibSiliconSecurityState::AuthenticatedBareMetal
        );
    }

    // 2. Unified BAR0-only (`expose_bar2 == false`) VFIO path + per-call MMIO fault injection (`0..18`)
    let v6e_json = include_str!(
        "../../../../../../docs/reverse_engineering/golden_mmio_traces/v6e_golden_bringup.json"
    );
    let unified_ok = FailAtMmioCallTransport {
        inner: GoldenTraceReplayMmioTransport::from_golden_json_array(v6e_json)?,
        calls: std::sync::atomic::AtomicUsize::new(0),
        fail_at_call: usize::MAX,
        expose_bar2: false,
    };
    let unified_rep = PhysicalChipBringUpSequencer::new(PhysicalChipBringUpConfig::for_chip(
        DeviceId(0),
        TpuGeneration::V6e,
        KernelDriverMode::Vfio,
    ))
    .bring_up_chip(&unified_ok)?;
    assert!(unified_rep.sequencer_ready);

    for fail_idx in 0..17 {
        let fault_t = FailAtMmioCallTransport {
            inner: GoldenTraceReplayMmioTransport::from_golden_json_array(v6e_json)?,
            calls: std::sync::atomic::AtomicUsize::new(0),
            fail_at_call: fail_idx,
            expose_bar2: true,
        };
        assert!(
            PhysicalChipBringUpSequencer::new(PhysicalChipBringUpConfig::for_chip(
                DeviceId(0),
                TpuGeneration::V6e,
                KernelDriverMode::Vfio,
            ))
            .bring_up_chip(&fault_t)
            .is_err()
        );
    }

    // 3. `reset_all_secondary_cores = true` across dual-TC (`V5p`: TC1 + SC0..SC3) and single-TC (`V6e`: no TC1 + SC0..SC1)
    for generation in [TpuGeneration::V5p, TpuGeneration::V6e] {
        let layout = GenerationGcsrLayout::for_generation(generation);
        let mut steps = vec![
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Read,
                bar_index: 0,
                offset: MmioOffset(layout.bar0_hib_revision.0),
                value: 0x0003_0101,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Read,
                bar_index: 0,
                offset: MmioOffset(layout.bar0_global_chip_id.0),
                value: 0, // Exercises `parsed_sku == 0` fallback branch!
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 0,
                offset: MmioOffset(layout.bar0_hib_dma_ring_base.0),
                value: 0x1000_0000,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 0,
                offset: MmioOffset(layout.bar0_hib_dma_ring_size.0),
                value: 64,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 0,
                offset: MmioOffset(layout.bar0_hib_init_control.0),
                value: 0x1F,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 0,
                offset: MmioOffset(layout.bar0_pll_target_khz.0),
                value: layout.bringup_pll_khz,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Read,
                bar_index: 0,
                offset: MmioOffset(layout.bar0_pll_lock_status.0),
                value: layout.required_pll_lock_mask,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 0,
                offset: MmioOffset(layout.bar0_clock_island_control.0),
                value: layout.required_clock_island_mask,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Read,
                bar_index: 0,
                offset: MmioOffset(layout.bar0_clock_island_status.0),
                value: layout.required_clock_island_mask,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 2,
                offset: MmioOffset(layout.tc0.core_reset.0),
                value: 0,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 2,
                offset: MmioOffset(layout.tc0.pc.0),
                value: 0,
            },
        ];
        if let Some(tc1) = layout.tc1 {
            steps.push(GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 2,
                offset: MmioOffset(tc1.core_reset.0),
                value: 0,
            });
            steps.push(GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 2,
                offset: MmioOffset(tc1.pc.0),
                value: 0,
            });
        }
        for sc in &layout.sparse_cores {
            steps.push(GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 2,
                offset: MmioOffset(sc.core_reset.0),
                value: 0,
            });
        }
        steps.extend([
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 0,
                offset: MmioOffset(layout.bar0_error_collector_clear.0),
                value: 1,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 0,
                offset: MmioOffset(layout.bar0_sync_flag_base.0),
                value: 0,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 0,
                offset: MmioOffset(layout.bar0_sync_flag_base.0 + 8),
                value: 0,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Read,
                bar_index: 2,
                offset: MmioOffset(layout.tc0.run_status.0),
                value: 1,
            },
        ]);
        let total_steps = steps.len();
        let replay_sec = GoldenTraceReplayMmioTransport::new(steps.clone());
        let mut sec_cfg =
            PhysicalChipBringUpConfig::for_chip(DeviceId(0), generation, KernelDriverMode::Vfio);
        sec_cfg.reset_all_secondary_cores = true;
        sec_cfg.sync_flag_clear_words = 2;
        let sec_rep =
            PhysicalChipBringUpSequencer::new(sec_cfg.clone()).bring_up_chip(&replay_sec)?;
        assert!(replay_sec.is_complete());
        assert_eq!(sec_rep.harvest_fuse_mask, 3);
        assert_eq!(sec_rep.sku_code, generation.pcie_device_id());

        for fail_idx in 0..total_steps {
            let fault_sec = FailAtMmioCallTransport {
                inner: GoldenTraceReplayMmioTransport::new(steps.clone()),
                calls: std::sync::atomic::AtomicUsize::new(0),
                fail_at_call: fail_idx,
                expose_bar2: true,
            };
            assert!(
                PhysicalChipBringUpSequencer::new(sec_cfg.clone())
                    .bring_up_chip(&fault_sec)
                    .is_err()
            );
        }
    }

    // 4. `PhysicalMmioTransport` with 128 KiB BAR0 (`MmioOutOfBounds` fallback on `GLOBAL_CHIP_ID = 0xA106_7000`)
    let mut bar0_mem = vec![0_u64; 16_384]; // 128 KiB
    let mut bar2_mem = vec![0_u64; 10_000_000]; // 80 MiB (> V4 0x0403_A018)
    let v4_layout = GenerationGcsrLayout::for_generation(TpuGeneration::V4);
    for (byte_off, word_val) in [
        (v4_layout.bar0_hib_revision.0, 0x005E_0101_u64),
        (
            v4_layout.bar0_pll_lock_status.0,
            v4_layout.required_pll_lock_mask,
        ),
        (
            v4_layout.bar0_clock_island_status.0,
            v4_layout.required_clock_island_mask,
        ),
    ] {
        let idx = usize::try_from(byte_off / 8).unwrap_or(0);
        if let Some(slot) = bar0_mem.get_mut(idx) {
            *slot = word_val;
        }
    }
    let tc0_idx = usize::try_from(v4_layout.tc0.run_status.0 / 8).unwrap_or(0);
    if let Some(slot) = bar2_mem.get_mut(tc0_idx) {
        *slot = 1;
    }
    let phys_t = PhysicalMmioTransport::new(
        Some(MappedBarAperture {
            bar_index: 0,
            base_vaddr: bar0_mem.as_mut_ptr() as usize,
            size: ByteSize(bar0_mem.len() * 8),
            writable: true,
        }),
        Some(MappedBarAperture {
            bar_index: 2,
            base_vaddr: bar2_mem.as_mut_ptr() as usize,
            size: ByteSize(bar2_mem.len() * 8),
            writable: true,
        }),
        None,
    );
    let phys_rep = PhysicalChipBringUpSequencer::new(PhysicalChipBringUpConfig::for_chip(
        DeviceId(0),
        TpuGeneration::V4,
        KernelDriverMode::Gasket,
    ))
    .bring_up_chip(&phys_t)?;
    assert!(phys_rep.sequencer_ready);
    assert_eq!(phys_rep.sku_code, TpuGeneration::V4.pcie_device_id());

    // 5. CloudVmAutoDetect (`hib_rev == 0`) on VFIO (warm ok, bus drop, fatal 0x40, read err) and Gasket
    let mut auto_vfio_cfg = PhysicalChipBringUpConfig::for_chip(
        DeviceId(0),
        TpuGeneration::V6e,
        KernelDriverMode::Vfio,
    );
    auto_vfio_cfg.host_mode = PhysicalBringUpHostMode::CloudVmAutoDetect;
    let v6e_layout = GenerationGcsrLayout::for_generation(TpuGeneration::V6e);
    let warm_ok_t = GoldenTraceReplayMmioTransport::new(vec![
        GoldenMmioStep {
            kind: GoldenMmioStepKind::Read,
            bar_index: 0,
            offset: MmioOffset(v6e_layout.bar0_hib_revision.0),
            value: 0,
        },
        GoldenMmioStep {
            kind: GoldenMmioStepKind::Read,
            bar_index: 2,
            offset: MmioOffset(v6e_layout.tc0.run_status.0),
            value: 1,
        },
    ]);
    let warm_rep =
        PhysicalChipBringUpSequencer::new(auto_vfio_cfg.clone()).bring_up_chip(&warm_ok_t)?;
    assert!(warm_rep.sequencer_ready);
    assert_eq!(
        warm_rep.security_state,
        HibSiliconSecurityState::PreUngatedWarmSilicon
    );

    // SR-IOV VF PF-masked `hib_rev in [0, u64::MAX]` & `tc0_status == u64::MAX` succeed as PreUngatedWarmSilicon
    for pf_hib_rev in [0_u64, u64::MAX] {
        let pf_masked_vf_t = GoldenTraceReplayMmioTransport::new(vec![
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Read,
                bar_index: 0,
                offset: MmioOffset(v6e_layout.bar0_hib_revision.0),
                value: pf_hib_rev,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Read,
                bar_index: 2,
                offset: MmioOffset(v6e_layout.tc0.run_status.0),
                value: u64::MAX,
            },
        ]);
        let pf_masked_rep = PhysicalChipBringUpSequencer::new(auto_vfio_cfg.clone())
            .bring_up_chip(&pf_masked_vf_t)?;
        assert!(pf_masked_rep.sequencer_ready);
        assert_eq!(pf_masked_rep.hib_revision_raw, pf_hib_rev);
        assert_eq!(
            pf_masked_rep.security_state,
            HibSiliconSecurityState::PreUngatedWarmSilicon
        );
        assert_eq!(pf_masked_rep.tc0_run_status, u64::MAX);
    }

    let bad_vf_t = GoldenTraceReplayMmioTransport::new(vec![
        GoldenMmioStep {
            kind: GoldenMmioStepKind::Read,
            bar_index: 0,
            offset: MmioOffset(v6e_layout.bar0_hib_revision.0),
            value: 0,
        },
        GoldenMmioStep {
            kind: GoldenMmioStepKind::Read,
            bar_index: 2,
            offset: MmioOffset(v6e_layout.tc0.run_status.0),
            value: 0x41_u64,
        },
    ]);
    assert!(matches!(
        PhysicalChipBringUpSequencer::new(auto_vfio_cfg.clone()).bring_up_chip(&bad_vf_t),
        Err(LibTpuError::PhysicalHibBringUpError(_))
    ));
    // Truncated trace after hib_rev==0 exercises `?` on `read_completion_status_u64`
    let trunc_vf_t = GoldenTraceReplayMmioTransport::new(vec![GoldenMmioStep {
        kind: GoldenMmioStepKind::Read,
        bar_index: 0,
        offset: MmioOffset(v6e_layout.bar0_hib_revision.0),
        value: 0,
    }]);
    assert!(
        PhysicalChipBringUpSequencer::new(auto_vfio_cfg)
            .bring_up_chip(&trunc_vf_t)
            .is_err()
    );

    let mut auto_gasket_cfg = PhysicalChipBringUpConfig::for_chip(
        DeviceId(0),
        TpuGeneration::V4,
        KernelDriverMode::Gasket,
    );
    auto_gasket_cfg.host_mode = PhysicalBringUpHostMode::CloudVmAutoDetect;
    let gasket_zero_t = GoldenTraceReplayMmioTransport::new(vec![GoldenMmioStep {
        kind: GoldenMmioStepKind::Read,
        bar_index: 0,
        offset: MmioOffset(v4_layout.bar0_hib_revision.0),
        value: 0,
    }]);
    let gasket_rep =
        PhysicalChipBringUpSequencer::new(auto_gasket_cfg.clone()).bring_up_chip(&gasket_zero_t)?;
    assert!(!gasket_rep.sequencer_ready);
    assert_eq!(
        gasket_rep.security_state,
        HibSiliconSecurityState::HypervisorGatedGuest
    );
    let gasket_max_t = GoldenTraceReplayMmioTransport::new(vec![GoldenMmioStep {
        kind: GoldenMmioStepKind::Read,
        bar_index: 0,
        offset: MmioOffset(v4_layout.bar0_hib_revision.0),
        value: u64::MAX,
    }]);
    let gasket_max_rep =
        PhysicalChipBringUpSequencer::new(auto_gasket_cfg.clone()).bring_up_chip(&gasket_max_t)?;
    assert_eq!(gasket_max_rep.hib_revision_raw, 0);
    assert!(!gasket_max_rep.sequencer_ready);
    let mut ro_bar0_words = vec![0_u64; 16_384];
    if let Some(slot) = ro_bar0_words.get_mut((v4_layout.bar0_hib_revision.0 / 8) as usize) {
        *slot = 0x005E_0034;
    }
    let gasket_ro_t = PhysicalMmioTransport::new(
        Some(MappedBarAperture {
            bar_index: 0,
            base_vaddr: ro_bar0_words.as_ptr() as usize,
            size: ByteSize(ro_bar0_words.len() * 8),
            writable: false,
        }),
        None,
        None,
    );
    let gasket_ro_rep =
        PhysicalChipBringUpSequencer::new(auto_gasket_cfg).bring_up_chip(&gasket_ro_t)?;
    assert_eq!(gasket_ro_rep.hib_revision_raw, 0x005E_0034);
    assert!(!gasket_ro_rep.sequencer_ready);

    // 6. Explicit error branches: bad chip_config override, PCIe DEVSTA fault, bus drop u64::MAX,
    //    ColdResetBareMetal hib_rev==0, PLL timeout, Clock-Island timeout, RUN_STATUS fatal 0x40, RUN_STATUS timeout
    let mut bad_archive_cfg = PhysicalChipBringUpConfig::for_chip(
        DeviceId(0),
        TpuGeneration::V6e,
        KernelDriverMode::Vfio,
    );
    bad_archive_cfg.chip_config_archive_override = Some(String::from("missing.binarypb"));
    assert!(
        PhysicalChipBringUpSequencer::new(bad_archive_cfg)
            .bring_up_chip(&GoldenTraceReplayMmioTransport::new(Vec::new()))
            .is_err()
    );

    let mut devsta_cfg = PhysicalChipBringUpConfig::for_chip(
        DeviceId(0),
        TpuGeneration::V6e,
        KernelDriverMode::Vfio,
    );
    devsta_cfg.pcie_device_status = PCIE_DEVSTA_FATAL_ERR;
    assert!(matches!(
        PhysicalChipBringUpSequencer::new(devsta_cfg)
            .bring_up_chip(&GoldenTraceReplayMmioTransport::new(Vec::new())),
        Err(LibTpuError::PhysicalHibBringUpError(_))
    ));

    for bad_hib_rev in [u64::MAX, 0_u64] {
        let t = GoldenTraceReplayMmioTransport::new(vec![GoldenMmioStep {
            kind: GoldenMmioStepKind::Read,
            bar_index: 0,
            offset: MmioOffset(v6e_layout.bar0_hib_revision.0),
            value: bad_hib_rev,
        }]);
        assert!(matches!(
            PhysicalChipBringUpSequencer::new(PhysicalChipBringUpConfig::for_chip(
                DeviceId(0),
                TpuGeneration::V6e,
                KernelDriverMode::Vfio,
            ))
            .bring_up_chip(&t),
            Err(LibTpuError::PhysicalHibBringUpError(_))
        ));
    }

    // PLL lock timeout (`max_poll_attempts = 2`)
    let mut short_poll_cfg = PhysicalChipBringUpConfig::for_chip(
        DeviceId(0),
        TpuGeneration::V4,
        KernelDriverMode::Gasket,
    );
    short_poll_cfg.max_poll_attempts = 2;
    let pll_timeout_t = GoldenTraceReplayMmioTransport::new(vec![
        GoldenMmioStep {
            kind: GoldenMmioStepKind::Read,
            bar_index: 0,
            offset: MmioOffset(v4_layout.bar0_hib_revision.0),
            value: 0x005E_0101,
        },
        GoldenMmioStep {
            kind: GoldenMmioStepKind::Read,
            bar_index: 0,
            offset: MmioOffset(v4_layout.bar0_global_chip_id.0),
            value: 0x005E_0000_0000_0000,
        },
        GoldenMmioStep {
            kind: GoldenMmioStepKind::Write,
            bar_index: 0,
            offset: MmioOffset(v4_layout.bar0_hib_dma_ring_base.0),
            value: 0x1000_0000,
        },
        GoldenMmioStep {
            kind: GoldenMmioStepKind::Write,
            bar_index: 0,
            offset: MmioOffset(v4_layout.bar0_hib_dma_ring_size.0),
            value: 64,
        },
        GoldenMmioStep {
            kind: GoldenMmioStepKind::Write,
            bar_index: 0,
            offset: MmioOffset(v4_layout.bar0_hib_init_control.0),
            value: 0x1F,
        },
        GoldenMmioStep {
            kind: GoldenMmioStepKind::Write,
            bar_index: 0,
            offset: MmioOffset(v4_layout.bar0_pll_target_khz.0),
            value: 1_050_000,
        },
        GoldenMmioStep {
            kind: GoldenMmioStepKind::Read,
            bar_index: 0,
            offset: MmioOffset(v4_layout.bar0_pll_lock_status.0),
            value: 0,
        },
        GoldenMmioStep {
            kind: GoldenMmioStepKind::Read,
            bar_index: 0,
            offset: MmioOffset(v4_layout.bar0_pll_lock_status.0),
            value: 1,
        },
    ]);
    assert!(matches!(
        PhysicalChipBringUpSequencer::new(short_poll_cfg.clone()).bring_up_chip(&pll_timeout_t),
        Err(LibTpuError::PhysicalHibBringUpError(_))
    ));

    // Clock-island timeout (`max_poll_attempts = 1`)
    short_poll_cfg.max_poll_attempts = 1;
    let island_timeout_t = GoldenTraceReplayMmioTransport::new(vec![
        GoldenMmioStep {
            kind: GoldenMmioStepKind::Read,
            bar_index: 0,
            offset: MmioOffset(v4_layout.bar0_hib_revision.0),
            value: 0x005E_0101,
        },
        GoldenMmioStep {
            kind: GoldenMmioStepKind::Read,
            bar_index: 0,
            offset: MmioOffset(v4_layout.bar0_global_chip_id.0),
            value: 0x005E_0000_0000_0000,
        },
        GoldenMmioStep {
            kind: GoldenMmioStepKind::Write,
            bar_index: 0,
            offset: MmioOffset(v4_layout.bar0_hib_dma_ring_base.0),
            value: 0x1000_0000,
        },
        GoldenMmioStep {
            kind: GoldenMmioStepKind::Write,
            bar_index: 0,
            offset: MmioOffset(v4_layout.bar0_hib_dma_ring_size.0),
            value: 64,
        },
        GoldenMmioStep {
            kind: GoldenMmioStepKind::Write,
            bar_index: 0,
            offset: MmioOffset(v4_layout.bar0_hib_init_control.0),
            value: 0x1F,
        },
        GoldenMmioStep {
            kind: GoldenMmioStepKind::Write,
            bar_index: 0,
            offset: MmioOffset(v4_layout.bar0_pll_target_khz.0),
            value: 1_050_000,
        },
        GoldenMmioStep {
            kind: GoldenMmioStepKind::Read,
            bar_index: 0,
            offset: MmioOffset(v4_layout.bar0_pll_lock_status.0),
            value: 0x3F,
        },
        GoldenMmioStep {
            kind: GoldenMmioStepKind::Write,
            bar_index: 0,
            offset: MmioOffset(v4_layout.bar0_clock_island_control.0),
            value: 0x3F,
        },
        GoldenMmioStep {
            kind: GoldenMmioStepKind::Read,
            bar_index: 0,
            offset: MmioOffset(v4_layout.bar0_clock_island_status.0),
            value: 0x01,
        },
    ]);
    assert!(matches!(
        PhysicalChipBringUpSequencer::new(short_poll_cfg.clone()).bring_up_chip(&island_timeout_t),
        Err(LibTpuError::PhysicalHibBringUpError(_))
    ));

    // RUN_STATUS fatal bit `0x40`, timeout (`0`), and Stage 4 SR-IOV VF PF-masked `u64::MAX` matrix
    for (final_run_status, host_mode, drv_mode, expect_ok) in [
        (
            0x40_u64,
            PhysicalBringUpHostMode::ColdResetBareMetal,
            KernelDriverMode::Gasket,
            false,
        ),
        (
            0x00_u64,
            PhysicalBringUpHostMode::ColdResetBareMetal,
            KernelDriverMode::Gasket,
            false,
        ),
        (
            u64::MAX,
            PhysicalBringUpHostMode::ColdResetBareMetal,
            KernelDriverMode::Vfio,
            false,
        ),
        (
            u64::MAX,
            PhysicalBringUpHostMode::CloudVmAutoDetect,
            KernelDriverMode::Gasket,
            false,
        ),
        (
            u64::MAX,
            PhysicalBringUpHostMode::CloudVmAutoDetect,
            KernelDriverMode::Vfio,
            true,
        ),
    ] {
        let mut mode_cfg = short_poll_cfg.clone();
        mode_cfg.host_mode = host_mode;
        mode_cfg.driver_mode = drv_mode;
        let run_fail_t = GoldenTraceReplayMmioTransport::new(vec![
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Read,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_hib_revision.0),
                value: 0x005E_0101,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Read,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_global_chip_id.0),
                value: u64::MAX,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_hib_dma_ring_base.0),
                value: 0x1000_0000,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_hib_dma_ring_size.0),
                value: 64,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_hib_init_control.0),
                value: 0x1F,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_pll_target_khz.0),
                value: 1_050_000,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Read,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_pll_lock_status.0),
                value: 0x3F,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_clock_island_control.0),
                value: 0x3F,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Read,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_clock_island_status.0),
                value: 0x3F,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 2,
                offset: MmioOffset(v4_layout.tc0.core_reset.0),
                value: 0,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_error_collector_clear.0),
                value: 1,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_sync_flag_base.0),
                value: 0,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Read,
                bar_index: 2,
                offset: MmioOffset(v4_layout.tc0.run_status.0),
                value: final_run_status,
            },
        ]);
        let res = PhysicalChipBringUpSequencer::new(mode_cfg).bring_up_chip(&run_fail_t);
        if expect_ok {
            let rep = res?;
            assert!(rep.sequencer_ready);
            assert_eq!(
                rep.security_state,
                HibSiliconSecurityState::PreUngatedWarmSilicon
            );
            assert_eq!(rep.sku_code, TpuGeneration::V4.pcie_device_id());
        } else {
            assert!(matches!(res, Err(LibTpuError::PhysicalHibBringUpError(_))));
        }
    }
    Ok(())
}

#[test]
fn test_verify_ironwood_physical_silicon_bring_up_all_branches() -> LibTpuResult<()> {
    struct MockIronwoodBringUpPort {
        devsta: u16,
        global_id: u64,
        islands: u64,
        gfc_status: u64,
        fail_bar0: bool,
        fail_bar2: bool,
        fail_devsta: bool,
    }
    impl SequencerBringUpPort for MockIronwoodBringUpPort {
        fn read_reset_on_open(&self) -> LibTpuResult<bool> {
            Ok(false)
        }
        fn read_pcie_device_status_u16(&self) -> LibTpuResult<u16> {
            if self.fail_devsta {
                return Err(LibTpuError::NullPointer {
                    parameter: "devsta",
                });
            }
            Ok(self.devsta)
        }
        fn read_bar0_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
            if self.fail_bar0 {
                return Err(LibTpuError::NullPointer { parameter: "bar0" });
            }
            let rmap = ChipRegisterMap::for_generation(TpuGeneration::V7x);
            if offset.0 == rmap.global_chip_id_csr {
                Ok(self.global_id)
            } else {
                Ok(self.islands)
            }
        }
        fn write_bar0_u64(&mut self, _offset: MmioOffset, _value: u64) -> LibTpuResult<()> {
            Ok(())
        }
        fn read_bar2_u64(&self, _offset: MmioOffset) -> LibTpuResult<u64> {
            if self.fail_bar2 {
                return Err(LibTpuError::NullPointer { parameter: "bar2" });
            }
            Ok(self.gfc_status)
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

    let req_islands = ClockIslandPowerFlags::required_for_generation(TpuGeneration::V7x).bits();
    let ok_port = MockIronwoodBringUpPort {
        devsta: 0,
        global_id: u64::from(IRONWOOD_TPU7X_PCIE_DEVICE_ID) << 48,
        islands: req_islands,
        gfc_status: 0x0001,
        fail_bar0: false,
        fail_bar2: false,
        fail_devsta: false,
    };
    let mut mut_port = ok_port;
    assert!(!mut_port.read_reset_on_open()?);
    mut_port.write_bar0_u64(MmioOffset(0), 0)?;
    mut_port.write_bar2_u64(MmioOffset(0), 0)?;
    assert_eq!(mut_port.partition_gasket_page_tables(4096, 2048)?, 1);
    mut_port.sleep_backoff_us(1);

    let rep = verify_ironwood_physical_silicon_bring_up(
        &mut_port,
        DeviceId(0),
        crate::types::ElementType::F4E2M1Fn,
        crate::types::MxScalingBlockSize::Block32OcpMxV1,
        IRONWOOD_HBM3E_BYTES_PER_CHIP,
    )?;
    assert_eq!(rep.pcie_device_id, IRONWOOD_TPU7X_PCIE_DEVICE_ID);
    assert_eq!(rep.hbm3e_capacity_bytes, IRONWOOD_HBM3E_BYTES_PER_CHIP);

    // Unsupported dtype
    assert!(matches!(
        verify_ironwood_physical_silicon_bring_up(
            &mut_port,
            DeviceId(0),
            crate::types::ElementType::F32,
            crate::types::MxScalingBlockSize::Block32OcpMxV1,
            IRONWOOD_HBM3E_BYTES_PER_CHIP,
        ),
        Err(LibTpuError::IronwoodPhysicalSiliconBringUpError(_))
    ));
    // DEVSTA transport error & fatal/UR bit set
    assert!(
        verify_ironwood_physical_silicon_bring_up(
            &MockIronwoodBringUpPort {
                fail_devsta: true,
                ..mut_port
            },
            DeviceId(0),
            crate::types::ElementType::F8E4M3Fn,
            crate::types::MxScalingBlockSize::Block64IronwoodWide,
            IRONWOOD_HBM3E_BYTES_PER_CHIP,
        )
        .is_err()
    );
    assert!(matches!(
        verify_ironwood_physical_silicon_bring_up(
            &MockIronwoodBringUpPort {
                devsta: 0x0008,
                ..mut_port
            },
            DeviceId(0),
            crate::types::ElementType::F8E4M3Fn,
            crate::types::MxScalingBlockSize::Block64IronwoodWide,
            IRONWOOD_HBM3E_BYTES_PER_CHIP,
        ),
        Err(LibTpuError::IronwoodPhysicalSiliconBringUpError(_))
    ));
    // BAR0 error, undersized HBM3e, gated clock islands, wrong PCIe device ID, BAR2 error, CSR trap
    assert!(
        verify_ironwood_physical_silicon_bring_up(
            &MockIronwoodBringUpPort {
                fail_bar0: true,
                ..mut_port
            },
            DeviceId(0),
            crate::types::ElementType::F4E2M1Fn,
            crate::types::MxScalingBlockSize::Block32OcpMxV1,
            IRONWOOD_HBM3E_BYTES_PER_CHIP,
        )
        .is_err()
    );
    assert!(matches!(
        verify_ironwood_physical_silicon_bring_up(
            &mut_port,
            DeviceId(0),
            crate::types::ElementType::F4E2M1Fn,
            crate::types::MxScalingBlockSize::Block32OcpMxV1,
            IRONWOOD_HBM3E_BYTES_PER_CHIP - 1,
        ),
        Err(LibTpuError::IronwoodPhysicalSiliconBringUpError(_))
    ));
    assert!(matches!(
        verify_ironwood_physical_silicon_bring_up(
            &MockIronwoodBringUpPort {
                islands: 0,
                ..mut_port
            },
            DeviceId(0),
            crate::types::ElementType::F4E2M1Fn,
            crate::types::MxScalingBlockSize::Block32OcpMxV1,
            IRONWOOD_HBM3E_BYTES_PER_CHIP,
        ),
        Err(LibTpuError::IronwoodPhysicalSiliconBringUpError(_))
    ));
    assert!(
        verify_ironwood_physical_silicon_bring_up(
            &MockIronwoodBringUpPort {
                fail_bar2: true,
                ..mut_port
            },
            DeviceId(0),
            crate::types::ElementType::F4E2M1Fn,
            crate::types::MxScalingBlockSize::Block32OcpMxV1,
            IRONWOOD_HBM3E_BYTES_PER_CHIP,
        )
        .is_err()
    );
    assert!(matches!(
        verify_ironwood_physical_silicon_bring_up(
            &MockIronwoodBringUpPort {
                global_id: 0x006F_0000_0000_0000,
                ..mut_port
            },
            DeviceId(0),
            crate::types::ElementType::F4E2M1Fn,
            crate::types::MxScalingBlockSize::Block32OcpMxV1,
            IRONWOOD_HBM3E_BYTES_PER_CHIP,
        ),
        Err(LibTpuError::IronwoodPhysicalSiliconBringUpError(_))
    ));
    assert!(matches!(
        verify_ironwood_physical_silicon_bring_up(
            &MockIronwoodBringUpPort {
                gfc_status: 0xDEAD_0001,
                ..mut_port
            },
            DeviceId(0),
            crate::types::ElementType::F4E2M1Fn,
            crate::types::MxScalingBlockSize::Block32OcpMxV1,
            IRONWOOD_HBM3E_BYTES_PER_CHIP,
        ),
        Err(LibTpuError::IronwoodPhysicalSiliconBringUpError(_))
    ));
    Ok(())
}
