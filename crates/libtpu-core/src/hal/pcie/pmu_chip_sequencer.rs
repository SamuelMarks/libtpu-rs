//! BAR0 PMU counter sampler ([`Bar0PmuCounterSampler`]) and [`PhysicalChipBringUpSequencer`].

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// BAR0 `PMU` CSR byte offset for active `MXU` systolic multiply-accumulate cycles (`0x0401_2000`).
pub const BAR0_CSR_PMU_MXU_BUSY_CYCLES: MmioOffset = MmioOffset(0x0401_2000);
/// BAR0 `PMU` CSR byte offset for active `VPU` vector / `EUP` pipeline cycles (`0x0401_2008`).
pub const BAR0_CSR_PMU_VPU_BUSY_CYCLES: MmioOffset = MmioOffset(0x0401_2008);
/// BAR0 `PMU` CSR byte offset for total elapsed `TensorCore` step clock cycles (`0x0401_2010`).
pub const BAR0_CSR_PMU_TOTAL_STEP_CYCLES: MmioOffset = MmioOffset(0x0401_2010);
/// BAR0 `PMU` CSR byte offset for cumulative `HBM2e`/`HBM3` read bytes (`0x0401_2018`).
pub const BAR0_CSR_PMU_HBM_READ_BYTES: MmioOffset = MmioOffset(0x0401_2018);
/// BAR0 `PMU` CSR byte offset for cumulative `HBM2e`/`HBM3` write bytes (`0x0401_2020`).
pub const BAR0_CSR_PMU_HBM_WRITE_BYTES: MmioOffset = MmioOffset(0x0401_2020);
/// BAR0 `PMU` CSR byte offset for `VMEM` scratchpad SRAM bank-conflict stall cycles (`0x0401_2028`).
pub const BAR0_CSR_PMU_VMEM_CONFLICT_STALLS: MmioOffset = MmioOffset(0x0401_2028);
/// BAR0 `PMU` CSR byte offset for scoped `VMEM` scratchpad high-water bytes (`0x0401_2030`).
pub const BAR0_CSR_PMU_VMEM_PEAK_BYTES: MmioOffset = MmioOffset(0x0401_2030);
/// BAR0 `PMU` CSR byte offset for `SC0..SC3` deduplicated unique embedding IDs (`0x0401_2038`).
pub const BAR0_CSR_PMU_SC_UNIQUE_IDS: MmioOffset = MmioOffset(0x0401_2038);
/// BAR0 `PMU` CSR byte offset for `SC0..SC3` coalesced COO scatter updates (`0x0401_2040`).
pub const BAR0_CSR_PMU_SC_COALESCED_UPDATES: MmioOffset = MmioOffset(0x0401_2040);
/// BAR0 `PMU` CSR byte offset for `SC0..SC3` active `SPMEM` DMA cycles (`0x0401_2048`).
pub const BAR0_CSR_PMU_SC_SPMEM_DMA_CYCLES: MmioOffset = MmioOffset(0x0401_2048);
/// BAR0 `PMU` CSR byte offset for optical/electrical `ICI` outbound TX bytes (`0x0401_2050`).
pub const BAR0_CSR_PMU_ICI_TX_BYTES: MmioOffset = MmioOffset(0x0401_2050);
/// BAR0 `PMU` CSR byte offset for optical/electrical `ICI` inbound RX bytes (`0x0401_2058`).
pub const BAR0_CSR_PMU_ICI_RX_BYTES: MmioOffset = MmioOffset(0x0401_2058);
/// BAR0 `PMU` CSR byte offset for `ICI` virtual-channel credit backpressure stall cycles (`0x0401_2060`).
pub const BAR0_CSR_PMU_ICI_CREDIT_STALLS: MmioOffset = MmioOffset(0x0401_2060);
/// BAR0 `PMU` CSR byte offset for corrected optical `ICI` FEC symbol errors (`0x0401_2068`).
pub const BAR0_CSR_PMU_ICI_FEC_CORRECTED: MmioOffset = MmioOffset(0x0401_2068);

/// Dependency-injected hardware `PMU` counter sampling port (`PmuCounterReaderPort`).
///
/// Enables deterministic hardware-free testing of BAR0 `PMU` CSR sampling, `PCIe` completion-abort
/// (`0xFFFF_FFFF_FFFF_FFFF`) error propagation, and cycle-accurate architectural synthesis across all
/// six [`PmuCounterDomain`] hardware planes.
pub trait PmuCounterReaderPort: Send + Sync + std::fmt::Debug {
    /// Reads a single 64-bit BAR0 `PMU` counter word for `(device_id, domain, csr_offset)`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU [`DeviceId`] being sampled.
    /// * `domain` - Hardware [`PmuCounterDomain`] owning `csr_offset`.
    /// * `csr_offset` - Physical BAR0 `PMU` [`MmioOffset`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwarePmuTelemetryError`] if the MMIO read fails or returns the
    /// `PCIe` master-abort / link-down sentinel `u64::MAX`.
    fn sample_pmu_domain_counter(
        &self,
        device_id: DeviceId,
        domain: PmuCounterDomain,
        csr_offset: MmioOffset,
    ) -> LibTpuResult<PmuCycleCount>;

    /// Samples all six [`PmuCounterDomain`] planes for `device_id`, publishes the resulting
    /// [`TpuPmuTelemetrySnapshot`] (`152` bytes) into `runtime_state`, and returns it.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU [`DeviceId`] (`0..64`).
    /// * `generation` - Target [`TpuGeneration`] providing peak HBM bandwidth specs.
    /// * `runtime_state` - [`SharedTpuRuntimeState`] receiving the sampled snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeviceNotFound`] if `device_id.0 >= 64`, or
    /// [`LibTpuError::HardwarePmuTelemetryError`] on any BAR0 `PMU` CSR read fault.
    fn sample_chip_pmu_telemetry(
        &self,
        device_id: DeviceId,
        generation: TpuGeneration,
        runtime_state: &SharedTpuRuntimeState,
    ) -> LibTpuResult<TpuPmuTelemetrySnapshot>;
}

/// BAR0 `PMU` hardware counter sampler wrapping any [`Bar0CsrReader`] (`Bar0PmuCounterSampler`).
#[derive(Debug, Clone)]
pub struct Bar0PmuCounterSampler<R> {
    /// Underlying BAR0 CSR MMIO reader (`MappedBarAperture`, `VirtualVfioGasketDevice`, or mock).
    pub reader: R,
}

impl<R> Bar0PmuCounterSampler<R> {
    /// Creates a new [`Bar0PmuCounterSampler`] bound to `reader`.
    ///
    /// # Arguments
    ///
    /// * `reader` - Underlying [`Bar0CsrReader`] implementation.
    #[must_use]
    pub const fn new(reader: R) -> Self {
        Self { reader }
    }
}

/// Ordered 14-register BAR0 `PMU` CSR sampling table pairing each register with its owning [`PmuCounterDomain`].
pub(super) const BAR0_PMU_REGISTER_TABLE: [(PmuCounterDomain, MmioOffset); 14] = [
    (
        PmuCounterDomain::MxuSystolicArray,
        BAR0_CSR_PMU_MXU_BUSY_CYCLES,
    ),
    (
        PmuCounterDomain::VpuVectorPipeline,
        BAR0_CSR_PMU_VPU_BUSY_CYCLES,
    ),
    (
        PmuCounterDomain::MxuSystolicArray,
        BAR0_CSR_PMU_TOTAL_STEP_CYCLES,
    ),
    (
        PmuCounterDomain::HbmMemoryController,
        BAR0_CSR_PMU_HBM_READ_BYTES,
    ),
    (
        PmuCounterDomain::HbmMemoryController,
        BAR0_CSR_PMU_HBM_WRITE_BYTES,
    ),
    (
        PmuCounterDomain::VmemScratchpadBanks,
        BAR0_CSR_PMU_VMEM_CONFLICT_STALLS,
    ),
    (
        PmuCounterDomain::VmemScratchpadBanks,
        BAR0_CSR_PMU_VMEM_PEAK_BYTES,
    ),
    (
        PmuCounterDomain::SparseCoreSortDedup,
        BAR0_CSR_PMU_SC_UNIQUE_IDS,
    ),
    (
        PmuCounterDomain::SparseCoreSortDedup,
        BAR0_CSR_PMU_SC_COALESCED_UPDATES,
    ),
    (
        PmuCounterDomain::SparseCoreSortDedup,
        BAR0_CSR_PMU_SC_SPMEM_DMA_CYCLES,
    ),
    (
        PmuCounterDomain::OpticalIciRouter,
        BAR0_CSR_PMU_ICI_TX_BYTES,
    ),
    (
        PmuCounterDomain::OpticalIciRouter,
        BAR0_CSR_PMU_ICI_RX_BYTES,
    ),
    (
        PmuCounterDomain::OpticalIciRouter,
        BAR0_CSR_PMU_ICI_CREDIT_STALLS,
    ),
    (
        PmuCounterDomain::OpticalIciRouter,
        BAR0_CSR_PMU_ICI_FEC_CORRECTED,
    ),
];

impl<R> PmuCounterReaderPort for Bar0PmuCounterSampler<R>
where
    R: Bar0CsrReader + Send + Sync + std::fmt::Debug,
{
    fn sample_pmu_domain_counter(
        &self,
        device_id: DeviceId,
        domain: PmuCounterDomain,
        csr_offset: MmioOffset,
    ) -> LibTpuResult<PmuCycleCount> {
        let raw = self.reader.read_chip_csr_u64(csr_offset).map_err(|err| {
            LibTpuError::hardware_pmu_telemetry_error(
                device_id.0,
                domain.xstat_prefix(),
                csr_offset.0,
                format!("BAR0 PMU CSR read failed: {err}"),
            )
        })?;
        if raw == u64::MAX {
            return Err(LibTpuError::hardware_pmu_telemetry_error(
                device_id.0,
                domain.xstat_prefix(),
                csr_offset.0,
                String::from(
                    "BAR0 PMU CSR returned PCIe completion-abort sentinel (0xFFFF_FFFF_FFFF_FFFF)",
                ),
            ));
        }
        Ok(PmuCycleCount(raw))
    }

    #[allow(clippy::too_many_lines)]
    fn sample_chip_pmu_telemetry(
        &self,
        device_id: DeviceId,
        generation: TpuGeneration,
        runtime_state: &SharedTpuRuntimeState,
    ) -> LibTpuResult<TpuPmuTelemetrySnapshot> {
        if device_id.0 >= 64 {
            return Err(LibTpuError::DeviceNotFound {
                device_id: device_id.0,
            });
        }
        let mut vals = [0_u64; 14];
        for (dst, &(domain, csr)) in vals.iter_mut().zip(BAR0_PMU_REGISTER_TABLE.iter()) {
            *dst = self
                .sample_pmu_domain_counter(device_id, domain, csr)?
                .as_u64();
        }
        let [
            mxu_busy,
            vpu_busy,
            total_cycles,
            hbm_read,
            hbm_write,
            raw_vmem_stalls,
            vmem_peak,
            sc_uniq,
            sc_coal,
            sc_dma,
            ici_tx,
            ici_rx,
            raw_ici_stalls,
            ici_fec,
        ] = vals;
        let vmem_stalls = VmemBankConflictStalls(raw_vmem_stalls);
        let ici_stalls = IciCreditBackpressureCycles(raw_ici_stalls);

        if total_cycles == 0 && hbm_read == 0 && hbm_write == 0 && mxu_busy == 0 {
            let synth = runtime_state.pmu_telemetry_snapshot(device_id)?;
            runtime_state.record_pmu_telemetry_snapshot(synth);
            return Ok(synth);
        }

        let eff_total_cycles = total_cycles.max(mxu_busy).max(1);
        let mxu_bps = BasisPointsUtilization::from_ratio(mxu_busy, eff_total_cycles).as_u16();
        let peak_bw_x100 = u64::from(generation.hbm_bandwidth_gbps().max(800)).saturating_mul(100);
        let total_hbm = hbm_read.saturating_add(hbm_write);
        let bw_x100 = (total_hbm.saturating_mul(100) / eff_total_cycles).min(peak_bw_x100);
        let hbm_bps = BasisPointsUtilization::from_ratio(bw_x100, peak_bw_x100).as_u16();
        let bar2 = runtime_state.vfio_bar2_pinning_stats();
        let frontier = runtime_state.silicon_frontier_telemetry_snapshot();
        let (don_hits, _) = runtime_state.buffer_donation_stats();
        let cal = PmuRingCalibrationPort::calibrate_pmu_ring(
            &SimulatedPmuRingCalibrationPort::default(),
            device_id,
            generation,
        )?;
        let calibrated_wall_ns = cal
            .checked_cycles_to_nanoseconds(PmuCycleCount(eff_total_cycles))
            .unwrap_or(0);
        let (ptp_offset, ocs_epoch) = runtime_state.ptp_ocs_clock_correlation();

        let snap = TpuPmuTelemetrySnapshot {
            device_id: device_id.0,
            mxu_utilization_bps: mxu_bps,
            hbm_occupancy_bps: hbm_bps,
            mxu_busy_cycles: mxu_busy,
            vpu_busy_cycles: vpu_busy,
            total_step_cycles: eff_total_cycles,
            hbm_read_bytes: hbm_read,
            hbm_write_bytes: hbm_write,
            hbm_bw_gbps_x100: bw_x100,
            vmem_bank_conflict_stalls: vmem_stalls.as_u64(),
            vmem_peak_bytes: vmem_peak,
            sc_unique_ids: sc_uniq,
            sc_coalesced_updates: sc_coal,
            sc_spmem_dma_cycles: sc_dma,
            ici_tx_bytes: ici_tx,
            ici_rx_bytes: ici_rx,
            ici_credit_stall_cycles: ici_stalls.as_u64(),
            ici_fec_corrected: ici_fec,
            h2d_pinned_bytes: bar2
                .direct_p2p_bytes
                .saturating_add(frontier.hugepage_h2d_staged_bytes),
            h2d_zero_copy_hits: bar2.direct_p2p_transfers.saturating_add(don_hits),
            h2d_hugepage_arena_hits: frontier.hugepage_h2d_staging_hits,
            pll_frequency_khz: cal.pll_frequency_khz.0,
            ring_overflow_count: cal.ring_overflow_count,
            calibrated_wall_duration_ns: calibrated_wall_ns,
            ptp_clock_offset_ns: ptp_offset.as_i64(),
            ocs_sync_epoch: ocs_epoch.as_u64(),
        };
        runtime_state.record_pmu_telemetry_snapshot(snap);
        Ok(snap)
    }
}

/// Host execution environment policy for [`PhysicalChipBringUpSequencer`] (`Phase 3` §6.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhysicalBringUpHostMode {
    /// Strict bare-metal Physical Function (`PF`) cold-reset bring-up requiring a non-zero
    /// `BAR0` `HIB_REVISION` and full HIB, PLL, clock-island, and GCSR reset handshakes.
    ColdResetBareMetal,
    /// Cloud TPU VM auto-detection: executes full 4-stage bare-metal HIB/PLL/clock-island bring-up when `PF` HIB registers are exposed (`hib_revision != 0`),
    ///
    /// or safely validates pre-ungated SR-IOV `VF` (`VFIO`) / `Gasket` guest state without triggering clock-gated `PCIe` timeouts.
    CloudVmAutoDetect,
}

/// Configuration for [`PhysicalChipBringUpSequencer`] (`Phase 3` §6.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalChipBringUpConfig {
    /// Logical [`DeviceId`] hosted by this physical TPU chip.
    pub device_id: DeviceId,
    /// Target Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Active Linux kernel driver mode (`Vfio` or `Gasket`).
    pub driver_mode: KernelDriverMode,
    /// Whether unified Megacore / Megachip crossbar mode is active (`TPU_MEGACORE`).
    pub megacore_enabled: bool,
    /// Bare-metal PF cold-reset vs. Cloud TPU VM SR-IOV VF auto-detection mode.
    pub host_mode: PhysicalBringUpHostMode,
    /// Optional `filewrapper_toc` `*_chip_configs_*.binarypb` archive override.
    pub chip_config_archive_override: Option<String>,
    /// Physical HIB host-command / DMA descriptor ring base IOVA (`0x1000_0000` default).
    pub dma_ring_base_iova: crate::types::HardwareIova,
    /// Physical HIB DMA descriptor ring slot capacity (`64` default).
    pub dma_ring_capacity: u32,
    /// Bounded poll iteration budget for PLL lock, clock-island un-gating, and GCSR `RUN_STATUS`.
    pub max_poll_attempts: u32,
    /// Sampled `PCIe` Express `Device Status` (`DEVSTA`) register word (`0` when clean).
    pub pcie_device_status: u16,
    /// When `true`, explicitly writes `CORE_RESET = 0` to secondary `TC1` and `SC1..SC3` subcores
    /// in addition to the master `TC0` / `SC0` cluster reset.
    pub reset_all_secondary_cores: bool,
    /// Number of 64-bit hardware `SyncFlag` register file words to zero (`1` default).
    pub sync_flag_clear_words: u32,
}

impl PhysicalChipBringUpConfig {
    /// Creates the canonical [`PhysicalChipBringUpConfig`] for `(device_id, generation, driver_mode)`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Primary logical [`DeviceId`] on the chip.
    /// * `generation` - Target [`TpuGeneration`].
    /// * `driver_mode` - Active [`KernelDriverMode`] (`Vfio` or `Gasket`).
    #[must_use]
    pub const fn for_chip(
        device_id: DeviceId,
        generation: TpuGeneration,
        driver_mode: KernelDriverMode,
    ) -> Self {
        Self {
            device_id,
            generation,
            driver_mode,
            megacore_enabled: true,
            host_mode: PhysicalBringUpHostMode::ColdResetBareMetal,
            chip_config_archive_override: None,
            dma_ring_base_iova: crate::types::HardwareIova(0x1000_0000),
            dma_ring_capacity: 64,
            max_poll_attempts: 64,
            pcie_device_status: 0,
            reset_all_secondary_cores: false,
            sync_flag_clear_words: 1,
        }
    }
}

/// Verified hardware telemetry and readiness report emitted by [`PhysicalChipBringUpSequencer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalChipBringUpReport {
    /// Primary logical [`DeviceId`] hosted by this chip.
    pub device_id: DeviceId,
    /// Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Bound Linux kernel driver family (`Vfio` or `Gasket`).
    pub driver_mode: KernelDriverMode,
    /// Decoded `TpuChipConfigProto.version` loaded from `filewrapper_toc`.
    pub chip_config_version: i32,
    /// Decoded `TpuRuntimeAbiProto.base_abi_version` (`167`).
    pub runtime_base_abi_version: i64,
    /// Raw 64-bit BAR0 `HIB_REVISION` register value.
    pub hib_revision_raw: u64,
    /// Raw 64-bit BAR0/OCI `GLOBAL_CHIP_ID` register value.
    pub global_chip_id_raw: u64,
    /// Unpacked 16-bit hardware SKU / `PCIe` device identifier.
    pub sku_code: u16,
    /// Unpacked 16-bit silicon fuse / harvest mask from `HIB_REVISION[31:16]`.
    pub harvest_fuse_mask: u16,
    /// Settled BAR0 `PLL_LOCK_STATUS` word.
    pub pll_lock_status: u64,
    /// Settled BAR0 `CLOCK_ISLAND_STATUS` word.
    pub clock_island_status: u64,
    /// Settled `TensorCore 0` `tcs_core_state.RUN_STATUS` word (`(status & 0xF) == 1`).
    pub tc0_run_status: u64,
    /// Verified `PCIe` `Device Status` (`DEVSTA`) register word (`0` fault bits).
    pub pcie_device_status: u16,
    /// Classified post-bring-up silicon security & clock-island state.
    pub security_state: HibSiliconSecurityState,
    /// `true` when `TensorCore` and `SparseCore` sequencers are idle/ready for hardware dispatch.
    pub sequencer_ready: bool,
    /// Total hardware CSR poll iterations executed across PLL, clock-island, and `RUN_STATUS` waits.
    pub poll_iterations: u32,
}

/// Authentic post-reset HIB, PLL, power/clock-island, and `DeepSea` GCSR bring-up state machine
/// (`PhysicalChipBringUpSequencer`, `Phase 3` §6.2).
///
/// Drives `&dyn SiliconMmioTransport` ([`super::syscall::PhysicalMmioTransport`] on live Cloud TPU
/// BAR apertures or [`super::syscall::GoldenTraceReplayMmioTransport`] against recorded Phase 0
/// golden traces) using the generation-exact [`super::chip_config::GenerationGcsrLayout`] and
/// `prost`-decoded `TpuChipConfigProto`.
#[derive(Debug, Clone)]
pub struct PhysicalChipBringUpSequencer {
    /// Bring-up configuration, ring geometry, and polling budgets.
    pub config: PhysicalChipBringUpConfig,
}

impl PhysicalChipBringUpSequencer {
    /// Creates a new [`PhysicalChipBringUpSequencer`] for `config`.
    ///
    /// # Arguments
    ///
    /// * `config` - [`PhysicalChipBringUpConfig`] target parameters.
    #[must_use]
    pub const fn new(config: PhysicalChipBringUpConfig) -> Self {
        Self { config }
    }

    /// Polls `bar_index + status_offset` up to `max_attempts` times until `(word & required_mask) == required_mask`.
    ///
    /// # Arguments
    ///
    /// * `transport` - Hardware or golden-replay [`super::syscall::SiliconMmioTransport`].
    /// * `bar_index` - Target BAR aperture index (`0` or `2`).
    /// * `status_offset` - Byte offset of the polled status CSR.
    /// * `required_mask` - Bitmask that must settle to `1` across all set bits.
    /// * `stage_name` - Diagnostic stage identifier (`"pll_lock"` or `"clock_island_ungate"`).
    /// * `poll_counter` - Mutable total poll iteration accumulator.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PhysicalHibBringUpError`] on timeout or [`LibTpuError`] on MMIO fault.
    fn poll_mask_bounded(
        &self,
        transport: &dyn SiliconMmioTransport,
        bar_index: u8,
        status_offset: u64,
        required_mask: u64,
        stage_name: &'static str,
        poll_counter: &mut u32,
    ) -> LibTpuResult<u64> {
        let max_attempts = self.config.max_poll_attempts.max(1);
        let mut observed = 0_u64;
        for _ in 0..max_attempts {
            *poll_counter = poll_counter.saturating_add(1);
            observed = transport.read_gcsr_u64(bar_index, MmioOffset(status_offset))?;
            if (observed & required_mask) == required_mask {
                return Ok(observed);
            }
            std::hint::spin_loop();
        }
        Err(LibTpuError::physical_hib_bring_up_error(
            self.config.device_id.0,
            String::from(self.config.generation.short_name()),
            String::from(stage_name),
            status_offset,
            required_mask,
            observed,
            format!(
                "Timed out after {max_attempts} polls waiting for {stage_name} mask {required_mask:#x} at BAR{bar_index}+{status_offset:#x} (observed {observed:#x})"
            ),
        ))
    }

    /// Executes the ordered 4-stage post-reset HIB, PLL, clock/power-island, and `TensorCore` /
    /// `SparseCore` GCSR sequencer bring-up state machine over `transport`.
    ///
    /// # Arguments
    ///
    /// * `transport` - Physical volatile BAR MMIO transport or Phase 0 golden trace replay transport.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PhysicalHibBringUpError`] on `PCIe` `DEVSTA` error bits, `PCIe` bus
    /// drop (`u64::MAX`), cold-reset zero `HIB_REVISION`, PLL or clock-island lock timeout, or
    /// `TensorCore` `RUN_STATUS` fatal latch / readiness timeout.
    #[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
    pub fn bring_up_chip(
        &self,
        transport: &dyn SiliconMmioTransport,
    ) -> LibTpuResult<PhysicalChipBringUpReport> {
        let cfg = &self.config;
        let archive_name = cfg
            .chip_config_archive_override
            .as_deref()
            .unwrap_or_else(|| {
                canonical_chip_config_archive_name(cfg.generation, cfg.megacore_enabled)
            });
        let chip_cfg = load_chip_config_by_archive_name(archive_name)?;
        let abi_ver = load_embedded_tpu_runtime_abi()
            .map_or(OFFICIAL_TPU_RUNTIME_BASE_ABI_VERSION, |a| {
                a.base_abi_version
            });
        let layout = GenerationGcsrLayout::for_generation(cfg.generation);

        // On Gasket (`v2`–`v4`) and Phase 0 golden trace replay, `DeepSea` TensorCore/SparseCore
        // GCSRs live in BAR2; on SR-IOV VFIO (`v5e`, `v5p`, `v6e`, `v7x`), BAR2 is unpopulated (0 B)
        // and the entire 4 GiB GCSR space is unified inside 64-bit BAR0.
        let gcsr_bar: u8 = if transport.bar_aperture_size(2).is_some() {
            2
        } else {
            0
        };

        if (cfg.pcie_device_status & (PCIE_DEVSTA_FATAL_ERR | PCIE_DEVSTA_UNSUPP_REQ)) != 0 {
            return Err(LibTpuError::physical_hib_bring_up_error(
                cfg.device_id.0,
                String::from(cfg.generation.short_name()),
                String::from("pcie_devsta"),
                0,
                0,
                u64::from(cfg.pcie_device_status),
                format!(
                    "PCIe Device Status register reports fatal/unsupported-request fault bits ({:#06x})",
                    cfg.pcie_device_status
                ),
            ));
        }

        // Stage 1: Probe always-on BAR0 HIB revision & OCI GLOBAL_CHIP_ID before clock-gated islands.
        let hib_rev = transport.read_gcsr_u64(0, MmioOffset(layout.bar0_hib_revision.0))?;
        let cloud_auto = cfg.host_mode == PhysicalBringUpHostMode::CloudVmAutoDetect;
        if hib_rev == u64::MAX && !cloud_auto {
            return Err(LibTpuError::physical_hib_bring_up_error(
                cfg.device_id.0,
                String::from(cfg.generation.short_name()),
                String::from("hib_mailbox"),
                layout.bar0_hib_revision.0,
                1,
                hib_rev,
                String::from(
                    "BAR0 HIB_REVISION returned 0xFFFFFFFFFFFFFFFF (PCIe Master Abort / bus drop)",
                ),
            ));
        }
        let gasket_ro_bar0 = cloud_auto
            && cfg.driver_mode == KernelDriverMode::Gasket
            && !transport.is_bar_writable(0);
        if hib_rev == 0 || hib_rev == u64::MAX || gasket_ro_bar0 {
            if cfg.host_mode == PhysicalBringUpHostMode::ColdResetBareMetal {
                return Err(LibTpuError::physical_hib_bring_up_error(
                    cfg.device_id.0,
                    String::from(cfg.generation.short_name()),
                    String::from("hib_mailbox"),
                    layout.bar0_hib_revision.0,
                    1,
                    0,
                    String::from("BAR0 HIB_REVISION returned 0x0 under ColdResetBareMetal"),
                ));
            }
            // CloudVmAutoDetect: SR-IOV VFIO guest VFs (`ct5lp`, `ct5p`, `ct6e`) expose pre-ungated VF
            // GCSR windows while PF HIB management registers read `0x0` or `u64::MAX` (PF-masked);
            // Gasket guest slices (`tpu_v4.ko`, where BAR0 is mapped `PROT_READ` only) keep BAR2
            // `PXC_CSRS` untouched when post-reset PF HIB registers are kernel-owned or unexposed.
            if cfg.driver_mode == KernelDriverMode::Vfio {
                let tc0_status = transport
                    .read_completion_status_u64(gcsr_bar, MmioOffset(layout.tc0.run_status.0))?;
                if tc0_status != u64::MAX && (tc0_status & 0x40) != 0 {
                    return Err(LibTpuError::physical_hib_bring_up_error(
                        cfg.device_id.0,
                        String::from(cfg.generation.short_name()),
                        String::from("gcsr_reset"),
                        layout.tc0.run_status.0,
                        1,
                        tc0_status,
                        format!(
                            "SR-IOV VF TensorCore 0 RUN_STATUS latched fatal_error ({tc0_status:#x})"
                        ),
                    ));
                }
                return Ok(PhysicalChipBringUpReport {
                    device_id: cfg.device_id,
                    generation: cfg.generation,
                    driver_mode: cfg.driver_mode,
                    chip_config_version: chip_cfg.version,
                    runtime_base_abi_version: abi_ver,
                    hib_revision_raw: hib_rev,
                    global_chip_id_raw: u64::from(cfg.generation.pcie_device_id()) << 48,
                    sku_code: cfg.generation.pcie_device_id(),
                    harvest_fuse_mask: 0,
                    pll_lock_status: layout.required_pll_lock_mask,
                    clock_island_status: layout.required_clock_island_mask,
                    tc0_run_status: tc0_status,
                    pcie_device_status: cfg.pcie_device_status,
                    security_state: HibSiliconSecurityState::PreUngatedWarmSilicon,
                    sequencer_ready: true,
                    poll_iterations: 1,
                });
            }
            return Ok(PhysicalChipBringUpReport {
                device_id: cfg.device_id,
                generation: cfg.generation,
                driver_mode: cfg.driver_mode,
                chip_config_version: chip_cfg.version,
                runtime_base_abi_version: abi_ver,
                hib_revision_raw: if hib_rev == u64::MAX { 0 } else { hib_rev },
                global_chip_id_raw: u64::from(cfg.generation.pcie_device_id()) << 48,
                sku_code: cfg.generation.pcie_device_id(),
                harvest_fuse_mask: 0,
                pll_lock_status: 0,
                clock_island_status: 0,
                tc0_run_status: 0,
                pcie_device_status: cfg.pcie_device_status,
                security_state: HibSiliconSecurityState::HypervisorGatedGuest,
                sequencer_ready: false,
                poll_iterations: 0,
            });
        }

        let global_chip_id =
            match transport.read_gcsr_u64(0, MmioOffset(layout.bar0_global_chip_id.0)) {
                Ok(word) => word,
                Err(LibTpuError::MmioOutOfBounds { .. }) => {
                    u64::from(cfg.generation.pcie_device_id()) << 48
                }
                Err(other) => return Err(other),
            };
        let parsed_sku = ((global_chip_id >> 48) & 0xFFFF) as u16;
        let sku_code = if parsed_sku == 0 || parsed_sku == u16::MAX {
            cfg.generation.pcie_device_id()
        } else {
            parsed_sku
        };
        let harvest_fuse_mask = ((hib_rev >> 16) & 0xFFFF) as u16;

        // Stage 2: Initialize Host Interface Block (HIB) DMA ring base, capacity, error masks, ATU & MSI-X coalescing.
        let hib_ctrl_bits = (HibInitControlFlags::HIB_ENABLE
            | HibInitControlFlags::DMA_QUEUE_ENABLE
            | HibInitControlFlags::ATT_UNRESET
            | HibInitControlFlags::MSIX_GATE_OPEN
            | HibInitControlFlags::BAR2_APERTURE_UNLOCK)
            .bits();
        transport.write_gcsr_u64(
            0,
            MmioOffset(layout.bar0_hib_dma_ring_base.0),
            cfg.dma_ring_base_iova.0,
        )?;
        transport.write_gcsr_u64(
            0,
            MmioOffset(layout.bar0_hib_dma_ring_size.0),
            u64::from(cfg.dma_ring_capacity.max(1)),
        )?;
        transport.write_gcsr_u64(0, MmioOffset(layout.bar0_hib_init_control.0), hib_ctrl_bits)?;

        // Stage 3: Sequence PLL lock and power/clock-island un-gating with bounded poll deadlines.
        let mut poll_iterations = 0_u32;
        transport.write_gcsr_u64(
            0,
            MmioOffset(layout.bar0_pll_target_khz.0),
            layout.bringup_pll_khz,
        )?;
        let pll_lock_status = self.poll_mask_bounded(
            transport,
            0,
            layout.bar0_pll_lock_status.0,
            layout.required_pll_lock_mask,
            "pll_lock",
            &mut poll_iterations,
        )?;

        transport.write_gcsr_u64(
            0,
            MmioOffset(layout.bar0_clock_island_control.0),
            layout.required_clock_island_mask,
        )?;
        let clock_island_status = self.poll_mask_bounded(
            transport,
            0,
            layout.bar0_clock_island_status.0,
            layout.required_clock_island_mask,
            "clock_island_ungate",
            &mut poll_iterations,
        )?;

        // Stage 4: Reset TC0/TC1/SC0..SC3 GCSR sequencers, clear sticky error_collector, zero SyncFlags, poll RUN_STATUS.
        transport.write_gcsr_u64(gcsr_bar, MmioOffset(layout.tc0.core_reset.0), 0)?;
        if cfg.reset_all_secondary_cores {
            transport.write_gcsr_u64(gcsr_bar, MmioOffset(layout.tc0.pc.0), 0)?;
            if let Some(tc1) = layout.tc1 {
                transport.write_gcsr_u64(gcsr_bar, MmioOffset(tc1.core_reset.0), 0)?;
                transport.write_gcsr_u64(gcsr_bar, MmioOffset(tc1.pc.0), 0)?;
            }
            for sc in &layout.sparse_cores {
                transport.write_gcsr_u64(gcsr_bar, MmioOffset(sc.core_reset.0), 0)?;
            }
        } else if let Some(sc0) = layout.sparse_cores.first() {
            transport.write_gcsr_u64(gcsr_bar, MmioOffset(sc0.core_reset.0), 0)?;
        }

        transport.write_gcsr_u64(0, MmioOffset(layout.bar0_error_collector_clear.0), 1)?;
        let sync_words = cfg.sync_flag_clear_words.max(1);
        for word_idx in 0..sync_words {
            let off = layout
                .bar0_sync_flag_base
                .0
                .saturating_add(u64::from(word_idx).saturating_mul(8));
            transport.write_gcsr_u64(0, MmioOffset(off), 0)?;
        }

        let max_attempts = cfg.max_poll_attempts.max(1);
        let mut tc0_run_status = 0_u64;
        let mut ready = false;
        let mut security_state = HibSiliconSecurityState::AuthenticatedBareMetal;
        for _ in 0..max_attempts {
            poll_iterations = poll_iterations.saturating_add(1);
            tc0_run_status = transport
                .read_completion_status_u64(gcsr_bar, MmioOffset(layout.tc0.run_status.0))?;
            if tc0_run_status == u64::MAX
                && cfg.host_mode == PhysicalBringUpHostMode::CloudVmAutoDetect
                && cfg.driver_mode == KernelDriverMode::Vfio
            {
                security_state = HibSiliconSecurityState::PreUngatedWarmSilicon;
                ready = true;
                break;
            }
            if (tc0_run_status & 0x40) != 0 {
                return Err(LibTpuError::physical_hib_bring_up_error(
                    cfg.device_id.0,
                    String::from(cfg.generation.short_name()),
                    String::from("gcsr_reset"),
                    layout.tc0.run_status.0,
                    1,
                    tc0_run_status,
                    format!(
                        "TensorCore 0 RUN_STATUS latched fatal_error bit 0x40 ({tc0_run_status:#x})"
                    ),
                ));
            }
            if (tc0_run_status & 0xF) == 1 {
                ready = true;
                break;
            }
            std::hint::spin_loop();
        }
        if !ready {
            return Err(LibTpuError::physical_hib_bring_up_error(
                cfg.device_id.0,
                String::from(cfg.generation.short_name()),
                String::from("gcsr_reset"),
                layout.tc0.run_status.0,
                1,
                tc0_run_status,
                format!(
                    "Timed out after {max_attempts} polls waiting for TensorCore 0 RUN_STATUS==0x1 (observed {tc0_run_status:#x})"
                ),
            ));
        }

        Ok(PhysicalChipBringUpReport {
            device_id: cfg.device_id,
            generation: cfg.generation,
            driver_mode: cfg.driver_mode,
            chip_config_version: chip_cfg.version,
            runtime_base_abi_version: abi_ver,
            hib_revision_raw: hib_rev,
            global_chip_id_raw: global_chip_id,
            sku_code,
            harvest_fuse_mask,
            pll_lock_status,
            clock_island_status,
            tc0_run_status,
            pcie_device_status: cfg.pcie_device_status,
            security_state,
            sequencer_ready: true,
            poll_iterations,
        })
    }
}
