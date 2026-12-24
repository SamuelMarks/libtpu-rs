//! Pipelined compute/collective overlap, optical RDMA rings, and OCS pod schedules.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Single `MXU` output panel chunk overlapped with a BAR2 `AsyncDmaSlot` ICI ring collective
/// (`PipelinedComputeCollectiveChunk`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelinedComputeCollectiveChunk {
    /// Zero-based pipeline chunk index (`0..K_chunks`).
    pub chunk_index: u32,
    /// Starting output contraction row `m_start`.
    pub row_start: usize,
    /// Number of output contraction rows in this panel chunk.
    pub row_count: usize,
    /// Hardware [`SyncFlagId`] signaled by `MXU` immediately upon panel `chunk_index` completion.
    pub mxu_panel_done_flag: SyncFlagId,
    /// Pipelined BAR2 `AsyncDmaSlot` ICI ring schedule triggered by `mxu_panel_done_flag`.
    pub ring_schedule: IciHardwareRingSchedule,
}

/// Multi-chunk `MXU0..3` compute <-> BAR2 `AsyncDmaSlot` ICI collective overlap schedule
/// (`PipelinedComputeCollectiveSchedule`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelinedComputeCollectiveSchedule {
    /// Active [`crate::types::ComputeCollectiveOverlapGranularity`].
    pub granularity: crate::types::ComputeCollectiveOverlapGranularity,
    /// Collective operation kind (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`).
    pub collective_kind: IciHardwareCollectiveKind,
    /// Number of pipelined contraction-to-collective chunks (`K_chunks`).
    pub num_pipeline_chunks: u32,
    /// Estimated fraction of ICI collective ring latency hidden behind `MXU` compute (`0..=10_000` bps).
    pub hidden_ici_latency_bps: crate::types::BasisPointsUtilization,
    /// Ordered per-chunk `MXU` -> `AsyncDmaSlot` ring descriptors.
    pub chunks: Vec<PipelinedComputeCollectiveChunk>,
}

/// Single peer-IOVA (`dma-buf` / `VFIO` P2P) HBM-to-HBM ring step descriptor (`IciP2pRingChunkDescriptor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IciP2pRingChunkDescriptor {
    /// Monotonic ICI ring collective epoch identifier.
    pub ring_epoch: IciRingEpochId,
    /// Zero-based ring phase step ordinal.
    pub step_index: u32,
    /// `false` during `ReduceScatter` VPU accumulation steps, `true` during `AllGather` / P2P broadcast steps.
    pub is_all_gather_phase: bool,
    /// Source [`ChipId`] pushing this chunk.
    pub src_chip: ChipId,
    /// Destination peer [`ChipId`] receiving this chunk in HBM.
    pub dst_chip: ChipId,
    /// Target peer HBM / `dma-buf` IOVA (`base + chunk_offset_bytes`).
    pub peer_dmabuf_iova: u64,
    /// Intra-tensor byte offset of this ring chunk.
    pub chunk_offset_bytes: u64,
    /// Byte length of this ring chunk.
    pub chunk_len_bytes: u64,
    /// VPU in-flight reduction combiner (`Sum`, `Product`, `Min`, `Max`).
    pub reduction_op: CollectiveReductionOp,
    /// Remote `BAR0_CSR_SYNC_FLAG_BASE` atomic completion target (`RemoteSyncFlagTarget`).
    pub remote_sync_target: RemoteSyncFlagTarget,
}

/// Complete pipelined `N - 1` `ReduceScatter` + `N - 1` `AllGather` hardware ICI ring schedule
/// (`IciHardwareRingSchedule`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IciHardwareRingSchedule {
    /// Collective operation kind (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`, `CollectivePermute`, `RaggedAllToAll`).
    pub collective_kind: IciHardwareCollectiveKind,
    /// Monotonic collective epoch ID.
    pub ring_epoch: IciRingEpochId,
    /// Number of pipelined `ReduceScatter` steps (`N - 1` for `AllReduce` and `ReduceScatter`).
    pub reduce_scatter_steps: u32,
    /// Number of pipelined `AllGather` / P2P steps (`N - 1` for `AllReduce` / `AllGather` / `AllToAll`).
    pub all_gather_steps: u32,
    /// Per-step peer-IOVA HBM-to-HBM DMA descriptors with remote `SyncFlag` targets.
    pub chunk_descriptors: Vec<IciP2pRingChunkDescriptor>,
    /// Encoded BAR2 `AsyncDmaSlot` VLIW ring program.
    pub rdma_program: IciOpticalRdmaRingProgram,
}

/// Hardware / emulated optical `SerDes` RDMA port interface (`OpticalRdmaTransportPort`) for multi-host pod collectives (`v4-16`..`v4-64`, `v5litepod-16`..`v5litepod-256`,
///
/// `v5p-16`..`v5p-8960`, `v6e-16`..`v6e-256`).
pub trait OpticalRdmaTransportPort {
    /// Reads the physical optical PCS/PMA training status [`crate::hal::OpticalPcsLockFlags`] for
    /// `(chip_coord, port_id)`.
    ///
    /// # Arguments
    ///
    /// * `chip_coord` - Local 3D torus [`ChipCoordinates`].
    /// * `port_id` - Physical optical/electrical [`IciPortId`] (`0..6`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if reading the BAR0 optical PCS status register fails.
    fn read_optical_pcs_lock(
        &self,
        chip_coord: ChipCoordinates,
        port_id: IciPortId,
    ) -> LibTpuResult<crate::hal::OpticalPcsLockFlags>;

    /// Reads per-port [`IciPortHealthTelemetry`] (`IciLinkHealthFlags`, FEC symbol errors, VC credit stalls).
    ///
    /// # Arguments
    ///
    /// * `chip_coord` - Local 3D torus [`ChipCoordinates`].
    /// * `port_id` - Physical [`IciPortId`] (`0..6`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if reading BAR0 port health CSRs fails.
    fn read_port_health_telemetry(
        &self,
        chip_coord: ChipCoordinates,
        port_id: IciPortId,
    ) -> LibTpuResult<IciPortHealthTelemetry>;

    /// Programs `VC0`/`VC1` dateline deadlock-free [`IciSwitchCsrWord`] unicast route entries into
    /// `BAR2_ICI_SWITCH_UNICAST_TABLE_OFFSET` (`0x0009_0000`) for `chip_coord`.
    ///
    /// # Arguments
    ///
    /// * `chip_coord` - Local 3D torus [`ChipCoordinates`].
    /// * `bar2_table_offset` - Physical BAR2 switch table byte offset (`BAR2_ICI_SWITCH_UNICAST_TABLE_OFFSET`).
    /// * `csr_words` - Encoded [`IciSwitchCsrWord`] slice.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if BAR2 MMIO programming fails.
    fn program_bar2_unicast_table(
        &mut self,
        chip_coord: ChipCoordinates,
        bar2_table_offset: u64,
        csr_words: &[IciSwitchCsrWord],
    ) -> LibTpuResult<()>;

    /// Commits `ctrl_word` into `BAR0_CSR_ICI_ROUTING_TABLE_CTRL` (`0x0000_9020`).
    ///
    /// # Arguments
    ///
    /// * `ctrl_word` - Packed routing table commit control word.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if committing `BAR0_CSR_ICI_ROUTING_TABLE_CTRL` fails.
    fn commit_bar0_routing_table_ctrl(&mut self, ctrl_word: u64) -> LibTpuResult<()>;

    /// Submits an optical `SerDes` RDMA packet ring hop (`src_coord -> dst_coord` on `egress_port`, `vc`).
    ///
    /// # Arguments
    ///
    /// * `src_coord` - Source [`ChipCoordinates`].
    /// * `dst_coord` - Destination [`ChipCoordinates`].
    /// * `egress_port` - Egress [`IciPortId`] (`0..6`).
    /// * `vc` - Torus [`VirtualChannelId`] (`VC0` or `VC1`).
    /// * `payload_bytes` - Transferred RDMA payload byte length.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the optical RDMA packet transmission faults.
    fn submit_optical_rdma_ring_packet(
        &mut self,
        src_coord: ChipCoordinates,
        dst_coord: ChipCoordinates,
        egress_port: IciPortId,
        vc: VirtualChannelId,
        payload_bytes: usize,
    ) -> LibTpuResult<()>;
}

/// Deterministic in-memory [`OpticalRdmaTransportPort`] simulating `16` to `8960`-chip optical 2D/3D twisted-torus pods with programmable mid-step PCS/FEC link faults
///
/// (`SimulatedOpticalRdmaPort`).
#[derive(Debug, Clone)]
pub struct SimulatedOpticalRdmaPort {
    /// Target Cloud TPU generation.
    pub generation: TpuGeneration,
    /// Per-link `(chip_coord, port_id)` overridden `(OpticalPcsLockFlags, IciPortHealthTelemetry)`.
    pub link_overrides:
        BTreeMap<(u32, u32, u32, u8), (crate::hal::OpticalPcsLockFlags, IciPortHealthTelemetry)>,
    /// Total 64-bit `IciSwitchCsrWord` entries written to `BAR2_ICI_SWITCH_UNICAST_TABLE_OFFSET`.
    pub programmed_bar2_words: usize,
    /// Last committed `BAR0_CSR_ICI_ROUTING_TABLE_CTRL` word.
    pub committed_bar0_ctrl: u64,
    /// Total optical RDMA packet ring hops transmitted.
    pub transmitted_rdma_packets: usize,
    /// Total optical RDMA payload bytes transmitted.
    pub transmitted_rdma_bytes: usize,
}

impl SimulatedOpticalRdmaPort {
    /// Creates a nominal healthy [`SimulatedOpticalRdmaPort`] for `generation`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub const fn new(generation: TpuGeneration) -> Self {
        Self {
            generation,
            link_overrides: BTreeMap::new(),
            programmed_bar2_words: 0,
            committed_bar0_ctrl: 0,
            transmitted_rdma_packets: 0,
            transmitted_rdma_bytes: 0,
        }
    }

    /// Injects a deterministic optical PCS / FEC fault or override on `(chip_coord, port_id)`.
    ///
    /// # Arguments
    ///
    /// * `chip_coord` - Source chip 3D torus coordinates.
    /// * `port_id` - Physical optical [`IciPortId`] (`0..6`).
    /// * `pcs_flags` - Overridden [`crate::hal::OpticalPcsLockFlags`].
    /// * `telemetry` - Overridden [`IciPortHealthTelemetry`].
    pub fn inject_link_override(
        &mut self,
        chip_coord: ChipCoordinates,
        port_id: IciPortId,
        pcs_flags: crate::hal::OpticalPcsLockFlags,
        telemetry: IciPortHealthTelemetry,
    ) {
        self.link_overrides.insert(
            (chip_coord.x, chip_coord.y, chip_coord.z, port_id.as_u8()),
            (pcs_flags, telemetry),
        );
    }
}

impl OpticalRdmaTransportPort for SimulatedOpticalRdmaPort {
    fn read_optical_pcs_lock(
        &self,
        chip_coord: ChipCoordinates,
        port_id: IciPortId,
    ) -> LibTpuResult<crate::hal::OpticalPcsLockFlags> {
        if let Some((pcs, _)) =
            self.link_overrides
                .get(&(chip_coord.x, chip_coord.y, chip_coord.z, port_id.as_u8()))
        {
            return Ok(*pcs);
        }
        Ok(crate::hal::OpticalPcsLockFlags::required_ready_mask())
    }

    fn read_port_health_telemetry(
        &self,
        chip_coord: ChipCoordinates,
        port_id: IciPortId,
    ) -> LibTpuResult<IciPortHealthTelemetry> {
        if let Some((_, tel)) =
            self.link_overrides
                .get(&(chip_coord.x, chip_coord.y, chip_coord.z, port_id.as_u8()))
        {
            return Ok(*tel);
        }
        Ok(IciPortHealthTelemetry {
            port_id,
            health_flags: IciLinkHealthFlags::nominal_healthy_for_generation(self.generation),
            fec_symbol_errors: 0,
            credit_stall_cycles: 0,
        })
    }

    fn program_bar2_unicast_table(
        &mut self,
        _chip_coord: ChipCoordinates,
        _bar2_table_offset: u64,
        csr_words: &[IciSwitchCsrWord],
    ) -> LibTpuResult<()> {
        self.programmed_bar2_words = self.programmed_bar2_words.saturating_add(csr_words.len());
        Ok(())
    }

    fn commit_bar0_routing_table_ctrl(&mut self, ctrl_word: u64) -> LibTpuResult<()> {
        self.committed_bar0_ctrl = ctrl_word;
        Ok(())
    }

    fn submit_optical_rdma_ring_packet(
        &mut self,
        _src_coord: ChipCoordinates,
        _dst_coord: ChipCoordinates,
        _egress_port: IciPortId,
        _vc: VirtualChannelId,
        payload_bytes: usize,
    ) -> LibTpuResult<()> {
        self.transmitted_rdma_packets = self.transmitted_rdma_packets.saturating_add(1);
        self.transmitted_rdma_bytes = self.transmitted_rdma_bytes.saturating_add(payload_bytes);
        Ok(())
    }
}

/// Multi-host Optical Circuit Switch (`OCS`) 3D twisted-torus reconfiguration & 4-VC `SerDes`
/// RDMA transport port (`Phase 4` §7.2, `OpticalOcsPodTransportPort`).
pub trait OpticalOcsPodTransportPort {
    /// Queries BAR0 `SerDes` PCS/PMA lock flags on `port_id` of `wrap_src` routed through `ocs_switch`.
    ///
    /// # Arguments
    ///
    /// * `ocs_switch` - Controlling [`OcsCircuitSwitchId`].
    /// * `wrap_src` - Source [`MultiSlicePodCoordinate`].
    /// * `port_id` - Physical optical [`IciPortId`] (`0..6`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if reading optical PCS status fails.
    fn query_ocs_wrap_link_pcs_status(
        &self,
        ocs_switch: OcsCircuitSwitchId,
        wrap_src: MultiSlicePodCoordinate,
        port_id: IciPortId,
    ) -> LibTpuResult<crate::hal::OpticalPcsLockFlags>;

    /// Reconfigures `ocs_switch` MEMS mirrors / switch tables to bypass degraded link
    /// `(degraded_src -> degraded_dst)` onto `virtual_channel` (`VC0..=VC3`).
    ///
    /// # Arguments
    ///
    /// * `ocs_switch` - Target [`OcsCircuitSwitchId`].
    /// * `degraded_src` - Source 3D [`ChipCoordinates`] of the degraded optical link.
    /// * `degraded_dst` - Destination 3D [`ChipCoordinates`] of the degraded optical link.
    /// * `virtual_channel` - Deadlock-free bypass [`VirtualChannelId`] (`0..=3`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if programming the OCS bypass fails.
    fn reconfigure_ocs_wrap_bypass(
        &mut self,
        ocs_switch: OcsCircuitSwitchId,
        degraded_src: ChipCoordinates,
        degraded_dst: ChipCoordinates,
        virtual_channel: VirtualChannelId,
    ) -> LibTpuResult<usize>;

    /// Transmits a credit-controlled optical `SerDes` RDMA payload stripe from `src` to `dst` on `vc`.
    ///
    /// # Arguments
    ///
    /// * `src` - Source [`MultiSlicePodCoordinate`].
    /// * `dst` - Destination [`MultiSlicePodCoordinate`].
    /// * `vc` - Credit-controlled [`VirtualChannelId`] (`0..=3`).
    /// * `payload` - Outgoing RDMA payload slice.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `vc.as_u8() >= 4` or optical RDMA credit submission fails.
    fn transmit_vc_credit_rdma_stripe(
        &mut self,
        src: MultiSlicePodCoordinate,
        dst: MultiSlicePodCoordinate,
        vc: VirtualChannelId,
        payload: &[u8],
    ) -> LibTpuResult<usize>;
}

/// Deterministic in-memory [`OpticalOcsPodTransportPort`] simulating `16`-chip to `8960`-chip
/// multi-host 2D & 3D twisted-torus OCS fabrics (`SimulatedOpticalOcsPodPort`).
#[derive(Debug, Clone)]
pub struct SimulatedOpticalOcsPodPort {
    /// Target Cloud TPU hardware generation.
    pub generation: TpuGeneration,
    /// Programmable PCS lock overrides keyed by `(x, y, z, port_id)`.
    pub pcs_overrides: BTreeMap<(u32, u32, u32, u8), crate::hal::OpticalPcsLockFlags>,
    /// Recorded `(ocs_switch, src, dst, vc)` OCS bypass reconfigurations.
    pub ocs_reconfigurations: Vec<(
        OcsCircuitSwitchId,
        ChipCoordinates,
        ChipCoordinates,
        VirtualChannelId,
    )>,
    /// Per-virtual-channel (`VC0..=VC3`) cumulative transmitted RDMA bytes.
    pub vc_transmitted_bytes: [usize; 4],
}

impl SimulatedOpticalOcsPodPort {
    /// Creates a healthy [`SimulatedOpticalOcsPodPort`] for `generation`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub const fn new(generation: TpuGeneration) -> Self {
        Self {
            generation,
            pcs_overrides: BTreeMap::new(),
            ocs_reconfigurations: Vec::new(),
            vc_transmitted_bytes: [0; 4],
        }
    }

    /// Injects an [`crate::hal::OpticalPcsLockFlags`] override on `(coord, port_id)`.
    ///
    /// # Arguments
    ///
    /// * `coord` - 3D [`ChipCoordinates`] of the source chip.
    /// * `port_id` - Physical [`IciPortId`] (`0..6`).
    /// * `flags` - Overridden [`crate::hal::OpticalPcsLockFlags`].
    pub fn inject_pcs_override(
        &mut self,
        coord: ChipCoordinates,
        port_id: IciPortId,
        flags: crate::hal::OpticalPcsLockFlags,
    ) {
        self.pcs_overrides
            .insert((coord.x, coord.y, coord.z, port_id.as_u8()), flags);
    }
}

impl OpticalOcsPodTransportPort for SimulatedOpticalOcsPodPort {
    fn query_ocs_wrap_link_pcs_status(
        &self,
        _ocs_switch: OcsCircuitSwitchId,
        wrap_src: MultiSlicePodCoordinate,
        port_id: IciPortId,
    ) -> LibTpuResult<crate::hal::OpticalPcsLockFlags> {
        let c = wrap_src.torus_xyz;
        if let Some(&flags) = self.pcs_overrides.get(&(c.x, c.y, c.z, port_id.as_u8())) {
            return Ok(flags);
        }
        Ok(crate::hal::OpticalPcsLockFlags::required_ready_mask())
    }

    fn reconfigure_ocs_wrap_bypass(
        &mut self,
        ocs_switch: OcsCircuitSwitchId,
        degraded_src: ChipCoordinates,
        degraded_dst: ChipCoordinates,
        virtual_channel: VirtualChannelId,
    ) -> LibTpuResult<usize> {
        let _ = VirtualChannelId::new(virtual_channel.as_u8())?;
        self.ocs_reconfigurations
            .push((ocs_switch, degraded_src, degraded_dst, virtual_channel));
        Ok(self.ocs_reconfigurations.len())
    }

    fn transmit_vc_credit_rdma_stripe(
        &mut self,
        _src: MultiSlicePodCoordinate,
        _dst: MultiSlicePodCoordinate,
        vc: VirtualChannelId,
        payload: &[u8],
    ) -> LibTpuResult<usize> {
        let checked_vc = VirtualChannelId::new(vc.as_u8())?;
        for slot in self
            .vc_transmitted_bytes
            .iter_mut()
            .skip(usize::from(checked_vc.as_u8()))
            .take(1)
        {
            *slot = slot.saturating_add(payload.len());
        }
        Ok(payload.len())
    }
}

/// Multi-host optical OCS pod collective schedule family (`Phase 4` §7.2,
/// `OcsPodCollectiveScheduleKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OcsPodCollectiveScheduleKind {
    /// Bidirectional CW (`VC0 -> VC2`) + CCW (`VC1 -> VC3`) 2D/3D twisted-torus ring splitting
    /// payload bytes `50% / 50%` across opposing rings.
    BidirectionalTwistedTorusRing,
    /// `Rabenseifner` recursive-halving `ReduceScatter` + recursive-doubling `AllGather` (and
    /// Bruck power-of-two `AllToAll`) over `log2(N)` distance steps.
    RabenseifnerHalvingDoubling,
}

/// Single routed phase exchange in an [`OcsPodCollectiveSchedulePlan`] (`OcsPodScheduledPhaseStep`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OcsPodScheduledPhaseStep {
    /// Zero-based phase step index.
    pub step_index: u32,
    /// Source [`MultiSlicePodCoordinate`].
    pub src: MultiSlicePodCoordinate,
    /// Destination [`MultiSlicePodCoordinate`].
    pub dst: MultiSlicePodCoordinate,
    /// Deadlock-free [`VirtualChannelId`] (`0..=3`) assigned after dateline/OCS-bypass promotion.
    pub virtual_channel: VirtualChannelId,
    /// Bytes transferred along this step.
    pub step_bytes: usize,
}

/// Planned multi-host optical OCS pod collective schedule across `16`, `64`, `256`, or `1024+`
/// chips (`OcsPodCollectiveSchedulePlan`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OcsPodCollectiveSchedulePlan {
    /// Selected schedule family (`BidirectionalTwistedTorusRing` or `RabenseifnerHalvingDoubling`).
    pub schedule_kind: OcsPodCollectiveScheduleKind,
    /// Collective operation kind (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`).
    pub collective_kind: IciHardwareCollectiveKind,
    /// Total participant chip count (`16`, `64`, `256`, `1024+`).
    pub num_chips: usize,
    /// Number of logical synchronous communication steps (`N - 1`, `2 * (N - 1)`, or `2 * log2(N)`).
    pub num_phase_steps: u32,
    /// Sampled rank-`0` phase steps with `VC0..=VC3` assignments.
    pub rank0_phase_steps: Vec<OcsPodScheduledPhaseStep>,
    /// Count of OCS wrap-link bypass reconfigurationsonto `VC3`.
    pub ocs_bypass_reconfigurations: usize,
}

impl DeadlockFreeIciRouter {
    /// Plans and validates a bidirectional 3D twisted-torus ring or `Rabenseifner` recursive-halving/doubling collective schedule over [`OpticalOcsPodTransportPort`]
    ///
    /// (`VirtualChannelId` `0..=3` dateline deadlock avoidance) across `16`, `64`, `256`, and `1024+` chip topologies (`Phase 4` §7.2).
    ///
    /// # Arguments
    ///
    /// * `slice_id` - Target [`SliceId`].
    /// * `pod_hosts` - Validated [`PodHostCount`].
    /// * `ocs_switch` - Controlling [`OcsCircuitSwitchId`].
    /// * `ocs_port` - Hardware or simulated [`OpticalOcsPodTransportPort`].
    /// * `schedule_kind` - [`OcsPodCollectiveScheduleKind`] (`BidirectionalTwistedTorusRing` or `RabenseifnerHalvingDoubling`).
    /// * `collective_kind` - [`IciHardwareCollectiveKind`] (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`).
    /// * `pod_coords` - Ordered global [`MultiSlicePodCoordinate`] slice (`>= 2` chips).
    /// * `payload_bytes` - Per-rank tensor byte size (`>= 1`).
    /// * `allow_dcn_failover` - When `true`, returns [`LibTpuError::IciRoutingError`] on severed fabric for DCN failover.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `pod_coords.len() < 2`, `payload_bytes == 0`,
    /// or `RabenseifnerHalvingDoubling` is requested on a non-power-of-two chip count, or
    /// [`LibTpuError::OpticalOcsTopologyReconfigError`] / [`LibTpuError::IciRoutingError`] on severed links.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn plan_ocs_pod_collective_schedule(
        &mut self,
        slice_id: SliceId,
        pod_hosts: PodHostCount,
        ocs_switch: OcsCircuitSwitchId,
        ocs_port: &mut dyn OpticalOcsPodTransportPort,
        schedule_kind: OcsPodCollectiveScheduleKind,
        collective_kind: IciHardwareCollectiveKind,
        pod_coords: &[MultiSlicePodCoordinate],
        payload_bytes: usize,
        allow_dcn_failover: bool,
    ) -> LibTpuResult<OcsPodCollectiveSchedulePlan> {
        let n = pod_coords.len();
        let &[c0, _, ..] = pod_coords else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "pod_coords",
                reason: format!(
                    "OCS pod collective schedule requires >= 2 chips and >0 bytes (chips={n}, bytes={payload_bytes})"
                ),
            });
        };
        if payload_bytes == 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "pod_coords",
                reason: format!(
                    "OCS pod collective schedule requires >= 2 chips and >0 bytes (chips={n}, bytes={payload_bytes})"
                ),
            });
        }
        if schedule_kind == OcsPodCollectiveScheduleKind::RabenseifnerHalvingDoubling
            && !n.is_power_of_two()
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "schedule_kind",
                reason: format!(
                    "RabenseifnerHalvingDoubling requires power-of-two chip count, got {n}"
                ),
            });
        }

        let mut rank0_phase_steps = Vec::new();
        let mut bypass_count = 0_usize;

        match schedule_kind {
            OcsPodCollectiveScheduleKind::BidirectionalTwistedTorusRing => {
                let fwd_dst = pod_coords.get(1).copied().unwrap_or(c0);
                let rev_dst = pod_coords.get(n - 1).copied().unwrap_or(c0);
                let fwd_hops = self.compute_four_vc_ocs_pod_route(
                    slice_id,
                    pod_hosts,
                    ocs_switch,
                    ocs_port,
                    c0,
                    fwd_dst,
                    allow_dcn_failover,
                )?;
                let rev_hops = self.compute_four_vc_ocs_pod_route(
                    slice_id,
                    pod_hosts,
                    ocs_switch,
                    ocs_port,
                    c0,
                    rev_dst,
                    allow_dcn_failover,
                )?;
                let fwd_has_bypass = fwd_hops.iter().any(|(_, vc)| vc.as_u8() == 3);
                let rev_has_bypass = rev_hops.iter().any(|(_, vc)| vc.as_u8() == 3);
                if fwd_has_bypass || rev_has_bypass {
                    bypass_count = self.faulted_links.len().max(1);
                }
                let fwd_vc = fwd_hops.last().map_or(VirtualChannelId(0), |&(_, vc)| vc);
                // Promote opposing reverse ring onto odd dateline channel (`VC1`, or `VC3` on wrap/bypass)
                let rev_raw = rev_hops
                    .last()
                    .map_or(1_u8, |&(_, vc)| if vc.as_u8() >= 2 { 3 } else { 1 });
                let rev_vc = VirtualChannelId(rev_raw);
                let half_chunk = (payload_bytes / (2 * n)).max(1);
                let _ =
                    ocs_port.transmit_vc_credit_rdma_stripe(c0, fwd_dst, fwd_vc, &[0xA5_u8; 32])?;
                let _ =
                    ocs_port.transmit_vc_credit_rdma_stripe(c0, rev_dst, rev_vc, &[0x5A_u8; 32])?;
                rank0_phase_steps.push(OcsPodScheduledPhaseStep {
                    step_index: 0,
                    src: c0,
                    dst: fwd_dst,
                    virtual_channel: fwd_vc,
                    step_bytes: half_chunk,
                });
                rank0_phase_steps.push(OcsPodScheduledPhaseStep {
                    step_index: 1,
                    src: c0,
                    dst: rev_dst,
                    virtual_channel: rev_vc,
                    step_bytes: half_chunk,
                });
                let n_minus_1 = u32::try_from(n - 1).unwrap_or(1);
                let num_phase_steps = match collective_kind {
                    IciHardwareCollectiveKind::AllReduce => n_minus_1.saturating_mul(2),
                    _ => n_minus_1,
                };
                Ok(OcsPodCollectiveSchedulePlan {
                    schedule_kind,
                    collective_kind,
                    num_chips: n,
                    num_phase_steps,
                    rank0_phase_steps,
                    ocs_bypass_reconfigurations: bypass_count,
                })
            }
            OcsPodCollectiveScheduleKind::RabenseifnerHalvingDoubling => {
                let log2_n = n.trailing_zeros();
                let mut step_idx = 0_u32;
                if matches!(
                    collective_kind,
                    IciHardwareCollectiveKind::AllReduce | IciHardwareCollectiveKind::ReduceScatter
                ) {
                    let mut dist = n / 2;
                    let mut cur_bytes = (payload_bytes / 2).max(1);
                    while dist >= 1 {
                        let peer = pod_coords.get(dist).copied().unwrap_or(c0);
                        let hops = self.compute_four_vc_ocs_pod_route(
                            slice_id,
                            pod_hosts,
                            ocs_switch,
                            ocs_port,
                            c0,
                            peer,
                            allow_dcn_failover,
                        )?;
                        if hops.iter().any(|(_, vc)| vc.as_u8() == 3) {
                            bypass_count = self.faulted_links.len().max(1);
                        }
                        let vc = hops.last().map_or(VirtualChannelId(0), |&(_, v)| v);
                        let _ = ocs_port.transmit_vc_credit_rdma_stripe(
                            c0,
                            peer,
                            vc,
                            &[0xC3_u8; 32],
                        )?;
                        rank0_phase_steps.push(OcsPodScheduledPhaseStep {
                            step_index: step_idx,
                            src: c0,
                            dst: peer,
                            virtual_channel: vc,
                            step_bytes: cur_bytes,
                        });
                        step_idx = step_idx.saturating_add(1);
                        cur_bytes = (cur_bytes / 2).max(1);
                        dist /= 2;
                    }
                }
                if matches!(
                    collective_kind,
                    IciHardwareCollectiveKind::AllReduce
                        | IciHardwareCollectiveKind::AllGather
                        | IciHardwareCollectiveKind::AllToAll
                ) {
                    let mut dist = 1_usize;
                    let mut cur_bytes = (payload_bytes / n).max(1);
                    while dist < n {
                        let peer = pod_coords.get(dist).copied().unwrap_or(c0);
                        let hops = self.compute_four_vc_ocs_pod_route(
                            slice_id,
                            pod_hosts,
                            ocs_switch,
                            ocs_port,
                            c0,
                            peer,
                            allow_dcn_failover,
                        )?;
                        if hops.iter().any(|(_, vc)| vc.as_u8() == 3) {
                            bypass_count = self.faulted_links.len().max(1);
                        }
                        let raw_vc = hops
                            .last()
                            .map_or(1_u8, |&(_, v)| if v.as_u8() >= 2 { v.as_u8() } else { 1 });
                        let vc = VirtualChannelId(raw_vc);
                        let _ = ocs_port.transmit_vc_credit_rdma_stripe(
                            c0,
                            peer,
                            vc,
                            &[0x3C_u8; 32],
                        )?;
                        rank0_phase_steps.push(OcsPodScheduledPhaseStep {
                            step_index: step_idx,
                            src: c0,
                            dst: peer,
                            virtual_channel: vc,
                            step_bytes: cur_bytes,
                        });
                        step_idx = step_idx.saturating_add(1);
                        cur_bytes = cur_bytes.saturating_mul(2).min(payload_bytes);
                        dist = dist.saturating_mul(2);
                    }
                }
                let num_phase_steps = if collective_kind == IciHardwareCollectiveKind::AllReduce {
                    log2_n.saturating_mul(2)
                } else {
                    log2_n.max(1)
                };
                Ok(OcsPodCollectiveSchedulePlan {
                    schedule_kind,
                    collective_kind,
                    num_chips: n,
                    num_phase_steps,
                    rank0_phase_steps,
                    ocs_bypass_reconfigurations: bypass_count,
                })
            }
        }
    }
}
