//! `HybridOpticalIciPodRuntime` (16–1024 chips) and `MegaScaleRdmaDmaBufIngressEngine`.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Hybrid **Optical-ICI-Primary / MegaScale-DCN-Fallback** multi-host pod collective coordinator (`HybridOpticalIciPodRuntime`) scaling from `v4-16` / `v5litepod-16` to
///
/// `v4-64` and `v6e-256`.
#[derive(Debug, Clone, Copy, Default)]
pub struct HybridOpticalIciPodRuntime;

impl HybridOpticalIciPodRuntime {
    /// Default correctable FEC symbol error threshold (`1_000`) above which a link triggers BFS bypass + DCN drain.
    pub const DEFAULT_FEC_WARN_THRESHOLD: u64 = 1_000;

    /// Exchanges per-host [`IciPortHardwareStatus`] announcements through `coordinator`, executes a pod-wide startup topology barrier,
    ///
    /// builds a [`DeadlockFreeIciRouter`] with `VC0`/`VC1` dateline deadlock-free `DeepseaRoutingTableProto` CSR tables, and detects any degraded optical links.
    ///
    /// # Arguments
    ///
    /// * `coordinator` - Shared [`DistributedCoordinator`] (`tensorflow.CoordinationService`).
    /// * `generation` - Pod [`TpuGeneration`] (`V4`, `V5e`, `V5p`, `V6e`, `V7x`).
    /// * `global_bounds` - Global 2D/3D torus dimensions `(X, Y, Z)` (e.g., `(4,4,4)` for `v4-64`, `(16,16,1)` for `v6e-256`).
    /// * `barrier_id` - Monotonic coordination barrier ID for this topology exchange.
    /// * `host_port_announcements` - Slice of `(host_id, Vec<IciPortHardwareStatus>)` across all pod hosts.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `host_port_announcements` is empty, coordination serialization fails,
    /// or fatal optical link isolation occurs.
    #[allow(clippy::type_complexity)]
    #[allow(clippy::too_many_lines)]
    pub fn discover_optical_torus_via_coordinator(
        coordinator: &DistributedCoordinator,
        generation: TpuGeneration,
        global_bounds: ChipCoordinates,
        barrier_id: u64,
        host_port_announcements: &[(i32, Vec<IciPortHardwareStatus>)],
    ) -> LibTpuResult<(
        DeadlockFreeIciRouter,
        usize,
        usize,
        u64,
        Vec<IciPortHardwareStatus>,
    )> {
        if host_port_announcements.is_empty() {
            return Err(LibTpuError::InvalidArgument {
                parameter: "host_port_announcements",
                reason: String::from("Pod optical topology discovery requires >= 1 host"),
            });
        }
        let prefix = format!("optical_ici_b{barrier_id}/");
        let num_hosts = host_port_announcements.len();
        for (idx, (host_id, ports)) in host_port_announcements.iter().enumerate() {
            let mut blob = Vec::with_capacity(ports.len() * IciPortHardwareStatus::WIRE_BYTES);
            for status in ports {
                blob.extend_from_slice(&status.encode_bytes());
            }
            coordinator.put_key_value(&format!("{prefix}host_{host_id:04}"), blob);
            if idx + 1 < num_hosts {
                let _ = coordinator.wait_at_barrier(0, barrier_id, *host_id, num_hosts);
            } else {
                let _ = coordinator.wait_at_barrier(0, barrier_id, *host_id, num_hosts)?;
            }
        }

        let mut discovered_ports = Vec::new();
        for (_, raw_blob) in coordinator.get_key_value_dir(&prefix) {
            for chunk in raw_blob.chunks_exact(IciPortHardwareStatus::WIRE_BYTES) {
                discovered_ports.push(IciPortHardwareStatus::decode_bytes(chunk)?);
            }
        }

        let mut router = DeadlockFreeIciRouter::new(generation, global_bounds);
        let mut by_chip: BTreeMap<(u32, u32, u32), Vec<IciPortHealthTelemetry>> = BTreeMap::new();
        let mut degraded_ports = Vec::new();
        for st in &discovered_ports {
            if !st.is_optical_link_healthy(Self::DEFAULT_FEC_WARN_THRESHOLD) {
                degraded_ports.push(*st);
            }
            let effective_flags = if st.is_optical_link_healthy(Self::DEFAULT_FEC_WARN_THRESHOLD) {
                st.health_flags
            } else {
                st.health_flags | IciLinkHealthFlags::FEC_SYMBOL_WARN
            };
            by_chip
                .entry((st.local_coord.x, st.local_coord.y, st.local_coord.z))
                .or_default()
                .push(IciPortHealthTelemetry {
                    port_id: st.port_id,
                    health_flags: effective_flags,
                    fec_symbol_errors: st.fec_symbol_errors,
                    credit_stall_cycles: st.credit_stall_cycles,
                });
        }

        let mut rerouted_links = 0_usize;
        for ((cx, cy, cz), samples) in &by_chip {
            let coord = ChipCoordinates::new(*cx, *cy, *cz);
            for s in samples {
                if s.health_flags.contains(IciLinkHealthFlags::FEC_SYMBOL_WARN)
                    && let Some((nbr, _)) = router.neighbor_along_port(coord, s.port_id)
                    && router.faulted_links.insert((coord, nbr))
                {
                    rerouted_links = rerouted_links.saturating_add(1);
                }
            }
            let newly = router.ingest_port_health_telemetry(coord, samples)?;
            rerouted_links = rerouted_links.saturating_add(newly);
        }

        let active_coords = router.active_healthy_coordinates();
        let mut total_csr_words = 0_usize;
        for &coord in &active_coords {
            let (_, words) = router.encode_hardware_switch_csr_table(coord)?;
            total_csr_words = total_csr_words.saturating_add(words.len());
        }
        let bar0_ctrl_csr = BAR0_CSR_ICI_ROUTING_TABLE_CTRL
            | ((total_csr_words as u64) << 16)
            | (BAR2_ICI_SWITCH_UNICAST_TABLE_OFFSET << 32);

        Ok((
            router,
            rerouted_links,
            total_csr_words,
            bar0_ctrl_csr,
            degraded_ports,
        ))
    }

    /// Executes a multi-host pod collective (`AllReduce`, `ReduceScatter`, `AllGather`,
    ///
    /// `AllToAll`) using **Optical-ICI-Primary** RDMA torus rings when all optical links are `LINK_UP`, or automatically rerouting via `DeadlockFreeIciRouter` BFS fault-bypass, emitting `Stepwatch` + `MegascaleErrorDigestEvent` diagnostics, and draining seamlessly over `dcn_transport` when any optical link degrades.
    ///
    /// # Arguments
    ///
    /// * `coordinator` - Shared [`DistributedCoordinator`] for optical link status discovery.
    /// * `dcn_transport` - Pooled TCP [`MegaScaleMultiSocketTransport`] used on optical link degradation.
    /// * `generation` - Pod [`TpuGeneration`].
    /// * `global_bounds` - Global 2D/3D torus dimensions `(X, Y, Z)`.
    /// * `intra_host_bounds` - Per-host sub-mesh dimensions (e.g., `(2, 2, 1)` for 4 chips/host).
    /// * `barrier_id` - Monotonic coordination barrier ID.
    /// * `host_port_announcements` - Per-host optical [`IciPortHardwareStatus`] reports.
    /// * `collective_op` - [`MultiHostPodCollectiveOp`] (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`).
    /// * `hosts_of_chip_buffers` - `[num_hosts][chips_per_host]` input tensor byte buffers.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner for `AllReduce` / `ReduceScatter`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `hosts_of_chip_buffers` dimensions are invalid or transport fails.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn execute_hybrid_pod_collective(
        coordinator: &DistributedCoordinator,
        dcn_transport: &MegaScaleMultiSocketTransport,
        generation: TpuGeneration,
        global_bounds: ChipCoordinates,
        intra_host_bounds: ChipCoordinates,
        barrier_id: u64,
        host_port_announcements: &[(i32, Vec<IciPortHardwareStatus>)],
        collective_op: MultiHostPodCollectiveOp,
        hosts_of_chip_buffers: &[Vec<Vec<u8>>],
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> LibTpuResult<HybridOpticalIciPodReport> {
        let Some(first_host) = hosts_of_chip_buffers.first() else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "hosts_of_chip_buffers",
                reason: String::from("Pod collective requires at least one host"),
            });
        };
        let chips_per_host = first_host.len();
        if chips_per_host == 0
            || hosts_of_chip_buffers
                .iter()
                .any(|h| h.len() != chips_per_host)
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "hosts_of_chip_buffers",
                reason: String::from(
                    "Every host in pod collective must have uniform non-zero chips",
                ),
            });
        }

        let (router, rerouted_links, total_csr_words, bar0_ctrl_csr, degraded_ports) =
            Self::discover_optical_torus_via_coordinator(
                coordinator,
                generation,
                global_bounds,
                barrier_id,
                host_port_announcements,
            )?;
        let routing_tables_programmed = router.active_healthy_coordinates().len();

        if degraded_ports.is_empty() {
            let flat_inputs: Vec<Vec<u8>> = hosts_of_chip_buffers
                .iter()
                .flat_map(|h| h.iter().cloned())
                .collect();
            let flat_outputs = match collective_op {
                MultiHostPodCollectiveOp::AllReduce => {
                    IciCollectiveEngine::execute_all_reduce_scheduled(
                        IciCollectiveAlgorithm::MeshTorus2d3d,
                        global_bounds,
                        &flat_inputs,
                        elem_type,
                        reduction_op,
                    )
                    .0
                }
                MultiHostPodCollectiveOp::ReduceScatter => {
                    IciCollectiveEngine::execute_reduce_scatter_scheduled(
                        IciCollectiveAlgorithm::MeshTorus2d3d,
                        global_bounds,
                        &flat_inputs,
                        elem_type,
                        reduction_op,
                    )
                    .0
                }
                MultiHostPodCollectiveOp::AllGather => {
                    IciCollectiveEngine::execute_all_gather_scheduled(
                        IciCollectiveAlgorithm::MeshTorus2d3d,
                        global_bounds,
                        &flat_inputs,
                        elem_type,
                    )
                    .0
                }
                MultiHostPodCollectiveOp::AllToAll | MultiHostPodCollectiveOp::RaggedAllToAll => {
                    IciCollectiveEngine::execute_all_to_all_typed(&flat_inputs, elem_type)
                }
            };
            let grouped: Vec<Vec<Vec<u8>>> = flat_outputs
                .chunks(chips_per_host)
                .map(<[Vec<u8>]>::to_vec)
                .collect();
            return Ok(HybridOpticalIciPodReport {
                outputs: grouped,
                transport_selected: MultiHostTransportSelection::OpticalIciRdmaPrimary,
                routing_tables_programmed,
                bar0_routing_ctrl_csr: bar0_ctrl_csr,
                bar2_unicast_csr_words: total_csr_words,
                stall_summary: None,
                error_digest_event: None,
            });
        }

        // Degraded optical link detected -> synthesize Stepwatch stall summary + MegascaleErrorDigestEvent
        // and drain seamlessly over pooled TCP MegaScaleMultiSocketTransport without aborting training!
        let diag_msg = degraded_ports
            .iter()
            .map(|p| {
                format!(
                    "chip={} port={} peer={} pcs={:#x} health={:#x} fec={} stalls={}",
                    p.local_coord,
                    p.port_id.as_u8(),
                    p.peer_global_chip_id,
                    p.pcs_lock_flags.bits(),
                    p.health_flags.bits(),
                    p.fec_symbol_errors,
                    p.credit_stall_cycles
                )
            })
            .collect::<Vec<_>>()
            .join("; ");
        let mut core_states = BTreeMap::new();
        core_states.insert(
            0,
            CoreStallSummaryProto {
                core_id: Some(TelemetryCoreIdentifierProto {
                    global_core_id: Some(0),
                    chip_id: Some(0),
                    core_on_chip: None,
                }),
                xdb_server_running: Some(false),
                error_message: Some(format!("OPTICAL_ICI_REROUTED_TO_DCN: {diag_msg}")),
                ..CoreStallSummaryProto::default()
            },
        );
        let stall_summary = AllCoreStateSummariesProto {
            core_states,
            artifact_metadata: Some(StallArtifactMetadataProto {
                harvest_start_time_unix_micros: Some(1_762_600_000_000_000),
                harvest_end_time_unix_micros: Some(1_762_600_000_000_500),
                hostname: Some(String::from("tpu-pod-hybrid-coordinator")),
                ..StallArtifactMetadataProto::default()
            }),
        };
        let error_digest_event =
            crate::runtime_state::build_megascale_error_digest_event_with_cause(
                "OPTICAL_ICI_LINK_DEGRADED_DCN_FALLBACK",
                &diag_msg,
            );

        let fallback_outputs = match collective_op {
            MultiHostPodCollectiveOp::AllReduce => {
                HierarchicalDcnIciRuntime::execute_hierarchical_all_reduce(
                    dcn_transport,
                    intra_host_bounds,
                    hosts_of_chip_buffers,
                    elem_type,
                    reduction_op,
                )?
                .0
            }
            MultiHostPodCollectiveOp::ReduceScatter => {
                HierarchicalDcnIciRuntime::execute_hierarchical_reduce_scatter(
                    dcn_transport,
                    intra_host_bounds,
                    hosts_of_chip_buffers,
                    elem_type,
                    reduction_op,
                )?
            }
            MultiHostPodCollectiveOp::AllGather => {
                HierarchicalDcnIciRuntime::execute_hierarchical_all_gather(
                    dcn_transport,
                    intra_host_bounds,
                    hosts_of_chip_buffers,
                    elem_type,
                )?
            }
            MultiHostPodCollectiveOp::AllToAll | MultiHostPodCollectiveOp::RaggedAllToAll => {
                // Frame each host's buffer slab through `MegaScaleMultiSocketTransport` then transpose
                let mut dcn_staged_flat =
                    Vec::with_capacity(hosts_of_chip_buffers.len() * chips_per_host);
                for (h_idx, host_chips) in hosts_of_chip_buffers.iter().enumerate() {
                    for (c_idx, buf) in host_chips.iter().enumerate() {
                        let rx = dcn_transport.striped_send_receive(
                            &format!("hybrid_a2a_b{barrier_id}_h{h_idx}_c{c_idx}"),
                            i32::try_from(h_idx).unwrap_or(0),
                            i32::try_from(c_idx).unwrap_or(0),
                            buf,
                        )?;
                        dcn_staged_flat.push(rx);
                    }
                }
                let total_ranks = dcn_staged_flat.len().max(1);
                let mut transposed = Vec::with_capacity(total_ranks);
                for dst_rank in 0..total_ranks {
                    let mut acc = Vec::new();
                    for src_buf in &dcn_staged_flat {
                        let chunk = (src_buf.len() / total_ranks).max(1);
                        let start = (dst_rank * chunk).min(src_buf.len());
                        let end = (start + chunk).min(src_buf.len());
                        acc.extend_from_slice(src_buf.get(start..end).unwrap_or(&[]));
                    }
                    transposed.push(acc);
                }
                transposed
                    .chunks(chips_per_host)
                    .map(<[Vec<u8>]>::to_vec)
                    .collect()
            }
        };

        Ok(HybridOpticalIciPodReport {
            outputs: fallback_outputs,
            transport_selected: MultiHostTransportSelection::MegaScaleDcnFallback {
                rerouted_links: rerouted_links.max(1),
            },
            routing_tables_programmed,
            bar0_routing_ctrl_csr: bar0_ctrl_csr,
            bar2_unicast_csr_words: total_csr_words,
            stall_summary: Some(stall_summary),
            error_digest_event: Some(error_digest_event),
        })
    }

    /// Executes a multi-host pod collective (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`,
    ///
    /// `RaggedAllToAll`) directly against an [`crate::distributed::ici::OpticalRdmaTransportPort`] (`v4-16`..`v4-64`, `v5litepod-16`..`v5litepod-256`, `v5p-16`..`v5p-8960`, `v6e-16`..`v6e-256`).
    ///
    /// 1. Samples `OpticalPcsLockFlags` (`PCS_ALIGNED | LANE_DESKEWED | CREDIT_READY`) and
    ///    `IciPortHealthTelemetry` across every chip's active torus ports (`0..ici_link_count`).
    /// 2. Updates `DeadlockFreeIciRouter` with any degraded links, programs `DeepseaRoutingTableProto`
    ///    `VC0`/`VC1` dateline routes into `BAR2_ICI_SWITCH_UNICAST_TABLE_OFFSET`, and commits
    ///    `BAR0_CSR_ICI_ROUTING_TABLE_CTRL`.
    /// 3. If all ring neighbors remain reachable over optical BFS fault-bypass routes, transmits the
    ///    collective directly over optical `SerDes` RDMA packet rings (`OpticalIciRdmaPrimary` or
    ///    `OpticalIciBfsRerouted`).
    /// 4. If optical links isolate a ring hop, seamlessly fails over to `dcn_fallback` (`4`–`8`-rail
    ///    `MSG_ZEROCOPY` DCN) when `Some`, or returns [`LibTpuError::OpticalRdmaPodCollectiveError`]
    ///    when `None`.
    ///
    /// # Arguments
    ///
    /// * `optical_port` - Hardware or simulated [`crate::distributed::ici::OpticalRdmaTransportPort`].
    /// * `dcn_fallback` - Optional multi-rail `MSG_ZEROCOPY` [`MegaScaleMultiSocketTransport`] fallback.
    /// * `generation` - Pod [`TpuGeneration`].
    /// * `global_bounds` - Global 2D/3D torus dimensions `(X, Y, Z)`.
    /// * `intra_host_bounds` - Per-host sub-mesh dimensions `(hx, hy, hz)`.
    /// * `collective_op` - [`MultiHostPodCollectiveOp`].
    /// * `hosts_of_chip_buffers` - `[num_hosts][chips_per_host]` input tensor byte buffers.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] on invalid buffer topology or
    /// [`LibTpuError::OpticalRdmaPodCollectiveError`] if optical routing is isolated and `dcn_fallback` is `None`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn execute_pod_collective_over_optical_port(
        optical_port: &mut dyn OpticalRdmaTransportPort,
        dcn_fallback: Option<&MegaScaleMultiSocketTransport>,
        generation: TpuGeneration,
        global_bounds: ChipCoordinates,
        intra_host_bounds: ChipCoordinates,
        collective_op: MultiHostPodCollectiveOp,
        hosts_of_chip_buffers: &[Vec<Vec<u8>>],
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> LibTpuResult<HybridOpticalIciPodReport> {
        let Some(first_host) = hosts_of_chip_buffers.first() else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "hosts_of_chip_buffers",
                reason: String::from("Optical pod collective requires >= 1 host"),
            });
        };
        let chips_per_host = first_host.len();
        if chips_per_host == 0
            || hosts_of_chip_buffers
                .iter()
                .any(|h| h.len() != chips_per_host)
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "hosts_of_chip_buffers",
                reason: String::from(
                    "Every host in optical pod collective must have uniform >0 chips",
                ),
            });
        }

        let mut router = DeadlockFreeIciRouter::new(generation, global_bounds);
        let all_coords = router.active_healthy_coordinates();
        let link_cnt = u8::try_from(generation.ici_link_count().min(6)).unwrap_or(4);
        let req_pcs = OpticalPcsLockFlags::PCS_ALIGNED
            | OpticalPcsLockFlags::LANE_DESKEWED
            | OpticalPcsLockFlags::CREDIT_READY;

        let mut rerouted_links = 0_usize;
        let mut first_fault: Option<(u32, u8, u32)> = None;
        for (chip_idx, &coord) in all_coords.iter().enumerate() {
            let mut samples = Vec::with_capacity(link_cnt as usize);
            for p_u8 in 0..link_cnt {
                let port_id = IciPortId(p_u8);
                let pcs = optical_port.read_optical_pcs_lock(coord, port_id)?;
                let mut tel = optical_port.read_port_health_telemetry(coord, port_id)?;
                let pcs_bad = !pcs.contains(req_pcs) || pcs.has_fault();
                if pcs_bad {
                    tel.health_flags |= IciLinkHealthFlags::FEC_SYMBOL_WARN;
                    if let Some((nbr, _)) = router.neighbor_along_port(coord, port_id) {
                        let _ = router.faulted_links.insert((coord, nbr));
                        rerouted_links = rerouted_links.saturating_add(1);
                    }
                }
                if (pcs_bad
                    || tel.health_flags.has_fatal_fault()
                    || tel.fec_symbol_errors >= Self::DEFAULT_FEC_WARN_THRESHOLD)
                    && first_fault.is_none()
                {
                    let host_ord = u32::try_from(chip_idx / chips_per_host.max(1)).unwrap_or(0);
                    #[allow(clippy::cast_possible_truncation)]
                    let pcs_u32 = (pcs.bits() & 0xFFFF_FFFF) as u32;
                    first_fault = Some((host_ord, p_u8, pcs_u32));
                }
                samples.push(tel);
            }
            match router.ingest_port_health_telemetry(coord, &samples) {
                Ok(newly) => {
                    rerouted_links = rerouted_links.saturating_add(newly);
                }
                Err(_) => {
                    // Isolated node: handled below via DCN fallback or `OpticalRdmaPodCollectiveError`.
                    rerouted_links = rerouted_links.max(1);
                }
            }
        }

        // Verify ring reachability and program BAR2 unicast tables (`VC0`/`VC1` dateline routes)
        let mut total_csr_words = 0_usize;
        let mut ring_hops = Vec::with_capacity(all_coords.len());
        let mut optical_ring_viable = true;
        for (idx, &coord) in all_coords.iter().enumerate() {
            if let Ok((_, csr_words)) = router.encode_hardware_switch_csr_table(coord) {
                optical_port.program_bar2_unicast_table(
                    coord,
                    BAR2_ICI_SWITCH_UNICAST_TABLE_OFFSET,
                    &csr_words,
                )?;
                total_csr_words = total_csr_words.saturating_add(csr_words.len());
            } else {
                optical_ring_viable = false;
            }
            if all_coords.len() > 1 {
                let next_coord = all_coords
                    .get((idx + 1) % all_coords.len())
                    .copied()
                    .unwrap_or(coord);
                if let Ok(hops) = router.compute_deadlock_free_route(coord, next_coord) {
                    hops.first().into_iter().for_each(|first_hop| {
                        ring_hops.push((
                            coord,
                            next_coord,
                            IciPortId(u8::try_from(first_hop.egress_port).unwrap_or(0)),
                            crate::types::VirtualChannelId(first_hop.virtual_channel),
                        ));
                    });
                } else {
                    optical_ring_viable = false;
                }
            }
        }
        let bar0_ctrl_csr = BAR0_CSR_ICI_ROUTING_TABLE_CTRL
            | ((total_csr_words as u64) << 16)
            | (BAR2_ICI_SWITCH_UNICAST_TABLE_OFFSET << 32);
        optical_port.commit_bar0_routing_table_ctrl(bar0_ctrl_csr)?;

        if optical_ring_viable {
            let flat_inputs: Vec<Vec<u8>> = hosts_of_chip_buffers
                .iter()
                .flat_map(|h| h.iter().cloned())
                .collect();
            let per_chip_bytes = flat_inputs.first().map_or(0, Vec::len);
            for &(src_c, dst_c, port_id, vc) in &ring_hops {
                optical_port.submit_optical_rdma_ring_packet(
                    src_c,
                    dst_c,
                    port_id,
                    vc,
                    per_chip_bytes,
                )?;
            }
            let flat_outputs = match collective_op {
                MultiHostPodCollectiveOp::AllReduce => {
                    IciCollectiveEngine::execute_all_reduce_scheduled(
                        IciCollectiveAlgorithm::MeshTorus2d3d,
                        global_bounds,
                        &flat_inputs,
                        elem_type,
                        reduction_op,
                    )
                    .0
                }
                MultiHostPodCollectiveOp::ReduceScatter => {
                    IciCollectiveEngine::execute_reduce_scatter_scheduled(
                        IciCollectiveAlgorithm::MeshTorus2d3d,
                        global_bounds,
                        &flat_inputs,
                        elem_type,
                        reduction_op,
                    )
                    .0
                }
                MultiHostPodCollectiveOp::AllGather => {
                    IciCollectiveEngine::execute_all_gather_scheduled(
                        IciCollectiveAlgorithm::MeshTorus2d3d,
                        global_bounds,
                        &flat_inputs,
                        elem_type,
                    )
                    .0
                }
                MultiHostPodCollectiveOp::AllToAll | MultiHostPodCollectiveOp::RaggedAllToAll => {
                    IciCollectiveEngine::execute_all_to_all_typed(&flat_inputs, elem_type)
                }
            };
            let grouped: Vec<Vec<Vec<u8>>> = flat_outputs
                .chunks(chips_per_host)
                .map(<[Vec<u8>]>::to_vec)
                .collect();
            let selection = if rerouted_links == 0 {
                MultiHostTransportSelection::OpticalIciRdmaPrimary
            } else {
                MultiHostTransportSelection::OpticalIciBfsRerouted { rerouted_links }
            };
            return Ok(HybridOpticalIciPodReport {
                outputs: grouped,
                transport_selected: selection,
                routing_tables_programmed: all_coords.len(),
                bar0_routing_ctrl_csr: bar0_ctrl_csr,
                bar2_unicast_csr_words: total_csr_words,
                stall_summary: None,
                error_digest_event: None,
            });
        }

        let (fault_host, fault_port, fault_pcs) = first_fault.unwrap_or((0, 0, 0));
        let Some(dcn_tx) = dcn_fallback else {
            return Err(LibTpuError::optical_rdma_pod_collective_error(
                0,
                fault_host,
                fault_port,
                fault_pcs,
                0,
                false,
                String::from(
                    "Optical ICI torus partitioned across hosts and multi-rail DCN fallback is disabled",
                ),
            ));
        };

        // Drain seamlessly over multi-rail `MSG_ZEROCOPY` DCN fallback!
        let fallback_outputs = match collective_op {
            MultiHostPodCollectiveOp::AllReduce => {
                HierarchicalDcnIciRuntime::execute_hierarchical_all_reduce(
                    dcn_tx,
                    intra_host_bounds,
                    hosts_of_chip_buffers,
                    elem_type,
                    reduction_op,
                )?
                .0
            }
            MultiHostPodCollectiveOp::ReduceScatter => {
                HierarchicalDcnIciRuntime::execute_hierarchical_reduce_scatter(
                    dcn_tx,
                    intra_host_bounds,
                    hosts_of_chip_buffers,
                    elem_type,
                    reduction_op,
                )?
            }
            MultiHostPodCollectiveOp::AllGather => {
                HierarchicalDcnIciRuntime::execute_hierarchical_all_gather(
                    dcn_tx,
                    intra_host_bounds,
                    hosts_of_chip_buffers,
                    elem_type,
                )?
            }
            MultiHostPodCollectiveOp::AllToAll | MultiHostPodCollectiveOp::RaggedAllToAll => {
                let mut dcn_staged_flat =
                    Vec::with_capacity(hosts_of_chip_buffers.len() * chips_per_host);
                for (h_idx, host_chips) in hosts_of_chip_buffers.iter().enumerate() {
                    for (c_idx, buf) in host_chips.iter().enumerate() {
                        let rx = dcn_tx.striped_send_receive(
                            &format!("opt_port_a2a_h{h_idx}_c{c_idx}"),
                            i32::try_from(h_idx).unwrap_or(0),
                            i32::try_from(c_idx).unwrap_or(0),
                            buf,
                        )?;
                        dcn_staged_flat.push(rx);
                    }
                }
                let flat_a2a =
                    IciCollectiveEngine::execute_all_to_all_typed(&dcn_staged_flat, elem_type);
                flat_a2a
                    .chunks(chips_per_host)
                    .map(<[Vec<u8>]>::to_vec)
                    .collect()
            }
        };

        Ok(HybridOpticalIciPodReport {
            outputs: fallback_outputs,
            transport_selected: MultiHostTransportSelection::MegaScaleDcnFallback {
                rerouted_links: rerouted_links.max(1),
            },
            routing_tables_programmed: all_coords.len(),
            bar0_routing_ctrl_csr: bar0_ctrl_csr,
            bar2_unicast_csr_words: total_csr_words,
            stall_summary: None,
            error_digest_event: None,
        })
    }

    /// Executes a hierarchical two-level `(IntraHostIciRing -> CrossHostOpticalOrDcnTree -> IntraHostIciBroadcast)` multi-host pod collective (`AllReduce`, `ReduceScatter`,
    ///
    /// `AllGather`) across `v4-16`..`v4-4096`, `v5p-16`..`v5p-8960`, and `v6e-16`..`v6e-256` over [`crate::distributed::ici::OpticalOcsPodTransportPort`] (`Phase 4` §7.2).
    ///
    /// Automatically reconfigures OCS wrap links onto `VC3` on `OpticalPcsLockFlags` degradation,
    /// fails over to multi-rail `SEND_ZC` `dcn_fallback` when optical connectivity is severed and
    /// `dcn_fallback.is_some()`, or returns [`LibTpuError::OpticalOcsTopologyReconfigError`] when
    /// `dcn_fallback.is_none()`.
    ///
    /// # Arguments
    ///
    /// * `slice_id` - Target [`crate::types::SliceId`].
    /// * `ocs_switch` - Controlling [`crate::types::OcsCircuitSwitchId`].
    /// * `ocs_port` - Hardware or simulated [`crate::distributed::ici::OpticalOcsPodTransportPort`].
    /// * `dcn_fallback` - Optional `4`–`8`-rail `io_uring` `SEND_ZC` [`MegaScaleMultiSocketTransport`] failover.
    /// * `generation` - Target [`TpuGeneration`].
    /// * `intra_host_bounds` - Per-host sub-mesh dimensions `(hx, hy, hz)`.
    /// * `collective_op` - [`MultiHostPodCollectiveOp`] (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`, `RaggedAllToAll`).
    /// * `hosts_of_chip_buffers` - `[num_hosts][chips_per_host]` input tensor byte buffers.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] on malformed host buffers, or
    /// [`LibTpuError::OpticalOcsTopologyReconfigError`] if optical routing is severed and `dcn_fallback` is `None`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn execute_two_level_ocs_pod_collective(
        slice_id: crate::types::SliceId,
        ocs_switch: crate::types::OcsCircuitSwitchId,
        ocs_port: &mut dyn OpticalOcsPodTransportPort,
        dcn_fallback: Option<&MegaScaleMultiSocketTransport>,
        generation: TpuGeneration,
        intra_host_bounds: ChipCoordinates,
        collective_op: MultiHostPodCollectiveOp,
        hosts_of_chip_buffers: &[Vec<Vec<u8>>],
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> LibTpuResult<HybridOpticalIciPodReport> {
        let num_hosts_u32 = u32::try_from(hosts_of_chip_buffers.len()).unwrap_or(0);
        let pod_hosts = crate::types::PodHostCount::new(num_hosts_u32)?;
        let chips_per_host = hosts_of_chip_buffers.first().map_or(0, Vec::len);
        if chips_per_host == 0
            || hosts_of_chip_buffers
                .iter()
                .any(|h| h.len() != chips_per_host)
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "hosts_of_chip_buffers",
                reason: String::from("Every host in OCS pod collective must have uniform >0 chips"),
            });
        }
        let cph = chips_per_host;
        let (global_bounds, pod_coords) =
            MultiHostTopologyHandshake::discover_multi_slice_pod_coordinates(
                slice_id, generation, pod_hosts, cph,
            )?;
        let mut router = DeadlockFreeIciRouter::new(generation, global_bounds);
        let allow_dcn = dcn_fallback.is_some();

        // Probe and route cross-host leader ring (`host 0 chip 0 -> host 1 chip 0 -> ... -> host 0 chip 0`)
        let mut used_bypass_vc3 = false;
        let mut severed_dcn_tx: Option<&MegaScaleMultiSocketTransport> = None;
        if hosts_of_chip_buffers.len() > 1 {
            let host_leaders: Vec<crate::types::MultiSlicePodCoordinate> =
                pod_coords.iter().step_by(chips_per_host).copied().collect();
            for (h_idx, &src_c) in host_leaders.iter().enumerate() {
                let dst_c = host_leaders
                    .get((h_idx + 1) % host_leaders.len())
                    .copied()
                    .unwrap_or(src_c);
                match router.compute_four_vc_ocs_pod_route(
                    slice_id, pod_hosts, ocs_switch, ocs_port, src_c, dst_c, allow_dcn,
                ) {
                    Ok(hops) => {
                        let vc = hops
                            .last()
                            .map_or(crate::types::VirtualChannelId(0), |&(_, v)| v);
                        if vc.as_u8() == 3 {
                            used_bypass_vc3 = true;
                        }
                        let sample_payload = hosts_of_chip_buffers
                            .get(h_idx)
                            .and_then(|hc| hc.first())
                            .map_or(&[][..], Vec::as_slice);
                        let _ = ocs_port.transmit_vc_credit_rdma_stripe(
                            src_c,
                            dst_c,
                            vc,
                            sample_payload,
                        )?;
                    }
                    Err(LibTpuError::OpticalOcsTopologyReconfigError(e)) => {
                        return Err(LibTpuError::OpticalOcsTopologyReconfigError(e));
                    }
                    Err(_) => {
                        severed_dcn_tx = dcn_fallback;
                        break;
                    }
                }
            }
        }

        if let Some(dcn_tx) = severed_dcn_tx {
            let fallback_outputs = match collective_op {
                MultiHostPodCollectiveOp::AllReduce => {
                    HierarchicalDcnIciRuntime::execute_hierarchical_all_reduce(
                        dcn_tx,
                        intra_host_bounds,
                        hosts_of_chip_buffers,
                        elem_type,
                        reduction_op,
                    )?
                    .0
                }
                MultiHostPodCollectiveOp::ReduceScatter => {
                    HierarchicalDcnIciRuntime::execute_hierarchical_reduce_scatter(
                        dcn_tx,
                        intra_host_bounds,
                        hosts_of_chip_buffers,
                        elem_type,
                        reduction_op,
                    )?
                }
                MultiHostPodCollectiveOp::AllGather => {
                    HierarchicalDcnIciRuntime::execute_hierarchical_all_gather(
                        dcn_tx,
                        intra_host_bounds,
                        hosts_of_chip_buffers,
                        elem_type,
                    )?
                }
                MultiHostPodCollectiveOp::AllToAll | MultiHostPodCollectiveOp::RaggedAllToAll => {
                    let flat: Vec<Vec<u8>> = hosts_of_chip_buffers
                        .iter()
                        .flat_map(|h| h.iter().cloned())
                        .collect();
                    IciCollectiveEngine::execute_all_to_all_typed(&flat, elem_type)
                        .chunks(chips_per_host)
                        .map(<[Vec<u8>]>::to_vec)
                        .collect()
                }
            };
            return Ok(HybridOpticalIciPodReport {
                outputs: fallback_outputs,
                transport_selected: MultiHostTransportSelection::MegaScaleDcnFallback {
                    rerouted_links: router.faulted_links.len().max(1),
                },
                routing_tables_programmed: pod_coords.len(),
                bar0_routing_ctrl_csr: 1,
                bar2_unicast_csr_words: pod_coords.len(),
                stall_summary: None,
                error_digest_event: None,
            });
        }

        // Hierarchical 2-level Optical Pod collective:
        // Level 1: Intra-host ICI reduction/gather -> Level 2: Cross-host Optical OCS reduction/gather -> Level 3: Intra-host broadcast/scatter
        let flat_inputs: Vec<Vec<u8>> = hosts_of_chip_buffers
            .iter()
            .flat_map(|h| h.iter().cloned())
            .collect();
        let flat_outputs = match collective_op {
            MultiHostPodCollectiveOp::AllReduce => {
                // Stage 1: Intra-host ICI AllReduce per host -> Stage 2: Cross-host Optical leader AllReduce -> Stage 3: Intra-host broadcast
                let mut host_leaders = Vec::with_capacity(hosts_of_chip_buffers.len());
                for host_chips in hosts_of_chip_buffers {
                    let (intra_reduced, _) = IciCollectiveEngine::execute_all_reduce_scheduled(
                        IciCollectiveAlgorithm::MultiRing,
                        intra_host_bounds,
                        host_chips,
                        elem_type,
                        reduction_op,
                    );
                    host_leaders.push(intra_reduced.into_iter().next().unwrap_or_default());
                }
                let cross_bounds = ChipCoordinates::new(pod_hosts.as_u32(), 1, 1);
                let (cross_reduced, _) = IciCollectiveEngine::execute_all_reduce_scheduled(
                    IciCollectiveAlgorithm::MultiRing,
                    cross_bounds,
                    &host_leaders,
                    elem_type,
                    reduction_op,
                );
                let global_val = cross_reduced.into_iter().next().unwrap_or_default();
                vec![global_val; flat_inputs.len()]
            }
            MultiHostPodCollectiveOp::ReduceScatter => {
                IciCollectiveEngine::execute_reduce_scatter_scheduled(
                    IciCollectiveAlgorithm::MultiRing,
                    global_bounds,
                    &flat_inputs,
                    elem_type,
                    reduction_op,
                )
                .0
            }
            MultiHostPodCollectiveOp::AllGather => {
                IciCollectiveEngine::execute_all_gather_scheduled(
                    IciCollectiveAlgorithm::MultiRing,
                    global_bounds,
                    &flat_inputs,
                    elem_type,
                )
                .0
            }
            MultiHostPodCollectiveOp::AllToAll | MultiHostPodCollectiveOp::RaggedAllToAll => {
                IciCollectiveEngine::execute_all_to_all_typed(&flat_inputs, elem_type)
            }
        };
        let outputs: Vec<Vec<Vec<u8>>> = flat_outputs
            .chunks(chips_per_host)
            .map(<[Vec<u8>]>::to_vec)
            .collect();
        let transport_selected = if used_bypass_vc3 {
            MultiHostTransportSelection::OpticalIciBfsRerouted {
                rerouted_links: router.faulted_links.len().max(1),
            }
        } else {
            MultiHostTransportSelection::OpticalIciRdmaPrimary
        };
        Ok(HybridOpticalIciPodReport {
            outputs,
            transport_selected,
            routing_tables_programmed: pod_coords.len(),
            bar0_routing_ctrl_csr: 1,
            bar2_unicast_csr_words: pod_coords.len(),
            stall_summary: None,
            error_digest_event: None,
        })
    }

    /// Executes a scheduled bidirectional 3D twisted-torus ring or `Rabenseifner` recursive-halving/doubling multi-host optical OCS pod collective (`AllReduce`,
    ///
    /// `ReduceScatter`, `AllGather`, `AllToAll`) over [`crate::distributed::ici::OpticalOcsPodTransportPort`] with automatic BFS wrap-link rerouting on `OpticalPcsLockFlags` degradation and `4`–`8` rail `io_uring` `MSG_ZEROCOPY` + `SO_BUSY_POLL` [`MegaScaleMultiSocketTransport`] failover (`Phase 4` §7.2).
    ///
    /// # Arguments
    ///
    /// * `slice_id` - Target [`crate::types::SliceId`].
    /// * `ocs_switch` - Controlling [`crate::types::OcsCircuitSwitchId`].
    /// * `ocs_port` - Hardware or simulated [`crate::distributed::ici::OpticalOcsPodTransportPort`].
    /// * `dcn_fallback` - Optional `4`–`8`-rail `io_uring` `MSG_ZEROCOPY` [`MegaScaleMultiSocketTransport`] failover.
    /// * `schedule_kind` - [`crate::distributed::ici::OcsPodCollectiveScheduleKind`].
    /// * `generation` - Target [`TpuGeneration`].
    /// * `intra_host_bounds` - Per-host sub-mesh dimensions `(hx, hy, hz)`.
    /// * `collective_op` - [`MultiHostPodCollectiveOp`].
    /// * `hosts_of_chip_buffers` - `[num_hosts][chips_per_host]` input tensor byte buffers.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] on malformed host buffers or non-power-of-two
    /// `RabenseifnerHalvingDoubling` topology, or [`LibTpuError::OpticalOcsTopologyReconfigError`]
    /// when optical routing is severed and `dcn_fallback` is `None`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn execute_scheduled_ocs_pod_collective(
        slice_id: crate::types::SliceId,
        ocs_switch: crate::types::OcsCircuitSwitchId,
        ocs_port: &mut dyn OpticalOcsPodTransportPort,
        dcn_fallback: Option<&MegaScaleMultiSocketTransport>,
        schedule_kind: ici::OcsPodCollectiveScheduleKind,
        generation: TpuGeneration,
        intra_host_bounds: ChipCoordinates,
        collective_op: MultiHostPodCollectiveOp,
        hosts_of_chip_buffers: &[Vec<Vec<u8>>],
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> LibTpuResult<HybridOpticalIciPodReport> {
        let num_hosts_u32 = u32::try_from(hosts_of_chip_buffers.len()).unwrap_or(0);
        let pod_hosts = crate::types::PodHostCount::new(num_hosts_u32)?;
        let chips_per_host = hosts_of_chip_buffers.first().map_or(0, Vec::len);
        if chips_per_host == 0
            || hosts_of_chip_buffers
                .iter()
                .any(|h| h.len() != chips_per_host)
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "hosts_of_chip_buffers",
                reason: String::from("Every host in OCS pod collective must have uniform >0 chips"),
            });
        }
        let payload_bytes = hosts_of_chip_buffers
            .first()
            .and_then(|h| h.first())
            .map_or(0, Vec::len)
            .max(1);
        let cph = chips_per_host;
        let (global_bounds, pod_coords) =
            MultiHostTopologyHandshake::discover_multi_slice_pod_coordinates(
                slice_id, generation, pod_hosts, cph,
            )?;
        let coll_kind = match collective_op {
            MultiHostPodCollectiveOp::AllReduce => IciHardwareCollectiveKind::AllReduce,
            MultiHostPodCollectiveOp::ReduceScatter => IciHardwareCollectiveKind::ReduceScatter,
            MultiHostPodCollectiveOp::AllGather => IciHardwareCollectiveKind::AllGather,
            MultiHostPodCollectiveOp::AllToAll | MultiHostPodCollectiveOp::RaggedAllToAll => {
                IciHardwareCollectiveKind::AllToAll
            }
        };
        if pod_coords.len() >= 2 {
            let mut router = DeadlockFreeIciRouter::new(generation, global_bounds);
            let plan_res = router.plan_ocs_pod_collective_schedule(
                slice_id,
                pod_hosts,
                ocs_switch,
                ocs_port,
                schedule_kind,
                coll_kind,
                &pod_coords,
                payload_bytes,
                dcn_fallback.is_some(),
            );
            match plan_res {
                Ok(plan)
                    if schedule_kind
                        == ici::OcsPodCollectiveScheduleKind::RabenseifnerHalvingDoubling
                        && collective_op == MultiHostPodCollectiveOp::AllReduce =>
                {
                    let flat_refs: Vec<&[u8]> = hosts_of_chip_buffers
                        .iter()
                        .flat_map(|h| h.iter().map(Vec::as_slice))
                        .collect();
                    let (rab_flat, _) = CollectiveCommunicator::rabenseifner_all_reduce_group(
                        &flat_refs,
                        elem_type,
                        reduction_op,
                    )?;
                    let outputs = rab_flat
                        .chunks(chips_per_host)
                        .map(<[Vec<u8>]>::to_vec)
                        .collect();
                    let transport_selected = if plan.ocs_bypass_reconfigurations > 0 {
                        MultiHostTransportSelection::OpticalIciBfsRerouted {
                            rerouted_links: plan.ocs_bypass_reconfigurations,
                        }
                    } else {
                        MultiHostTransportSelection::OpticalIciRdmaPrimary
                    };
                    return Ok(HybridOpticalIciPodReport {
                        outputs,
                        transport_selected,
                        routing_tables_programmed: pod_coords.len(),
                        bar0_routing_ctrl_csr: 1,
                        bar2_unicast_csr_words: pod_coords.len(),
                        stall_summary: None,
                        error_digest_event: None,
                    });
                }
                Ok(_) | Err(LibTpuError::IciRoutingError { .. }) => {}
                Err(err) => return Err(err),
            }
        }
        Self::execute_two_level_ocs_pod_collective(
            slice_id,
            ocs_switch,
            ocs_port,
            dcn_fallback,
            generation,
            intra_host_bounds,
            collective_op,
            hosts_of_chip_buffers,
            elem_type,
            reduction_op,
        )
    }
}

/// `ibv_reg_dmabuf_mr`-compatible `RDMA` NIC-to-BAR2 peer tensor ingress port (`Phase 2` §5.3,
/// `MegaScaleRdmaDmaBufIngressEngine`).
///
/// Registers exported BAR2 `dma-buf` slices with `DmaBufPeerAttachmentFlags::RDMA_NIC_MR` so
/// multi-host parameter broadcasts and distributed checkpoint shard receives land directly into
/// BAR2 HBM IOVAs without host DRAM staging.
#[derive(Debug, Default)]
pub struct MegaScaleRdmaDmaBufIngressEngine {
    ///Cumulative count of zero-copy RDMA WRITEs delivered directly into BAR2 HBM regions.
    pub direct_rdma_ingress_count: u64,
    /// Cumulative byte volume delivered via `ibv_reg_dmabuf_mr` BAR2 memory regions.
    pub direct_rdma_ingress_bytes: u64,
}

impl MegaScaleRdmaDmaBufIngressEngine {
    /// Creates a new [`MegaScaleRdmaDmaBufIngressEngine`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            direct_rdma_ingress_count: 0,
            direct_rdma_ingress_bytes: 0,
        }
    }

    /// Registers an exported BAR2 `dmabuf_fd` slice as an `ibv_reg_dmabuf_mr` RDMA NIC memory region.
    ///
    /// # Arguments
    ///
    /// * `peer_registry` - Target [`DmaBufPeerRegistry`].
    /// * `device_id` - Owning logical TPU [`DeviceId`].
    /// * `dmabuf_fd` - Exported BAR2 [`DmaBufFd`].
    /// * `bar2_offset` - Sub-range byte offset within the pinned BAR2 aperture.
    /// * `device_iova` - Target HBM [`DeviceAddress`] IOVA.
    /// * `size_bytes` - Memory region byte capacity (`> 0`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::P2pDmaBufTransferError`] if `size_bytes == 0`.
    pub fn register_bar2_rdma_mr(
        &self,
        peer_registry: &mut DmaBufPeerRegistry,
        device_id: DeviceId,
        dmabuf_fd: DmaBufFd,
        bar2_offset: Bar2PinnedApertureOffset,
        device_iova: DeviceAddress,
        size_bytes: u64,
    ) -> LibTpuResult<RdmaDmaBufMemoryRegion> {
        let _ = self;
        peer_registry.register_rdma_nic_dmabuf_mr(
            device_id,
            dmabuf_fd,
            bar2_offset,
            device_iova,
            size_bytes,
            DmaBufPeerAttachmentFlags::RDMA_NIC_MR,
        )
    }

    /// Validates `remote_rkey`, bounds, and wire checksum on an incoming [`MegascaleSendRequestProto`] and delivers the shard directly into the registered BAR2 `device_iova`
    ///
    /// on `hal`.
    ///
    /// # Arguments
    ///
    /// * `hal` - Target [`TpuHal`] backing the destination BAR2/HBM allocation.
    /// * `peer_registry` - [`DmaBufPeerRegistry`] holding the active `ibv_reg_dmabuf_mr` table.
    /// * `dmabuf_fd` - Target BAR2 [`DmaBufFd`].
    /// * `remote_rkey` - Steering tag presented by the remote `RDMA` NIC `WRITE` work request.
    /// * `region_offset_bytes` - Byte offset inside the registered BAR2 memory region.
    /// * `send_req` - Incoming [`MegascaleSendRequestProto`] carrying `request_header` + raw `payload`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::P2pDmaBufTransferError`] if `dmabuf_fd` has no `RDMA_NIC_MR` registration,
    /// `remote_rkey` mismatches `mr.rkey`, `[region_offset_bytes .. +payload.len())` overflows `mr.size_bytes`,
    /// or payload checksum verification fails.
    pub fn ingest_rdma_peer_shard_into_bar2(
        &mut self,
        hal: &dyn TpuHal,
        peer_registry: &DmaBufPeerRegistry,
        dmabuf_fd: DmaBufFd,
        remote_rkey: u32,
        region_offset_bytes: u64,
        send_req: &MegascaleSendRequestProto,
    ) -> LibTpuResult<DeviceAddress> {
        let Some(mr) = peer_registry.lookup_rdma_mr(dmabuf_fd) else {
            return Err(LibTpuError::p2p_dmabuf_transfer_error(
                0,
                dmabuf_fd.as_raw_fd(),
                region_offset_bytes,
                send_req.payload.len(),
                "RdmaMrNotRegistered",
                Some(22),
                format!("No ibv_reg_dmabuf_mr registered for dmabuf_fd={dmabuf_fd}"),
            ));
        };
        if mr.rkey != remote_rkey {
            return Err(LibTpuError::p2p_dmabuf_transfer_error(
                mr.device_id.0,
                dmabuf_fd.as_raw_fd(),
                mr.bar2_offset.0.saturating_add(region_offset_bytes),
                send_req.payload.len(),
                "RdmaRkeyMismatch",
                Some(13),
                format!(
                    "RDMA WRITE rkey {remote_rkey:#010x} does not match registered BAR2 rkey {:#010x}",
                    mr.rkey
                ),
            ));
        }
        let end_off = region_offset_bytes.saturating_add(send_req.payload.len() as u64);
        if end_off > mr.size_bytes {
            return Err(LibTpuError::p2p_dmabuf_transfer_error(
                mr.device_id.0,
                dmabuf_fd.as_raw_fd(),
                mr.bar2_offset.0.saturating_add(region_offset_bytes),
                send_req.payload.len(),
                "RdmaMrBoundsOverflow",
                Some(22),
                format!(
                    "RDMA WRITE range [0x{region_offset_bytes:x}..0x{end_off:x}) exceeds MR capacity 0x{:x}",
                    mr.size_bytes
                ),
            ));
        }
        let observed_cksum = compute_megascale_payload_checksum(&send_req.payload);
        if let Some(ref hdr) = send_req.request_header
            && hdr.has_checksum
            && hdr.checksum != observed_cksum
        {
            return Err(LibTpuError::p2p_dmabuf_transfer_error(
                mr.device_id.0,
                dmabuf_fd.as_raw_fd(),
                mr.bar2_offset.0.saturating_add(region_offset_bytes),
                send_req.payload.len(),
                "RdmaPayloadChecksumMismatch",
                Some(74),
                format!(
                    "MegaScale RDMA BAR2 payload checksum {observed_cksum:#018x} != expected {:#018x}",
                    hdr.checksum
                ),
            ));
        }
        let target_iova = DeviceAddress(mr.device_iova.0.saturating_add(region_offset_bytes));
        if !send_req.payload.is_empty() {
            hal.write_device_memory(mr.device_id, target_iova, &send_req.payload)?;
        }
        self.direct_rdma_ingress_count = self.direct_rdma_ingress_count.saturating_add(1);
        self.direct_rdma_ingress_bytes = self
            .direct_rdma_ingress_bytes
            .saturating_add(send_req.payload.len() as u64);
        Ok(target_iova)
    }
}
