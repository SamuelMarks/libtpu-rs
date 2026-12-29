//! `HierarchicalDcnIciRuntime`, `MegaScaleFullActionGraphRunner`, and `RapidEye` telemetry.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Two-level hierarchical `DCN` + `ICI` collective execution engine (`HierarchicalDcnIciRuntime`).
#[derive(Debug, Clone, Copy, Default)]
pub struct HierarchicalDcnIciRuntime;

impl HierarchicalDcnIciRuntime {
    /// Executes a 3-stage hierarchical `AllReduce` across `slices_of_chip_buffers`.
    ///
    /// Performs:
    /// 1. Intra-slice 2D/3D `ICI` `ReduceScatter` within each slice (`[num_chips_per_slice]` rails),
    /// 2. Inter-slice multi-socket `DCN` `AllReduce` per rail across all slices over `transport`,
    /// 3. Intra-slice 2D/3D `ICI` `AllGather` reconstructing full buffers on every chip.
    ///
    /// # Arguments
    ///
    /// * `transport` - Multi-socket DCN transport.
    /// * `slice_mesh` - Intra-slice 2D/3D chip bounds.
    /// * `slices_of_chip_buffers` - `[num_slices][chips_per_slice]` input byte buffers.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if slice shapes are empty/inconsistent or DCN transport fails.
    #[allow(clippy::too_many_lines)]
    pub fn execute_hierarchical_all_reduce(
        transport: &MegaScaleMultiSocketTransport,
        slice_mesh: ChipCoordinates,
        slices_of_chip_buffers: &[Vec<Vec<u8>>],
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> LibTpuResult<(Vec<Vec<Vec<u8>>>, MegascaleCollectiveScheduleProto)> {
        let Some(first_slice) = slices_of_chip_buffers.first() else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "slices_of_chip_buffers",
                reason: String::from("Hierarchical AllReduce requires at least one slice"),
            });
        };
        let chips_per_slice = first_slice.len();
        if chips_per_slice == 0
            || slices_of_chip_buffers
                .iter()
                .any(|s| s.len() != chips_per_slice)
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "slices_of_chip_buffers",
                reason: String::from("All slices must have the same non-zero chip count"),
            });
        }

        // Stage 1: Intra-slice ICI ReduceScatter
        let mut scattered_per_slice = Vec::with_capacity(slices_of_chip_buffers.len());
        for slice_bufs in slices_of_chip_buffers {
            let (shards, _) = IciCollectiveEngine::execute_reduce_scatter_scheduled(
                IciCollectiveAlgorithm::MeshTorus2d3d,
                slice_mesh,
                slice_bufs,
                elem_type,
                reduction_op,
            );
            scattered_per_slice.push(shards);
        }

        // Stage 2: Inter-slice multi-socket DCN AllReduce per rail
        let num_slices = slices_of_chip_buffers.len();
        let mut dcn_reduced_rails: Vec<Vec<u8>> = Vec::with_capacity(chips_per_slice);
        let mut descriptors = Vec::new();
        for rail in 0..chips_per_slice {
            let mut rail_acc: Option<Vec<u8>> = None;
            for (s_idx, slice_shards) in scattered_per_slice.iter().enumerate() {
                let shard = slice_shards.get(rail).map_or(&[][..], Vec::as_slice);
                let key = format!("hier_ar/rail_{rail}/slice_{s_idx}");
                let wire_rx = transport.striped_send_receive(
                    &key,
                    i32::try_from(s_idx).unwrap_or(0),
                    i32::try_from(rail).unwrap_or(0),
                    shard,
                )?;
                rail_acc = Some(match rail_acc {
                    None => wire_rx,
                    Some(prev) => IciCollectiveEngine::reduce_pair_typed(
                        &prev,
                        &wire_rx,
                        elem_type,
                        reduction_op,
                    ),
                });
                descriptors.push(MegascaleChannelSliceDescriptorProto {
                    channel_id: u32::try_from(rail).unwrap_or(0),
                    src_slice_id: i32::try_from(s_idx).unwrap_or(0),
                    dst_slice_id: i32::try_from((s_idx + 1) % num_slices).unwrap_or(0),
                    payload_bytes: shard.len() as u64,
                    ici_ring_stage: 1,
                });
            }
            dcn_reduced_rails.push(rail_acc.unwrap_or_default());
        }

        // Stage 3: Intra-slice ICI AllGather
        let (gathered_slice, _) = IciCollectiveEngine::execute_all_gather_scheduled(
            IciCollectiveAlgorithm::MeshTorus2d3d,
            slice_mesh,
            &dcn_reduced_rails,
            elem_type,
        );
        let out_slices = vec![gathered_slice; num_slices];
        let red_code = match reduction_op {
            CollectiveReductionOp::Sum => 0,
            CollectiveReductionOp::Product => 1,
            CollectiveReductionOp::Min => 2,
            CollectiveReductionOp::Max => 3,
        };
        Ok((
            out_slices,
            MegascaleCollectiveScheduleProto {
                collective_name: String::from("hierarchical-dcn-ici-all-reduce"),
                reduction_kind: red_code,
                hierarchical_ici_then_dcn: true,
                channel_descriptors: descriptors,
            },
        ))
    }

    /// Executes hierarchical two-level `ReduceScatter` across `[num_slices][chips_per_slice]`,
    /// returning one unique `1 / (S * C)` reduced shard per `(slice, chip)`.
    ///
    /// # Arguments
    ///
    /// * `transport` - Multi-socket DCN transport.
    /// * `slice_mesh` - Intra-slice mesh bounds.
    /// * `slices_of_chip_buffers` - Input buffers `[S][C]`.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if slice shapes are invalid or DCN transport fails.
    pub fn execute_hierarchical_reduce_scatter(
        transport: &MegaScaleMultiSocketTransport,
        slice_mesh: ChipCoordinates,
        slices_of_chip_buffers: &[Vec<Vec<u8>>],
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> LibTpuResult<Vec<Vec<Vec<u8>>>> {
        let (reduced_slices, _) = Self::execute_hierarchical_all_reduce(
            transport,
            slice_mesh,
            slices_of_chip_buffers,
            elem_type,
            reduction_op,
        )?;
        let num_slices = reduced_slices.len();
        let chips_per_slice = reduced_slices.first().map_or(1, Vec::len);
        let total_ranks = num_slices * chips_per_slice;
        let full = reduced_slices
            .first()
            .and_then(|s| s.first())
            .cloned()
            .unwrap_or_default();
        let flat_inputs = vec![full; total_ranks];
        let (flat_shards, _) = IciCollectiveEngine::execute_reduce_scatter_scheduled(
            IciCollectiveAlgorithm::HalvingDoubling,
            slice_mesh,
            &flat_inputs,
            elem_type,
            CollectiveReductionOp::Min,
        );
        Ok(flat_shards
            .chunks(chips_per_slice)
            .map(<[Vec<u8>]>::to_vec)
            .collect())
    }

    /// Executes hierarchical two-level `AllGather` across `[num_slices][chips_per_slice]` shards:
    /// intra-slice ICI `AllGather` followed by inter-slice multi-socket DCN `AllGather`.
    ///
    /// # Arguments
    ///
    /// * `transport` - Multi-socket DCN transport.
    /// * `slice_mesh` - Intra-slice mesh bounds.
    /// * `slices_of_chip_shards` - Input shards `[S][C]`.
    /// * `elem_type` - Tensor [`ElementType`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `slices_of_chip_shards` is empty or DCN transport fails.
    pub fn execute_hierarchical_all_gather(
        transport: &MegaScaleMultiSocketTransport,
        slice_mesh: ChipCoordinates,
        slices_of_chip_shards: &[Vec<Vec<u8>>],
        elem_type: ElementType,
    ) -> LibTpuResult<Vec<Vec<Vec<u8>>>> {
        if slices_of_chip_shards.is_empty() {
            return Err(LibTpuError::InvalidArgument {
                parameter: "slices_of_chip_shards",
                reason: String::from("Hierarchical AllGather requires at least one slice"),
            });
        }
        let mut slice_blobs = Vec::with_capacity(slices_of_chip_shards.len());
        for (s_idx, chip_shards) in slices_of_chip_shards.iter().enumerate() {
            let (intra, _) = IciCollectiveEngine::execute_all_gather_scheduled(
                IciCollectiveAlgorithm::MeshTorus2d3d,
                slice_mesh,
                chip_shards,
                elem_type,
            );
            let local_full = intra.first().cloned().unwrap_or_default();
            let rx = transport.striped_send_receive(
                &format!("hier_ag/slice_{s_idx}"),
                i32::try_from(s_idx).unwrap_or(0),
                0,
                &local_full,
            )?;
            slice_blobs.push(rx);
        }
        let (global_vec, _) = IciCollectiveEngine::execute_all_gather_scheduled(
            IciCollectiveAlgorithm::HalvingDoubling,
            slice_mesh,
            &slice_blobs,
            elem_type,
        );
        let global_full = global_vec.first().cloned().unwrap_or_default();
        Ok(slices_of_chip_shards
            .iter()
            .map(|c| vec![global_full.clone(); c.len()])
            .collect())
    }
}

/// Complete executor for all 17 [`mega_scale_action::Action`] variants in [`MegaScaleActionGraphProto`].
#[derive(Debug, Clone, Copy, Default)]
pub struct MegaScaleFullActionGraphRunner;

impl MegaScaleFullActionGraphRunner {
    /// Executes `graph` over `transport` starting from `external_inputs`.
    ///
    /// Evaluates all 17 `MegaScaleAction` variants (`PrepareInput`, `DeviceToHost`,
    /// `DeviceToHostDone`, `DeviceToDevice`, `Compress`, `Slice`, `NetworkSendPrepare`, `NetworkSend`,
    /// `NetworkSendDone`, `NetworkReceive`, `Decompress`, `Compute`, `HostToDevice`,
    /// `HostToDeviceDone`, `PrepareOutput`, `SimulatedChannel`, and `End`), returning
    /// `(final_output, ExecutorTelemetryProto)`.
    ///
    /// # Arguments
    ///
    /// * `graph` - Compiled [`MegaScaleActionGraphProto`].
    /// * `external_inputs` - Initial buffers keyed by `ExternalKey` or `"input_<index>"`.
    /// * `transport` - Multi-socket DCN transport backing `NetworkSend` and `NetworkReceive`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if any action encounters a DCN transport or decompression error.
    #[allow(clippy::too_many_lines)]
    pub fn execute_graph(
        graph: &MegaScaleActionGraphProto,
        external_inputs: &BTreeMap<String, Vec<u8>>,
        transport: &MegaScaleMultiSocketTransport,
    ) -> LibTpuResult<(Vec<u8>, ExecutorTelemetryProto)> {
        let mut results: BTreeMap<i32, Vec<u8>> = BTreeMap::new();
        let mut last_bytes = external_inputs.values().next().cloned().unwrap_or_default();

        for (pos, action_node) in graph.actions.iter().enumerate() {
            let idx = if action_node.index != 0 || pos == 0 {
                action_node.index
            } else {
                i32::try_from(pos).unwrap_or(0)
            };
            let resolved_inputs =
                Self::gather_inputs(action_node, &results, external_inputs, &last_bytes);
            let primary = resolved_inputs.first().cloned().unwrap_or_default();

            let produced = match &action_node.action {
                Some(mega_scale_action::Action::PrepareInput(prep)) => {
                    let k = format!("device_{}", prep.device_id);
                    external_inputs.get(&k).cloned().unwrap_or(primary)
                }
                Some(mega_scale_action::Action::DeviceToHost(d2h)) => {
                    if d2h.host_subshards.is_empty() {
                        primary
                    } else {
                        let mut sub_out = Vec::new();
                        for sl in &d2h.host_subshards {
                            let off = usize::try_from(sl.offset.max(0))
                                .unwrap_or(0)
                                .min(primary.len());
                            let len = usize::try_from(sl.size.max(0)).unwrap_or(0);
                            let end = off.saturating_add(len).min(primary.len());
                            sub_out.extend_from_slice(primary.get(off..end).unwrap_or(&[]));
                        }
                        sub_out
                    }
                }
                Some(
                    mega_scale_action::Action::DeviceToHostDone(_)
                    | mega_scale_action::Action::DeviceToDevice(_)
                    | mega_scale_action::Action::HostToDevice(_)
                    | mega_scale_action::Action::HostToDeviceDone(_)
                    | mega_scale_action::Action::PrepareOutput(_)
                    | mega_scale_action::Action::NetworkSendPrepare(_)
                    | mega_scale_action::Action::NetworkSendDone(_)
                    | mega_scale_action::Action::End(_),
                )
                | None => primary,
                Some(mega_scale_action::Action::Slice(sl)) => {
                    let off = usize::try_from(sl.offset.max(0))
                        .unwrap_or(0)
                        .min(primary.len());
                    let len = usize::try_from(sl.size.max(0)).unwrap_or(0);
                    let end = off.saturating_add(len).min(primary.len());
                    primary.get(off..end).unwrap_or(&[]).to_vec()
                }
                Some(mega_scale_action::Action::Compress(_)) => {
                    MegaScaleMultiSocketTransport::encode_wire_payload(&primary, true)
                }
                Some(mega_scale_action::Action::Decompress(_)) => {
                    MegaScaleMultiSocketTransport::decode_wire_payload(&primary, true)?
                }
                Some(mega_scale_action::Action::NetworkSend(ns)) => {
                    let key = format!(
                        "graph_{}_lvl_{}",
                        graph.id,
                        ns.dcn_topology_level.unwrap_or(0)
                    );
                    transport.striped_send_receive(&key, 0, 0, &primary)?
                }
                Some(mega_scale_action::Action::NetworkReceive(nr)) => {
                    let guard = transport.mailbox.lock();
                    guard.get(&nr.done_key).cloned().unwrap_or_else(|| {
                        guard.iter().next_back().map_or_else(
                            || {
                                vec![
                                    0_u8;
                                    usize::try_from(nr.buffer_size.max(0)).unwrap_or(primary.len())
                                ]
                            },
                            |(_, any_val)| any_val.clone(),
                        )
                    })
                }
                Some(mega_scale_action::Action::Compute(comp)) => {
                    Self::eval_compute_action(comp.operation, &resolved_inputs)
                }
                Some(mega_scale_action::Action::SimulatedChannel(sim)) => {
                    Self::eval_compute_action(sim.operation.unwrap_or(1), &resolved_inputs)
                }
            };
            last_bytes.clone_from(&produced);
            results.insert(idx, produced);
        }

        let telemetry = ExecutorTelemetryProto {
            pending_graphs: vec![PendingGraphStateProto {
                graph: Some(graph.clone()),
                launch_id: 1,
                loop_counter: 0,
                completed_actions: results.keys().copied().collect(),
                pending_actions: Vec::new(),
                active_actions: Vec::new(),
            }],
        };
        Ok((last_bytes, telemetry))
    }

    /// Resolves input buffers for `action_node` from `results` (`ActionIndex`) or `external_inputs` (`ExternalKey`).
    ///
    /// # Arguments
    ///
    /// * `action_node` - Current [`crate::proto::MegaScaleActionProto`] node.
    /// * `results` - Previously evaluated action output buffers keyed by `ActionIndex`.
    /// * `external_inputs` - External input buffers keyed by `ExternalKey`.
    /// * `fallback` - Default buffer used when an action specifies no inputs or an unknown key.
    pub(super) fn gather_inputs(
        action_node: &crate::proto::MegaScaleActionProto,
        results: &BTreeMap<i32, Vec<u8>>,
        external_inputs: &BTreeMap<String, Vec<u8>>,
        fallback: &[u8],
    ) -> Vec<Vec<u8>> {
        if action_node.inputs.is_empty() {
            return vec![fallback.to_vec()];
        }
        action_node
            .inputs
            .iter()
            .map(|inp| match &inp.source {
                Some(mega_scale_action::input::Source::ActionIndex(i)) => {
                    results.get(i).cloned().unwrap_or_else(|| fallback.to_vec())
                }
                Some(mega_scale_action::input::Source::ExternalKey(k)) => external_inputs
                    .get(k)
                    .cloned()
                    .unwrap_or_else(|| fallback.to_vec()),
                None => fallback.to_vec(),
            })
            .collect()
    }

    /// Evaluates a `MegaScaleAction::Compute` (`SUM=1`, `MAX=2`, `MIN=3`, `PRODUCT=4`) over `F32` buffers.
    ///
    /// # Arguments
    ///
    /// * `op_code` - `MegaScaleAction::Compute` reduction operation code.
    /// * `inputs` - Input `F32` tensor byte buffers.
    pub(super) fn eval_compute_action(op_code: i32, inputs: &[Vec<u8>]) -> Vec<u8> {
        let red_op = match op_code {
            2 => CollectiveReductionOp::Max,
            3 => CollectiveReductionOp::Min,
            4 => CollectiveReductionOp::Product,
            _ => CollectiveReductionOp::Sum,
        };
        let (out, _) = IciCollectiveEngine::execute_all_reduce_scheduled(
            IciCollectiveAlgorithm::HalvingDoubling,
            ChipCoordinates::new(2, 1, 1),
            inputs,
            ElementType::F32,
            red_op,
        );
        out.into_iter().next().unwrap_or_default()
    }
}

/// Telemetry builder synthesizing structured [`MegaScaleRuntimeErrorProto`], [`RapidEyeInfoProto`],
/// and [`RapidEyeErrorDigestProto`] diagnostics (`Phase 8.3`).
#[derive(Debug, Clone, Copy, Default)]
pub struct RapidEyeTelemetryBuilder;

impl RapidEyeTelemetryBuilder {
    /// Builds a structured [`MegaScaleRuntimeErrorProto`] (carrying a populated [`RapidEyeInfoProto`] inside [`RuntimeStateSummaryProto`]) alongside a root-cause
    ///
    /// [`RapidEyeErrorDigestProto`].
    ///
    /// # Arguments
    ///
    /// * `generation` - Cloud TPU generation (`V2`..`V7x`).
    /// * `slice_id` - Faulting slice index.
    /// * `task_id` - Faulting worker task index.
    /// * `num_slices` - Total slices in the `MegaScale` cluster.
    /// * `cause` - Classified [`rapid_eye_error_digest_proto::Cause`].
    /// * `hlo_module_name` - Active HLO module name running on the TensorCore/SparseCore.
    /// * `message` - Detailed fault diagnostic message.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn build_error_and_digest(
        generation: TpuGeneration,
        slice_id: i32,
        task_id: i32,
        num_slices: i64,
        cause: rapid_eye_error_digest_proto::Cause,
        hlo_module_name: &str,
        message: &str,
    ) -> (MegaScaleRuntimeErrorProto, RapidEyeErrorDigestProto) {
        let rapid_eye = RapidEyeInfoProto {
            telemetry: Some(ExecutorTelemetryProto {
                pending_graphs: vec![PendingGraphStateProto {
                    graph: Some(MegaScaleActionGraphProto {
                        id: format!("megascale_graph_s{slice_id}_t{task_id}"),
                        actions: Vec::new(),
                        ..MegaScaleActionGraphProto::default()
                    }),
                    launch_id: 1,
                    loop_counter: 0,
                    completed_actions: Vec::new(),
                    pending_actions: vec![1],
                    active_actions: Vec::new(),
                }],
            }),
            tpu_core_hlos: vec![TpuCoreHloProto {
                core_idx: 0,
                hlo_name: String::from(hlo_module_name),
                ..TpuCoreHloProto::default()
            }],
            transport_infos: Vec::new(),
            is_truncated: false,
            num_slices: num_slices.max(1),
            num_tasks_per_slice: 1,
            slice_id,
            task_id,
            incarnation_id: 1,
            tpu_version: generation as i32,
            chip_config_name: generation.to_string(),
        };

        let is_hang = matches!(
            cause,
            rapid_eye_error_digest_proto::Cause::DataInputStall
                | rapid_eye_error_digest_proto::Cause::NetworkingIssue
        );
        let err_type = if is_hang {
            mega_scale_runtime_error::ErrorType::HangDetected as i32
        } else {
            mega_scale_runtime_error::ErrorType::UnrecoverableError as i32
        };
        let hang_type = if is_hang {
            mega_scale_runtime_error::HangErrorType::TimeoutError as i32
        } else {
            mega_scale_runtime_error::HangErrorType::HangErrorUnspecified as i32
        };

        let runtime_err = MegaScaleRuntimeErrorProto {
            error_type: err_type,
            unrecoverable_error_type:
                mega_scale_runtime_error::UnrecoverableErrorType::UnrecoverableErrorUnclassified
                    as i32,
            hang_error_type: hang_type,
            error_message: String::from(message),
            estimated_start_time_ms: 1_700_000_000_000,
            triggering_launch_id: slice_id,
            hostname: format!("tpu-slice{slice_id}-worker{task_id}"),
            user: String::from("libtpu-rs"),
            job_name: String::from("megascale_worker"),
            task_id,
            task_uid: (i64::from(slice_id) << 16) | i64::from(task_id),
            runtime_state: Some(RuntimeStateSummaryProto {
                rapid_eye_info: Some(rapid_eye),
            }),
            event_id: 0xDEAD_BEEF_2026_0008,
            runtime_error_id: 0xEE08_0000_0001,
        };

        let culprit_worker = rapid_eye_error_digest_proto::WorkerAndCoreInfo {
            worker_id: format!("slice_{slice_id}_task_{task_id}"),
            host_name: format!("tpu-slice{slice_id}-worker{task_id}"),
            core_info: Some(
                rapid_eye_error_digest_proto::worker_and_core_info::CoreInfo {
                    chip_id: 0,
                    core_idx: 0,
                    physical_location: format!("s{slice_id}:t{task_id}:c0"),
                },
            ),
        };

        let digest = RapidEyeErrorDigestProto {
            potential_cause: cause as i32,
            potential_culprit_workers: vec![culprit_worker.clone()],
            launches: Vec::new(),
            all_workers: Vec::new(),
            faulty_network_links: Vec::new(),
            error_messages: vec![rapid_eye_error_digest_proto::ErrorMessage {
                worker: Some(culprit_worker),
                error_message: String::from(message),
            }],
            offloaded_sparse_core_tag_pc: Vec::new(),
            build_info: None,
            timestamp_ns: 1_700_000_000_000_000_000,
            first_recorded_error: Some(runtime_err.clone()),
            event_id: 0xDEAD_BEEF_2026_0008,
            xid: 1,
            app_type: String::from("jax_megascale"),
            runtime_error_ids: vec![0xEE08_0000_0001],
        };

        (runtime_err, digest)
    }
}

/// Hardware status announcement for a single inter-host or intra-host optical ICI `SerDes` port exchanged across [`DistributedCoordinator`] at pod startup
///
/// (`IciPortHardwareStatus`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IciPortHardwareStatus {
    /// 3D torus coordinates of the local reporting chip.
    pub local_coord: ChipCoordinates,
    /// Physical ICI directional port (`0..=5` = `+X, -X, +Y, -Y, +Z, -Z`).
    pub port_id: IciPortId,
    /// Global chip ID discovered at the remote end of the optical fiber.
    pub peer_global_chip_id: u32,
    /// Optical PCS/PMA `SerDes` lock bitmask (`PCS_ALIGNED | LANE_DESKEWED | CREDIT_READY`).
    pub pcs_lock_flags: OpticalPcsLockFlags,
    /// Live BAR0 ICI link-health status bitmask (`IciLinkHealthFlags`).
    pub health_flags: IciLinkHealthFlags,
    /// Negotiated optical `SerDes` lane line rate (`200`, `400`, or `800 Gbps`).
    pub lane_rate: SerdesLaneRateGbps,
    /// Sampled correctable FEC symbol error count.
    pub fec_symbol_errors: u64,
    /// Sampled virtual-channel credit stall cycle count.
    pub credit_stall_cycles: u64,
}

impl IciPortHardwareStatus {
    /// Fixed binary wire record width in bytes (`52`).
    pub const WIRE_BYTES: usize = 52;

    /// Serializes this [`IciPortHardwareStatus`] into a deterministic 52-byte little-endian record.
    #[must_use]
    pub fn encode_bytes(&self) -> [u8; Self::WIRE_BYTES] {
        let mut out = [0_u8; Self::WIRE_BYTES];
        out[0..4].copy_from_slice(&self.local_coord.x.to_le_bytes());
        out[4..8].copy_from_slice(&self.local_coord.y.to_le_bytes());
        out[8..12].copy_from_slice(&self.local_coord.z.to_le_bytes());
        out[12] = self.port_id.as_u8();
        out[14..16].copy_from_slice(&self.lane_rate.as_gbps().to_le_bytes());
        out[16..20].copy_from_slice(&self.peer_global_chip_id.to_le_bytes());
        out[20..28].copy_from_slice(&self.pcs_lock_flags.bits().to_le_bytes());
        out[28..36].copy_from_slice(&self.health_flags.bits().to_le_bytes());
        out[36..44].copy_from_slice(&self.fec_symbol_errors.to_le_bytes());
        out[44..52].copy_from_slice(&self.credit_stall_cycles.to_le_bytes());
        out
    }

    /// Deserializes a 52-byte little-endian wire record back into [`IciPortHardwareStatus`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw byte slice of length `>= 52`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeserializationFailed`] if `raw.len() < 52` or `lane_rate` is invalid.
    pub fn decode_bytes(raw: &[u8]) -> LibTpuResult<Self> {
        if raw.len() < Self::WIRE_BYTES {
            return Err(LibTpuError::DeserializationFailed {
                reason: format!(
                    "IciPortHardwareStatus wire record too short: {} < {}",
                    raw.len(),
                    Self::WIRE_BYTES
                ),
            });
        }
        let read_u32 = |off: usize| -> u32 {
            raw.get(off..off + 4)
                .and_then(|sl| <[u8; 4]>::try_from(sl).ok())
                .map_or(0, u32::from_le_bytes)
        };
        let read_u64 = |off: usize| -> u64 {
            raw.get(off..off + 8)
                .and_then(|sl| <[u8; 8]>::try_from(sl).ok())
                .map_or(0, u64::from_le_bytes)
        };
        let rate_gbps = raw
            .get(14..16)
            .and_then(|sl| <[u8; 2]>::try_from(sl).ok())
            .map_or(0, u16::from_le_bytes);
        let lane_rate = SerdesLaneRateGbps::from_gbps(rate_gbps)?;
        let port_u8 = raw.get(12).copied().unwrap_or(0);
        Ok(Self {
            local_coord: ChipCoordinates::new(read_u32(0), read_u32(4), read_u32(8)),
            port_id: IciPortId(port_u8),
            peer_global_chip_id: read_u32(16),
            pcs_lock_flags: OpticalPcsLockFlags::from_bits_retain(read_u64(20)),
            health_flags: IciLinkHealthFlags::from_bits_retain(read_u64(28)),
            lane_rate,
            fec_symbol_errors: read_u64(36),
            credit_stall_cycles: read_u64(44),
        })
    }

    /// Returns `true` when optical PCS alignment, lane deskew, credit ring, and link health are all nominal.
    ///
    /// # Arguments
    ///
    /// * `fec_warn_threshold` - Maximum tolerated correctable FEC symbol error count before degrading.
    #[must_use]
    pub fn is_optical_link_healthy(&self, fec_warn_threshold: u64) -> bool {
        let req_pcs = OpticalPcsLockFlags::PCS_ALIGNED
            | OpticalPcsLockFlags::LANE_DESKEWED
            | OpticalPcsLockFlags::CREDIT_READY;
        let req_health = IciLinkHealthFlags::PCS_ALIGN_LOCKED
            | IciLinkHealthFlags::FEC_SYNCED
            | IciLinkHealthFlags::LLR_CREDITS_READY;
        self.pcs_lock_flags.contains(req_pcs)
            && !self
                .pcs_lock_flags
                .contains(OpticalPcsLockFlags::LINK_FAULT)
            && self.health_flags.contains(req_health)
            && !self.health_flags.intersects(
                IciLinkHealthFlags::FEC_SYMBOL_WARN
                    | IciLinkHealthFlags::UNCORRECTABLE_CRC_FAULT
                    | IciLinkHealthFlags::CREDIT_STALL_FAULT,
            )
            && self.fec_symbol_errors < fec_warn_threshold
            && self.credit_stall_cycles == 0
    }
}

/// Multi-host pod collective operation kind supported by [`HybridOpticalIciPodRuntime`] (`MultiHostPodCollectiveOp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultiHostPodCollectiveOp {
    /// Global torus `AllReduce` (`Sum`, `Max`, `Min`, `Product`).
    AllReduce,
    /// Global torus `ReduceScatter` (`1 / N_global` shard per chip).
    ReduceScatter,
    /// Global torus `AllGather` (concatenates all chip shards across the pod).
    AllGather,
    /// Global torus `AllToAll` (all-to-all transpose across all pod chips).
    AllToAll,
    /// Variable-length `MoE` / uneven token-dispatch `RaggedAllToAll` across all pod chips.
    RaggedAllToAll,
}

/// Active transport path selected by [`HybridOpticalIciPodRuntime`] (`MultiHostTransportSelection`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultiHostTransportSelection {
    /// Primary hardware optical ICI `SerDes` RDMA torus rings (`OpticalIciRdmaPrimary`).
    OpticalIciRdmaPrimary,
    /// Optical ICI `SerDes` RDMA ring preserved via live `DeadlockFreeIciRouter` BFS fault-bypass rerouting.
    OpticalIciBfsRerouted {
        /// Number of degraded optical links bypassed on the torus fabric.
        rerouted_links: usize,
    },
    /// Seamless fallback to pooled multi-socket TCP `MegaScaleMultiSocketTransport` after optical link degradation.
    MegaScaleDcnFallback {
        /// Number of degraded optical links rerouted via `DeadlockFreeIciRouter` BFS bypass.
        rerouted_links: usize,
    },
}

/// Execution & diagnostic report returned by [`HybridOpticalIciPodRuntime::execute_hybrid_pod_collective`].
#[derive(Debug, Clone)]
pub struct HybridOpticalIciPodReport {
    /// Per-host `[num_hosts][chips_per_host]` output byte buffers.
    pub outputs: Vec<Vec<Vec<u8>>>,
    /// Selected transport (`OpticalIciRdmaPrimary` vs. `MegaScaleDcnFallback`).
    pub transport_selected: MultiHostTransportSelection,
    /// Number of per-chip `DeepseaRoutingTableProto` routing tables programmed.
    pub routing_tables_programmed: usize,
    /// Value committed to `BAR0_CSR_ICI_ROUTING_TABLE_CTRL` (`0x0000_9020`).
    pub bar0_routing_ctrl_csr: u64,
    /// Total 64-bit `IciSwitchCsrWord` entries staged for `BAR2_ICI_SWITCH_UNICAST_TABLE_OFFSET` (`0x0009_0000`).
    pub bar2_unicast_csr_words: usize,
    /// `Stepwatch` `AllCoreStateSummariesProto` stall summary emitted when optical links degraded.
    pub stall_summary: Option<AllCoreStateSummariesProto>,
    /// `MegascaleErrorDigestEvent` (`DeviceDebugEventProto`) emitted when optical links degraded.
    pub error_digest_event: Option<DeviceDebugEventProto>,
}
