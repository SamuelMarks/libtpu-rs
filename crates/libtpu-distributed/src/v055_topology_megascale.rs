//! `libtpu==0.0.55` Superpod `TopologyShape` (`Toroidal` & `Hierarchical`), `TpuGenerationProto`,
//! and `MegaScale` (`RETRYABLE_ERROR`, `LOCAL_NETWORK_FAILURE`, `DeviceToHost` subshards,
//! `num_endpoint_groups`) extensions (`Phase 4` §7.3).

use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::{
    MegaScaleActionGraphProto, MegaScaleRuntimeErrorProto, SuperpodTopologyShapeProto,
    TpuGenerationEnumProtoExt as _, TpuGenerationProto, mega_scale_action,
    mega_scale_runtime_error, superpod_topology_shape as topology_shape,
};
use crate::types::{ChipCoordinates, TpuGeneration};

use super::{DistributedCoordinator, TorusIciRouter};

/// Summary of `0.0.55` `MegaScaleAction::DeviceToHost` subshard slices and `num_endpoint_groups`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MegaScaleV055GraphSubshardSummary {
    /// Effective endpoint group count (`MegaScaleActionGraph.num_endpoint_groups`, `>= 1`).
    pub endpoint_groups: usize,
    /// Total bytes across `DeviceToHost.d2d_subshards` (`tag 6`).
    pub d2d_subshard_bytes: usize,
    /// Total bytes across `DeviceToHost.send_prepare_subshards` (`tag 8`).
    pub send_prepare_subshard_bytes: usize,
    /// Total bytes across `DeviceToHost.host_subshards` (`tag 9`).
    pub host_subshard_bytes: usize,
    /// Count of `DeviceToHost` actions setting `skip_sync_flag_bump == true` (`tag 7`).
    pub skipped_sync_flag_bumps: usize,
}

/// Extracts and validates `0.0.55` `DeviceToHost` subshards (`tags 6..9`) and `num_endpoint_groups` (`tag 15`)
/// across a [`MegaScaleActionGraphProto`].
///
/// # Arguments
///
/// * `graph` - Compiled [`MegaScaleActionGraphProto`].
/// * `payload` - Source device tensor byte slice being staged to host/DCN.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `graph.num_endpoint_groups < 0` or any subshard
/// specifies a negative offset/size.
pub fn evaluate_megascale_v055_d2h_subshards(
    graph: &MegaScaleActionGraphProto,
    payload: &[u8],
) -> LibTpuResult<(Vec<u8>, MegaScaleV055GraphSubshardSummary)> {
    if graph.num_endpoint_groups < 0 {
        return Err(LibTpuError::InvalidArgument {
            parameter: "num_endpoint_groups",
            reason: format!(
                "MegaScaleActionGraph.num_endpoint_groups cannot be negative, got {}",
                graph.num_endpoint_groups
            ),
        });
    }
    let endpoint_groups = usize::try_from(graph.num_endpoint_groups)
        .unwrap_or(1)
        .max(1);
    let mut d2d_bytes = 0_usize;
    let mut send_prep_bytes = 0_usize;
    let mut host_bytes = 0_usize;
    let mut skipped_bumps = 0_usize;
    let mut gathered_host = Vec::new();

    let sum_slices = |slices: &[mega_scale_action::Slice],
                      collect: Option<&mut Vec<u8>>|
     -> LibTpuResult<usize> {
        let mut total = 0_usize;
        let mut out_opt = collect;
        for sl in slices {
            let off = usize::try_from(sl.offset).map_err(|_| LibTpuError::InvalidArgument {
                parameter: "DeviceToHost.subshard.offset",
                reason: format!("negative DeviceToHost subshard offset {}", sl.offset),
            })?;
            let sz = usize::try_from(sl.size).map_err(|_| LibTpuError::InvalidArgument {
                parameter: "DeviceToHost.subshard.size",
                reason: format!("negative DeviceToHost subshard size {}", sl.size),
            })?;
            let clamped_off = off.min(payload.len());
            let clamped_end = clamped_off.saturating_add(sz).min(payload.len());
            let chunk = payload.get(clamped_off..clamped_end).unwrap_or(&[]);
            total = total.saturating_add(chunk.len());
            if let Some(ref mut dst) = out_opt {
                dst.extend_from_slice(chunk);
            }
        }
        Ok(total)
    };

    for node in &graph.actions {
        if let Some(mega_scale_action::Action::DeviceToHost(d2h)) = &node.action {
            if d2h.skip_sync_flag_bump {
                skipped_bumps = skipped_bumps.saturating_add(1);
            }
            d2d_bytes = d2d_bytes.saturating_add(sum_slices(&d2h.d2d_subshards, None)?);
            send_prep_bytes =
                send_prep_bytes.saturating_add(sum_slices(&d2h.send_prepare_subshards, None)?);
            host_bytes = host_bytes
                .saturating_add(sum_slices(&d2h.host_subshards, Some(&mut gathered_host))?);
        }
    }

    let effective_payload = if gathered_host.is_empty() {
        payload.to_vec()
    } else {
        gathered_host
    };
    Ok((
        effective_payload,
        MegaScaleV055GraphSubshardSummary {
            endpoint_groups,
            d2d_subshard_bytes: d2d_bytes,
            send_prepare_subshard_bytes: send_prep_bytes,
            host_subshard_bytes: host_bytes,
            skipped_sync_flag_bumps: skipped_bumps,
        },
    ))
}

impl TorusIciRouter {
    /// Exports this [`TorusIciRouter`] and `generation` into a `0.0.55`
    /// `(SuperpodTopologyShapeProto, TpuGenerationProto)` pair.
    ///
    /// Emits `topology_shape::Shape::Toroidal` (including `twisted_torus_shape = 1` when `z > x`
    /// and `wrap_around_enabled`) for 2D/3D torus meshes, or `topology_shape::Shape::Hierarchical`
    /// when `hierarchical_groups > 0` (e.g., `Ironwood` `v7x` optical pod groups).
    ///
    /// # Arguments
    ///
    /// * `generation` - Hardware [`TpuGeneration`] converted to `0.0.55` [`TpuGenerationProto`].
    /// * `hierarchical_groups` - If `> 0`, emits `TopologyShape::Hierarchical` with `num_groups`; otherwise `Toroidal`.
    #[must_use]
    pub fn to_superpod_topology_shape_proto(
        &self,
        generation: TpuGeneration,
        hierarchical_groups: i64,
    ) -> (SuperpodTopologyShapeProto, TpuGenerationProto) {
        let gen_proto = TpuGenerationProto::from_tpu_generation(generation);
        let nx = i64::from(self.mesh_bounds.x.max(1));
        let ny = i64::from(self.mesh_bounds.y.max(1));
        let nz = i64::from(self.mesh_bounds.z.max(1));
        let shape = if hierarchical_groups > 0 {
            let total_chips = nx.saturating_mul(ny).saturating_mul(nz);
            let boards = (total_chips / 4).max(1);
            topology_shape::Shape::Hierarchical(topology_shape::Hierarchical {
                num_chips: total_chips,
                num_boards: boards,
                num_groups: hierarchical_groups,
            })
        } else {
            let twist = i32::from(self.wrap_around_enabled && nz > nx && nx >= 4);
            topology_shape::Shape::Toroidal(topology_shape::Toroidal {
                x_dimension: nx,
                y_dimension: ny,
                z_dimension: nz,
                x_wrapping: self.wrap_around_enabled && nx >= 4,
                y_wrapping: self.wrap_around_enabled && ny >= 4,
                z_wrapping: self.wrap_around_enabled && nz >= 4,
                twisted_torus_shape: twist,
            })
        };
        (SuperpodTopologyShapeProto { shape: Some(shape) }, gen_proto)
    }

    /// Reconstructs a [`TorusIciRouter`] and optional [`TpuGeneration`] from a `0.0.55`
    /// [`SuperpodTopologyShapeProto`] and [`TpuGenerationProto`].
    ///
    /// # Arguments
    ///
    /// * `topo_shape` - Decoded `superpod.routing.proto.TopologyShape`.
    /// * `gen_proto` - `0.0.55` `tpu.TpuGenerationProto` enum discriminant.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `topo_shape.shape` is `None` or has non-positive dimensions.
    pub fn from_superpod_topology_shape_proto(
        topo_shape: &SuperpodTopologyShapeProto,
        gen_proto: TpuGenerationProto,
    ) -> LibTpuResult<(Self, Option<TpuGeneration>)> {
        let generation = gen_proto.to_tpu_generation().ok();
        match &topo_shape.shape {
            Some(topology_shape::Shape::Toroidal(tor)) => {
                let x = u32::try_from(tor.x_dimension)
                    .ok()
                    .filter(|&v| v > 0)
                    .ok_or_else(|| LibTpuError::InvalidArgument {
                        parameter: "TopologyShape.Toroidal.x_dimension",
                        reason: format!("x_dimension must be > 0, got {}", tor.x_dimension),
                    })?;
                let y = u32::try_from(tor.y_dimension)
                    .ok()
                    .filter(|&v| v > 0)
                    .ok_or_else(|| LibTpuError::InvalidArgument {
                        parameter: "TopologyShape.Toroidal.y_dimension",
                        reason: format!("y_dimension must be > 0, got {}", tor.y_dimension),
                    })?;
                let z = u32::try_from(tor.z_dimension.max(1)).unwrap_or(1);
                let wrap = tor.x_wrapping
                    || tor.y_wrapping
                    || tor.z_wrapping
                    || tor.twisted_torus_shape != 0;
                Ok((Self::new(ChipCoordinates::new(x, y, z), wrap), generation))
            }
            Some(topology_shape::Shape::Hierarchical(hier)) => {
                let chips = u32::try_from(hier.num_chips)
                    .ok()
                    .filter(|&v| v > 0)
                    .ok_or_else(|| LibTpuError::InvalidArgument {
                        parameter: "TopologyShape.Hierarchical.num_chips",
                        reason: format!("num_chips must be > 0, got {}", hier.num_chips),
                    })?;
                let groups = u32::try_from(hier.num_groups.max(1)).unwrap_or(1);
                let per_group = (chips / groups).max(1);
                Ok((
                    Self::new(ChipCoordinates::new(per_group, groups, 1), true),
                    generation,
                ))
            }
            None => Err(LibTpuError::InvalidArgument {
                parameter: "TopologyShape.shape",
                reason: String::from("SuperpodTopologyShapeProto.shape cannot be empty"),
            }),
        }
    }
}

impl DistributedCoordinator {
    /// Records a `0.0.55` classified [`MegaScaleRuntimeErrorProto`] supporting
    /// `ErrorType::RETRYABLE_ERROR` (`4`) and `UnrecoverableErrorType::LOCAL_NETWORK_FAILURE` (`3`).
    ///
    /// # Arguments
    ///
    /// * `slice_id` - Reporting slice index.
    /// * `task_id` - Reporting worker task index.
    /// * `is_retryable` - If `true`, sets `RETRYABLE_ERROR` (`4`); otherwise `UNRECOVERABLE_ERROR` (`2`).
    /// * `is_local_network_failure` - If `true`, sets `LOCAL_NETWORK_FAILURE` (`3`); otherwise `HOST_TO_DEVICE_ERROR` (`1`).
    /// * `error_message` - Diagnostic fault message.
    #[must_use]
    pub fn report_v055_megascale_error(
        &self,
        slice_id: i32,
        task_id: i32,
        is_retryable: bool,
        is_local_network_failure: bool,
        error_message: &str,
    ) -> MegaScaleRuntimeErrorProto {
        let error_type = if is_retryable {
            mega_scale_runtime_error::ErrorType::RetryableError as i32
        } else {
            mega_scale_runtime_error::ErrorType::UnrecoverableError as i32
        };
        let unrecoverable_type = if is_retryable {
            mega_scale_runtime_error::UnrecoverableErrorType::UnrecoverableErrorUnclassified as i32
        } else if is_local_network_failure {
            mega_scale_runtime_error::UnrecoverableErrorType::LocalNetworkFailure as i32
        } else {
            mega_scale_runtime_error::UnrecoverableErrorType::HostToDeviceError as i32
        };
        let err = MegaScaleRuntimeErrorProto {
            error_type,
            unrecoverable_error_type: unrecoverable_type,
            hang_error_type: 0,
            error_message: String::from(error_message),
            estimated_start_time_ms: 0,
            triggering_launch_id: slice_id,
            hostname: format!("tpu-slice{slice_id}-worker{task_id}"),
            user: String::new(),
            job_name: String::from("megascale_worker"),
            task_id,
            task_uid: i64::from(task_id),
            runtime_state: None,
            event_id: u64::try_from(task_id.max(0)).unwrap_or(0),
            runtime_error_id: if is_retryable { 4 } else { 3 },
        };
        self.put_key_value(
            &format!("errors/v055/{slice_id}/{task_id}"),
            error_message.as_bytes().to_vec(),
        );
        err
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for `0.0.55` `SuperpodTopologyShapeProto`, `TpuGenerationProto`, and `MegaScale` extensions.

    use super::*;
    use crate::proto::MegaScaleActionProto;

    /// Verifies `Toroidal` (with twisted torus) and `Hierarchical` `TopologyShape` roundtrips and error branches.
    #[test]
    fn test_superpod_topology_shape_and_tpu_generation_proto_roundtrips() -> LibTpuResult<()> {
        let router_3d = TorusIciRouter::new(ChipCoordinates::new(4, 4, 8), true);
        let (tor_shape, gen_pb) = router_3d.to_superpod_topology_shape_proto(TpuGeneration::V5p, 0);
        assert_eq!(gen_pb, TpuGenerationProto::TpuGenerationV5p);
        let (dec_router, dec_gen) =
            TorusIciRouter::from_superpod_topology_shape_proto(&tor_shape, gen_pb)?;
        assert_eq!(dec_router.mesh_bounds, ChipCoordinates::new(4, 4, 8));
        assert!(dec_router.wrap_around_enabled);
        assert_eq!(dec_gen, Some(TpuGeneration::V5p));

        let router_2d = TorusIciRouter::new(ChipCoordinates::new(2, 2, 1), false);
        let (tor_2d, _) = router_2d.to_superpod_topology_shape_proto(TpuGeneration::V6e, 0);
        let (dec_flat, trillium_gen) = TorusIciRouter::from_superpod_topology_shape_proto(
            &tor_2d,
            TpuGenerationProto::TpuGenerationV6e,
        )?;
        assert!(!dec_flat.wrap_around_enabled);
        assert_eq!(trillium_gen, Some(TpuGeneration::V6e));

        let (hier_shape, ironwood_pb) =
            router_3d.to_superpod_topology_shape_proto(TpuGeneration::V7x, 4);
        let (dec_hier, ironwood_gen) =
            TorusIciRouter::from_superpod_topology_shape_proto(&hier_shape, ironwood_pb)?;
        assert_eq!(dec_hier.mesh_bounds.y, 4);
        assert_eq!(ironwood_gen, Some(TpuGeneration::V7x));

        // Cover narrow `nx < 4` with `nz > nx`, wrapped 2D `nz <= nx`, and isolated `y_wrapping`
        let wrapped_2d = TorusIciRouter::new(ChipCoordinates::new(4, 4, 1), true);
        let (wrapped_2d_shape, _) =
            wrapped_2d.to_superpod_topology_shape_proto(TpuGeneration::V6e, 0);
        let (dec_wrapped_2d, _) = TorusIciRouter::from_superpod_topology_shape_proto(
            &wrapped_2d_shape,
            TpuGenerationProto::TpuGenerationV6e,
        )?;
        assert!(dec_wrapped_2d.wrap_around_enabled);
        let narrow_z = TorusIciRouter::new(ChipCoordinates::new(2, 2, 4), true);
        let (narrow_shape, _) = narrow_z.to_superpod_topology_shape_proto(TpuGeneration::V4, 0);
        let (dec_narrow, _) = TorusIciRouter::from_superpod_topology_shape_proto(
            &narrow_shape,
            TpuGenerationProto::TpuGenerationV4,
        )?;
        assert!(dec_narrow.wrap_around_enabled);
        let (dec_y_wrap, _) = TorusIciRouter::from_superpod_topology_shape_proto(
            &SuperpodTopologyShapeProto {
                shape: Some(topology_shape::Shape::Toroidal(topology_shape::Toroidal {
                    x_dimension: 2,
                    y_dimension: 4,
                    z_dimension: 1,
                    y_wrapping: true,
                    ..topology_shape::Toroidal::default()
                })),
            },
            TpuGenerationProto::TpuGenerationV5e,
        )?;
        assert!(dec_y_wrap.wrap_around_enabled);

        // Negative branches
        assert!(
            TorusIciRouter::from_superpod_topology_shape_proto(
                &SuperpodTopologyShapeProto { shape: None },
                TpuGenerationProto::TpuGenerationInvalid
            )
            .is_err()
        );
        assert!(
            TorusIciRouter::from_superpod_topology_shape_proto(
                &SuperpodTopologyShapeProto {
                    shape: Some(topology_shape::Shape::Toroidal(topology_shape::Toroidal {
                        x_dimension: 0,
                        y_dimension: 2,
                        ..topology_shape::Toroidal::default()
                    })),
                },
                TpuGenerationProto::TpuGenerationV4,
            )
            .is_err()
        );
        assert!(
            TorusIciRouter::from_superpod_topology_shape_proto(
                &SuperpodTopologyShapeProto {
                    shape: Some(topology_shape::Shape::Toroidal(topology_shape::Toroidal {
                        x_dimension: 2,
                        y_dimension: 0,
                        ..topology_shape::Toroidal::default()
                    })),
                },
                TpuGenerationProto::TpuGenerationV4,
            )
            .is_err()
        );
        assert!(
            TorusIciRouter::from_superpod_topology_shape_proto(
                &SuperpodTopologyShapeProto {
                    shape: Some(topology_shape::Shape::Hierarchical(
                        topology_shape::Hierarchical {
                            num_chips: 0,
                            num_boards: 1,
                            num_groups: 1,
                        }
                    )),
                },
                TpuGenerationProto::TpuGenerationV7x,
            )
            .is_err()
        );
        Ok(())
    }

    /// Verifies `0.0.55` `RETRYABLE_ERROR`, `LOCAL_NETWORK_FAILURE`, `DeviceToHost` subshards, and `num_endpoint_groups`.
    #[test]
    fn test_megascale_v055_errors_and_d2h_subshards() -> LibTpuResult<()> {
        let coord = DistributedCoordinator::new();
        let retry_err =
            coord.report_v055_megascale_error(0, 1, true, false, "transient RDMA congestion");
        assert_eq!(retry_err.error_type, 4); // RETRYABLE_ERROR
        assert_eq!(retry_err.unrecoverable_error_type, 0);

        let net_err = coord.report_v055_megascale_error(1, 2, false, true, "ToR link flap");
        assert_eq!(net_err.error_type, 2); // UNRECOVERABLE_ERROR
        assert_eq!(net_err.unrecoverable_error_type, 3); // LOCAL_NETWORK_FAILURE

        let h2d_err =
            coord.report_v055_megascale_error(1, 3, false, false, "PCIe completion timeout");
        assert_eq!(h2d_err.unrecoverable_error_type, 1);

        let payload = b"0123456789ABCDEF";
        let graph = MegaScaleActionGraphProto {
            id: String::from("v055_d2h"),
            num_endpoint_groups: 4,
            actions: vec![
                MegaScaleActionProto::default(),
                MegaScaleActionProto {
                    index: 0,
                    action: Some(mega_scale_action::Action::DeviceToHost(
                        mega_scale_action::DeviceToHost {
                            done_key: String::from("d2h_done"),
                            device_id: 0,
                            skip_sync_flag_bump: true,
                            d2d_subshards: vec![mega_scale_action::Slice { offset: 0, size: 4 }],
                            send_prepare_subshards: vec![mega_scale_action::Slice {
                                offset: 4,
                                size: 4,
                            }],
                            host_subshards: vec![mega_scale_action::Slice { offset: 8, size: 8 }],
                            ..mega_scale_action::DeviceToHost::default()
                        },
                    )),
                    ..MegaScaleActionProto::default()
                },
                MegaScaleActionProto {
                    index: 1,
                    action: Some(mega_scale_action::Action::DeviceToHost(
                        mega_scale_action::DeviceToHost {
                            skip_sync_flag_bump: false,
                            ..mega_scale_action::DeviceToHost::default()
                        },
                    )),
                    ..MegaScaleActionProto::default()
                },
            ],
            ..MegaScaleActionGraphProto::default()
        };
        let (host_out, summary) = evaluate_megascale_v055_d2h_subshards(&graph, payload)?;
        assert_eq!(host_out, b"89ABCDEF");
        assert_eq!(summary.endpoint_groups, 4);
        assert_eq!(summary.d2d_subshard_bytes, 4);
        assert_eq!(summary.send_prepare_subshard_bytes, 4);
        assert_eq!(summary.host_subshard_bytes, 8);
        assert_eq!(summary.skipped_sync_flag_bumps, 1);

        // Fallback when `host_subshards` is empty + error branches
        let empty_graph = MegaScaleActionGraphProto::default();
        let (passthrough, s2) = evaluate_megascale_v055_d2h_subshards(&empty_graph, payload)?;
        assert_eq!(passthrough, payload);
        assert_eq!(s2.endpoint_groups, 1);

        let neg_groups = MegaScaleActionGraphProto {
            num_endpoint_groups: -1,
            ..MegaScaleActionGraphProto::default()
        };
        assert!(evaluate_megascale_v055_d2h_subshards(&neg_groups, payload).is_err());

        let neg_off = MegaScaleActionGraphProto {
            actions: vec![MegaScaleActionProto {
                action: Some(mega_scale_action::Action::DeviceToHost(
                    mega_scale_action::DeviceToHost {
                        d2d_subshards: vec![mega_scale_action::Slice {
                            offset: -1,
                            size: 4,
                        }],
                        ..mega_scale_action::DeviceToHost::default()
                    },
                )),
                ..MegaScaleActionProto::default()
            }],
            ..MegaScaleActionGraphProto::default()
        };
        assert!(evaluate_megascale_v055_d2h_subshards(&neg_off, payload).is_err());

        let neg_sz = MegaScaleActionGraphProto {
            actions: vec![MegaScaleActionProto {
                action: Some(mega_scale_action::Action::DeviceToHost(
                    mega_scale_action::DeviceToHost {
                        host_subshards: vec![mega_scale_action::Slice {
                            offset: 0,
                            size: -4,
                        }],
                        ..mega_scale_action::DeviceToHost::default()
                    },
                )),
                ..MegaScaleActionProto::default()
            }],
            ..MegaScaleActionGraphProto::default()
        };
        assert!(evaluate_megascale_v055_d2h_subshards(&neg_sz, payload).is_err());

        let neg_prep = MegaScaleActionGraphProto {
            actions: vec![MegaScaleActionProto {
                action: Some(mega_scale_action::Action::DeviceToHost(
                    mega_scale_action::DeviceToHost {
                        send_prepare_subshards: vec![mega_scale_action::Slice {
                            offset: -1,
                            size: 4,
                        }],
                        ..mega_scale_action::DeviceToHost::default()
                    },
                )),
                ..MegaScaleActionProto::default()
            }],
            ..MegaScaleActionGraphProto::default()
        };
        assert!(evaluate_megascale_v055_d2h_subshards(&neg_prep, payload).is_err());
        Ok(())
    }
}
