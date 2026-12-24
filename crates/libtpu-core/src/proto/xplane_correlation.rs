//! Hardware BAR0 PMU & IEEE-1588 PTP/OCS multi-slice `XSpace` timeline correlation.

use crate::error::LibTpuResult;
#[cfg(test)]
use libtpu_proto::ProtoSchemaMessage as _;
#[allow(clippy::wildcard_imports, unused_imports)]
use libtpu_proto::xplane::*;

/// Ensures `/sparsecore:SC:0..3` planes exist in `xspace` with calibrated PLL frequency metadata.
///
/// # Arguments
///
/// * `xspace` - Mutable [`XSpaceProto`] receiving any missing `/sparsecore:SC:0..3` planes.
/// * `calibration` - BAR0 [`crate::hal::PmuRingCalibrationSnapshot`] providing monotonic & PLL anchors.
/// * `step_id` - Monotonic `Stepwatch` training step identifier.
/// * `duration_ps` - Calibrated step duration in picoseconds.
fn ensure_sparsecore_planes(
    xspace: &mut XSpaceProto,
    calibration: &crate::hal::PmuRingCalibrationSnapshot,
    step_id: u64,
    duration_ps: i64,
) {
    let mut next_plane_id = xspace
        .planes
        .iter()
        .map(|p| p.id)
        .max()
        .unwrap_or(0)
        .saturating_add(1);
    for sc_idx in 0_u8..4_u8 {
        let sc_plane_name = format!("/sparsecore:SC:{sc_idx}");
        if !xspace.planes.iter().any(|p| p.name == sc_plane_name) {
            let mut event_metadata = std::collections::BTreeMap::new();
            event_metadata.insert(
                500,
                XEventMetadataProto {
                    id: 500,
                    name: format!("stepwatch_step_{step_id}"),
                    metadata: Vec::new(),
                    display_name: format!("Stepwatch Step {step_id}"),
                    stats: Vec::new(),
                    child_id: Vec::new(),
                },
            );
            let mut stat_metadata = std::collections::BTreeMap::new();
            stat_metadata.insert(
                501,
                XStatMetadataProto {
                    id: 501,
                    name: String::from("pmu_pll_frequency_khz"),
                    description: String::from("Calibrated BAR0 PLL frequency in kHz"),
                },
            );
            xspace.planes.push(XPlaneProto {
                id: next_plane_id,
                name: sc_plane_name.clone(),
                lines: vec![XLineProto {
                    id: i64::from(sc_idx),
                    display_id: i64::from(sc_idx),
                    name: sc_plane_name,
                    display_name: format!("SparseCore Subcore {sc_idx}"),
                    timestamp_ns: i64::try_from(calibration.host_monotonic_anchor_ns)
                        .unwrap_or(i64::MAX),
                    duration_ps,
                    events: Vec::new(),
                }],
                event_metadata,
                stat_metadata,
                stats: vec![XStatProto {
                    metadata_id: 501,
                    value: Some(x_stat::Value::Uint64Value(u64::from(
                        calibration.pll_frequency_khz.0,
                    ))),
                }],
            });
            next_plane_id = next_plane_id.saturating_add(1);
        }
    }
}

/// Correlates multi-slice TPU, `SparseCore`, and ICI timelines with `Stepwatch` and `MegaScale`.
///
/// Synchronizes `/device:TPU:0..N`, `/sparsecore:SC:0..3`, and `/ici:Router` [`XPlaneProto`]
/// timelines inside `xspace` with `Stepwatch` step markers and an optional
/// `MegascaleErrorDigestEvent` using a calibrated BAR0 [`crate::hal::PmuRingCalibrationSnapshot`].
///
/// # Arguments
///
/// * `xspace` - Mutable [`XSpaceProto`] receiving calibrated `/sparsecore:SC:0..3` planes and step markers.
/// * `calibration` - BAR0 [`crate::hal::PmuRingCalibrationSnapshot`] providing rational picosecond anchors.
/// * `step_id` - Monotonic `Stepwatch` training step identifier.
/// * `step_start_cycle` - BAR0 cycle counter at `Stepwatch` step entry.
/// * `step_duration_cycles` - BAR0 cycle duration of the step.
/// * `megascale_digest_cause` - Optional `MegascaleErrorDigestEvent` `potential_cause` annotation.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError::PmuSiliconRingCalibrationError`] if rational picosecond
/// conversion overflows or `calibration` has a zero denominator.
pub fn correlate_xspace_timelines_with_stepwatch_and_megascale(
    xspace: &mut XSpaceProto,
    calibration: &crate::hal::PmuRingCalibrationSnapshot,
    step_id: u64,
    step_start_cycle: crate::types::PmuCycleCount,
    step_duration_cycles: crate::types::PmuCycleCount,
    megascale_digest_cause: Option<&str>,
) -> LibTpuResult<()> {
    let offset_ps = calibration.calibrated_event_offset_ps(step_start_cycle)?;
    let duration_ps_u64 = calibration.checked_cycles_to_picoseconds(step_duration_cycles)?;
    let duration_ps = i64::try_from(duration_ps_u64).unwrap_or(i64::MAX);
    ensure_sparsecore_planes(xspace, calibration, step_id, duration_ps);

    for plane in &mut xspace.planes {
        let is_correlated_target = plane.name.starts_with("/device:TPU:")
            || plane.name.starts_with("/sparsecore:SC:")
            || plane.name == "/ici:Router";
        if !is_correlated_target {
            continue;
        }
        plane
            .event_metadata
            .entry(500)
            .or_insert_with(|| XEventMetadataProto {
                id: 500,
                name: format!("stepwatch_step_{step_id}"),
                metadata: Vec::new(),
                display_name: format!("Stepwatch Step {step_id}"),
                stats: Vec::new(),
                child_id: Vec::new(),
            });
        plane
            .stat_metadata
            .entry(502)
            .or_insert_with(|| XStatMetadataProto {
                id: 502,
                name: String::from("megascale_error_cause"),
                description: String::from("Correlated MegascaleErrorDigestEvent potential_cause"),
            });
        let mut ev_stats = Vec::new();
        if let Some(cause) = megascale_digest_cause {
            ev_stats.push(XStatProto {
                metadata_id: 502,
                value: Some(x_stat::Value::StrValue(String::from(cause))),
            });
        }
        if let Some(first_line) = plane.lines.first_mut() {
            first_line.events.push(XEventProto {
                metadata_id: 500,
                duration_ps,
                stats: ev_stats,
                data: Some(x_event::Data::OffsetPs(offset_ps)),
            });
            first_line.duration_ps = first_line.duration_ps.max(duration_ps);
        }
    }
    Ok(())
}

/// Aligns multi-slice `/device:TPU:0..N`, `/sparsecore:SC:0..3`, and `/ici:Router` timelines.
///
/// Adjusts [`XEventProto`] `offset_ps` across worker hosts via
/// [`crate::runtime_state::PtpOcsClockCorrelationPort`] within `skew_budget`, attaching
/// `Stepwatch`, `MegascaleErrorDigestEvent`, `ptp_clock_offset_ns`, and `ocs_sync_epoch` metadata.
///
/// # Arguments
///
/// * `xspace` - Mutable [`XSpaceProto`] to align in place.
/// * `calibration` - BAR0 [`crate::hal::PmuRingCalibrationSnapshot`] providing PLL rational ratios.
/// * `ptp_port` - [`crate::runtime_state::PtpOcsClockCorrelationPort`] implementation.
/// * `slice_id` - Multi-host pod slice ordinal.
/// * `host_id` - Worker host ordinal within `slice_id`.
/// * `skew_budget` - Maximum tolerated cross-host skew ([`crate::types::PtpMaxSkewBudgetNs`]).
/// * `step_id` - Monotonic `Stepwatch` training step identifier.
/// * `step_start_cycle` - BAR0 cycle counter at `Stepwatch` step entry.
/// * `step_duration_cycles` - BAR0 cycle duration of the step.
/// * `megascale_digest_cause` - Optional `MegascaleErrorDigestEvent` `potential_cause` annotation.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError::MultiSlicePtpClockSyncError`] if the sampled PTP offset
/// exceeds `skew_budget`, or [`crate::error::LibTpuError::PmuSiliconRingCalibrationError`] on invalid PLL ratios.
#[allow(clippy::too_many_arguments)]
pub fn align_multi_slice_xspace_with_ptp_ocs(
    xspace: &mut XSpaceProto,
    calibration: &crate::hal::PmuRingCalibrationSnapshot,
    ptp_port: &dyn crate::runtime_state::PtpOcsClockCorrelationPort,
    slice_id: u32,
    host_id: u32,
    skew_budget: crate::types::PtpMaxSkewBudgetNs,
    step_id: u64,
    step_start_cycle: crate::types::PmuCycleCount,
    step_duration_cycles: crate::types::PmuCycleCount,
    megascale_digest_cause: Option<&str>,
) -> LibTpuResult<crate::runtime_state::PtpOcsClockCorrelationSample> {
    let sample = ptp_port.sample_ptp_ocs_clock_correlation(slice_id, host_id, skew_budget)?;
    correlate_xspace_timelines_with_stepwatch_and_megascale(
        xspace,
        calibration,
        step_id,
        step_start_cycle,
        step_duration_cycles,
        megascale_digest_cause,
    )?;
    let ptp_offset_ps = sample.ptp_clock_offset_ns.as_i64().saturating_mul(1_000);
    for plane in &mut xspace.planes {
        let is_target = plane.name.starts_with("/device:TPU:")
            || plane.name.starts_with("/sparsecore:SC:")
            || plane.name == "/ici:Router";
        if !is_target {
            continue;
        }
        plane
            .stat_metadata
            .entry(503)
            .or_insert_with(|| XStatMetadataProto {
                id: 503,
                name: String::from("ptp_clock_offset_ns"),
                description: String::from("Signed IEEE-1588 PTP host-to-OCS clock offset in ns"),
            });
        plane
            .stat_metadata
            .entry(504)
            .or_insert_with(|| XStatMetadataProto {
                id: 504,
                name: String::from("ocs_sync_epoch"),
                description: String::from("Optical Circuit Switch global sync beacon epoch"),
            });
        plane.stats.push(XStatProto {
            metadata_id: 503,
            value: Some(x_stat::Value::Int64Value(
                sample.ptp_clock_offset_ns.as_i64(),
            )),
        });
        plane.stats.push(XStatProto {
            metadata_id: 504,
            value: Some(x_stat::Value::Uint64Value(sample.ocs_sync_epoch.as_u64())),
        });
        for line in &mut plane.lines {
            for ev in &mut line.events {
                if let Some(x_event::Data::OffsetPs(ref mut off_ps)) = ev.data {
                    *off_ps = (*off_ps).saturating_add(ptp_offset_ps).max(0);
                }
            }
        }
    }
    Ok(sample)
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::hal::{PmuRingCalibrationPort, SimulatedPmuRingCalibrationPort};
    use crate::types::{DeviceId, PmuCycleCount, TpuGeneration};

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_phase5_correlate_xspace_timelines_with_stepwatch_and_megascale() -> LibTpuResult<()> {
        let port = SimulatedPmuRingCalibrationPort::default();
        let cal = port.calibrate_pmu_ring(DeviceId(0), TpuGeneration::V5p)?;
        let mut xspace = XSpaceProto {
            planes: vec![
                XPlaneProto {
                    id: 1,
                    name: String::from("/device:TPU:0"),
                    lines: vec![XLineProto {
                        id: 0,
                        display_id: 0,
                        name: String::from("TensorCore 0"),
                        display_name: String::from("TensorCore 0"),
                        timestamp_ns: 1_000_000,
                        duration_ps: 0,
                        events: Vec::new(),
                    }],
                    ..XPlaneProto::default()
                },
                XPlaneProto {
                    id: 2,
                    name: String::from("/ici:Router"),
                    lines: vec![XLineProto {
                        id: 0,
                        display_id: 0,
                        name: String::from("ICI Port 0"),
                        display_name: String::from("ICI Port 0"),
                        timestamp_ns: 1_000_000,
                        duration_ps: 0,
                        events: Vec::new(),
                    }],
                    ..XPlaneProto::default()
                },
                XPlaneProto {
                    id: 3,
                    name: String::from("/host:CPU"),
                    lines: Vec::new(),
                    ..XPlaneProto::default()
                },
                XPlaneProto {
                    id: 4,
                    name: String::from("/device:TPU:1"),
                    lines: Vec::new(),
                    ..XPlaneProto::default()
                },
            ],
            errors: Vec::new(),
            warnings: Vec::new(),
            hostnames: Vec::new(),
        };
        correlate_xspace_timelines_with_stepwatch_and_megascale(
            &mut xspace,
            &cal,
            7,
            PmuCycleCount(1_950),
            PmuCycleCount(950_000),
            Some("OPTICAL_ICI_LINK_DEGRADED"),
        )?;
        // Repeat call exercises existing `/sparsecore:SC:0..3` branch + `None` cause branch
        correlate_xspace_timelines_with_stepwatch_and_megascale(
            &mut xspace,
            &cal,
            8,
            PmuCycleCount(2_900),
            PmuCycleCount(950),
            None,
        )?;
        assert!(xspace.planes.iter().any(|p| p.name == "/sparsecore:SC:0"));
        assert!(xspace.planes.iter().any(|p| p.name == "/sparsecore:SC:3"));

        let ptp_ok = crate::runtime_state::DefaultPtpOcsClockCorrelationPort {
            configured_offset_ns: crate::types::PtpClockOffsetNs(-120),
            configured_ocs_epoch: crate::types::OcsGlobalSyncEpoch(42),
            ..crate::runtime_state::DefaultPtpOcsClockCorrelationPort::default()
        };
        let aligned = align_multi_slice_xspace_with_ptp_ocs(
            &mut xspace,
            &cal,
            &ptp_ok,
            0,
            1,
            crate::types::PtpMaxSkewBudgetNs::DEFAULT_POD_BUDGET,
            9,
            PmuCycleCount(4_000),
            PmuCycleCount(1_000),
            Some("OCS_WRAP_LINK_REROUTED"),
        )?;
        assert_eq!(aligned.ocs_sync_epoch.as_u64(), 42);
        // Repeat alignment exercises existing `or_insert_with` entries for `503` and `504`
        let _ = align_multi_slice_xspace_with_ptp_ocs(
            &mut xspace,
            &cal,
            &ptp_ok,
            0,
            1,
            crate::types::PtpMaxSkewBudgetNs::DEFAULT_POD_BUDGET,
            10,
            PmuCycleCount(5_000),
            PmuCycleCount(1_000),
            None,
        )?;
        let ptp_skewed = crate::runtime_state::DefaultPtpOcsClockCorrelationPort {
            configured_offset_ns: crate::types::PtpClockOffsetNs(1_500),
            configured_ocs_epoch: crate::types::OcsGlobalSyncEpoch(42),
            ..crate::runtime_state::DefaultPtpOcsClockCorrelationPort::default()
        };
        assert!(matches!(
            align_multi_slice_xspace_with_ptp_ocs(
                &mut xspace,
                &cal,
                &ptp_skewed,
                0,
                2,
                crate::types::PtpMaxSkewBudgetNs::DEFAULT_POD_BUDGET,
                11,
                PmuCycleCount(6_000),
                PmuCycleCount(1_000),
                None,
            ),
            Err(crate::error::LibTpuError::MultiSlicePtpClockSyncError(_))
        ));

        // Cover `ev.data` non-`OffsetPs` (`None`) false arm in `align_multi_slice_xspace_with_ptp_ocs` (L480/L482).
        if let Some(first_plane) = xspace.planes.first_mut()
            && let Some(first_line) = first_plane.lines.first_mut()
        {
            first_line.events.push(XEventProto {
                metadata_id: 999,
                duration_ps: 10,
                stats: Vec::new(),
                data: None,
            });
        }
        let _ = align_multi_slice_xspace_with_ptp_ocs(
            &mut xspace,
            &cal,
            &ptp_ok,
            0,
            1,
            crate::types::PtpMaxSkewBudgetNs::DEFAULT_POD_BUDGET,
            12,
            PmuCycleCount(7_000),
            PmuCycleCount(1_000),
            None,
        )?;

        // Cover calibration error propagation at L350 & L445 (`scale_denominator == 0`) and L351 (`step_duration_cycles` overflow).
        let mut zero_den_cal = cal;
        zero_den_cal.scale_denominator = crate::types::PmuClockScaleDenominator(0);
        assert!(matches!(
            align_multi_slice_xspace_with_ptp_ocs(
                &mut xspace,
                &zero_den_cal,
                &ptp_ok,
                0,
                1,
                crate::types::PtpMaxSkewBudgetNs::DEFAULT_POD_BUDGET,
                13,
                PmuCycleCount(8_000),
                PmuCycleCount(1_000),
                None,
            ),
            Err(crate::error::LibTpuError::PmuSiliconRingCalibrationError(_))
        ));
        assert!(matches!(
            correlate_xspace_timelines_with_stepwatch_and_megascale(
                &mut xspace,
                &cal,
                14,
                PmuCycleCount(8_000),
                PmuCycleCount(u64::MAX),
                None,
            ),
            Err(crate::error::LibTpuError::PmuSiliconRingCalibrationError(_))
        ));

        // Phase 5 §8.3: `DefaultMultiHostXSpaceMerger` (`MultiHostXSpaceMergerPort`) all branches
        let merger = DefaultMultiHostXSpaceMerger;
        let anchor = crate::types::XSpaceClockAlignmentAnchorNs(1_000_000);
        let budget50 = crate::types::PtpMaxSkewBudgetNs(50);
        assert!(matches!(
            merger.merge_multihost_xspaces_pb(1, budget50, anchor, &[]),
            Err(crate::error::LibTpuError::MultiHostXSpaceMergeError(_))
        ));
        let dup_hosts = [
            MultiHostXSpaceInput {
                host_rank: crate::types::PodSliceHostRank(0),
                ptp_offset_ns: crate::types::PtpClockOffsetNs(0),
                xspace_pb: &[],
            },
            MultiHostXSpaceInput {
                host_rank: crate::types::PodSliceHostRank(0),
                ptp_offset_ns: crate::types::PtpClockOffsetNs(5),
                xspace_pb: &[],
            },
        ];
        assert!(matches!(
            merger.merge_multihost_xspaces_pb(1, budget50, anchor, &dup_hosts),
            Err(crate::error::LibTpuError::MultiHostXSpaceMergeError(_))
        ));
        let skew_hosts = [
            MultiHostXSpaceInput {
                host_rank: crate::types::PodSliceHostRank(0),
                ptp_offset_ns: crate::types::PtpClockOffsetNs(-30),
                xspace_pb: &[],
            },
            MultiHostXSpaceInput {
                host_rank: crate::types::PodSliceHostRank(1),
                ptp_offset_ns: crate::types::PtpClockOffsetNs(30),
                xspace_pb: &[],
            },
        ];
        assert!(matches!(
            merger.merge_multihost_xspaces_pb(1, budget50, anchor, &skew_hosts),
            Err(crate::error::LibTpuError::MultiHostXSpaceMergeError(_))
        ));
        let corrupt_hosts = [MultiHostXSpaceInput {
            host_rank: crate::types::PodSliceHostRank(0),
            ptp_offset_ns: crate::types::PtpClockOffsetNs(0),
            xspace_pb: &[0xFF, 0xFF, 0xFF],
        }];
        assert!(matches!(
            merger.merge_multihost_xspaces_pb(1, budget50, anchor, &corrupt_hosts),
            Err(crate::error::LibTpuError::MultiHostXSpaceMergeError(_))
        ));

        let host0_pb = xspace.encode_proto();
        let valid_hosts = [
            MultiHostXSpaceInput {
                host_rank: crate::types::PodSliceHostRank(0),
                ptp_offset_ns: crate::types::PtpClockOffsetNs(-8),
                xspace_pb: &host0_pb,
            },
            MultiHostXSpaceInput {
                host_rank: crate::types::PodSliceHostRank(1),
                ptp_offset_ns: crate::types::PtpClockOffsetNs(12),
                xspace_pb: &[],
            },
        ];
        let merged_pb = merger.merge_multihost_xspaces_pb(7, budget50, anchor, &valid_hosts)?;
        let decoded_merged = XSpaceProto::decode_proto(&merged_pb)?;
        assert_eq!(decoded_merged.hostnames.len(), 2);
        assert!(
            decoded_merged
                .planes
                .iter()
                .any(|p| p.name == "/host:1/ici:Router")
        );
        let synth_both = [
            MultiHostXSpaceInput {
                host_rank: crate::types::PodSliceHostRank(0),
                ptp_offset_ns: crate::types::PtpClockOffsetNs(0),
                xspace_pb: &[],
            },
            MultiHostXSpaceInput {
                host_rank: crate::types::PodSliceHostRank(1),
                ptp_offset_ns: crate::types::PtpClockOffsetNs(4),
                xspace_pb: &[],
            },
        ];
        let synth_pb = merger.merge_multihost_xspaces_pb(8, budget50, anchor, &synth_both)?;
        assert_ne!(synth_pb.len(), 0);

        // Multi-rack (`64`-chip / `16`-host + `64`-host) `/dev/ptp*` CLOCK_TAI + OCS `merge_multirack_ptp_ocs_xspaces_pb`
        assert!(matches!(
            merger.merge_multirack_ptp_ocs_xspaces_pb(1, budget50, anchor, &[]),
            Err(crate::error::LibTpuError::MultiRackPtpXSpaceMergeError(_))
        ));
        let rack0 = crate::types::OcsRackCoordinate {
            rack_x: 0,
            rack_y: 0,
            rack_z: 0,
        };
        let rack1 = crate::types::OcsRackCoordinate {
            rack_x: 1,
            rack_y: 0,
            rack_z: 0,
        };
        let mr_dup = [
            MultiRackHostXSpaceInput {
                rack_coord: rack0,
                host_rank: crate::types::PodSliceHostRank(0),
                ptp_tai_offset_ns: crate::types::PtpClockOffsetNs(0),
                ocs_sync_epoch: crate::types::OcsGlobalSyncEpoch(99),
                xspace_pb: &[],
            },
            MultiRackHostXSpaceInput {
                rack_coord: rack1,
                host_rank: crate::types::PodSliceHostRank(0),
                ptp_tai_offset_ns: crate::types::PtpClockOffsetNs(4),
                ocs_sync_epoch: crate::types::OcsGlobalSyncEpoch(99),
                xspace_pb: &[],
            },
        ];
        assert!(matches!(
            merger.merge_multirack_ptp_ocs_xspaces_pb(1, budget50, anchor, &mr_dup),
            Err(crate::error::LibTpuError::MultiRackPtpXSpaceMergeError(_))
        ));
        let mr_epoch_mismatch = [
            mr_dup[0],
            MultiRackHostXSpaceInput {
                rack_coord: rack1,
                host_rank: crate::types::PodSliceHostRank(1),
                ptp_tai_offset_ns: crate::types::PtpClockOffsetNs(4),
                ocs_sync_epoch: crate::types::OcsGlobalSyncEpoch(100),
                xspace_pb: &[],
            },
        ];
        assert!(matches!(
            merger.merge_multirack_ptp_ocs_xspaces_pb(1, budget50, anchor, &mr_epoch_mismatch),
            Err(crate::error::LibTpuError::MultiRackPtpXSpaceMergeError(_))
        ));
        let mr_skew = [
            mr_dup[0],
            MultiRackHostXSpaceInput {
                rack_coord: rack1,
                host_rank: crate::types::PodSliceHostRank(1),
                ptp_tai_offset_ns: crate::types::PtpClockOffsetNs(65),
                ocs_sync_epoch: crate::types::OcsGlobalSyncEpoch(99),
                xspace_pb: &[],
            },
        ];
        assert!(matches!(
            merger.merge_multirack_ptp_ocs_xspaces_pb(1, budget50, anchor, &mr_skew),
            Err(crate::error::LibTpuError::MultiRackPtpXSpaceMergeError(_))
        ));
        let mr_corrupt = [MultiRackHostXSpaceInput {
            rack_coord: rack0,
            host_rank: crate::types::PodSliceHostRank(0),
            ptp_tai_offset_ns: crate::types::PtpClockOffsetNs(0),
            ocs_sync_epoch: crate::types::OcsGlobalSyncEpoch(99),
            xspace_pb: &[0xFF, 0xFF, 0xFF],
        }];
        assert!(matches!(
            merger.merge_multirack_ptp_ocs_xspaces_pb(1, budget50, anchor, &mr_corrupt),
            Err(crate::error::LibTpuError::MultiRackPtpXSpaceMergeError(_))
        ));

        // Pre-populate `/ocs:CircuitSwitch` on host 0 to cover both `any` branches while scaling to 64 hosts across 8 racks!
        let mut xspace_with_ocs = xspace.clone();
        xspace_with_ocs.planes.push(XPlaneProto {
            id: 99,
            name: String::from("/ocs:CircuitSwitch"),
            ..XPlaneProto::default()
        });
        let host0_with_ocs_pb = xspace_with_ocs.encode_proto();
        let hosts_64: Vec<MultiRackHostXSpaceInput<'_>> = (0_u32..64_u32)
            .map(|h| MultiRackHostXSpaceInput {
                rack_coord: crate::types::OcsRackCoordinate {
                    rack_x: u16::try_from((h / 8) & 1).unwrap_or(0),
                    rack_y: u16::try_from((h / 16) & 1).unwrap_or(0),
                    rack_z: u16::try_from((h / 32) & 1).unwrap_or(0),
                },
                host_rank: crate::types::PodSliceHostRank(h),
                ptp_tai_offset_ns: crate::types::PtpClockOffsetNs(i64::from(h % 21) - 10),
                ocs_sync_epoch: crate::types::OcsGlobalSyncEpoch(77),
                xspace_pb: if h == 0 { &host0_with_ocs_pb } else { &[] },
            })
            .collect();
        let merged_64 =
            merger.merge_multirack_ptp_ocs_xspaces_pb(9, budget50, anchor, &hosts_64)?;
        let decoded_64 = XSpaceProto::decode_proto(&merged_64)?;
        assert_eq!(decoded_64.hostnames.len(), 64);
        assert!(
            decoded_64
                .planes
                .iter()
                .any(|p| p.name == "/host:0/ocs:CircuitSwitch")
        );
        assert!(
            decoded_64
                .planes
                .iter()
                .any(|p| p.name == "/host:63/ocs:CircuitSwitch")
        );
        Ok(())
    }
}
