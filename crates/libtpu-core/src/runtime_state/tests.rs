//! Unit tests for `SharedTpuRuntimeState`, sync vtable, `Stepwatch`, and PMU snapshots.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use std::sync::atomic::AtomicUsize;

/// Counter tracking debug callback invocations during tests.
static INVOKED_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Test debug callback invoker incrementing [`INVOKED_COUNT`].
///
/// # Arguments
///
/// * `entry` - Registered [`DebugCallbackEntry`] metadata.
/// * `code` - Diagnostic status code.
/// * `msg` - Diagnostic message text.
fn count_invoker(entry: DebugCallbackEntry, code: i32, msg: &str) {
    if entry.callback_id > 0 && code == 7 && !msg.is_empty() {
        INVOKED_COUNT.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_shared_runtime_state_hbm_dma_compile_execute_callbacks_and_traces() -> LibTpuResult<()> {
    let state = SharedTpuRuntimeState::default();
    let dev0 = DeviceId(0);
    let dev1 = DeviceId(1);
    state.register_device_capacity(dev0, 1_048_576);
    assert_eq!(state.device_hbm_snapshot(DeviceId(99)), None);

    // Allocate, overwrite same address, allocate second address, reset peak, dealloc known & fallback
    state.record_hbm_alloc(dev0, DeviceAddress(0x1000), 4096, 1_048_576);
    state.record_hbm_alloc(dev0, DeviceAddress(0x1000), 8192, 0);
    state.record_hbm_alloc(dev0, DeviceAddress(0x2000), 2048, 1_048_576);
    state.record_hbm_alloc(dev1, DeviceAddress(0x3000), 1024, 524_288);
    let (in_use, peak, cap, allocs, active) = state.aggregate_hbm_totals();
    assert_eq!(in_use, 8192 + 2048 + 1024);
    assert_eq!(peak, 8192 + 2048 + 1024);
    assert_eq!(cap, 1_048_576 + 524_288);
    assert_eq!(allocs, 4);
    assert_eq!(active, 3);
    assert_eq!(state.all_device_hbm_snapshots().len(), 2);

    state.record_hbm_dealloc(dev0, DeviceAddress(0x2000), 0);
    state.record_hbm_dealloc(dev0, DeviceAddress(0x9999), 512);
    state.record_hbm_dealloc(DeviceId(77), DeviceAddress(0x1000), 256);
    state.reset_device_peak_hbm(dev0);
    state.reset_device_peak_hbm(DeviceId(77));
    let snap0 = state
        .device_hbm_snapshot(dev0)
        .ok_or(LibTpuError::DeviceNotFound { device_id: 0 })?;
    assert_eq!(snap0.bytes_in_use, 8192 - 512);
    assert_eq!(snap0.peak_bytes_in_use, snap0.bytes_in_use);

    // Inactive profiling: DMA, compile, execute, collective do not push trace spans
    assert!(!state.is_profiling_active());
    state.record_dma_h2d(128);
    state.record_dma_d2h(64);
    state.record_dma_d2d(32);
    state.record_compilation("inactive_mod", 500);
    state.record_execution(dev0, CoreIndex(0), false, "inactive_exec", 2, 10, 256, 512);
    state.record_collective("all_reduce", 64);
    assert_eq!(state.snapshot_trace_spans(), [] as [RecordedTraceSpan; 0]);
    assert_eq!(state.dma_counters(), (128, 64, 96, 4));
    assert_eq!(state.compilation_counters(), (1, 500));
    assert_eq!(state.execution_counters(), (1, 10, 256));

    // Active profiling + ring caps
    {
        let _prof_guard = crate::hal::emulator::core_engine::PROFILER_TEST_SERIAL_LOCK.lock();
        state.begin_profiler_session();
        assert!(state.is_profiling_active());
        state.record_dma_h2d(256);
        state.record_dma_d2h(256);
        state.record_dma_d2d(256);
        state.record_compilation("active_mod", 1_500);
        state.record_collective("reduce_scatter", 128);
        state.record_execution(dev1, CoreIndex(1), false, "tc_only_step", 2, 10, 512, 1024);
        for step in 0..(MAX_CORE_PROGRAM_SUMMARIES + 2) {
            state.record_execution(
                dev0,
                CoreIndex(0),
                true,
                &format!("step_{step}"),
                4,
                20,
                1024,
                4096,
            );
        }
        let progs = state.recent_core_programs();
        assert_eq!(progs.len(), MAX_CORE_PROGRAM_SUMMARIES * 2 + 1);

        for idx in 0..(MAX_TRACE_RING_EVENTS + 4) {
            state.push_trace_span(
                TracePlaneKind::TpuDevice,
                "TensorCore 0",
                &format!("ev_{idx}"),
                1,
                1_000,
                64,
                128,
            );
        }
        assert_eq!(state.snapshot_trace_spans().len(), MAX_TRACE_RING_EVENTS);
        state.clear_trace_spans();
        assert_eq!(state.snapshot_trace_spans(), [] as [RecordedTraceSpan; 0]);
        state.end_profiler_session();
        state.end_profiler_session();
        assert!(!state.is_profiling_active());
    }

    let cb1 = state.register_debug_callback(0x1111, 0x2222);
    let cb2 = state.register_debug_callback(0x3333, 0x4444);
    assert_eq!(state.registered_debug_callbacks().len(), 2);
    assert_eq!(state.trigger_debug_callbacks(7, "stall_check", None), 2);
    assert_eq!(
        state.trigger_debug_callbacks(7, "stall_check", Some(count_invoker)),
        2
    );
    assert_eq!(INVOKED_COUNT.load(Ordering::Relaxed), 2);
    assert_eq!(state.debug_events_triggered(), 4);
    state.unregister_debug_callback(cb1)?;
    assert!(state.unregister_debug_callback(cb1).is_err());
    state.unregister_debug_callback(cb2)?;
    assert_eq!(
        state.registered_debug_callbacks(),
        [] as [DebugCallbackEntry; 0]
    );

    let global = global_shared_runtime_state();
    assert!(Arc::strong_count(global) >= 1);
    Ok(())
}

#[test]
fn test_external_runtime_sync_vtable() {
    let dev0 = DeviceId(0);
    let global = global_shared_runtime_state();
    let global_vt = global_runtime_sync_vtable();
    // SAFETY: `global_vt` is a `'static` vtable; self-bind is ignored.
    unsafe {
        global.bind_peer_sync_vtable(core::ptr::from_ref(global_vt));
    }

    let primary: &'static SharedTpuRuntimeState = Box::leak(Box::new(SharedTpuRuntimeState::new()));
    let primary_vt: &'static ExternalRuntimeSyncVtable =
        Box::leak(Box::new(build_runtime_sync_vtable(primary)));
    let secondary = SharedTpuRuntimeState::new();
    // SAFETY: `primary_vt` is leaked for `'static` lifetime.
    unsafe {
        secondary.bind_peer_sync_vtable(core::ptr::from_ref(primary_vt));
    }
    secondary.record_hbm_alloc(dev0, DeviceAddress(0x5000), 4096, 65536);
    assert_eq!(primary.aggregate_hbm_totals().0, 4096);
    assert_eq!(secondary.aggregate_hbm_totals().0, 4096);
    assert!(secondary.device_hbm_snapshot(dev0).is_some());
    secondary.record_hbm_dealloc(dev0, DeviceAddress(0x5000), 0);
    assert_eq!(primary.aggregate_hbm_totals().0, 0);
    secondary.record_dma_h2d(100);
    secondary.record_dma_d2h(200);
    secondary.record_dma_d2d(300);
    secondary.record_compilation("bridged_mod", 2_000);
    secondary.record_execution(dev0, CoreIndex(0), false, "bridged_prog", 1, 5, 64, 128);
    assert_eq!(secondary.dma_counters(), (100, 200, 300, 3));
    assert_eq!(secondary.compilation_counters(), (1, 2_000));
    assert_eq!(secondary.execution_counters(), (1, 5, 64));
    secondary.record_sequencer_readiness(dev0, true);
    assert!(secondary.is_device_sequencer_ready(dev0));
    assert_eq!(primary.sequencer_ready_mask(), 1);
    secondary.record_ici_link_telemetry(0x07, 11, 22, 3);
    assert_eq!(secondary.ici_link_telemetry(), (0x07, 11, 22, 3));
    secondary.record_sparsecore_dispatch(0x0F, 99);
    assert_eq!(secondary.sparsecore_telemetry(), (0x0F, 1, 99));
    secondary.record_autotuner_event(false, 4);
    assert_eq!(secondary.autotuner_telemetry(), (0, 1, 4));
    let bridged_snap = secondary.phase5_telemetry_snapshot();
    assert_eq!(bridged_snap.sequencer_ready_mask, 1);
    assert_eq!(bridged_snap.ici_fec_symbol_errors, 11);
    assert_eq!(bridged_snap.sparsecore_dispatches, 1);
    assert_eq!(bridged_snap.autotuner_candidates_evaluated, 4);
    assert_eq!(size_of::<Phase5TelemetrySnapshot>(), 88);
    // SAFETY: Null pointer unbinds the peer vtable cleanly.
    unsafe {
        secondary.bind_peer_sync_vtable(core::ptr::null());
    }

    secondary.record_sequencer_readiness(dev0, true);
    assert!(secondary.is_device_sequencer_ready(dev0));
    assert_eq!(secondary.sequencer_ready_mask(), 1);
    secondary.record_sequencer_readiness(dev0, false);
    assert!(!secondary.is_device_sequencer_ready(dev0));
    assert_eq!(secondary.sequencer_ready_mask(), 0);

    secondary.record_ici_link_telemetry(0x07, 12, 34, 1);
    assert_eq!(secondary.ici_link_telemetry(), (0x07, 23, 56, 4));

    secondary.record_sparsecore_dispatch(0x0F, 128);
    assert_eq!(secondary.sparsecore_telemetry(), (0x0F, 2, 227));

    secondary.record_autotuner_event(false, 6);
    secondary.record_autotuner_event(true, 0);
    assert_eq!(secondary.autotuner_telemetry(), (1, 2, 10));
}

#[test]
fn test_0_0_54_stepwatch_and_megascale_error_digest() {
    use crate::proto::ProtoSchemaMessage as _;

    // 0.0.55 & legacy 0.0.54 StepWatchConfig textproto & MegascaleErrorDigestEvent unit tests
    assert_eq!(DEFAULT_STEPWATCH_CONFIG_TEXTPROTO_0_0_54.len(), 1119);
    assert_eq!(DEFAULT_STEPWATCH_CONFIG_TEXTPROTO_0_0_55.len(), 1174);
    let sw_cfg = default_stepwatch_config().unwrap_or_default();
    assert_eq!(sw_cfg.metrics.len(), 5);
    assert_eq!(sw_cfg.sampling_period_seconds, Some(15));
    assert_eq!(sw_cfg.target_baseline_samples, Some(64));
    assert_eq!(
        sw_cfg.metrics.first().and_then(|m| m.attributed_cause),
        Some(crate::proto::step_watch_config::SlowdownCause::MxlaHostCompute as i32)
    );
    let legacy_sw_cfg = parse_stepwatch_config_textproto(DEFAULT_STEPWATCH_CONFIG_TEXTPROTO_0_0_54)
        .unwrap_or_default();
    assert_eq!(legacy_sw_cfg, sw_cfg);
    let no_trailing_nl = parse_stepwatch_config_textproto(
        "metrics {\n  metric_name: \"/m\"\n  cause: MXLA_DCN_RX\n}",
    )
    .unwrap_or_default();
    assert_eq!(no_trailing_nl.metrics.len(), 1);
    assert!(parse_stepwatch_config_textproto("bad === textproto").is_err());
    assert!(parse_stepwatch_config_textproto("sampling_period_seconds: 15").is_err());
    assert!(
        parse_stepwatch_config_textproto(
            "sampling_period_seconds: 0\nmetrics { metric_name: \"/m\" }"
        )
        .is_err()
    );
    assert!(
        parse_stepwatch_config_textproto(
            "sampling_period_seconds: 5\nmetrics { metric_name: \"\" }"
        )
        .is_err()
    );

    let full_ev = build_megascale_error_digest_test_event(false);
    let (decoded_full, summary_full) =
        decode_and_format_megascale_error_digest(7, &full_ev.encode_proto()).unwrap_or_else(|_| {
            (
                crate::proto::MegascaleErrorDigestEventProto::default(),
                String::new(),
            )
        });
    assert!(summary_full.contains("Potential cause: Bad TPU chips"));
    assert!(decoded_full.payload.is_some());

    let sparse_ev = build_megascale_error_digest_test_event(true);
    if let Some(crate::proto::device_debug_event::Event::MegascaleErrorDigestEvent(inner_sp)) =
        &sparse_ev.event
    {
        let (_, summary_sp) = decode_and_format_megascale_error_digest(8, &inner_sp.encode_proto())
            .unwrap_or_else(|_| {
                (
                    crate::proto::MegascaleErrorDigestEventProto::default(),
                    String::new(),
                )
            });
        assert!(summary_sp.contains("HANG_DETECTED"));
        assert!(!summary_sp.contains("Potential cause: Bad TPU chips"));
    }
    let payloadless = crate::proto::MegascaleErrorDigestEventProto {
        metadata: Some(crate::proto::MegascaleErrorDigestEventMetadataProto {
            first_error_type: String::from("HANG_DETECTED"),
        }),
        payload: None,
    };
    let (_, summary_no_payload) =
        decode_and_format_megascale_error_digest(9, &payloadless.encode_proto()).unwrap_or_else(
            |_| {
                (
                    crate::proto::MegascaleErrorDigestEventProto::default(),
                    String::new(),
                )
            },
        );
    assert!(summary_no_payload.contains("potential_cause=UNKNOWN"));
    let metadataless = crate::proto::MegascaleErrorDigestEventProto {
        metadata: None,
        payload: Some(crate::proto::MegascaleErrorDigestEventPayloadProto {
            potential_cause: String::from("BAD_TPU_CHIP"),
            ..crate::proto::MegascaleErrorDigestEventPayloadProto::default()
        }),
    };
    let (_, summary_no_meta) =
        decode_and_format_megascale_error_digest(10, &metadataless.encode_proto()).unwrap_or_else(
            |_| {
                (
                    crate::proto::MegascaleErrorDigestEventProto::default(),
                    String::new(),
                )
            },
        );
    assert!(summary_no_meta.contains("first_error_type=UNKNOWN"));
    assert!(decode_and_format_megascale_error_digest(11, &[]).is_err());
    assert!(decode_and_format_megascale_error_digest(11, &[0xFF, 0xFF]).is_err());
    let wrong_outer = crate::proto::DeviceDebugEventProto {
        timestamp: String::from("t"),
        ..crate::proto::DeviceDebugEventProto::default()
    };
    assert!(decode_and_format_megascale_error_digest(11, &wrong_outer.encode_proto()).is_err());
    assert!(decode_and_format_megascale_error_digest(11, &[0x78, 0x01]).is_err());
}

#[test]
fn test_graduation_telemetry_snapshot_all_modes_and_flr_states() {
    assert_eq!(
        encode_dispatch_mode_and_policy(crate::config::HardwareDispatchMode::ForceDisable),
        (
            0,
            crate::types::SequencerGraduationPolicy::ConservativeHostFallback as u8,
        )
    );
    assert_eq!(
        encode_dispatch_mode_and_policy(crate::config::HardwareDispatchMode::Auto),
        (
            1,
            crate::types::SequencerGraduationPolicy::VerifiedTraceAuto as u8,
        )
    );
    assert_eq!(
        encode_dispatch_mode_and_policy(crate::config::HardwareDispatchMode::ForceEnable),
        (
            2,
            crate::types::SequencerGraduationPolicy::ForcedSilicon as u8,
        )
    );
    let state = SharedTpuRuntimeState::new();
    let cold = state.graduation_telemetry_snapshot();
    assert_eq!(
        cold.vfio_flr_reset_state,
        crate::types::VfioFlrResetState::CleanColdBoot as u8
    );
    state.record_sequencer_readiness(DeviceId(0), true);
    let ready = state.graduation_telemetry_snapshot();
    assert_eq!(
        ready.vfio_flr_reset_state,
        crate::types::VfioFlrResetState::PreInitializedReady as u8
    );
    assert!(ready.numa_gemm_workers >= 1);

    // Cover `TfnpdExecutableCache::is_empty`, `clear_executable_cache`, and `record_sparsecore_embedding_fusions(0)`:
    assert!(state.tfnpd_executable_cache.lock().is_empty());
    let prog_res = crate::compiler::CompiledProgram::compile(
        "mlir",
        b"module { func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> { return %x : tensor<2xf32> } }",
        &[],
    );
    assert!(prog_res.is_ok());
    if let Ok(prog) = prog_res {
        let shared_prog = Arc::new(prog);
        state.insert_cached_executable([0x12_u8; 32], Arc::clone(&shared_prog));
        state.insert_cached_executable([0x12_u8; 32], shared_prog);
    }
    assert!(!state.tfnpd_executable_cache.lock().is_empty());
    state.clear_executable_cache();
    assert!(state.tfnpd_executable_cache.lock().is_empty());
    state.record_sparsecore_embedding_fusions(0);
    state.record_sparsecore_embedding_fusions(3);
    assert_eq!(state.fusion_pass_stats().1, 3);

    state.record_post_flr_microcode_handshake(2, 1);
    state.record_hugepage_h2d_staging(4, 1_073_741_824);
    state.record_hardware_ici_ring_collective(4);
    state.record_sparsecore_coo_dma_batch(0x0F);
    state.record_megatron_tp_fusions(2);
    state.record_silicon_flops_provenance(true, 8_796_093_022_208);
    state.record_silicon_flops_provenance(false, 2_147_483_648);
    let frontier = state.silicon_frontier_telemetry_snapshot();
    assert_eq!(frontier.microcode_handshake_state, 2);
    assert_eq!(frontier.active_hib_firmware_slot, 1);
    assert_eq!(frontier.active_sparsecore_subcore_mask, 0x0F);
    assert_eq!(frontier.hugepage_active_slabs, 4);
    assert_eq!(frontier.ici_active_ring_channels, 4);
    assert_eq!(frontier.hugepage_h2d_staging_hits, 1);
    assert_eq!(frontier.hugepage_h2d_staged_bytes, 1_073_741_824);
    assert_eq!(frontier.hardware_ici_ring_collectives, 1);
    assert_eq!(frontier.sparsecore_coo_dma_batches, 1);
    assert_eq!(frontier.megatron_tp_fusions, 2);
    assert_eq!(frontier.unelided_silicon_flops_retired, 8_796_093_022_208);
    assert_eq!(frontier.elided_algebraic_flops_retired, 2_147_483_648);
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase6_pmu_and_vfio_bar2_telemetry_snapshots() {
    let state = SharedTpuRuntimeState::new();
    assert!(state.pmu_telemetry_snapshot(DeviceId(64)).is_err());
    let idle_pmu = state
        .pmu_telemetry_snapshot(DeviceId(0))
        .unwrap_or_default();
    assert_eq!(idle_pmu.device_id, 0);
    assert!(idle_pmu.mxu_utilization_pct() > 0.0);
    assert!(idle_pmu.hbm_occupancy_pct() > 0.0);
    assert!(idle_pmu.hbm_bw_gbps() > 0.0);
    assert!((idle_pmu.sc_dedup_ratio() - 1.0).abs() < 1e-9);

    state.record_vmem_scratchpad_activity(262_144, VmemBankConflictStalls(42));
    state.record_sparsecore_dedup_counters(128, 512, PmuCycleCount(900));
    state.record_execution(
        DeviceId(0),
        CoreIndex(0),
        true,
        "pmu_synth_kernel",
        16,
        4_000,
        1_048_576,
        65_536,
    );
    state.record_vfio_bar2_pinning_stats(VfioBar2PinningStats {
        pinned_windows_active: 2,
        numa_bound_arenas: 2,
        max_bar_vmas_per_chip: 2,
        reserved_pad: 0,
        pinned_bytes_total: 67_108_864,
        direct_p2p_transfers: 3,
        direct_p2p_bytes: 50_331_648,
        hugepage_fallback_transfers: 1,
    });
    assert_eq!(state.vfio_bar2_pinning_stats().pinned_windows_active, 2);

    let synth_pmu = state
        .pmu_telemetry_snapshot(DeviceId(0))
        .unwrap_or_default();
    assert_eq!(synth_pmu.vmem_bank_conflict_stalls, 42);
    assert_eq!(synth_pmu.vmem_peak_bytes, 262_144);
    assert_eq!(synth_pmu.sc_unique_ids, 128);
    assert_eq!(synth_pmu.sc_coalesced_updates, 512);
    assert!((synth_pmu.sc_dedup_ratio() - 4.0).abs() < 1e-9);
    assert!(synth_pmu.h2d_pinned_bytes >= 50_331_648);
    assert!(synth_pmu.h2d_zero_copy_hits >= 3);

    let mut custom_pmu = synth_pmu;
    custom_pmu.device_id = 1;
    custom_pmu.mxu_busy_cycles = 9_900;
    custom_pmu.total_step_cycles = 10_000;
    custom_pmu.mxu_utilization_bps = 9_900;
    custom_pmu.h2d_pinned_bytes = 0;
    custom_pmu.pll_frequency_khz = 0;
    custom_pmu.calibrated_wall_duration_ns = 0;
    custom_pmu.ptp_clock_offset_ns = 0;
    custom_pmu.ocs_sync_epoch = 0;
    state.record_pmu_telemetry_snapshot(custom_pmu);
    let fetched_dev1 = state
        .pmu_telemetry_snapshot(DeviceId(1))
        .unwrap_or_default();
    assert_eq!(fetched_dev1.device_id, 1);
    assert_eq!(fetched_dev1.mxu_busy_cycles, 9_900);
    assert!(fetched_dev1.h2d_pinned_bytes >= 50_331_648);
    assert!(fetched_dev1.pll_frequency_khz >= 700_000);
    assert!(fetched_dev1.calibrated_wall_duration_ns > 0);

    let mut pre_calibrated = custom_pmu;
    pre_calibrated.device_id = 2;
    pre_calibrated.pll_frequency_khz = 1_150_000;
    pre_calibrated.calibrated_wall_duration_ns = 12_345;
    pre_calibrated.ptp_clock_offset_ns = -42;
    pre_calibrated.ocs_sync_epoch = 77;
    state.record_pmu_telemetry_snapshot(pre_calibrated);
    let fetched_dev2 = state
        .pmu_telemetry_snapshot(DeviceId(2))
        .unwrap_or_default();
    assert_eq!(fetched_dev2.pll_frequency_khz, 1_150_000);
    assert_eq!(fetched_dev2.calibrated_wall_duration_ns, 12_345);
    assert_eq!(fetched_dev2.ptp_clock_offset_ns, -42);
    assert_eq!(fetched_dev2.ocs_sync_epoch, 77);

    // Verify `record_ptp_ocs_clock_correlation` & `DefaultPtpOcsClockCorrelationPort`
    state.record_ptp_ocs_clock_correlation(PtpClockOffsetNs(-85), OcsGlobalSyncEpoch(19));
    assert_eq!(
        state.ptp_ocs_clock_correlation(),
        (PtpClockOffsetNs(-85), OcsGlobalSyncEpoch(19))
    );
    let ok_ptp = DefaultPtpOcsClockCorrelationPort {
        configured_offset_ns: PtpClockOffsetNs(-120),
        configured_ocs_epoch: OcsGlobalSyncEpoch(19),
        ..DefaultPtpOcsClockCorrelationPort::default()
    };
    let sample = ok_ptp
        .sample_ptp_ocs_clock_correlation(0, 1, PtpMaxSkewBudgetNs::DEFAULT_POD_BUDGET)
        .ok();
    assert!(sample.is_some_and(|s| s.ocs_sync_epoch == OcsGlobalSyncEpoch(19)));
    let hw_phc_ptp = DefaultPtpOcsClockCorrelationPort {
        configured_offset_ns: PtpClockOffsetNs(15),
        configured_ocs_epoch: OcsGlobalSyncEpoch(20),
        phc_sysfs_probe_path: ".",
    };
    assert_eq!(
        hw_phc_ptp
            .sample_ptp_ocs_clock_correlation(0, 0, PtpMaxSkewBudgetNs::DEFAULT_POD_BUDGET)
            .map(|s| s.phc_device_path),
        Ok(String::from("/dev/ptp0"))
    );
    let bad_ptp = DefaultPtpOcsClockCorrelationPort {
        configured_offset_ns: PtpClockOffsetNs(950),
        configured_ocs_epoch: OcsGlobalSyncEpoch(19),
        ..DefaultPtpOcsClockCorrelationPort::default()
    };
    assert!(matches!(
        bad_ptp.sample_ptp_ocs_clock_correlation(0, 1, PtpMaxSkewBudgetNs::DEFAULT_POD_BUDGET),
        Err(LibTpuError::MultiSlicePtpClockSyncError(_))
    ));
}

#[test]
fn test_parallel_blake3_subtree_digest_and_streaming_asm_resource_validation() {
    let small = b"module @small {}";
    let small_digest = compute_parallel_blake3_subtree_digest(
        small,
        crate::types::ParallelHashChunkBytes::DEFAULT_256KIB,
    );
    assert_eq!(small_digest, *blake3::hash(small).as_bytes());

    let mut large = vec![0x5A_u8; PARALLEL_MLIR_HASH_THRESHOLD_BYTES + 131_072];
    if let Some(last) = large.last_mut() {
        *last = 0xA5;
    }
    let d1 = compute_parallel_blake3_subtree_digest(
        &large,
        crate::types::ParallelHashChunkBytes::DEFAULT_256KIB,
    );
    let d2 = compute_parallel_blake3_subtree_digest(
        &large,
        crate::types::ParallelHashChunkBytes::DEFAULT_256KIB,
    );
    assert_eq!(d1, d2);
    let key_large = SharedTpuRuntimeState::compute_tfnpd_cache_key("mlir", &large, b"", 5, true);
    assert_ne!(key_large, [0_u8; 32]);

    let valid_res = br#"module @m {} {-# dialect_resources: { builtin: { w0: "0x040000000000803F", flag: true } } #-}"#;
    assert_eq!(
        validate_streaming_mlir_asm_resource_offsets(valid_res),
        Ok(1)
    );
    assert_eq!(validate_streaming_mlir_asm_resource_offsets(small), Ok(0));

    let unclosed = b"module @m {} {-# dialect_resources: { builtin: {} }";
    assert!(matches!(
        validate_streaming_mlir_asm_resource_offsets(unclosed),
        Err(LibTpuError::StreamingMlirParameterIngestError(_))
    ));

    let unclosed_quote =
        br#"module @m {} {-# dialect_resources: { builtin: { w0: "0x04000000 } } #-}"#;
    assert!(matches!(
        validate_streaming_mlir_asm_resource_offsets(unclosed_quote),
        Err(LibTpuError::StreamingMlirParameterIngestError(_))
    ));

    let too_short_hdr = br#"module @m {} {-# dialect_resources: { builtin: { w0: "0x0400" } } #-}"#;
    assert!(matches!(
        validate_streaming_mlir_asm_resource_offsets(too_short_hdr),
        Err(LibTpuError::StreamingMlirParameterIngestError(_))
    ));

    let odd_hex = br#"module @m {} {-# dialect_resources: { builtin: { w0: "0x04000000F" } } #-}"#;
    assert!(matches!(
        validate_streaming_mlir_asm_resource_offsets(odd_hex),
        Err(LibTpuError::StreamingMlirParameterIngestError(_))
    ));

    let non_hex = br#"module @m {} {-# dialect_resources: { builtin: { w0: "0x04000000ZZ" } } #-}"#;
    assert!(matches!(
        validate_streaming_mlir_asm_resource_offsets(non_hex),
        Err(LibTpuError::StreamingMlirParameterIngestError(_))
    ));

    // Cover `while pos < trailer.len()` false exit (empty trailer & exact-end blob),
    // dotted resource key (`*b != b'.'` false arm), and fallback key (`resource_{idx}`).
    assert_eq!(
        validate_streaming_mlir_asm_resource_offsets(b"{-##-}"),
        Ok(0)
    );
    assert_eq!(
        validate_streaming_mlir_asm_resource_offsets(
            b"{-#dense.weight_0:\"0x040000000000803F\"#-}"
        ),
        Ok(1)
    );
    assert_eq!(
        validate_streaming_mlir_asm_resource_offsets(b"{-#\"0x040000000000803F\"#-}"),
        Ok(1)
    );
    assert_eq!(
        extract_preceding_resource_key(b"   :  ", 3),
        String::from("resource_3")
    );
}
