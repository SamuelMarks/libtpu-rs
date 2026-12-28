//! Unit tests for `TpuCompilationEnvironmentProto`, `0.0.54` auto flags, execution target modes, and `proptest` bounds.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports)]
use super::*;

#[test]
fn test_compilation_env_and_megascale_validation() {
    let mut vcfg = TpuInitConfig::default();
    assert!(
            vcfg.apply_init_args(
                "--megascale_num_slices=4 --megascale_slice_id=2 \
                 --xla_tpu_use_shardy_partitioner=true --xla_tpu_autotune_level=2 \
                 --xla_tpu_xplane_trace_level=1 --xla_tpu_ici_all_reduce_combine_threshold_bytes=4096 \
                 --xla_tpu_bf16_emission_mode=HIGH --megascale_heartbeat_timeout_ms=500 \
                 --megascale_dcn_transport=tcp"
            )
            .is_ok()
        );
    vcfg.extra_flags
        .insert(String::from("xla_jf_llo_level"), String::from("2"));
    let comp_proto = vcfg.to_compilation_environment_proto();
    assert_eq!(comp_proto.xla_tpu_scoped_vmem_limit_kib, Some(16384));
    assert_eq!(comp_proto.xla_jf_llo_level, Some(2));

    let mut target_cfg = TpuInitConfig::default();
    assert!(
        target_cfg
            .apply_compilation_environment_proto(&crate::proto::TpuCompilationEnvironmentProto {
                xla_tpu_scoped_vmem_limit_kib: Some(0),
                xla_tpu_scoped_vmem_limit_sweep_profile_path: Some(String::from(
                    " ;plain_kv=1;--xla_tpu_enable_flash_attention=true;--xla_tpu_autotune_level=3"
                )),
                ..crate::proto::TpuCompilationEnvironmentProto::default()
            })
            .is_ok()
    );
    assert!(
        target_cfg
            .apply_compilation_environment_proto(&crate::proto::TpuCompilationEnvironmentProto {
                xla_tpu_scoped_vmem_limit_kib: Some(32768),
                ..crate::proto::TpuCompilationEnvironmentProto::default()
            })
            .is_ok()
    );
    assert_eq!(target_cfg.xla_tpu_scoped_vmem_limit_kib, 32768);
    assert!(
        target_cfg
            .apply_compilation_environment_proto(
                &crate::proto::TpuCompilationEnvironmentProto::default()
            )
            .is_ok()
    );
    assert!(
        target_cfg
            .apply_compilation_environment_proto(&crate::proto::TpuCompilationEnvironmentProto {
                xla_tpu_scoped_vmem_limit_kib: Some(-1),
                ..crate::proto::TpuCompilationEnvironmentProto::default()
            })
            .is_err()
    );
    assert!(
        target_cfg
            .apply_compilation_environment_proto(&crate::proto::TpuCompilationEnvironmentProto {
                xla_tpu_scoped_vmem_limit_kib: Some(99_999_999),
                ..crate::proto::TpuCompilationEnvironmentProto::default()
            })
            .is_err()
    );
    assert!(
        target_cfg
            .apply_compilation_environment_proto(&crate::proto::TpuCompilationEnvironmentProto {
                xla_tpu_scoped_vmem_limit_sweep_profile_path: Some(String::from(
                    "--xla_tpu_autotune_level=9"
                )),
                ..crate::proto::TpuCompilationEnvironmentProto::default()
            })
            .is_err()
    );
    assert!(
        vcfg.apply_init_args(
            "--xla_tpu_autotune_phase_ordering=true \
                 --xla_jf_llo_level=1 \
                 --xla_tpu_cross_module_net_router_ring_limit=8 \
                 --xla_vf_vmem_use_ior_algorithm=fast"
        )
        .is_ok()
    );
}

#[test]
fn test_compilation_env_invalid_flag_rejection() {
    for invalid_flag in [
        "--xla_tpu_scoped_vmem_limit_kib=0",
        "--xla_tpu_scoped_vmem_limit_kib=99999999",
        "--megascale_num_slices=0",
        "--megascale_num_slices=abc",
        "--megascale_slice_id=abc",
        "--megascale_num_slices=2 --megascale_slice_id=2",
        "--xla_tpu_use_shardy_partitioner=maybe",
        "--xla_tpu_autotune_level=abc",
        "--xla_tpu_autotune_level=9",
        "--xla_tpu_xplane_trace_level=9",
        "--xla_tpu_ici_all_reduce_combine_threshold_bytes=abc",
        "--xla_tpu_autotune_phase_ordering=bad",
        "--xla_jf_llo_level=bad",
        "--xla_tpu_cross_module_net_router_ring_limit=bad",
        "--megascale_heartbeat_timeout_ms=abc",
        "--megascale_heartbeat_timeout_ms=10",
        "--megascale_dcn_transport=udp",
        "--xla_tpu_hw_dispatch=maybe",
        "--xla_tpu_hw_dispatch_timeout_ms=abc",
        "--xla_tpu_hw_dispatch_timeout_ms=0",
    ] {
        let mut tmp = TpuInitConfig::default();
        assert!(
            tmp.apply_init_args(invalid_flag).is_err(),
            "Expected error for {invalid_flag}"
        );
    }
    let mut hw_cfg = TpuInitConfig::default();
    assert_eq!(HardwareDispatchMode::default(), HardwareDispatchMode::Auto);
    assert_ne!(format!("{:?}", HardwareDispatchMode::Auto), "");
    assert_eq!(
        [HardwareDispatchMode::Auto].to_vec().first().copied(),
        Some(HardwareDispatchMode::Auto)
    );
    assert!(!hw_cfg.hw_dispatch_enabled());
    assert_eq!(hw_cfg.hw_dispatch_mode(), HardwareDispatchMode::Auto);
    assert_eq!(hw_cfg.hw_dispatch_timeout_ms(), 50);
    assert!(
        hw_cfg
            .apply_init_args("--xla_tpu_hw_dispatch=true --xla_tpu_hw_dispatch_timeout_ms=125")
            .is_ok()
    );
    assert!(hw_cfg.hw_dispatch_enabled());
    assert_eq!(hw_cfg.hw_dispatch_mode(), HardwareDispatchMode::ForceEnable);
    assert_eq!(hw_cfg.hw_dispatch_timeout_ms(), 125);
    assert!(hw_cfg.apply_init_args("--xla_tpu_hw_dispatch=1").is_ok());
    assert_eq!(hw_cfg.hw_dispatch_mode(), HardwareDispatchMode::ForceEnable);
    assert!(hw_cfg.apply_init_args("--xla_tpu_hw_dispatch=auto").is_ok());
    assert!(!hw_cfg.hw_dispatch_enabled());
    assert_eq!(hw_cfg.hw_dispatch_mode(), HardwareDispatchMode::Auto);
    assert!(
        hw_cfg
            .apply_init_args("--xla_tpu_hw_dispatch=false")
            .is_ok()
    );
    assert_eq!(
        hw_cfg.hw_dispatch_mode(),
        HardwareDispatchMode::ForceDisable
    );
    assert!(hw_cfg.apply_init_args("--xla_tpu_hw_dispatch=0").is_ok());
    assert_eq!(
        hw_cfg.hw_dispatch_mode(),
        HardwareDispatchMode::ForceDisable
    );
    let mut zero_slices = TpuInitConfig {
        megascale_num_slices: 0,
        ..TpuInitConfig::default()
    };
    assert!(zero_slices.validate().is_err());
    zero_slices.megascale_num_slices = 1;
    zero_slices.premapped_buffer_size = ByteSize(128);
    assert!(zero_slices.validate().is_err());
    zero_slices.premapped_buffer_size = ByteSize(0);
    assert!(zero_slices.validate().is_ok());
}

#[test]
fn test_0_0_54_compilation_env_auto_flags() {
    let mut cfg_054 = TpuInitConfig::default();
    assert!(
        cfg_054
            .apply_init_args(
                "--xla_tpu_enable_one_hot_dot_to_gather=true \
                     --xla_tpu_one_hot_dot_to_gather_min_num_classes=16 \
                     --xla_tpu_enable_sc_tc_pipelining_debug_logs=auto \
                     --xla_tpu_enable_gather_subgraph_pipelining=false \
                     --xla_sc_enable_dma_send_sync_flag_tracker=1 \
                     --xla_tpu_sparse_core_all_to_all_max_rdma_size_kib=512 \
                     --xla_tpu_sparse_core_all_to_all_max_concurrent_dmas=auto \
                     --xla_tpu_num_sparse_cores_for_copy_offloading=2 \
                     --xla_tpu_sparse_core_all_to_all_max_rdma_size_kib=auto"
            )
            .is_ok()
    );
    assert!(
        cfg_054
            .apply_init_args("--xla_tpu_enable_one_hot_dot_to_gather=bad_bool")
            .is_err()
    );
    assert!(
        cfg_054
            .apply_init_args("--xla_tpu_one_hot_dot_to_gather_min_num_classes=-5")
            .is_err()
    );
    assert!(
        cfg_054
            .apply_init_args("--xla_tpu_sparse_core_all_to_all_max_rdma_size_kib=not_u64")
            .is_err()
    );
    assert!(!cfg_054.disable_dead_output_elision());
    assert_eq!(cfg_054.host_gemm_threads_override(), None);
    assert!(
        cfg_054
            .apply_init_args(
                "--xla_tpu_disable_dead_output_elision=true --xla_tpu_host_gemm_threads=16"
            )
            .is_ok()
    );
    assert!(cfg_054.disable_dead_output_elision());
    assert_eq!(cfg_054.host_gemm_threads_override(), Some("16"));
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_execution_target_mode_and_provenance() {
    assert_eq!(
        TpuExecutionTargetMode::default(),
        TpuExecutionTargetMode::PhysicalSiliconOrOfflineEmulator
    );
    assert_eq!(
        TpuExecutionTargetMode::PhysicalSiliconStrict.as_str(),
        "PhysicalSiliconStrict"
    );
    assert_eq!(
        TpuExecutionTargetMode::PhysicalSiliconOrOfflineEmulator.as_str(),
        "PhysicalSiliconOrOfflineEmulator"
    );
    assert_eq!(
        TpuExecutionTargetMode::PciAttachedHostCpu.as_str(),
        "PciAttachedHostCpu"
    );
    assert_eq!(
        TpuExecutionTargetMode::VirtualEmulatorOnly.as_str(),
        "VirtualEmulatorOnly"
    );
    assert_eq!(
        TpuExecutionTargetMode::from_driver_mode_flag("hardware"),
        Ok(TpuExecutionTargetMode::PhysicalSiliconStrict)
    );
    assert_eq!(
        TpuExecutionTargetMode::from_driver_mode_flag("auto"),
        Ok(TpuExecutionTargetMode::PhysicalSiliconOrOfflineEmulator)
    );
    assert_eq!(
        TpuExecutionTargetMode::from_driver_mode_flag("pci_attached_cpu"),
        Ok(TpuExecutionTargetMode::PciAttachedHostCpu)
    );
    assert_eq!(
        TpuExecutionTargetMode::from_driver_mode_flag("pci-attached-cpu"),
        Ok(TpuExecutionTargetMode::PciAttachedHostCpu)
    );
    assert_eq!(
        TpuExecutionTargetMode::from_driver_mode_flag("simulated"),
        Ok(TpuExecutionTargetMode::VirtualEmulatorOnly)
    );
    assert!(TpuExecutionTargetMode::from_driver_mode_flag("bogus").is_err());

    let mut memo_cfg = TpuInitConfig::default();
    assert_eq!(
        memo_cfg.output_memoization_policy(),
        crate::types::OutputMemoizationPolicy::Disabled
    );
    assert!(
        memo_cfg
            .apply_init_args("--xla_tpu_enable_pure_output_memoization=invalid")
            .is_err()
    );
    assert!(
        memo_cfg
            .apply_init_args("--xla_tpu_enable_pure_output_memoization=true")
            .is_ok()
    );
    assert_eq!(
        memo_cfg.output_memoization_policy(),
        crate::types::OutputMemoizationPolicy::OptInPureLineage
    );
    assert!(
        memo_cfg
            .apply_init_args("--xla_tpu_enable_pure_output_memoization=false")
            .is_ok()
    );
    assert_eq!(
        memo_cfg.output_memoization_policy(),
        crate::types::OutputMemoizationPolicy::Disabled
    );

    assert_eq!(ExecutionBackendProvenance::PhysicalTpuSilicon.as_raw(), 1);
    assert_eq!(ExecutionBackendProvenance::VirtualEmulator.as_raw(), 2);
    assert_eq!(ExecutionBackendProvenance::WebGpuWgsl.as_raw(), 3);
    assert_eq!(
        ExecutionBackendProvenance::from_raw(1),
        Ok(ExecutionBackendProvenance::PhysicalTpuSilicon)
    );
    assert_eq!(
        ExecutionBackendProvenance::from_raw(2),
        Ok(ExecutionBackendProvenance::VirtualEmulator)
    );
    assert_eq!(
        ExecutionBackendProvenance::from_raw(3),
        Ok(ExecutionBackendProvenance::WebGpuWgsl)
    );
    assert!(ExecutionBackendProvenance::from_raw(99).is_err());
    assert_eq!(
        ExecutionBackendProvenance::PhysicalTpuSilicon.as_str(),
        "PhysicalTpuSilicon"
    );
    assert_eq!(
        ExecutionBackendProvenance::VirtualEmulator.as_str(),
        "VirtualEmulator"
    );
    assert_eq!(
        ExecutionBackendProvenance::WebGpuWgsl.as_str(),
        "WebGpuWgsl"
    );
    assert!(ExecutionBackendProvenance::PhysicalTpuSilicon.is_physical_silicon());
    assert!(!ExecutionBackendProvenance::VirtualEmulator.is_physical_silicon());
    assert!(!ExecutionBackendProvenance::WebGpuWgsl.is_physical_silicon());

    let mut cfg = TpuInitConfig::default();
    assert!(!cfg.require_real_hardware());
    assert_eq!(
        cfg.execution_target_mode(),
        TpuExecutionTargetMode::PhysicalSiliconOrOfflineEmulator
    );

    assert!(cfg.apply_init_args("--tpu_driver_mode=hardware").is_ok());
    assert_eq!(
        cfg.execution_target_mode(),
        TpuExecutionTargetMode::PhysicalSiliconStrict
    );
    assert!(cfg.apply_init_args("--tpu_driver_mode=simulated").is_ok());
    assert_eq!(
        cfg.execution_target_mode(),
        TpuExecutionTargetMode::VirtualEmulatorOnly
    );
    assert!(cfg.apply_init_args("--tpu_driver_mode=auto").is_ok());
    assert_eq!(
        cfg.execution_target_mode(),
        TpuExecutionTargetMode::PhysicalSiliconOrOfflineEmulator
    );
    assert!(cfg.apply_init_args("--tpu_driver_mode=unknown").is_err());
    assert!(
        cfg.apply_init_args("--tpu_require_real_hardware=maybe")
            .is_err()
    );
    assert!(
        cfg.apply_init_args("--tpu_require_real_hardware=true")
            .is_ok()
    );
    assert!(cfg.require_real_hardware());
    assert_eq!(
        cfg.execution_target_mode(),
        TpuExecutionTargetMode::PhysicalSiliconStrict
    );
    assert!(cfg.apply_init_args("--tpu_driver_mode=simulated").is_err());

    let mut env_ok = BTreeMap::new();
    env_ok.insert(
        String::from("LIBTPU_REQUIRE_REAL_HARDWARE"),
        String::from("1"),
    );
    let cfg_env = TpuInitConfig::from_env_map(&env_ok);
    assert!(cfg_env.is_ok());
    if let Ok(c) = cfg_env {
        assert!(c.require_real_hardware());
        assert_eq!(
            c.execution_target_mode(),
            TpuExecutionTargetMode::PhysicalSiliconStrict
        );
    }

    let mut env_off = BTreeMap::new();
    env_off.insert(
        String::from("LIBTPU_REQUIRE_REAL_HARDWARE"),
        String::from("false"),
    );
    assert!(TpuInitConfig::from_env_map(&env_off).is_ok());

    let mut env_bad = BTreeMap::new();
    env_bad.insert(
        String::from("LIBTPU_REQUIRE_REAL_HARDWARE"),
        String::from("invalid_val"),
    );
    assert!(TpuInitConfig::from_env_map(&env_bad).is_err());

    // Phase 4: `TPU_PREMAPPED_BUFFER_PARTITION_COUNT`, `TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES`,
    // `TPU_MEGACORE`, and `concurrent_program_hbm_stack_bytes`
    let mut p4_env = BTreeMap::new();
    p4_env.insert(
        String::from("TPU_PREMAPPED_BUFFER_PARTITION_COUNT"),
        String::from("8"),
    );
    p4_env.insert(
        String::from("TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES"),
        String::from("8388608"),
    );
    p4_env.insert(String::from("TPU_MEGACORE"), String::from("megacore"));
    let mut p4_cfg = TpuInitConfig::from_env_map(&p4_env).unwrap_or_default();
    p4_cfg.generation = TpuGeneration::V5p;
    assert_eq!(p4_cfg.premapped_buffer_partition_count(), 8);
    assert_eq!(
        p4_cfg.premapped_buffer_transfer_threshold_bytes(),
        ByteSize(8_388_608)
    );
    assert!(p4_cfg.megacore_enabled());
    assert_eq!(
        p4_cfg.concurrent_program_hbm_stack_bytes(),
        ByteSize(4 * 1024 * 1024)
    );
    p4_cfg.extra_flags.insert(
        String::from("concurrent_program_hbm_stack_size"),
        String::from("8388608"),
    );
    assert_eq!(
        p4_cfg.concurrent_program_hbm_stack_bytes(),
        ByteSize(8_388_608)
    );

    let mut split_env = BTreeMap::new();
    split_env.insert(String::from("TPU_MEGACORE"), String::from("split"));
    let mut split_cfg = TpuInitConfig::from_env_map(&split_env).unwrap_or_default();
    split_cfg.generation = TpuGeneration::V4;
    assert!(!split_cfg.megacore_enabled());
    split_cfg.generation = TpuGeneration::V2;
    assert!(!split_cfg.megacore_enabled());
    split_cfg.generation = TpuGeneration::V6e;
    assert!(split_cfg.megacore_enabled());

    for (bad_k, bad_v) in [
        ("TPU_PREMAPPED_BUFFER_PARTITION_COUNT", "abc"),
        ("TPU_PREMAPPED_BUFFER_PARTITION_COUNT", "0"),
        ("TPU_PREMAPPED_BUFFER_PARTITION_COUNT", "65"),
        ("TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES", "xyz"),
        ("TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES", "1024"),
        ("TPU_MEGACORE", "invalid_mode"),
    ] {
        let mut bad_m = BTreeMap::new();
        bad_m.insert(String::from(bad_k), String::from(bad_v));
        assert!(TpuInitConfig::from_env_map(&bad_m).is_err());
    }
}

proptest::proptest! {
    #[test]
    fn proptest_bounds_and_init_args(
        x in 1_u32..32,
        y in 1_u32..32,
        z in 1_u32..32,
        flag_val in "[a-zA-Z0-9_]{1,12}"
    ) {
        let comma_str = format!("{x},{y},{z}");
        let x_str = format!("{x}x{y}X{z}");
        proptest::prop_assert_eq!(
            TpuInitConfig::parse_bounds(&comma_str).ok(),
            Some(ChipCoordinates::new(x, y, z))
        );
        proptest::prop_assert_eq!(
            TpuInitConfig::parse_bounds(&x_str).ok(),
            Some(ChipCoordinates::new(x, y, z))
        );
        let mut cfg = TpuInitConfig::default();
        let args = format!("--tpu_chips_per_host_bounds={comma_str} --xla_tpu_custom={flag_val}");
        proptest::prop_assert!(cfg.apply_init_args(&args).is_ok());
        proptest::prop_assert_eq!(cfg.chips_per_host_bounds, ChipCoordinates::new(x, y, z));
    }
}
