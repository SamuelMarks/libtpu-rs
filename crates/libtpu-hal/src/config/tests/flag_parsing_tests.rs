//! Unit tests for `LIBTPU_INIT_ARGS` CLI flag parsing, GCE `tpu-env`, and `sysfs` auto-discovery.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports)]
use super::*;

#[test]
fn test_parse_bounds_and_init_args() {
    let b = TpuInitConfig::parse_bounds("2,2,1");
    assert!(b.is_ok());
    assert!(TpuInitConfig::parse_bounds("2,2").is_err());
    assert!(TpuInitConfig::parse_bounds("a,2,1").is_err());
    assert!(TpuInitConfig::parse_bounds("2,b,1").is_err());
    assert!(TpuInitConfig::parse_bounds("2,2,c").is_err());
    assert!(TpuInitConfig::parse_bounds("0,2,1").is_err());
    assert!(TpuInitConfig::parse_bounds("2,0,1").is_err());
    assert!(TpuInitConfig::parse_bounds("2,2,0").is_err());

    let mut cfg = TpuInitConfig::default();
    assert_eq!(cfg.total_hosts(), 1);
    assert_eq!(cfg.chips_per_host(), 4);
    assert_ne!(format!("{cfg:?}"), "");
    let cloned = cfg.clone();
    assert_eq!(cloned.chips_per_host(), 4);

    assert!(cfg
            .apply_init_args(
                "--tpu_generation=v6e --xla_tpu_allow_async_allocations=false --xla_tpu_scoped_vmem_limit_kib=32768 --process_index=2 --tpu_chips_per_host_bounds=4x2x1 --tpu_host_bounds=2,1,1 --tpu_driver_mode=vfio --xla_tpu_use_sparse_core=true --xla_tpu_custom_flag"
            )
            .is_ok());
    assert_eq!(cfg.generation, TpuGeneration::V6e);
    assert!(!cfg.allow_async_allocations);
    assert_eq!(cfg.xla_tpu_scoped_vmem_limit_kib, 32768);
    assert_eq!(cfg.process_index, ProcessIndex(2));
    assert_eq!(cfg.chips_per_host(), 8);
    assert_eq!(cfg.total_hosts(), 2);
    assert_eq!(
        cfg.extra_flags
            .get("xla_tpu_custom_flag")
            .map(String::as_str),
        Some("true")
    );

    assert!(
        cfg.apply_init_args("-xla_tpu_allow_async_allocations=1")
            .is_ok()
    );
    assert!(cfg.allow_async_allocations);

    assert!(cfg.apply_init_args("---").is_err());
    assert!(cfg.apply_init_args("-").is_err());
    assert!(cfg.apply_init_args("-- positional").is_err());
    assert!(cfg.apply_init_args("positional_token").is_err());
    assert!(cfg.apply_init_args("--=val").is_err());
    assert!(
        cfg.apply_init_args("--xla_tpu_allow_async_allocations=maybe")
            .is_err()
    );
    assert!(
        cfg.apply_init_args("--xla_tpu_scoped_vmem_limit_kib=bad")
            .is_err()
    );
    assert!(cfg.apply_init_args("--process_index=bad").is_err());
    assert!(cfg.apply_init_args("--tpu_generation=invalid").is_err());
    assert!(
        cfg.apply_init_args("--tpu_chips_per_host_bounds=bad")
            .is_err()
    );
    assert!(cfg.apply_init_args("--tpu_host_bounds=bad").is_err());
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_from_env_map() {
    let _cfg_guard = GLOBAL_CONFIG_TEST_LOCK.lock();
    set_global_init_config(TpuInitConfig::default());
    assert!(TpuInitConfig::from_env_map(&BTreeMap::new()).is_ok());
    let mut env = BTreeMap::new();
    env.insert(String::from("TPU_ACCELERATOR_TYPE"), String::from("v4"));
    env.insert(
        String::from("TPU_CHIPS_PER_HOST_BOUNDS"),
        String::from("2,2,1"),
    );
    env.insert(String::from("TPU_HOST_BOUNDS"), String::from("1,2,1"));
    env.insert(
        String::from("TPU_VISIBLE_DEVICES"),
        String::from("0, 1, , 2,"),
    );
    env.insert(
        String::from("TPU_PREMAPPED_BUFFER_SIZE"),
        String::from("1048576"),
    );
    env.insert(String::from("MEGASCALE_NUM_SLICES"), String::from("4"));
    env.insert(String::from("MEGASCALE_SLICE_ID"), String::from("2"));
    env.insert(
        String::from("LIBTPU_INIT_ARGS"),
        String::from("--xla_tpu_flag=val"),
    );
    env.insert(String::from("TPU_WORKER_ID"), String::from("1"));
    env.insert(
        String::from("TPU_WORKER_HOSTNAMES"),
        String::from("worker-0,worker-1"),
    );

    let cfg = TpuInitConfig::from_env_map(&env);
    assert!(cfg.is_ok());
    if let Ok(c) = cfg {
        assert_eq!(c.generation, TpuGeneration::V4);
        assert_eq!(c.total_hosts(), 2);
        assert_eq!(c.process_index, ProcessIndex(1));
        assert_eq!(c.premapped_buffer_size, ByteSize(1_048_576));
        assert_eq!(c.megascale_num_slices, 4);
        assert_eq!(c.megascale_slice_id, 2);
        assert_eq!(c.visible_devices.as_ref().map(Vec::len), Some(3));
    }

    assert!(apply_global_cli_args(&[String::from("--tpu_generation=v6e")]).is_ok());
    assert!(apply_global_cli_args(&[String::from("---")]).is_err());
    assert_eq!(global_init_config().generation, TpuGeneration::V6e);
    set_global_init_config(TpuInitConfig::default());
    assert_eq!(global_init_config().generation, TpuGeneration::V5e);

    let bad_cases = [
        ("TPU_ACCELERATOR_TYPE", "bad"),
        ("TPU_CHIPS_PER_HOST_BOUNDS", "bad"),
        ("TPU_HOST_BOUNDS", "bad"),
        ("TPU_WORKER_ID", "bad"),
        ("TPU_VISIBLE_DEVICES", "0,abc"),
        ("TPU_PREMAPPED_BUFFER_SIZE", "abc"),
        ("MEGASCALE_NUM_SLICES", "abc"),
        ("MEGASCALE_SLICE_ID", "abc"),
        ("LIBTPU_INIT_ARGS", "---"),
    ];
    for (k, v) in bad_cases {
        let mut bad_env = BTreeMap::new();
        bad_env.insert(String::from(k), String::from(v));
        assert!(TpuInitConfig::from_env_map(&bad_env).is_err());
        assert!(effective_init_config_from_env_map(&bad_env).is_err());
    }
    let eff_global = effective_global_init_config();
    assert!(eff_global.is_ok());
    assert_eq!(
        Some(resolved_global_init_config().generation),
        eff_global.ok().map(|c| c.generation)
    );
    let mut bad_resolved_env = BTreeMap::new();
    bad_resolved_env.insert(String::from("LIBTPU_INIT_ARGS"), String::from("---"));
    assert_eq!(
        resolved_init_config_from_env_and_sysfs(&bad_resolved_env, None).generation,
        TpuGeneration::V5e
    );
    let mut alias_env = BTreeMap::new();
    alias_env.insert(
        String::from("LIBTPU_INIT_ARGS"),
        String::from("--chips_per_host=1,2,1 --host_bounds=2,1,1"),
    );
    let eff = effective_init_config_from_env_map(&alias_env);
    assert!(eff.is_ok());
    if let Ok(resolved) = eff {
        assert_eq!(
            resolved.chips_per_host_bounds,
            ChipCoordinates::new(1, 2, 1)
        );
        assert_eq!(resolved.host_bounds, ChipCoordinates::new(2, 1, 1));
    }
}

#[test]
fn test_gce_tpu_env_and_sysfs_auto_discovery() {
    // GCE `tpu-env` 2D/3D `TOPOLOGY`, `CHIPS_PER_HOST_BOUNDS`, `HOST_BOUNDS`, and `v6e-1`/`v6e-4`/`v6e-16`
    assert_eq!(
        TpuInitConfig::parse_topology_bounds("2x2").ok(),
        Some(ChipCoordinates::new(2, 2, 1))
    );
    assert_eq!(
        TpuInitConfig::parse_topology_bounds("2,2,1").ok(),
        Some(ChipCoordinates::new(2, 2, 1))
    );
    assert!(TpuInitConfig::parse_topology_bounds("0x2").is_err());
    assert!(TpuInitConfig::parse_topology_bounds("2x0").is_err());
    assert!(TpuInitConfig::parse_topology_bounds("bad").is_err());
    assert!(TpuInitConfig::parse_topology_bounds("2,bad").is_err());

    let mut gce_single = BTreeMap::new();
    gce_single.insert(
        String::from("TPU_ACCELERATOR_TYPE"),
        String::from("ct6e-standard-1t"),
    );
    if let Ok(c) = TpuInitConfig::from_env_map(&gce_single) {
        assert_eq!(c.generation, TpuGeneration::V6e);
        assert_eq!(c.chips_per_host_bounds, ChipCoordinates::new(1, 1, 1));
    } else {
        assert_eq!(1, 0);
    }

    let mut gce_multihost = BTreeMap::new();
    gce_multihost.insert(String::from("TPU_ACCELERATOR_TYPE"), String::from("v6e-16"));
    gce_multihost.insert(String::from("CHIPS_PER_HOST_BOUNDS"), String::from("2,2,1"));
    gce_multihost.insert(String::from("HOST_BOUNDS"), String::from("2,2,1"));
    if let Ok(c) = TpuInitConfig::from_env_map(&gce_multihost) {
        assert_eq!(c.generation, TpuGeneration::V6e);
        assert_eq!(c.chips_per_host_bounds, ChipCoordinates::new(2, 2, 1));
        assert_eq!(c.host_bounds, ChipCoordinates::new(2, 2, 1));
    } else {
        assert_eq!(1, 0);
    }

    let mut gce_topo = BTreeMap::new();
    gce_topo.insert(String::from("TPU_ACCELERATOR_TYPE"), String::from("v6e"));
    gce_topo.insert(String::from("TOPOLOGY"), String::from("2x4"));
    if let Ok(c) = TpuInitConfig::from_env_map(&gce_topo) {
        assert_eq!(c.chips_per_host_bounds, ChipCoordinates::new(2, 4, 1));
    } else {
        assert_eq!(1, 0);
    }
    let mut bad_topo = BTreeMap::new();
    bad_topo.insert(String::from("TOPOLOGY"), String::from("bad_topo"));
    assert!(TpuInitConfig::from_env_map(&bad_topo).is_err());

    let mut proc_bounds_and_topo = BTreeMap::new();
    proc_bounds_and_topo.insert(String::from("TPU_ACCELERATOR_TYPE"), String::from("v6e-8"));
    proc_bounds_and_topo.insert(String::from("TPU_PROCESS_BOUNDS"), String::from("2,1,1"));
    proc_bounds_and_topo.insert(String::from("TOPOLOGY"), String::from("2x4"));
    assert!(TpuInitConfig::from_env_map(&proc_bounds_and_topo).is_ok());

    let mut pod_16_only = BTreeMap::new();
    pod_16_only.insert(String::from("TPU_ACCELERATOR_TYPE"), String::from("v6e-16"));
    if let Ok(c) = TpuInitConfig::from_env_map(&pod_16_only) {
        assert_eq!(c.generation, TpuGeneration::V6e);
        assert_eq!(c.chips_per_host_bounds, ChipCoordinates::new(2, 2, 1));
    }
}

#[test]
fn test_sysfs_auto_discovery_and_overrides() {
    let _cfg_guard = GLOBAL_CONFIG_TEST_LOCK.lock();
    // Synthetic Linux `sysfs` auto-detection (`0x1ae0:0x006f` x 2 -> `V6e`, `(2, 1, 1)`)
    let tmp_sysfs = std::env::temp_dir().join(format!("libtpu_cfg_sysfs_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_sysfs);
    for slot in ["0000-00-00.0", "0000-00-04.0", "0000-00-05.0"] {
        let dir = tmp_sysfs.join(slot);
        let _ = std::fs::create_dir_all(&dir);
        if slot == "0000-00-00.0" {
            let _ = std::fs::write(dir.join("vendor"), "0x8086\n");
            let _ = std::fs::write(dir.join("device"), "0x1234\n");
        } else {
            let _ = std::fs::write(dir.join("vendor"), "0x1ae0\n");
            let _ = std::fs::write(dir.join("device"), "0x006f\n");
        }
    }
    set_global_init_config(TpuInitConfig::default());
    let probed = effective_init_config_from_env_and_sysfs(&BTreeMap::new(), Some(&tmp_sysfs));
    assert!(probed.is_ok());
    if let Ok(c) = probed {
        assert_eq!(c.generation, TpuGeneration::V6e);
        assert_eq!(c.chips_per_host_bounds, ChipCoordinates::new(2, 1, 1));
    }

    set_global_init_config(TpuInitConfig {
        generation: TpuGeneration::V4,
        ..TpuInitConfig::default()
    });
    assert_eq!(
        effective_init_config_from_env_and_sysfs(&BTreeMap::new(), Some(&tmp_sysfs))
            .ok()
            .map(|c| c.generation),
        Some(TpuGeneration::V4)
    );
    set_global_init_config(TpuInitConfig {
        chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
        ..TpuInitConfig::default()
    });
    assert_eq!(
        effective_init_config_from_env_and_sysfs(&BTreeMap::new(), Some(&tmp_sysfs))
            .ok()
            .map(|c| c.chips_per_host_bounds),
        Some(ChipCoordinates::new(1, 1, 1))
    );
    set_global_init_config(TpuInitConfig {
        host_bounds: ChipCoordinates::new(2, 2, 1),
        ..TpuInitConfig::default()
    });
    assert_eq!(
        effective_init_config_from_env_and_sysfs(&BTreeMap::new(), Some(&tmp_sysfs))
            .ok()
            .map(|c| c.host_bounds),
        Some(ChipCoordinates::new(2, 2, 1))
    );
    set_global_init_config(TpuInitConfig::default());

    let mut empty_cfg = TpuInitConfig::default();
    empty_cfg.apply_sysfs_hardware_defaults(&tmp_sysfs.join("nonexistent"));
    assert_eq!(empty_cfg.generation, TpuGeneration::V5e);
    let _ = std::fs::remove_dir_all(&tmp_sysfs);

    let mut emu_cfg = TpuInitConfig::default();
    assert_eq!(emu_cfg.emulated_hbm_quota_override(), None);
    assert_eq!(
        emu_cfg.effective_emulated_hbm_quota_bytes(),
        EmulatedHbmQuotaBytes::for_generation(TpuGeneration::V5e)
    );
    assert_eq!(
        emu_cfg.resolve_subteam_threads_per_virtual_chip(
            PhysicalCoreCount(12),
            VirtualSpmdShardCount(4)
        ),
        Ok(SubteamThreadsPerVirtualChip(3))
    );
    assert!(
        emu_cfg
            .apply_init_args(
                "--xla_tpu_emulated_hbm_limit_mib=256 --xla_tpu_virtual_chip_threads=2"
            )
            .is_ok()
    );
    assert_eq!(
        emu_cfg.emulated_hbm_quota_override(),
        Some(EmulatedHbmQuotaBytes(256 * 1024 * 1024))
    );
    assert_eq!(
        emu_cfg.effective_emulated_hbm_quota_bytes(),
        EmulatedHbmQuotaBytes(256 * 1024 * 1024)
    );
    assert_eq!(
        emu_cfg.resolve_subteam_threads_per_virtual_chip(
            PhysicalCoreCount(12),
            VirtualSpmdShardCount(4)
        ),
        Ok(SubteamThreadsPerVirtualChip(2))
    );
    assert!(
        emu_cfg
            .apply_init_args("--xla_tpu_virtual_chip_threads=auto")
            .is_ok()
    );
    assert_eq!(
        emu_cfg.resolve_subteam_threads_per_virtual_chip(
            PhysicalCoreCount(12),
            VirtualSpmdShardCount(4)
        ),
        Ok(SubteamThreadsPerVirtualChip(3))
    );
    for invalid_flag in [
        "--xla_tpu_emulated_hbm_limit_mib=0",
        "--xla_tpu_emulated_hbm_limit_mib=abc",
        "--xla_tpu_emulated_hbm_limit_mib=99999999",
        "--xla_tpu_virtual_chip_threads=0",
        "--xla_tpu_virtual_chip_threads=512",
        "--xla_tpu_virtual_chip_threads=abc",
    ] {
        assert!(emu_cfg.apply_init_args(invalid_flag).is_err());
    }
    emu_cfg.extra_flags.insert(
        String::from("xla_tpu_virtual_chip_threads"),
        String::from("not_a_u32"),
    );
    assert!(
        emu_cfg
            .resolve_subteam_threads_per_virtual_chip(
                PhysicalCoreCount(8),
                VirtualSpmdShardCount(4)
            )
            .is_err()
    );
    assert_eq!(parse_emulated_hbm_quota_from_init_args(None), None);
    assert_eq!(
        parse_emulated_hbm_quota_from_init_args(Some("--xla_tpu_host_isa=auto")),
        None
    );
    assert_eq!(
        parse_emulated_hbm_quota_from_init_args(Some("--xla_tpu_emulated_hbm_limit_mib")),
        None
    );
    assert_eq!(
        parse_emulated_hbm_quota_from_init_args(Some("--xla_tpu_emulated_hbm_limit_mib=128")),
        Some(EmulatedHbmQuotaBytes(128 * 1024 * 1024))
    );
    let _ = resolved_emulated_hbm_quota_override_fast();
}
