//! Staging fault propagation, `IMEM`/`CMEM` residency, authenticated HIB graduation, and silicon lease tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::proto::{ProgramRelocationProtoExt as _, ProtoSchemaMessage as _};

/// Exercises `execute_pipelined_mxu_ici_collective_overlap` timeout error, unelided GEMM scheduling/upload errors, zero-byte BAR2 pinning rejection,
///
/// `tc_match && !sc_match` with `HBM_IMEM_TENSORCORE_BASE` `CMEM` upload, and `HalBackend::Simulated` VPU profile query.
#[test]
#[allow(clippy::too_many_lines)]
fn test_linux_hal_staging_fault_propagation_and_base_imem_cmem_residency() -> LibTpuResult<()> {
    /// Fault-injecting [`SyscallProvider`] failing BAR2 MMIO ring writes on demand.
    #[derive(Debug)]
    struct FaultingRingSyscalls {
        /// Whether `mmio_write_u64` should fail.
        fail_writes: bool,
    }

    impl SyscallProvider for FaultingRingSyscalls {
        fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
            Ok(11)
        }
        fn ioctl_device(&self, _fd: i32, _req: u64, _sz: usize) -> LibTpuResult<i32> {
            Ok(0)
        }
        fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
            Ok(())
        }
        fn is_hardware_emulated_device(&self) -> bool {
            self.fail_writes
        }
        fn mmio_write_u64(
            &self,
            _bar_index: u8,
            _offset: MmioOffset,
            _value: u64,
        ) -> LibTpuResult<()> {
            if self.fail_writes {
                return Err(LibTpuError::ExecutionFailed {
                    device_id: 0,
                    reason: String::from("injected ring write failure"),
                });
            }
            Ok(())
        }
    }

    let cfg = TpuInitConfig {
        generation: TpuGeneration::V6e,
        ..TpuInitConfig::default()
    };
    let sim_backend = HalBackend::Simulated(SimulatedTpuHal::new(&cfg));
    assert_eq!(
        TpuHal::hardware_vpu_transcendental_profile(&sim_backend),
        VpuTranscendentalProfile::Ieee754Full
    );

    let fault_hal = LinuxDeviceHal::open(
        KernelDriverMode::Vfio,
        FaultingRingSyscalls { fail_writes: true },
        &cfg,
    )?;
    assert!(fault_hal.pre_pin_bar2_hugepage_windows(0).is_err());

    let router = DeadlockFreeIciRouter::new(TpuGeneration::V6e, ChipCoordinates::new(2, 2, 1));
    let coords = [
        ChipCoordinates::new(0, 0, 0),
        ChipCoordinates::new(1, 0, 0),
        ChipCoordinates::new(1, 1, 0),
        ChipCoordinates::new(0, 1, 0),
    ];
    let iovas = [0x1000_0000_u64, 0x2000_0000, 0x3000_0000, 0x4000_0000];
    assert!(
        fault_hal
            .execute_pipelined_mxu_ici_collective_overlap(
                DeviceId(0),
                &router,
                crate::types::ComputeCollectiveOverlapGranularity::HardwareAsyncDmaRing,
                IciHardwareCollectiveKind::AllReduce,
                CollectiveReductionOp::Sum,
                crate::types::IciRingEpochId(1),
                0,
                &coords,
                &iovas,
                64,
                262_144,
                crate::types::SyncFlagId(2),
                Some(0),
            )
            .is_err()
    );
    assert!(
        fault_hal
            .schedule_and_stage_unelided_gemm(
                DeviceId(0),
                256,
                256,
                256,
                crate::types::ElementType::Bf16,
            )
            .is_err()
    );
    assert!(
        fault_hal
            .schedule_and_stage_unelided_gemm_with_epilogue(
                DeviceId(0),
                0,
                256,
                256,
                crate::types::ElementType::Bf16,
                crate::compiler::llo::UnelidedVpuEpilogueKind::Relu,
                crate::compiler::llo::UnelidedOutputDowncastKind::RneBf16,
            )
            .is_err()
    );
    assert!(
        fault_hal
            .schedule_and_stage_unelided_gemm_with_epilogue(
                DeviceId(0),
                256,
                256,
                256,
                crate::types::ElementType::Bf16,
                crate::compiler::llo::UnelidedVpuEpilogueKind::Relu,
                crate::compiler::llo::UnelidedOutputDowncastKind::RneBf16,
            )
            .is_err()
    );

    let emu_hal = LinuxDeviceHal::open(
        KernelDriverMode::Vfio,
        VirtualVfioGasketDevice::from_config(&cfg),
        &cfg,
    )?;
    emu_hal.sequencer_ready_devices.lock().clear();
    let prog = CompiledProgram::compile(
            "mlir",
            br"module @base_slot { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.negate %x : tensor<4xf32> return %0 : tensor<4xf32> } }",
            b"",
        )?;
    let buf_in =
        TpuHal::allocate_device_memory(&emu_hal, DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16))?;
    let buf_out =
        TpuHal::allocate_device_memory(&emu_hal, DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16))?;
    let hash64 = compute_program_resident_hash64(&prog);
    let gen_bitstream =
        prog.relocate_generation_bitstream(emu_hal.topology.generation, &[buf_in], &[buf_out]);
    let cmem_rodata = prog.serialize();
    emulator::core_engine::register_precompiled_cmem_rodata(&cmem_rodata, &prog);
    let valid_sc = SparseCoreV3Codec::encode(&SparseCoreV3Instruction {
        subcore: SparseCoreSubcoreKind::Tec,
        op: SparseCoreOp::SpmemGatherDma,
        optimizer_id: 0,
        quant_mode: 0,
        vector_lanes: 16,
        spmem_offset: 0,
        hbm3e_byte_address: 0x1000_0000,
        sync_flag_id: 1,
    })
    .to_vec();
    emu_hal.encoded_program_cache.lock().insert(
        (emu_hal.topology.generation as u8, hash64),
        Arc::new(CachedEncodedDeviceProgram {
            imem_slot_iova: HBM_IMEM_TENSORCORE_BASE,
            gen_bitstream,
            cmem_rodata,
            sc_bitstream: valid_sc,
            scratch_hbm_bytes: 0,
            scratch_slot_offsets: Vec::new(),
        }),
    );
    {
        let mut slots = emu_hal.uploaded_imem_slots.lock();
        slots.insert((DeviceId(0), HBM_IMEM_TENSORCORE_BASE), hash64);
        slots.insert((DeviceId(0), HBM_IMEM_SPARSECORE_BASE), hash64 ^ 1);
    }
    TpuHal::execute_program(&emu_hal, DeviceId(0), &prog, &[buf_in], &[buf_out])?;
    let cached_res = TpuHal::execute_program_with_cached_outputs(
        &emu_hal,
        DeviceId(0),
        &prog,
        &[buf_in],
        &[buf_out],
        64,
    )?;
    assert!(cached_res.is_some());

    // Exercise `HybridPosixHardwareBackend::try_fast_execute_imem_with_cached_outputs`,
    // default `SyscallProvider::try_fast_execute_imem_with_cached_outputs` (`None` & `Some`),
    // and `active_hugepage_stagings > 0` with unmapped secondary buffer lookup/dealloc
    let (_, hybrid_fast) = HybridPosixHardwareBackend::open_with_syscalls(
        VirtualVfioGasketDevice::from_config(&cfg),
        "/dev/accel0",
        KernelDriverMode::Gasket,
        &cfg,
    )?;
    let hybrid_hal =
        LinuxDeviceHal::open_with_path(KernelDriverMode::Gasket, "/dev/accel0", hybrid_fast, &cfg)?;
    let hb_in = TpuHal::allocate_device_memory(
        &hybrid_hal,
        DeviceId(0),
        MemoryKind::DeviceHbm,
        ByteSize(16),
    )?;
    let hb_out = TpuHal::allocate_device_memory(
        &hybrid_hal,
        DeviceId(0),
        MemoryKind::DeviceHbm,
        ByteSize(16),
    )?;
    hybrid_hal.ensure_host_dma_staging_mapped(DeviceId(0), hb_in, 4096)?;
    TpuHal::write_device_memory(&hybrid_hal, DeviceId(0), hb_out, &[0_u8; 16])?;
    let mut hb_read = [0_u8; 16];
    TpuHal::read_device_memory(&hybrid_hal, DeviceId(0), hb_out, &mut hb_read)?;
    let hb_cached = TpuHal::execute_program_with_cached_outputs(
        &hybrid_hal,
        DeviceId(0),
        &prog,
        &[hb_in],
        &[hb_out],
        64,
    )?;
    assert!(hb_cached.is_some());
    let res_slot = hybrid_hal
        .resident_programs
        .lock()
        .get(&DeviceId(0))
        .map_or((HBM_IMEM_TENSORCORE_BASE, 64, 0, 0), |r| {
            (r.imem_iova, r.imem_len, r.cmem_len, r.sc_len)
        });
    assert!(
        hybrid_hal
            .syscalls
            .try_fast_execute_imem(
                DeviceId(0),
                res_slot.0,
                res_slot.1,
                res_slot.2,
                res_slot.3,
                &[(hb_in.0, 16)],
                &[(hb_out.0, 16)],
                9,
                false,
            )?
            .is_some()
    );
    TpuHal::deallocate_device_memory(&hybrid_hal, DeviceId(0), hb_out)?;
    TpuHal::deallocate_device_memory(&hybrid_hal, DeviceId(0), hb_in)?;

    {
        /// Minimal mock [`SyscallProvider`] exercising default `try_fast_execute_imem_with_cached_outputs` branches.
        #[derive(Debug)]
        struct SyncOnlyMockSys(Option<u64>);
        impl SyscallProvider for SyncOnlyMockSys {
            fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
                Ok(3)
            }
            fn ioctl_device(&self, _fd: i32, _req: u64, _sz: usize) -> LibTpuResult<i32> {
                Ok(0)
            }
            fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
                Ok(())
            }
            fn try_fast_execute_imem(
                &self,
                _device_id: DeviceId,
                _imem_base: u64,
                _imem_len: usize,
                _cmem_len: usize,
                _sc_len: usize,
                _inputs: &[(u64, usize)],
                _outputs: &[(u64, usize)],
                _completion_seq: u32,
                _signal_irq: bool,
            ) -> LibTpuResult<Option<u64>> {
                match self.0 {
                    Some(0) => Err(LibTpuError::DeviceNotFound { device_id: 99 }),
                    other => Ok(other),
                }
            }
        }
        assert_eq!(
            SyncOnlyMockSys(None).try_fast_execute_imem_with_cached_outputs(
                DeviceId(0),
                0,
                0,
                0,
                0,
                &[],
                &[],
                1,
                false,
                64
            )?,
            None
        );
        assert_eq!(
            SyncOnlyMockSys(Some(7)).try_fast_execute_imem_with_cached_outputs(
                DeviceId(0),
                0,
                0,
                0,
                0,
                &[],
                &[],
                1,
                false,
                64
            )?,
            Some((7, None))
        );
        assert!(
            SyncOnlyMockSys(Some(0))
                .try_fast_execute_imem_with_cached_outputs(
                    DeviceId(0),
                    0,
                    0,
                    0,
                    0,
                    &[],
                    &[],
                    1,
                    false,
                    64
                )
                .is_err()
        );
    }

    TpuHal::deallocate_device_memory(&emu_hal, DeviceId(0), buf_in)?;
    TpuHal::deallocate_device_memory(&emu_hal, DeviceId(0), buf_out)?;
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_graduate_authenticated_bare_metal_hib_all_branches() -> LibTpuResult<()> {
    let init_cfg = TpuInitConfig {
        generation: TpuGeneration::V6e,
        chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
        ..TpuInitConfig::default()
    };
    let hal = LinuxDeviceHal::open(
        KernelDriverMode::Vfio,
        VirtualVfioGasketDevice::from_config(&init_cfg),
        &init_cfg,
    )?;
    assert_eq!(
        hal.active_hib_security_state(DeviceId(0)),
        crate::types::HibSiliconSecurityState::HypervisorGatedGuest
    );
    assert_eq!(
        hal.active_dispatch_mode_provenance(DeviceId(0)),
        "host_simd_fallback"
    );

    // 1. `ForceDisable` returns `HypervisorGatedGuest` + `"host_simd_fallback"`
    let disabled_rep = hal.graduate_authenticated_bare_metal_hib(
        DeviceId(0),
        crate::config::HardwareDispatchMode::ForceDisable,
        None,
        None,
        None,
    )?;
    assert_eq!(
        disabled_rep.final_security_state,
        crate::types::HibSiliconSecurityState::HypervisorGatedGuest
    );
    assert_eq!(disabled_rep.dispatch_mode_provenance, "host_simd_fallback");

    // 2. Emulated canonical image discovery (`firmware_dir = None`, `explicit_firmware_path = None`)
    let emu_rep = hal.graduate_authenticated_bare_metal_hib(
        DeviceId(0),
        crate::config::HardwareDispatchMode::Auto,
        None,
        None,
        None,
    )?;
    assert_eq!(
        emu_rep.final_security_state,
        crate::types::HibSiliconSecurityState::AuthenticatedBareMetal
    );
    assert_eq!(
        hal.active_dispatch_mode_provenance(DeviceId(0)),
        "bare_metal_ungated_mxu_asic"
    );

    // 3. Synthetic `sysfs` + `firmware_dir` covering missing firmware (`Auto` fallback + `ForceEnable` error),
    //    signed `.fw` discovery (`ghostfish_hib.fw`), directory-read error, explicit override path (`Ok` + `Err`),
    //    and `PreUngatedWarmSilicon` provenance (`"physical_mxu_asic"`).
    let scratch = std::env::temp_dir().join(format!("libtpu_auth_hib_hal_{}", std::process::id()));
    let sysfs_accel = scratch.join("sysfs_accel");
    let accel0_dev = sysfs_accel.join("accel0").join("device");
    let empty_fw_dir = scratch.join("empty_fw");
    let populated_fw_dir = scratch.join("populated_fw");
    std::fs::create_dir_all(&accel0_dev).ok();
    std::fs::create_dir_all(&empty_fw_dir).ok();
    std::fs::create_dir_all(&populated_fw_dir).ok();
    std::fs::write(accel0_dev.join("reset_on_open"), b"1\n").ok();
    std::fs::write(accel0_dev.join("is_device_owned"), b"0\n").ok();

    // Fresh virtual device with zeroed `clock_island_status_csr` simulating a hypervisor-gated guest
    let fresh_hal = LinuxDeviceHal::open(
        KernelDriverMode::Vfio,
        VirtualVfioGasketDevice::from_config(&init_cfg),
        &init_cfg,
    )?;
    let v6_rmap_init = ChipRegisterMap::for_generation(TpuGeneration::V6e);
    fresh_hal
        .syscalls
        .mmio_write_u64(0, MmioOffset(v6_rmap_init.clock_island_status_csr), 0)?;
    fresh_hal.write_bar0_csr(v6_rmap_init.clock_island_status_csr, 0);

    let guest_auto = fresh_hal.graduate_authenticated_bare_metal_hib(
        DeviceId(0),
        crate::config::HardwareDispatchMode::Auto,
        Some(&sysfs_accel),
        Some(&empty_fw_dir),
        None,
    )?;
    assert_eq!(
        guest_auto.final_security_state,
        crate::types::HibSiliconSecurityState::HypervisorGatedGuest
    );
    assert_eq!(
        read_sysfs_accel_flag(&sysfs_accel, 0, "reset_on_open"),
        Some(1)
    );
    verify_sysfs_devices_unowned(&sysfs_accel, 1)?;

    assert!(matches!(
        fresh_hal.graduate_authenticated_bare_metal_hib(
            DeviceId(0),
            crate::config::HardwareDispatchMode::ForceEnable,
            Some(&sysfs_accel),
            Some(&empty_fw_dir),
            None,
        ),
        Err(LibTpuError::AuthenticatedHibFirmwareError(_))
    ));

    // Directory masquerading as `ghostfish_hib.fw` exercises `read(signed_hib_firmware)` IO error
    let dir_fw_root = scratch.join("dir_fw");
    std::fs::create_dir_all(dir_fw_root.join("ghostfish_hib.fw")).ok();
    assert!(matches!(
        fresh_hal.graduate_authenticated_bare_metal_hib(
            DeviceId(0),
            crate::config::HardwareDispatchMode::Auto,
            None,
            Some(&dir_fw_root),
            None,
        ),
        Err(LibTpuError::HardwareIoError { .. })
    ));

    // Missing explicit override path exercises `read(LIBTPU_HIB_FIRMWARE_PATH)` IO error
    let missing_override = scratch.join("nonexistent_hib.fw");
    assert!(matches!(
        fresh_hal.graduate_authenticated_bare_metal_hib(
            DeviceId(0),
            crate::config::HardwareDispatchMode::Auto,
            None,
            Some(&empty_fw_dir),
            Some(&missing_override),
        ),
        Err(LibTpuError::HardwareIoError { .. })
    ));

    // Valid signed `ghostfish_hib.fw` in `populated_fw_dir` and via explicit override path
    let signed_v6 =
        AuthenticatedHibFirmwareDescriptor::canonical_signed_firmware_image(TpuGeneration::V6e);
    let fw_file = populated_fw_dir.join("ghostfish_hib.fw");
    std::fs::write(&fw_file, signed_v6).ok();
    let dir_grad = fresh_hal.graduate_authenticated_bare_metal_hib(
        DeviceId(0),
        crate::config::HardwareDispatchMode::ForceEnable,
        Some(&sysfs_accel),
        Some(&populated_fw_dir),
        None,
    )?;
    assert_eq!(
        dir_grad.final_security_state,
        crate::types::HibSiliconSecurityState::AuthenticatedBareMetal
    );

    let override_hal = LinuxDeviceHal::open(
        KernelDriverMode::Vfio,
        VirtualVfioGasketDevice::from_config(&init_cfg),
        &init_cfg,
    )?;
    let override_grad = override_hal.graduate_authenticated_bare_metal_hib(
        DeviceId(0),
        crate::config::HardwareDispatchMode::ForceEnable,
        Some(&sysfs_accel),
        Some(&empty_fw_dir),
        Some(&fw_file),
    )?;
    assert_eq!(
        override_grad.final_security_state,
        crate::types::HibSiliconSecurityState::AuthenticatedBareMetal
    );
    assert_eq!(
        override_hal
            .graduate_authenticated_bare_metal_hib(
                DeviceId(0),
                crate::config::HardwareDispatchMode::ForceEnable,
                Some(&sysfs_accel),
                Some(&empty_fw_dir),
                Some(&fw_file),
            )?
            .initial_security_state,
        crate::types::HibSiliconSecurityState::AuthenticatedBareMetal
    );

    // `PreUngatedWarmSilicon` branch on `warm_hal` verifies `"physical_mxu_asic"` provenance
    let warm_hal = LinuxDeviceHal::open(
        KernelDriverMode::Vfio,
        VirtualVfioGasketDevice::from_config(&init_cfg),
        &init_cfg,
    )?;
    let v6_rmap = ChipRegisterMap::for_generation(TpuGeneration::V6e);
    let v6_desc = AuthenticatedHibFirmwareDescriptor::for_generation(TpuGeneration::V6e);
    std::fs::write(accel0_dev.join("reset_on_open"), b"0\n").ok();
    warm_hal.syscalls.mmio_write_u64(
        0,
        MmioOffset(v6_rmap.clock_island_status_csr),
        v6_desc.required_clock_islands.0,
    )?;
    let warm_rep = warm_hal.graduate_authenticated_bare_metal_hib(
        DeviceId(0),
        crate::config::HardwareDispatchMode::Auto,
        Some(&sysfs_accel),
        Some(&empty_fw_dir),
        None,
    )?;
    assert_eq!(
        warm_rep.final_security_state,
        crate::types::HibSiliconSecurityState::PreUngatedWarmSilicon
    );
    assert_eq!(
        warm_hal.active_dispatch_mode_provenance(DeviceId(0)),
        "physical_mxu_asic"
    );
    assert_eq!(
        resolve_hib_firmware_override_from_values(None, Some(std::ffi::OsString::from(""))),
        None
    );
    assert_eq!(
        resolve_hib_firmware_override_from_values(
            None,
            Some(std::ffi::OsString::from("/tmp/from_env.fw"))
        ),
        Some(std::path::PathBuf::from("/tmp/from_env.fw"))
    );
    let _ = warm_hal.close();
    std::fs::remove_dir_all(&scratch).ok();
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_linux_hal_pre_ungated_silicon_lease_all_branches() -> LibTpuResult<()> {
    let init_cfg = TpuInitConfig {
        generation: TpuGeneration::V6e,
        chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
        ..TpuInitConfig::default()
    };
    let scratch = std::env::temp_dir().join(format!("libtpu_lease_hal_{}", std::process::id()));
    let sysfs_accel = scratch.join("sysfs_accel");
    let accel0_dev = sysfs_accel.join("accel0").join("device");
    std::fs::create_dir_all(&accel0_dev).ok();
    std::fs::write(accel0_dev.join("reset_on_open"), b"0\n").ok();

    let hal = LinuxDeviceHal::open(
        KernelDriverMode::Vfio,
        VirtualVfioGasketDevice::from_config(&init_cfg),
        &init_cfg,
    )?;
    // 1. Direct kernel open on gated guest (`require_ungated = false` -> `Ok`, `require_ungated = true` -> `Err`)
    let guest_rep =
        hal.negotiate_pre_ungated_silicon_lease(DeviceId(0), Some(&sysfs_accel), None, false)?;
    assert_eq!(
        guest_rep.lease_mode,
        crate::types::SiliconClockLeaseMode::DirectKernelOpen
    );
    assert!(matches!(
        hal.negotiate_pre_ungated_silicon_lease(DeviceId(0), Some(&sysfs_accel), Some(""), true),
        Err(LibTpuError::PreUngatedSiliconLeaseError(_))
    ));

    // 2. Graduate bare-metal HIB -> `VendorSignedHibColdBoot` & `InheritedVfioDaemonLease`
    let _ = hal.graduate_authenticated_bare_metal_hib(
        DeviceId(0),
        crate::config::HardwareDispatchMode::Auto,
        None,
        None,
        None,
    )?;
    let cold_rep =
        hal.negotiate_pre_ungated_silicon_lease(DeviceId(0), Some(&sysfs_accel), None, true)?;
    assert_eq!(
        cold_rep.lease_mode,
        crate::types::SiliconClockLeaseMode::VendorSignedHibColdBoot
    );

    let lease_sock = scratch.join("vfio_lease.sock");
    std::fs::write(&lease_sock, b"fd=42,epoch=9\n").ok();
    let sock_str = lease_sock.to_string_lossy().into_owned();
    let inherited_rep = hal.negotiate_pre_ungated_silicon_lease(
        DeviceId(0),
        Some(&sysfs_accel),
        Some(&sock_str),
        true,
    )?;
    assert_eq!(
        inherited_rep.lease_mode,
        crate::types::SiliconClockLeaseMode::InheritedVfioDaemonLease
    );
    assert_eq!(
        inherited_rep.inherited_fd,
        Some(crate::types::VfioContainerLeaseFd(42))
    );
    assert_eq!(
        inherited_rep.lease_epoch,
        crate::types::SiliconLeaseEpoch(9)
    );

    // 3. Missing socket, malformed packet, negative lease FD, and `PCIE_DEVSTA_UNSUPP_REQ` fault
    let missing_sock = scratch.join("missing.sock").to_string_lossy().into_owned();
    assert!(matches!(
        hal.negotiate_pre_ungated_silicon_lease(
            DeviceId(0),
            Some(&sysfs_accel),
            Some(&missing_sock),
            false,
        ),
        Err(LibTpuError::PreUngatedSiliconLeaseError(_))
    ));
    std::fs::write(&lease_sock, b"invalid_packet\n").ok();
    assert!(matches!(
        hal.negotiate_pre_ungated_silicon_lease(
            DeviceId(0),
            Some(&sysfs_accel),
            Some(&sock_str),
            false,
        ),
        Err(LibTpuError::PreUngatedSiliconLeaseError(_))
    ));
    std::fs::write(&lease_sock, b"fd=-3,epoch=10\n").ok();
    assert!(matches!(
        hal.negotiate_pre_ungated_silicon_lease(
            DeviceId(0),
            Some(&sysfs_accel),
            Some(&sock_str),
            false,
        ),
        Err(LibTpuError::PreUngatedSiliconLeaseError(_))
    ));

    // Write `PCIe` config space with `PCIE_DEVSTA_UNSUPP_REQ` (`0x0008`) at offset `0x7A` (`PCI_EXP + 0x0A`)
    let mut cfg_bytes = vec![0_u8; 256];
    cfg_bytes.get_mut(0x06).into_iter().for_each(|b| *b = 0x10);
    cfg_bytes.get_mut(0x34).into_iter().for_each(|b| *b = 0x70);
    cfg_bytes.get_mut(0x70).into_iter().for_each(|b| *b = 0x10);
    cfg_bytes.get_mut(0x7A).into_iter().for_each(|b| *b = 0x08);
    std::fs::write(accel0_dev.join("config"), &cfg_bytes).ok();
    assert!(matches!(
        hal.negotiate_pre_ungated_silicon_lease(DeviceId(0), Some(&sysfs_accel), None, false),
        Err(LibTpuError::PreUngatedSiliconLeaseError(_))
    ));

    let _ = hal.close();
    std::fs::remove_dir_all(&scratch).ok();
    Ok(())
}

#[test]
fn test_linux_hal_sparsecore_spmem_overlap_port() -> LibTpuResult<()> {
    use crate::compiler::sparsecore::SparseCoreSpmemOverlapPort as _;
    let cfg = TpuInitConfig {
        generation: TpuGeneration::V6e,
        ..TpuInitConfig::default()
    };
    let hal = LinuxDeviceHal::open(
        KernelDriverMode::Vfio,
        VirtualVfioGasketDevice::from_config(&cfg),
        &cfg,
    )?;
    let sem = crate::types::TcScOverlapSemaphorePair::new(
        crate::types::SyncFlagId(4),
        crate::types::SyncFlagId(5),
    )?;
    let mut port = hal.sparsecore_spmem_overlap_port(DeviceId(0));
    port.stage_banked_subcore_spmem(
        0,
        crate::types::SpmemByteOffset(0x200),
        4096,
        &[0xAA_u8; 24],
    )?;
    port.stage_banked_subcore_spmem(1, crate::types::SpmemByteOffset(0x200), 4096, &[])?;
    let hs =
        port.signal_and_await_tc_sc_overlap(sem, crate::types::SparseCoreSubcoreMask::ALL_FOUR, 1)?;
    assert_ne!(hs, 0);
    assert!(matches!(
        port.stage_banked_subcore_spmem(4, crate::types::SpmemByteOffset(0), 64, &[]),
        Err(LibTpuError::SparseCoreSpmemOverlapError(_))
    ));
    assert!(matches!(
        port.stage_banked_subcore_spmem(0, crate::types::SpmemByteOffset(600_000), 4096, &[]),
        Err(LibTpuError::SparseCoreSpmemOverlapError(_))
    ));
    let mut deadlocked = port.with_simulated_sync_deadlock(true);
    assert!(matches!(
        deadlocked.signal_and_await_tc_sc_overlap(
            sem,
            crate::types::SparseCoreSubcoreMask::ALL_FOUR,
            1,
        ),
        Err(LibTpuError::SparseCoreSpmemOverlapError(_))
    ));
    let _ = hal.close();

    let cfg_v5e = TpuInitConfig {
        generation: TpuGeneration::V5e,
        ..TpuInitConfig::default()
    };
    let hal_v5e = LinuxDeviceHal::with_raw_fd(
        KernelDriverMode::Vfio,
        MockKernelSyscalls::default(),
        3,
        &cfg_v5e,
    );
    let mut port_v5e = hal_v5e.sparsecore_spmem_overlap_port(DeviceId(0));
    port_v5e.stage_banked_subcore_spmem(0, crate::types::SpmemByteOffset(0x100), 4096, &[])?;
    assert!(matches!(
        port_v5e.stage_banked_subcore_spmem(0, crate::types::SpmemByteOffset(262_144), 4096, &[],),
        Err(LibTpuError::SparseCoreSpmemOverlapError(_))
    ));

    // Cover `LinuxDeviceHal::allocate_device_memory` explicit `emulated_hbm_quota_override` (`Ok` + `Err`)
    // and non-emulated (`is_hardware_emulated_device() == false`) `OutOfMemory` passthrough.
    {
        /// Minimal [`SyscallProvider`] with configurable `is_hardware_emulated_device()`.
        #[derive(Debug)]
        struct ConfigurableEmulSyscalls(bool);
        impl SyscallProvider for ConfigurableEmulSyscalls {
            fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
                Ok(9)
            }
            fn ioctl_device(&self, _fd: i32, _req: u64, _sz: usize) -> LibTpuResult<i32> {
                Ok(0)
            }
            fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
                Ok(())
            }
            fn is_hardware_emulated_device(&self) -> bool {
                self.0
            }
            fn mmio_write_u64(
                &self,
                _bar_index: u8,
                _offset: MmioOffset,
                _value: u64,
            ) -> LibTpuResult<()> {
                Ok(())
            }
            fn mmio_read_u64(&self, _bar_index: u8, _offset: MmioOffset) -> LibTpuResult<u64> {
                Ok(0)
            }
        }

        let mut cfg_quota = TpuInitConfig::default();
        cfg_quota.apply_init_args("--xla_tpu_emulated_hbm_limit_mib=1")?;
        let hal_quota = LinuxDeviceHal::with_raw_fd(
            KernelDriverMode::Gasket,
            ConfigurableEmulSyscalls(true),
            4,
            &cfg_quota,
        );
        let q_ok =
            hal_quota.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;
        assert!(matches!(
            hal_quota.allocate_device_memory(
                DeviceId(0),
                MemoryKind::DeviceHbm,
                ByteSize(2 * 1024 * 1024),
            ),
            Err(LibTpuError::EmulatedHbmQuotaExceededError(_))
        ));
        hal_quota.deallocate_device_memory(DeviceId(0), q_ok)?;

        let hal_non_emul = LinuxDeviceHal::with_raw_fd(
            KernelDriverMode::Gasket,
            ConfigurableEmulSyscalls(false),
            5,
            &TpuInitConfig::default(),
        );
        assert!(matches!(
            hal_non_emul.allocate_device_memory(
                DeviceId(0),
                MemoryKind::DeviceHbm,
                ByteSize(usize::MAX / 2),
            ),
            Err(LibTpuError::OutOfMemory { .. })
        ));
    }
    Ok(())
}
