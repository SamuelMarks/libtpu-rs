//! `SparseCore` `SPMEM` overlap port, HIB interrupt fallbacks, and `v5p` poisoned doorbell tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::proto::{ProgramRelocationProtoExt as _, ProtoSchemaMessage as _};

#[test]
#[allow(clippy::too_many_lines)]
fn test_linux_hal_hib_port_fallbacks_and_mock_same_bindings_p2p_zero() -> LibTpuResult<()> {
    use crate::hal::AuthenticatedHibAttachPort as _;

    /// Mock `SyscallProvider` reporting both emulated device and real POSIX driver flags.
    #[derive(Debug)]
    struct EmulatedPosixMock(MockKernelSyscalls);
    impl SyscallProvider for EmulatedPosixMock {
        fn open_device(&self, path: &str) -> LibTpuResult<i32> {
            self.0.open_device(path)
        }
        fn ioctl_device(&self, fd: i32, request: u64, payload_size: usize) -> LibTpuResult<i32> {
            self.0.ioctl_device(fd, request, payload_size)
        }
        fn close_device(&self, fd: i32) -> LibTpuResult<()> {
            self.0.close_device(fd)
        }
        fn is_hardware_emulated_device(&self) -> bool {
            true
        }
        fn is_real_posix_kernel_driver(&self) -> bool {
            true
        }
    }

    let cfg = TpuInitConfig {
        generation: TpuGeneration::V6e,
        chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
        ..TpuInitConfig::default()
    };
    let mock_hal = LinuxDeviceHal::with_raw_fd(
        KernelDriverMode::Vfio,
        MockKernelSyscalls::default(),
        3,
        &cfg,
    );
    let hib_mock = LinuxHalAuthenticatedHibPort {
        hal: &mock_hal,
        firmware_dir: None,
    };
    let paths = hib_mock.searched_hib_firmware_paths(
        TpuGeneration::V6e,
        Some(std::path::Path::new("/tmp/override_ghostfish_hib.fw")),
    );
    assert_eq!(paths.len(), 2);
    assert_eq!(
        hib_mock.discover_signed_hib_firmware(TpuGeneration::V6e, None)?,
        None
    );

    let emu_posix_hal = LinuxDeviceHal::with_raw_fd(
        KernelDriverMode::Vfio,
        EmulatedPosixMock(MockKernelSyscalls::default()),
        4,
        &cfg,
    );
    let hib_emu_posix = LinuxHalAuthenticatedHibPort {
        hal: &emu_posix_hal,
        firmware_dir: None,
    };
    assert_eq!(
        hib_emu_posix.discover_signed_hib_firmware(TpuGeneration::V6e, None)?,
        None
    );

    let add_mlir = b"module @m { func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32> return %0 : tensor<4xf32> } }";
    let prog = CompiledProgram::compile("mlir", add_mlir, b"")?;
    let in_buf =
        mock_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;
    let out_buf =
        mock_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;
    mock_hal.execute_program(DeviceId(0), &prog, &[in_buf], &[out_buf])?;
    mock_hal.execute_program(DeviceId(0), &prog, &[in_buf], &[out_buf])?;

    let zero_p2p = mock_hal.load_file_slice_to_device_p2p(
        DeviceId(0),
        out_buf,
        std::path::Path::new("/tmp/libtpu_zero_len_linux.safetensors"),
        0,
        0,
        false,
    )?;
    assert_eq!(zero_p2p.bytes_transferred, 0);

    let hib_done0 = mock_hal.submit_bare_metal_hib_command_ring_msix(
        DeviceId(0),
        0,
        crate::types::HibCommandQueueTail(3),
        crate::types::HibDoorbellEpoch(7),
        EventFdHandle(14),
        crate::types::PcieCompletionTimeoutUs(25_000),
    )?;
    assert_eq!(hib_done0.settled_head, crate::types::HibCommandQueueHead(3));
    let hib_done1 = mock_hal.submit_bare_metal_hib_command_ring_msix(
        DeviceId(0),
        1,
        crate::types::HibCommandQueueTail(4),
        crate::types::HibDoorbellEpoch(8),
        EventFdHandle(15),
        crate::types::PcieCompletionTimeoutUs(25_000),
    )?;
    assert_eq!(hib_done1.core_id, 1);
    assert!(matches!(
        mock_hal.submit_bare_metal_hib_command_ring_msix(
            DeviceId(0),
            0,
            crate::types::HibCommandQueueTail(5),
            crate::types::HibDoorbellEpoch(9),
            EventFdHandle(-1),
            crate::types::PcieCompletionTimeoutUs(25_000),
        ),
        Err(LibTpuError::HibCommandRingInterruptError(_))
    ));
    {
        use crate::hal::HibInterruptCompletionPort as _;
        let mut manual_port = LinuxHalHibInterruptPort {
            hal: &mock_hal,
            bound_eventfds: [None, None],
            simulated_pcie_devsta: 0,
            auto_advance_head: false,
        };
        assert!(matches!(
            manual_port.submit_hib_command_and_await_msix(
                DeviceId(0),
                0,
                crate::types::HibCommandQueueTail(9),
                crate::types::HibDoorbellEpoch(10),
                crate::types::PcieCompletionTimeoutUs(5_000),
            ),
            Err(LibTpuError::HibCommandRingInterruptError(_))
        ));
        let _ = manual_port.bind_msix_completion_eventfd(DeviceId(0), 0, EventFdHandle(16))?;
        assert!(matches!(
            manual_port.submit_hib_command_and_await_msix(
                DeviceId(0),
                0,
                crate::types::HibCommandQueueTail(9),
                crate::types::HibDoorbellEpoch(10),
                crate::types::PcieCompletionTimeoutUs(0),
            ),
            Err(LibTpuError::HibCommandRingInterruptError(_))
        ));
        assert!(matches!(
            manual_port.submit_hib_command_and_await_msix(
                DeviceId(0),
                0,
                crate::types::HibCommandQueueTail(9),
                crate::types::HibDoorbellEpoch(10),
                crate::types::PcieCompletionTimeoutUs(5_000),
            ),
            Err(LibTpuError::HibCommandRingInterruptError(_))
        ));
        manual_port.simulated_pcie_devsta = PCIE_DEVSTA_FATAL_ERR;
        assert!(matches!(
            manual_port.submit_hib_command_and_await_msix(
                DeviceId(0),
                0,
                crate::types::HibCommandQueueTail(9),
                crate::types::HibDoorbellEpoch(11),
                crate::types::PcieCompletionTimeoutUs(5_000),
            ),
            Err(LibTpuError::HibCommandRingInterruptError(_))
        ));
    }

    mock_hal.deallocate_device_memory(DeviceId(0), in_buf)?;
    mock_hal.deallocate_device_memory(DeviceId(0), out_buf)?;

    let p2_sysfs =
        std::env::temp_dir().join(format!("libtpu_linux_hal_acs_{}", std::process::id()));
    assert!(matches!(
        mock_hal.probe_bare_metal_pcie_acs_p2p_topology(
            &p2_sysfs,
            "0000:81:00.0",
            DeviceId(99),
            false,
        ),
        Err(LibTpuError::DeviceNotFound { .. })
    ));
    let non_strict_acs = mock_hal.probe_bare_metal_pcie_acs_p2p_topology(
        &p2_sysfs,
        "0000:81:00.0",
        DeviceId(0),
        false,
    )?;
    assert_eq!(
        non_strict_acs.distance_class,
        crate::types::PcieP2pDistanceClass::CrossSocketHostBounceRequired
    );
    assert!(matches!(
        mock_hal.probe_bare_metal_pcie_acs_p2p_topology(
            &p2_sysfs,
            "0000:81:00.0",
            DeviceId(0),
            true,
        ),
        Err(LibTpuError::PcieAcsP2pTopologyError(_))
    ));

    // Phase 4 §7.1: `submit_authenticated_sparsecore_doorbell_ring` across V2/V3, ping/pong, and errors
    let sc_sem = crate::types::TcScOverlapSemaphorePair::new(
        crate::types::SyncFlagId(4),
        crate::types::SyncFlagId(5),
    )?;
    assert!(matches!(
        mock_hal.submit_authenticated_sparsecore_doorbell_ring(
            DeviceId(99),
            0,
            0x0F,
            1,
            64,
            &[0_u8; 24],
            sc_sem,
        ),
        Err(LibTpuError::DeviceNotFound { .. })
    ));
    // Default `HypervisorGatedGuest` -> `SparseCoreHardwareDoorbellError`
    mock_hal.hib_security_states.lock().insert(
        DeviceId(0),
        crate::types::HibSiliconSecurityState::HypervisorGatedGuest,
    );
    assert!(matches!(
        mock_hal.submit_authenticated_sparsecore_doorbell_ring(
            DeviceId(0),
            0,
            0x0F,
            1,
            64,
            &[0_u8; 24],
            sc_sem,
        ),
        Err(LibTpuError::SparseCoreHardwareDoorbellError(_))
    ));
    // Ungate `DeviceId(0)` as `AuthenticatedBareMetal`
    mock_hal.hib_security_states.lock().insert(
        DeviceId(0),
        crate::types::HibSiliconSecurityState::AuthenticatedBareMetal,
    );
    let sc_stride = if matches!(
        mock_hal.topology.generation,
        TpuGeneration::V6e | TpuGeneration::V7x
    ) {
        24_usize
    } else {
        16_usize
    };
    let valid_ring = vec![0xAA_u8; sc_stride * 2];
    assert_eq!(
        mock_hal.submit_authenticated_sparsecore_doorbell_ring(
            DeviceId(0),
            0,
            0x0F,
            1,
            64,
            &valid_ring,
            sc_sem,
        )?,
        2
    );
    assert_eq!(
        mock_hal.submit_authenticated_sparsecore_doorbell_ring(
            DeviceId(0),
            1,
            0xF0,
            2,
            64,
            &valid_ring,
            sc_sem,
        )?,
        2
    );
    for (bad_sc, bad_max, bad_payload) in [
        (4_u8, 64_u32, valid_ring.as_slice()),
        (0, 0, valid_ring.as_slice()),
        (0, 64, &[][..]),
        (0, 64, &[1_u8; 7][..]),
        (0, 1, valid_ring.as_slice()),
    ] {
        assert!(matches!(
            mock_hal.submit_authenticated_sparsecore_doorbell_ring(
                DeviceId(0),
                bad_sc,
                0x0F,
                1,
                bad_max,
                bad_payload,
                sc_sem,
            ),
            Err(LibTpuError::SparseCoreHardwareDoorbellError(_))
        ));
    }
    Ok(())
}

/// Exercises `LinuxHalHibInterruptPort` out-of-range `core_id` and `ioctl` registration failure,
///
/// `V5p` (`SparseCore` V2) and poisoned-device `submit_authenticated_sparsecore_doorbell_ring` branches, and `LinuxHalSparseCoreSpmemOverlapPort` `IMEM` upload error propagation.
///
/// # Errors
///
/// Returns [`LibTpuError`] if valid `MSI-X` binding or `V5p` `SparseCore` doorbell submission fails.
#[test]
#[allow(clippy::too_many_lines)]
fn test_linux_hal_hib_msix_error_v5p_poisoned_doorbell_and_spmem_upload_err() -> LibTpuResult<()> {
    use crate::compiler::sparsecore::SparseCoreSpmemOverlapPort as _;
    use crate::hal::HibInterruptCompletionPort as _;

    /// Mock [`SyscallProvider`] enabling emulated `HBM` DMA uploads while propagating `fd < 0` `EBADF`.
    #[derive(Debug)]
    struct EmulatedIoctlMock(
        /// Underlying [`MockKernelSyscalls`] provider.
        MockKernelSyscalls,
    );
    impl SyscallProvider for EmulatedIoctlMock {
        fn open_device(&self, path: &str) -> LibTpuResult<i32> {
            self.0.open_device(path)
        }
        fn ioctl_device(&self, fd: i32, request: u64, payload_size: usize) -> LibTpuResult<i32> {
            self.0.ioctl_device(fd, request, payload_size)
        }
        fn close_device(&self, fd: i32) -> LibTpuResult<()> {
            self.0.close_device(fd)
        }
        fn is_hardware_emulated_device(&self) -> bool {
            true
        }
    }

    let v5p_cfg = TpuInitConfig {
        generation: TpuGeneration::V5p,
        chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
        ..TpuInitConfig::default()
    };
    let v5p_hal = LinuxDeviceHal::with_raw_fd(
        KernelDriverMode::Vfio,
        MockKernelSyscalls::default(),
        5,
        &v5p_cfg,
    );
    let bad_fd_hal = LinuxDeviceHal::with_raw_fd(
        KernelDriverMode::Vfio,
        EmulatedIoctlMock(MockKernelSyscalls::default()),
        -1,
        &v5p_cfg,
    );

    // 1. `core_id > 1` with non-negative `eventfd`, valid `TC0`/`TC1` bindings, and `ioctl` registration failure
    let mut ok_port = LinuxHalHibInterruptPort {
        hal: &v5p_hal,
        bound_eventfds: [None, None],
        simulated_pcie_devsta: 0,
        auto_advance_head: false,
    };
    assert!(matches!(
        ok_port.bind_msix_completion_eventfd(DeviceId(0), 2, EventFdHandle(16)),
        Err(LibTpuError::HibCommandRingInterruptError(_))
    ));
    assert_eq!(
        ok_port.bind_msix_completion_eventfd(DeviceId(0), 0, EventFdHandle(17))?,
        0
    );
    assert_eq!(
        ok_port.bind_msix_completion_eventfd(DeviceId(0), 1, EventFdHandle(18))?,
        1
    );

    let mut fail_port = LinuxHalHibInterruptPort {
        hal: &bad_fd_hal,
        bound_eventfds: [None, None],
        simulated_pcie_devsta: 0,
        auto_advance_head: false,
    };
    assert!(matches!(
        fail_port.bind_msix_completion_eventfd(DeviceId(0), 0, EventFdHandle(19)),
        Err(LibTpuError::HibCommandRingInterruptError(_))
    ));

    // 2. `V5p` (`is_v3 == false`) upper-bank (`0xF0`) doorbell and poisoned-device rejection
    let sc_sem = crate::types::TcScOverlapSemaphorePair::new(
        crate::types::SyncFlagId(2),
        crate::types::SyncFlagId(3),
    )?;
    v5p_hal.hib_security_states.lock().insert(
        DeviceId(0),
        crate::types::HibSiliconSecurityState::AuthenticatedBareMetal,
    );
    let v2_ring = [0xAA_u8; 32];
    assert_eq!(
        v5p_hal.submit_authenticated_sparsecore_doorbell_ring(
            DeviceId(0),
            1,
            0xF0,
            2,
            64,
            &v2_ring,
            sc_sem,
        )?,
        2
    );
    v5p_hal.device_poisons.lock().insert(
        DeviceId(0),
        Some(String::from("simulated uncorrectable ECC")),
    );
    assert!(matches!(
        v5p_hal.submit_authenticated_sparsecore_doorbell_ring(
            DeviceId(0),
            0,
            0x0F,
            1,
            64,
            &v2_ring,
            sc_sem,
        ),
        Err(LibTpuError::SparseCoreHardwareDoorbellError(_))
    ));

    // 3. `LinuxHalSparseCoreSpmemOverlapPort::stage_banked_subcore_spmem` non-empty bitstream upload failure (`?` on L8235)
    let mut sc_overlap = LinuxHalSparseCoreSpmemOverlapPort {
        hal: &bad_fd_hal,
        device_id: DeviceId(0),
        simulate_sync_deadlock: false,
    };
    assert!(matches!(
        sc_overlap.stage_banked_subcore_spmem(
            0,
            crate::types::SpmemByteOffset(0),
            64,
            &[0x55_u8; 16],
        ),
        Err(LibTpuError::IoctlFailed { .. })
    ));
    Ok(())
}
