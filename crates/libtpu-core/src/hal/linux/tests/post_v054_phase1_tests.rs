//! Post-`v0.0.54` Phase 1 unit tests covering authenticated HIB microcode/lease graduation,
//! `MXU0..MXU3` triple-buffered VLIW schedules, `x86_64` `AVX-512_BF16`/`AMX-BF16` activation,
//! bare-metal `PCIe` Gen4/Gen5 x16 P2P validation, and double-buffered `GasketAttWindowSlot` H2D.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::compiler::llo::{
    SwingModuloPipeliner, UnelidedOutputDowncastKind, UnelidedVpuEpilogueKind,
};
use crate::config::{HardwareDispatchMode, TpuInitConfig};
use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::emulator::simd_microkernels::{
    decode_x86_avx512_bf16_cpuid_leaves, probe_x86_avx512_bf16_cpuid_and_xcr0,
};
use crate::hal::iommu::{
    HibDmaStagingConfig, P2pDmaBufStreamPort as _, PhysicalHibDmaEngine, VfioBar2ApertureRegistry,
};
use crate::hal::{
    HostAmxTileLifecycle, KernelDriverMode, LinuxDeviceHal, MappedBarAperture,
    MsiXInterruptReactor, PhysicalHbmPartitionMap, PhysicalHbmRegionKind, PhysicalMmioTransport,
    PosixKernelDriverBackend, SiliconMmioTransport, SyscallProvider,
};
use crate::types::{
    ByteSize, DeviceId, ElementType, HibMicrocodeImageDigest, HibSiliconSecurityState,
    MxuSystolicIslandMask, PcieLinkSpeedGen, PhysicalHbmAddr, TpuGeneration,
    XfeatureTilePermissionFlags,
};

use super::MockGasketAndVfioSyscalls;

/// Verifies `decode_x86_avx512_bf16_cpuid_leaves`, `probe_x86_avx512_bf16_cpuid_and_xcr0`,
/// and `HostAmxTileLifecycle::activate_required_amx_bf16_with` across all grant and denial branches.
#[test]
fn test_post_v054_phase1_host_simd_cpuid_and_amx_permission_branches() -> LibTpuResult<()> {
    fn ok_amx_probe() -> (i64, u64, i32) {
        (0, XfeatureTilePermissionFlags::AMX_FULL.bits(), 0)
    }
    fn denied_rc_probe() -> (i64, u64, i32) {
        (-1, 0, 1)
    }
    fn denied_mask_probe() -> (i64, u64, i32) {
        (0, XfeatureTilePermissionFlags::XTILECFG.bits(), 0)
    }

    let _ = probe_x86_avx512_bf16_cpuid_and_xcr0();
    // Leaf < 7, missing OSXSAVE, missing ZMM XCR0, missing AVX512F
    assert_eq!(
        decode_x86_avx512_bf16_cpuid_leaves(6, 1 << 27, 0xE6, 1, 1 << 16, 1 << 4),
        (false, false, false)
    );
    assert_eq!(
        decode_x86_avx512_bf16_cpuid_leaves(7, 0, 0xE6, 1, 1 << 16, 1 << 4),
        (false, false, false)
    );
    assert_eq!(
        decode_x86_avx512_bf16_cpuid_leaves(7, 1 << 27, 0x06, 1, 1 << 16, 1 << 4),
        (false, false, false)
    );
    assert_eq!(
        decode_x86_avx512_bf16_cpuid_leaves(7, 1 << 27, 0xE6, 1, 0, 1 << 4),
        (false, false, false)
    );
    // AVX512F only (subleaf 0) vs full Zen 4 / Xeon AVX512F + BW/VL + BF16
    assert_eq!(
        decode_x86_avx512_bf16_cpuid_leaves(7, 1 << 27, 0xE6, 0, 1 << 16, 1 << 4),
        (true, false, false)
    );
    let full_ebx = (1_u32 << 16) | (1_u32 << 30) | (1_u32 << 31);
    assert_eq!(
        decode_x86_avx512_bf16_cpuid_leaves(7, 1 << 27, 0xE6, 1, full_ebx, 1 << 4),
        (true, true, true)
    );

    assert!(matches!(
        HostAmxTileLifecycle::activate_required_amx_bf16_with(false, ok_amx_probe),
        Err(LibTpuError::HostSimdPermissionActivationError(_))
    ));
    assert!(matches!(
        HostAmxTileLifecycle::activate_required_amx_bf16_with(true, denied_rc_probe),
        Err(LibTpuError::HostSimdPermissionActivationError(_))
    ));
    assert!(matches!(
        HostAmxTileLifecycle::activate_required_amx_bf16_with(true, denied_mask_probe),
        Err(LibTpuError::HostSimdPermissionActivationError(_))
    ));
    let granted = HostAmxTileLifecycle::activate_required_amx_bf16_with(true, ok_amx_probe)?;
    assert!(granted.contains(XfeatureTilePermissionFlags::AMX_FULL));
    let _ = HostAmxTileLifecycle::activate_required_amx_bf16();
    Ok(())
}

/// Verifies `SwingModuloPipeliner::schedule_quad_mxu_authenticated_gemm`,
/// `LinuxDeviceHal::graduate_authenticated_hib_with_lease_and_mxu_islands`, and
/// `P2pDmaBufStreamPort::validate_bare_metal_gen4_gen5_p2p_link` across all branches.
#[test]
#[allow(clippy::too_many_lines)]
fn test_post_v054_phase1_authenticated_hib_mxu_islands_and_p2p_link() -> LibTpuResult<()> {
    for (generation, expected_mask) in [
        (TpuGeneration::V5e, MxuSystolicIslandMask::DUAL_MXU),
        (TpuGeneration::V4, MxuSystolicIslandMask::QUAD_MXU),
        (TpuGeneration::V5p, MxuSystolicIslandMask::QUAD_MXU),
        (TpuGeneration::V6e, MxuSystolicIslandMask::QUAD_MXU),
        (TpuGeneration::V7x, MxuSystolicIslandMask::QUAD_MXU),
    ] {
        let pipeliner = SwingModuloPipeliner::new(generation);
        assert_eq!(pipeliner.generation_mxu_island_mask(), expected_mask);
        let (plan, mask) = pipeliner.schedule_quad_mxu_authenticated_gemm(
            512,
            512,
            512,
            ElementType::Bf16,
            1,
            UnelidedVpuEpilogueKind::Gelu,
            UnelidedOutputDowncastKind::RneBf16,
        )?;
        assert_eq!(mask, expected_mask);
        assert_eq!(plan.vmem_buffer_depth, 3);
        assert_eq!(plan.max_bar_vmas_per_chip, 2);
    }

    let tmp = std::env::temp_dir().join(format!("libtpu_p054_hib_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).map_err(|e| LibTpuError::HardwareIoError {
        operation: "mkdir",
        errno: 1,
        message: e.to_string(),
    })?;
    let accel0_dev = tmp.join("accel0").join("device");
    std::fs::create_dir_all(&accel0_dev).map_err(|e| LibTpuError::HardwareIoError {
        operation: "mkdir",
        errno: 1,
        message: e.to_string(),
    })?;
    let _ = std::fs::write(accel0_dev.join("reset_on_open"), "1\n");

    let fw_path = tmp.join("hib_v6e_signed.bin");
    let fw_bytes = b"libtpu-v6e-signed-microcode-payload";
    let _ = std::fs::write(&fw_path, fw_bytes);
    let good_digest = HibMicrocodeImageDigest::from_microcode_bytes(fw_bytes);
    let bad_digest = HibMicrocodeImageDigest::from_microcode_bytes(b"tampered");

    let cfg = TpuInitConfig {
        generation: TpuGeneration::V6e,
        ..TpuInitConfig::default()
    };
    let hal = LinuxDeviceHal::open(
        KernelDriverMode::Vfio,
        MockGasketAndVfioSyscalls::new(),
        &cfg,
    )?;

    // 1. Expected digest without firmware path -> `AuthenticatedHibMicrocodeGraduationError`
    assert!(matches!(
        hal.graduate_authenticated_hib_with_lease_and_mxu_islands(
            DeviceId(0),
            HardwareDispatchMode::Auto,
            Some(&tmp),
            None,
            None,
            Some(good_digest),
            None,
        ),
        Err(LibTpuError::AuthenticatedHibMicrocodeGraduationError(_))
    ));

    // 2. Missing firmware file with expected digest -> `AuthenticatedHibMicrocodeGraduationError`
    let missing_fw = tmp.join("missing_fw.bin");
    assert!(matches!(
        hal.graduate_authenticated_hib_with_lease_and_mxu_islands(
            DeviceId(0),
            HardwareDispatchMode::Auto,
            Some(&tmp),
            None,
            Some(&missing_fw),
            Some(good_digest),
            None,
        ),
        Err(LibTpuError::AuthenticatedHibMicrocodeGraduationError(_))
    ));

    // 3. Missing firmware file without expected digest under `ForceDisable` degrades cleanly
    let disabled_rep = hal.graduate_authenticated_hib_with_lease_and_mxu_islands(
        DeviceId(0),
        HardwareDispatchMode::ForceDisable,
        Some(&tmp),
        None,
        Some(&missing_fw),
        None,
        None,
    )?;
    assert_eq!(
        disabled_rep.security_state,
        HibSiliconSecurityState::HypervisorGatedGuest
    );
    assert_eq!(
        disabled_rep.active_mxu_islands,
        MxuSystolicIslandMask::empty()
    );

    // 4. Tampered firmware digest -> `AuthenticatedHibMicrocodeGraduationError`
    assert!(matches!(
        hal.graduate_authenticated_hib_with_lease_and_mxu_islands(
            DeviceId(0),
            HardwareDispatchMode::Auto,
            Some(&tmp),
            None,
            Some(&fw_path),
            Some(bad_digest),
            None,
        ),
        Err(LibTpuError::AuthenticatedHibMicrocodeGraduationError(_))
    ));

    // 5. Dead lease socket under `ForceEnable` -> `AuthenticatedHibMicrocodeGraduationError`
    let dead_sock = tmp.join("dead_vfio_lease.sock");
    let dead_sock_str = dead_sock.to_string_lossy().into_owned();
    assert!(matches!(
        hal.graduate_authenticated_hib_with_lease_and_mxu_islands(
            DeviceId(0),
            HardwareDispatchMode::ForceEnable,
            Some(&tmp),
            None,
            Some(&fw_path),
            Some(good_digest),
            Some(&dead_sock_str),
        ),
        Err(LibTpuError::AuthenticatedHibMicrocodeGraduationError(_))
    ));
    // Verify `reset_on_open` was restored to `1` even on failure!
    let restored = std::fs::read_to_string(accel0_dev.join("reset_on_open")).unwrap_or_default();
    assert_eq!(restored.trim(), "1");

    // 6. Auto lease socket fallback on hypervisor-gated guest degrades cleanly to `empty()` MXU islands
    let auto_rep = hal.graduate_authenticated_hib_with_lease_and_mxu_islands(
        DeviceId(0),
        HardwareDispatchMode::Auto,
        Some(&tmp),
        None,
        None,
        None,
        Some(&dead_sock_str),
    )?;
    assert_eq!(auto_rep.active_mxu_islands, MxuSystolicIslandMask::empty());

    // 7. Ungated `VirtualVfioGasketDevice` graduation + valid `fd=42,epoch=9` lease socket -> `QUAD_MXU`
    let ungated_hal = LinuxDeviceHal::open(
        KernelDriverMode::Vfio,
        crate::hal::emulator::VirtualVfioGasketDevice::from_config(&cfg),
        &cfg,
    )?;
    let hib_ungated = ungated_hal.graduate_authenticated_hib_with_lease_and_mxu_islands(
        DeviceId(0),
        HardwareDispatchMode::Auto,
        Some(&tmp),
        None,
        None,
        None,
        None,
    )?;
    assert_eq!(
        hib_ungated.active_mxu_islands,
        MxuSystolicIslandMask::QUAD_MXU
    );

    let live_sock = tmp.join("live_vfio_lease.sock");
    let _ = std::fs::write(&live_sock, b"fd=42,epoch=9\n");
    let live_sock_str = live_sock.to_string_lossy().into_owned();
    let leased_rep = ungated_hal.graduate_authenticated_hib_with_lease_and_mxu_islands(
        DeviceId(0),
        HardwareDispatchMode::ForceEnable,
        Some(&tmp),
        None,
        Some(&fw_path),
        Some(good_digest),
        Some(&live_sock_str),
    )?;
    assert_eq!(leased_rep.verified_microcode_digest, Some(good_digest));
    assert_eq!(
        leased_rep.inherited_lease_fd,
        Some(crate::types::VfioDaemonLeaseFd(42))
    );
    assert_eq!(
        leased_rep.active_mxu_islands,
        MxuSystolicIslandMask::QUAD_MXU
    );

    // 8. Gated HAL under `ForceEnable` without valid certificate -> mapped `AuthenticatedHibMicrocodeGraduationError`
    assert!(matches!(
        hal.graduate_authenticated_hib_with_lease_and_mxu_islands(
            DeviceId(0),
            HardwareDispatchMode::ForceEnable,
            Some(&tmp),
            None,
            Some(&fw_path),
            Some(good_digest),
            None,
        ),
        Err(LibTpuError::AuthenticatedHibMicrocodeGraduationError(_))
    ));
    let _ = ungated_hal.close();

    // 9. `P2pDmaBufStreamPort::validate_bare_metal_gen4_gen5_p2p_link` via `VfioBar2ApertureRegistry`
    let reg = VfioBar2ApertureRegistry::new();
    let link_rep = reg.validate_bare_metal_gen4_gen5_p2p_link(
        &tmp,
        "0000:81:00.0",
        "0000:82:00.0",
        PcieLinkSpeedGen::Gen4_16GT,
        16,
        false,
    )?;
    assert_eq!(link_rep.tpu_link_width, 16);

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// Verifies `PhysicalHibDmaEngine::submit_h2d_double_buffered_gasket_att` ping-pong overlap,
/// BAR2 non-temporal `mirror_hbm_write` / `mirror_hbm_read` parity, and fault rollbacks.
#[test]
#[allow(clippy::too_many_lines)]
fn test_post_v054_phase1_double_buffered_gasket_att_all_branches() -> LibTpuResult<()> {
    #[derive(Debug, Default)]
    struct MockAttSyscalls {
        map_calls: AtomicU32,
        fail_on_map_call: AtomicU32,
        fail_wait: AtomicU32,
    }

    impl SyscallProvider for MockAttSyscalls {
        fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
            Ok(42)
        }
        fn ioctl_device(&self, _fd: i32, _req: u64, _sz: usize) -> LibTpuResult<i32> {
            Ok(0)
        }
        fn ioctl_bytes(&self, _fd: i32, req: u64, _buf: &mut [u8]) -> LibTpuResult<i32> {
            if req == crate::hal::GASKET_IOCTL_MAP_BUFFER {
                let n = self.map_calls.fetch_add(1, Ordering::SeqCst) + 1;
                let fail_at = self.fail_on_map_call.load(Ordering::SeqCst);
                if fail_at != 0 && n == fail_at {
                    return Err(LibTpuError::HardwareIoError {
                        operation: "GASKET_IOCTL_MAP_BUFFER",
                        errno: 12,
                        message: String::from("injected ATT window map failure"),
                    });
                }
            }
            Ok(0)
        }
        fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
            Ok(())
        }
        fn wait_for_interrupt_eventfd(
            &self,
            fd: crate::types::EventFdHandle,
            timeout_ms: i32,
        ) -> LibTpuResult<u64> {
            if self.fail_wait.load(Ordering::SeqCst) != 0 {
                return Err(LibTpuError::HardwareIoError {
                    operation: "poll_eventfd",
                    errno: 110,
                    message: String::from("injected MSI-X timeout"),
                });
            }
            PosixKernelDriverBackend::new().wait_for_interrupt_eventfd(fd, timeout_ms)
        }
    }

    let mut bar0_words = vec![0_u64; 0x3000];
    let mut bar_hbm_bytes = vec![0_u8; 512 * 1024];
    let mmio_t: Arc<dyn SiliconMmioTransport> = Arc::new(PhysicalMmioTransport::new(
        Some(MappedBarAperture {
            bar_index: 0,
            base_vaddr: bar0_words.as_mut_ptr() as usize,
            size: ByteSize(bar0_words.len() * 8),
            writable: true,
        }),
        None,
        None,
    ));
    let direct_ap = MappedBarAperture {
        bar_index: 2,
        base_vaddr: bar_hbm_bytes.as_mut_ptr() as usize,
        size: ByteSize(bar_hbm_bytes.len()),
        writable: true,
    };

    let mut init_cfg = TpuInitConfig {
        generation: TpuGeneration::V4,
        premapped_buffer_size: ByteSize(16 * 4096),
        ..TpuInitConfig::default()
    };
    init_cfg.extra_flags.insert(
        String::from("TPU_PREMAPPED_BUFFER_PARTITION_COUNT"),
        String::from("2"),
    );
    let pmap = PhysicalHbmPartitionMap::from_init_config(&init_cfg)?;
    let part = pmap.partition_for_core(0)?.clone();
    let reactor = Arc::new(MsiXInterruptReactor::new());
    let sys = Arc::new(MockAttSyscalls::default());
    let (read_ev, write_ev) = PosixKernelDriverBackend::new().create_eventfd_pair()?;
    let mut st_cfg = HibDmaStagingConfig::from_init_config(
        &init_cfg,
        DeviceId(0),
        KernelDriverMode::Gasket,
        42,
        0,
    );
    st_cfg.completion_eventfd = Some(read_ev);
    st_cfg.loopback_signal_eventfd = Some(write_ev);

    let mut eng = PhysicalHibDmaEngine::attach(
        Arc::<MockAttSyscalls>::clone(&sys),
        Arc::clone(&mmio_t),
        Arc::clone(&reactor),
        st_cfg,
        part.clone(),
        Some(direct_ap),
    )?;

    // Reject empty or unaligned payload
    assert!(
        eng.submit_h2d_double_buffered_gasket_att(&[], part.physical_base, 8192)
            .is_err()
    );
    assert!(
        eng.submit_h2d_double_buffered_gasket_att(&[1, 2, 3], part.physical_base, 8192)
            .is_err()
    );

    // 3-window ping -> pong -> ping streaming (`20 KiB` over `8 KiB` ATT half-windows)
    let mut tx = vec![0_u8; 20 * 1024];
    for (idx, b) in tx.iter_mut().enumerate() {
        *b = u8::try_from((idx * 7 + 3) % 253).unwrap_or(0);
    }
    let (rep, overlapped) =
        eng.submit_h2d_double_buffered_gasket_att(&tx, part.physical_base, 8 * 1024)?;
    assert_eq!(rep.bytes_transferred, 20 * 1024);
    assert_eq!(rep.descriptors_submitted, 3);
    assert_eq!(overlapped, 2);
    assert_eq!(eng.active_zero_copy_pin_count(), 0);

    let mut rx = vec![0_u8; 20 * 1024];
    let _ = eng.submit_d2h(
        part.physical_base,
        &mut rx,
        &crate::hal::iommu::HibDmaHostLayoutPolicy::ContiguousRaw,
    )?;
    assert_eq!(rx, tx);

    // Fault rollback 1: Out-of-bounds physical HBM address after next window is pre-pinned
    let oob_addr = PhysicalHbmAddr(
        part.region(PhysicalHbmRegionKind::UserTensorPool)
            .end
            .0
            .saturating_add(0x1000_0000),
    );
    assert!(
        eng.submit_h2d_double_buffered_gasket_att(&tx, oob_addr, 8 * 1024)
            .is_err()
    );
    assert_eq!(eng.active_zero_copy_pin_count(), 0);

    // Fault rollback 2: `PongWindow1` pre-pin failure rolls back `PingWindow0` pin cleanly
    let next_fail_call = sys.map_calls.load(Ordering::SeqCst) + 2;
    sys.fail_on_map_call.store(next_fail_call, Ordering::SeqCst);
    assert!(
        eng.submit_h2d_double_buffered_gasket_att(&tx, part.physical_base, 8 * 1024)
            .is_err()
    );
    sys.fail_on_map_call.store(0, Ordering::SeqCst);
    assert_eq!(eng.active_zero_copy_pin_count(), 0);

    // Fault rollback 3: `submit_descriptor_and_await` timeout unpins both `cur` and `next_pin`
    sys.fail_wait.store(1, Ordering::SeqCst);
    assert!(
        eng.submit_h2d_double_buffered_gasket_att(&tx, part.physical_base, 8 * 1024)
            .is_err()
    );
    assert_eq!(eng.active_zero_copy_pin_count(), 0);

    eng.teardown();
    let _ = PosixKernelDriverBackend::new().close_eventfd_pair(read_ev, write_ev);
    Ok(())
}
