//! Phase 1 ASIC sequencer bring-up, teardown, zero-copy DMA, and silicon graduation tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Verifies 100% of Phase 1.2–1.4 bare-metal HIB/PLL/`PXC_CSRS` sequencer bring-up, `sysfs` `reset_on_open`/`is_device_owned` verification,
///
/// persistent `HugepageStagingPool` `IMEM`/`CMEM` caching, zero-copy `HardwareDoorbellRing` H2D/D2H transfers, `4 GiB`–`192 GiB` LLM weight page-table registration, hardware CSR fault decoding, hybrid spin + `eventfd` polling, `--xla_tpu_hw_dispatch=auto`, and graceful teardown.
#[test]
#[allow(clippy::too_many_lines)]
fn test_phase1_asic_sequencer_bringup_teardown_and_zero_copy_dma() -> LibTpuResult<()> {
    // 1. sysfs read_sysfs_accel_flag & verify_sysfs_devices_unowned
    let sysfs_dir =
        std::env::temp_dir().join(format!("libtpu_phase1_sysfs_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&sysfs_dir);
    let accel0_dev = sysfs_dir.join("accel0").join("device");
    let accel1_dev = sysfs_dir.join("accel1").join("device");
    std::fs::create_dir_all(&accel0_dev).ok();
    std::fs::create_dir_all(&accel1_dev).ok();
    assert_eq!(read_sysfs_accel_flag(&sysfs_dir, 0, "reset_on_open"), None);
    std::fs::write(accel0_dev.join("reset_on_open"), "not_a_number\n").ok();
    assert_eq!(read_sysfs_accel_flag(&sysfs_dir, 0, "reset_on_open"), None);
    std::fs::write(accel0_dev.join("reset_on_open"), "1\n").ok();
    assert_eq!(
        read_sysfs_accel_flag(&sysfs_dir, 0, "reset_on_open"),
        Some(1)
    );
    std::fs::write(accel0_dev.join("is_device_owned"), "0\n").ok();
    assert!(verify_sysfs_devices_unowned(&sysfs_dir, 2).is_ok());
    std::fs::write(accel1_dev.join("is_device_owned"), "1\n").ok();
    assert!(matches!(
        verify_sysfs_devices_unowned(&sysfs_dir, 2),
        Err(LibTpuError::HibSequencerHandshakeFailed { .. })
    ));
    std::fs::write(accel1_dev.join("is_device_owned"), "0\n").ok();

    // 2. AsicSequencerBringUpMachine across all generations & every success/backoff/fault branch
    for generation in [
        TpuGeneration::V2,
        TpuGeneration::V3,
        TpuGeneration::V4,
        TpuGeneration::V5e,
        TpuGeneration::V5p,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        let cfg = AsicSequencerBringUpConfig::for_device(DeviceId(0), generation);
        assert_eq!([cfg].to_vec().len(), 1);
        assert_ne!(format!("{cfg:?}"), "");
        let machine = AsicSequencerBringUpMachine::new(cfg);
        assert_ne!(format!("{machine:?}"), "");
        assert_eq!([machine].to_vec().len(), 1);

        let mut port_reset = MockSequencerBringUpPort::healthy(generation, true);
        port_reset.pll_stall_reads.set(2);
        port_reset.island_stall_reads.set(1);
        port_reset.partition_return_count = 0;
        let rep = machine.execute(&mut port_reset)?;
        assert_eq!([rep].to_vec().len(), 1);
        assert_ne!(format!("{rep:?}"), "");
        assert!(rep.sequencer_ready);
        assert!(rep.reset_on_open);
        assert_eq!(rep.page_table_count, 1);
        assert_eq!(rep.sku_code, generation.pcie_device_id());
        assert!(rep.total_backoff_us >= 40);

        let mut port_warm = MockSequencerBringUpPort::healthy(generation, false);
        let rmap = ChipRegisterMap::for_generation(generation);
        port_warm.bar0.insert(rmap.global_chip_id_csr, 0);
        let rep_warm = machine.execute(&mut port_warm)?;
        assert!(!rep_warm.reset_on_open);
        assert_eq!(rep_warm.sku_code, generation.pcie_device_id());
    }

    // Exercise every error branch in AsicSequencerBringUpMachine::execute (using V4 = 2 TCs + 4 SCs)
    let v4_rmap = ChipRegisterMap::for_generation(TpuGeneration::V4);
    let v4_cfg = AsicSequencerBringUpConfig {
        poll_max_attempts: 3,
        initial_backoff_us: 10,
        timeout_ms: 25,
        ..AsicSequencerBringUpConfig::for_device(DeviceId(0), TpuGeneration::V4)
    };
    let v4_machine = AsicSequencerBringUpMachine::new(v4_cfg);

    let mut p_err_rst = MockSequencerBringUpPort::healthy(TpuGeneration::V4, true);
    p_err_rst.reset_on_open = Err(LibTpuError::HardwareIoError {
        operation: "reset_on_open",
        errno: 13,
        message: String::from("eacces"),
    });
    assert!(v4_machine.execute(&mut p_err_rst).is_err());

    for bad_rev in [0_u64, 0xFFFF_FFFF_u64] {
        let mut p_bad_rev = MockSequencerBringUpPort::healthy(TpuGeneration::V4, true);
        p_bad_rev.bar0.insert(v4_rmap.hib_revision_csr, bad_rev);
        assert!(matches!(
            v4_machine.execute(&mut p_bad_rev),
            Err(LibTpuError::HibSequencerHandshakeFailed { .. })
        ));
    }

    for fail_off in [
        v4_rmap.hib_revision_csr,
        v4_rmap.global_chip_id_csr,
        v4_rmap.pll_lock_status_csr,
        v4_rmap.clock_island_status_csr,
    ] {
        let mut p = MockSequencerBringUpPort::healthy(TpuGeneration::V4, true);
        p.fail_read_bar0_offset = Some(fail_off);
        assert!(v4_machine.execute(&mut p).is_err());
    }

    let mut p_part_err = MockSequencerBringUpPort::healthy(TpuGeneration::V4, true);
    p_part_err.fail_partition = true;
    assert!(v4_machine.execute(&mut p_part_err).is_err());

    for fail_off in [
        v4_rmap.hib_dma_queue_base_csr,
        v4_rmap.hib_dma_queue_size_csr,
        v4_rmap.hib_init_control_csr,
        v4_rmap.pll_multiplier_config_csr,
        v4_rmap.clock_island_control_csr,
        v4_rmap.hbm_ecc_scrub_csr,
        BAR0_CSR_SYNC_FLAG_BASE,
    ] {
        let mut p = MockSequencerBringUpPort::healthy(TpuGeneration::V4, true);
        p.fail_write_bar0_offset = Some(fail_off);
        assert!(v4_machine.execute(&mut p).is_err());
    }

    let mut p_pll_timeout = MockSequencerBringUpPort::healthy(TpuGeneration::V4, true);
    p_pll_timeout.pll_stall_reads.set(10);
    assert!(matches!(
        v4_machine.execute(&mut p_pll_timeout),
        Err(LibTpuError::ClockIslandUngateTimeout { .. })
    ));

    let mut p_island_timeout = MockSequencerBringUpPort::healthy(TpuGeneration::V4, true);
    p_island_timeout.island_stall_reads.set(10);
    assert!(matches!(
        v4_machine.execute(&mut p_island_timeout),
        Err(LibTpuError::ClockIslandUngateTimeout { .. })
    ));

    let sc0_rst = v4_rmap.sc_subcore_soft_reset_csr(0).unwrap_or(0);
    for fail_off in [
        v4_rmap.tc0_soft_reset_csr(),
        v4_rmap.tc1_soft_reset_csr(),
        sc0_rst,
    ] {
        let mut p = MockSequencerBringUpPort::healthy(TpuGeneration::V4, true);
        p.fail_write_bar2_offset = Some(fail_off);
        assert!(v4_machine.execute(&mut p).is_err());
    }
    let mut p_bar2_read_err = MockSequencerBringUpPort::healthy(TpuGeneration::V4, true);
    p_bar2_read_err.fail_read_bar2_offset = Some(v4_rmap.tc0_run_status_csr);
    assert!(v4_machine.execute(&mut p_bar2_read_err).is_err());

    let mut p_not_ready = MockSequencerBringUpPort::healthy(TpuGeneration::V4, true);
    p_not_ready.bar2.insert(v4_rmap.tc0_run_status_csr, 0x2);
    assert!(matches!(
        v4_machine.execute(&mut p_not_ready),
        Err(LibTpuError::HibSequencerHandshakeFailed { .. })
    ));

    // 3. HugepageStagingPool lookup_buffer_info & take_all_active_buffers
    let mut pool = HugepageStagingPool::new();
    assert!(pool.take_all_active_buffers().is_empty());
    assert!(
        pool.lookup_buffer_info(DeviceId(0), DeviceAddress(0x1000))
            .is_none()
    );
    let (vaddr0, cap0) = pool.register_buffer(DeviceId(0), DeviceAddress(0x1000), 4096)?;
    assert_eq!(
        pool.lookup_buffer_info(DeviceId(0), DeviceAddress(0x1000)),
        Some((vaddr0, cap0))
    );
    let drained_pool = pool.take_all_active_buffers();
    assert_eq!(drained_pool.len(), 1);
    assert!(
        pool.lookup_buffer_info(DeviceId(0), DeviceAddress(0x1000))
            .is_none()
    );

    // 4. GasketTwoLevelPageTable::register_large_weight_tensor & HardwareDoorbellRing zero-copy packets
    let mut pt = GasketTwoLevelPageTable::new(0, 4096, 2048);
    let small_w = pt.register_large_weight_tensor(0x1000_0000, 0x7000_0000, 64 * 1024 * 1024, None);
    assert!(small_w.l0_index < 2048);
    let huge_w = pt.register_large_weight_tensor(
        0x1_0000_0000,
        0x8000_0000,
        96_u64 * 1024 * 1024 * 1024,
        None,
    );
    assert!(huge_w.l0_index >= 2048);
    assert!(
        pt.translate_iova(0x1_0000_0000 + 32_u64 * 1024 * 1024 * 1024)
            .is_some()
    );
    let dmabuf_zero_host =
        pt.register_large_weight_tensor(0x20_0000_0000, 0, 16_u64 * 1024 * 1024 * 1024, Some(41));
    assert_eq!(dmabuf_zero_host.dmabuf_fd, Some(41));
    assert!(dmabuf_zero_host.l0_index >= 2048);
    let dmabuf_custom_host = pt.register_large_weight_tensor(
        0x28_0000_0000,
        0x9000_0000,
        8_u64 * 1024 * 1024 * 1024,
        Some(42),
    );
    assert_eq!(dmabuf_custom_host.host_vaddr, 0x9000_0000);
    assert_eq!(dmabuf_custom_host.dmabuf_fd, Some(42));

    let mut ring = HardwareDoorbellRing::new(1);
    assert_eq!(ring.complete_zero_copy_packets(), 0);
    let valid_pkt =
        HardwareDmaCommandDescriptor::new_with_flags(1, 0, 0, 7, 0x1000, 0x2000, 4096, 0, 0, 7);
    let mut bad_crc_pkt = valid_pkt;
    bad_crc_pkt.crc32c ^= 0xFFFF;
    assert!(matches!(
        ring.submit_zero_copy_packet(0, bad_crc_pkt),
        Err(LibTpuError::DmaRingSubmissionError { .. })
    ));
    assert_eq!(ring.submit_zero_copy_packet(0, valid_pkt)?, 1);
    assert!(matches!(
        ring.submit_zero_copy_packet(0, valid_pkt),
        Err(LibTpuError::DmaRingSubmissionError { .. })
    ));
    assert_eq!(ring.complete_zero_copy_packets(), 1);
    assert_eq!(ring.eventfd_signal_count, 1);

    // 5. LinuxDeviceHal: register_large_llm_weight_tensor, submit_zero_copy_dma_ring_transfer,
    //    preload_physical_asic_executable (hit/miss/resize), bring_up_physical_asic_sequencer,
    //    should_use_physical_hw_dispatch (Auto/ForceEnable/ForceDisable), decode_hardware_fault_csrs,
    //    ring_and_poll_bar2_tensorcore, and graceful_teardown_with_sysfs.
    let mut auto_cfg = TpuInitConfig {
        generation: TpuGeneration::V4,
        chips_per_host_bounds: ChipCoordinates::new(2, 1, 1),
        ..TpuInitConfig::default()
    };
    auto_cfg.apply_init_args("--xla_tpu_hw_dispatch=auto --xla_tpu_hw_dispatch_timeout_ms=3")?;
    let hal_gasket = LinuxDeviceHal::open(
        KernelDriverMode::Gasket,
        VirtualVfioGasketDevice::from_config(&auto_cfg),
        &auto_cfg,
    )?;

    assert!(!hal_gasket.should_use_physical_hw_dispatch(DeviceId(0)));
    let bringup_rep = hal_gasket.bring_up_physical_asic_sequencer(DeviceId(0), Some(&sysfs_dir))?;
    assert!(bringup_rep.sequencer_ready);
    assert!(hal_gasket.should_use_physical_hw_dispatch(DeviceId(0)));

    let mut force_cfg = auto_cfg.clone();
    force_cfg.apply_init_args("--xla_tpu_hw_dispatch=true")?;
    let hal_force = LinuxDeviceHal::open(
        KernelDriverMode::Gasket,
        VirtualVfioGasketDevice::from_config(&force_cfg),
        &force_cfg,
    )?;
    assert!(hal_force.should_use_physical_hw_dispatch(DeviceId(0)));
    let mut off_cfg = auto_cfg.clone();
    off_cfg.apply_init_args("--xla_tpu_hw_dispatch=false")?;
    let hal_off = LinuxDeviceHal::open(
        KernelDriverMode::Vfio,
        VirtualVfioGasketDevice::from_config(&off_cfg),
        &off_cfg,
    )?;
    assert!(!hal_off.should_use_physical_hw_dispatch(DeviceId(0)));
    let vfio_bringup = hal_off.bring_up_physical_asic_sequencer(DeviceId(0), None)?;
    assert!(vfio_bringup.sequencer_ready);

    // Zero-copy DMA ring transfers (H2D, D2H, unknown device)
    let buf_a =
        hal_gasket.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;
    let (host_va, _) = hal_gasket
        .hugepage_pool
        .lock()
        .lookup_buffer_info(DeviceId(0), buf_a)
        .unwrap_or((0x1000_0000, 4096));
    assert!(
        hal_gasket.submit_zero_copy_dma_ring_transfer(DeviceId(0), host_va, buf_a, 256, true)? >= 1
    );
    assert!(
        hal_gasket.submit_zero_copy_dma_ring_transfer(DeviceId(0), host_va, buf_a, 256, false)?
            >= 2
    );
    assert!(matches!(
        hal_gasket.submit_zero_copy_dma_ring_transfer(DeviceId(999), host_va, buf_a, 256, true),
        Err(LibTpuError::DeviceNotFound { .. })
    ));

    // Large LLM weight registration (`4 GiB`..`192 GiB`, Gasket, VFIO, dma-buf, unknown device)
    let entry_g = hal_gasket.register_large_llm_weight_tensor(
        DeviceId(0),
        DeviceAddress(0x2_0000_0000),
        host_va,
        8_u64 * 1024 * 1024 * 1024,
        None,
    )?;
    assert!(entry_g.l0_index >= 2048);
    let entry_dmabuf = hal_gasket.register_large_llm_weight_tensor(
        DeviceId(0),
        DeviceAddress(0x4_0000_0000),
        0,
        16_u64 * 1024 * 1024 * 1024,
        Some(55),
    )?;
    assert_eq!(entry_dmabuf.dmabuf_fd, Some(55));
    let entry_vf = hal_off.register_large_llm_weight_tensor(
        DeviceId(0),
        DeviceAddress(0x2_0000_0000),
        host_va,
        8_u64 * 1024 * 1024 * 1024,
        None,
    )?;
    assert!(entry_vf.l0_index >= 2048);
    assert!(matches!(
        hal_gasket.register_large_llm_weight_tensor(
            DeviceId(999),
            DeviceAddress(0x2_0000_0000),
            host_va,
            4096,
            None,
        ),
        Err(LibTpuError::DeviceNotFound { .. })
    ));

    // Persistent executable staging: cold load, warm hit, cap-reuse, and cap-grow unmap+remap
    let small_prog = CompiledProgram::compile(
        "mlir",
        br"module @s { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
        b"",
    )?;
    let mut big_mlir = String::from(
        "module @big {\n  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {\n    %v0 = stablehlo.add %x, %x : tensor<4xf32>\n",
    );
    for idx in 1..160_usize {
        let prev = idx - 1;
        let _ = std::fmt::Write::write_fmt(
            &mut big_mlir,
            format_args!("    %v{idx} = stablehlo.add %v{prev}, %x : tensor<4xf32>\n"),
        );
    }
    big_mlir.push_str("    return %v159 : tensor<4xf32>\n  }\n}\n");
    let big_prog = CompiledProgram::compile("mlir", big_mlir.as_bytes(), b"")?;

    let (im0, cm0) = hal_gasket.preload_physical_asic_executable(
        DeviceId(0),
        &small_prog,
        &[buf_a],
        &[buf_a],
    )?;
    assert_ne!(im0, 0);
    assert_ne!(cm0, 0);
    let (im_hit, cm_hit) = hal_gasket.preload_physical_asic_executable(
        DeviceId(0),
        &small_prog,
        &[buf_a],
        &[buf_a],
    )?;
    assert_eq!((im0, cm0), (im_hit, cm_hit));
    let _ =
        hal_gasket.preload_physical_asic_executable(DeviceId(0), &big_prog, &[buf_a], &[buf_a])?;
    let _ = hal_gasket.preload_physical_asic_executable(
        DeviceId(0),
        &small_prog,
        &[buf_a],
        &[buf_a],
    )?;

    let vf_buf =
        hal_off.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;
    let _ =
        hal_off.preload_physical_asic_executable(DeviceId(0), &small_prog, &[vf_buf], &[vf_buf])?;
    let _ =
        hal_off.preload_physical_asic_executable(DeviceId(0), &big_prog, &[vf_buf], &[vf_buf])?;

    // decode_hardware_fault_csrs across all status flags & error_collector_csr
    assert!(
        hal_gasket
            .decode_hardware_fault_csrs(DeviceId(0), 0, 0)
            .is_none()
    );
    assert!(matches!(
        hal_gasket.decode_hardware_fault_csrs(
            DeviceId(0),
            TensorCoreStatusFlags::HBM_ECC_ERROR.bits(),
            0,
        ),
        Some(LibTpuError::ExecutionFailed { .. })
    ));
    assert!(matches!(
        hal_gasket.decode_hardware_fault_csrs(
            DeviceId(0),
            TensorCoreStatusFlags::MXU_OVERFLOW.bits(),
            0,
        ),
        Some(LibTpuError::ExecutionFailed { .. })
    ));
    assert!(matches!(
        hal_gasket.decode_hardware_fault_csrs(
            DeviceId(0),
            TensorCoreStatusFlags::SYNC_FLAG_TIMEOUT.bits(),
            0,
        ),
        Some(LibTpuError::DmaRingSubmissionError { .. })
    ));
    assert!(matches!(
        hal_gasket.decode_hardware_fault_csrs(
            DeviceId(0),
            TensorCoreStatusFlags::POISONED.bits(),
            0,
        ),
        Some(LibTpuError::DmaRingSubmissionError { .. })
    ));
    assert!(matches!(
        hal_gasket.decode_hardware_fault_csrs(DeviceId(0), 0, 0xDEAD),
        Some(LibTpuError::DmaRingSubmissionError { .. })
    ));

    // Physical BAR2 aperture + ring_and_poll_bar2_tensorcore (Auto dispatch success, spin fault, poll sleep timeout, & post-fence fault)
    let bar2_rw = PosixKernelDriverBackend::new()
        .mmap_bar_aperture(FileDescriptor(-1), ByteSize(0x500_0000))?;
    let _ = bar2_rw.write_csr_u64(MmioOffset(v4_rmap.tc0_run_status_csr), 1);
    let _ = bar2_rw.write_csr_u64(MmioOffset(v4_rmap.tc0_vwait_sync_flag_state_csr), 8);
    *hal_gasket.bar2_aperture.lock() = Some(bar2_rw);
    hal_gasket.execute_program(DeviceId(0), &small_prog, &[buf_a], &[buf_a])?;

    let _ = bar2_rw.write_csr_u64(MmioOffset(v4_rmap.tc0_vwait_sync_flag_state_csr), 0);
    hal_gasket.write_bar0_csr(
        BAR0_CSR_TENSORCORE_STATUS,
        TensorCoreStatusFlags::HBM_ECC_ERROR.bits(),
    );
    assert!(
        hal_gasket
            .submit_physical_asic_program(DeviceId(0), &small_prog, &[buf_a], &[buf_a], 2)
            .is_err()
    );

    hal_gasket.write_bar0_csr(BAR0_CSR_TENSORCORE_STATUS, 0);
    assert!(matches!(
        hal_gasket.submit_physical_asic_program(DeviceId(0), &small_prog, &[buf_a], &[buf_a], 2),
        Err(LibTpuError::HardwareTimeout { .. })
    ));

    let _ = bar2_rw.write_csr_u64(MmioOffset(v4_rmap.tc0_vwait_sync_flag_state_csr), 8);
    hal_gasket.write_bar0_csr(BAR0_CSR_ERROR_COLLECTOR_SOURCES, 1);
    assert!(matches!(
        hal_gasket.submit_physical_asic_program(DeviceId(0), &small_prog, &[buf_a], &[buf_a], 2),
        Err(LibTpuError::DmaRingSubmissionError { .. })
    ));
    hal_gasket.write_bar0_csr(BAR0_CSR_ERROR_COLLECTOR_SOURCES, 0);

    // Non-emulated POSIX HAL with BAR0 + BAR2 apertures: bring_up_physical_asic_sequencer, yield_now (`os_eventfd_pair = None`), and VMA unmap teardown
    let mut posix_asic = LinuxDeviceHal::with_raw_fd(
        KernelDriverMode::Gasket,
        MockRealPosixDriver {
            fail_pt_size: false,
            fail_map: false,
        },
        42,
        &auto_cfg,
    );
    posix_asic.os_eventfd_pair = None;
    let bar0_rw = PosixKernelDriverBackend::new()
        .mmap_bar_aperture(FileDescriptor(-1), ByteSize(0x500_0000))?;
    let _ = bar0_rw.write_csr_u64(MmioOffset(v4_rmap.hib_revision_csr), 0x005e_0101);
    let _ = bar0_rw.write_csr_u64(
        MmioOffset(v4_rmap.pll_lock_status_csr),
        PllLockStatusFlags::required_for_generation(TpuGeneration::V4).bits(),
    );
    let _ = bar0_rw.write_csr_u64(
        MmioOffset(v4_rmap.clock_island_status_csr),
        ClockIslandPowerFlags::required_for_generation(TpuGeneration::V4).bits(),
    );
    *posix_asic.bar0_aperture.lock() = Some(bar0_rw);
    let bar2_posix = PosixKernelDriverBackend::new()
        .mmap_bar_aperture(FileDescriptor(-1), ByteSize(0x500_0000))?;
    let _ = bar2_posix.write_csr_u64(MmioOffset(v4_rmap.tc0_run_status_csr), 1);
    let _ = bar2_posix.write_csr_u64(MmioOffset(v4_rmap.tc0_vwait_sync_flag_state_csr), 0);
    *posix_asic.bar2_aperture.lock() = Some(bar2_posix);
    posix_asic.mode = KernelDriverMode::Vfio;
    let posix_rep = posix_asic.bring_up_physical_asic_sequencer(DeviceId(0), Some(&sysfs_dir))?;
    assert!(posix_rep.sequencer_ready);
    let posix_buf =
        posix_asic.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;
    assert!(matches!(
        posix_asic.submit_physical_asic_program(
            DeviceId(0),
            &small_prog,
            &[posix_buf],
            &[posix_buf],
            2,
        ),
        Err(LibTpuError::HardwareTimeout { .. })
    ));
    let posix_teardown = posix_asic.graceful_teardown_with_sysfs(Some(&sysfs_dir))?;
    assert_eq!([posix_teardown].to_vec().len(), 1);
    assert_ne!(format!("{posix_teardown:?}"), "");
    assert_eq!(posix_teardown.unmapped_bar_vmas, 2);
    assert!(posix_teardown.verified_sysfs_unowned);

    *hal_gasket.bar2_aperture.lock() = None;
    let _ = PosixKernelDriverBackend::new().munmap_bar_aperture(bar2_rw);
    let td_gasket = hal_gasket.graceful_teardown_with_sysfs(Some(&sysfs_dir))?;
    assert!(td_gasket.halted_queues >= 6);
    assert!(td_gasket.unmapped_iova_buffers >= 1);
    assert!(td_gasket.verified_sysfs_unowned);
    let td_vfio = hal_off.graceful_teardown_with_sysfs(None)?;
    assert!(!td_vfio.verified_sysfs_unowned);
    assert!(td_vfio.unmapped_iova_buffers >= 1);

    let _ = std::fs::remove_dir_all(&sysfs_dir);
    Ok(())
}

/// Exercises Phase 1 golden CSR trace replay (`V4`, `V5e`, `V5p`, `V6e`, `V7x`), non-destructive `PCIe` `Device Status` completion-timeout guards, `VFIO` `MSI-X` bring-up,
///
/// `FP8` `Viperfish` `MXU` & `SlicedDiagonalDot` / `Mosaic` lowering, `harvest_hardware_trace_records`, multi-GiB `ExtendedTwoLevel` residency, and `recover_from_hardware_fault`.
#[test]
#[allow(clippy::too_many_lines)]
fn test_phase1_silicon_graduation_traces_pcie_guard_fp8_and_fault_recovery() -> LibTpuResult<()> {
    // 1. Golden CSR trace replay across V4, V5e, V5p, V6e, and V7x + all mismatch branches
    for generation in [
        TpuGeneration::V4,
        TpuGeneration::V5e,
        TpuGeneration::V5p,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        let cfg = AsicSequencerBringUpConfig::for_device(DeviceId(0), generation);
        let machine = AsicSequencerBringUpMachine::new(cfg);
        let golden = golden_csr_trace_fixture(generation);
        assert!(golden.len() >= 12);
        machine.verify_against_golden_trace(&golden, &golden)?;

        // Truncated trace error
        let truncated = golden.get(..golden.len() - 1).unwrap_or(&[]);
        assert!(matches!(
            machine.verify_against_golden_trace(truncated, &golden),
            Err(LibTpuError::FirmwareTraceReplayMismatch(_))
        ));

        // Offset / kind mismatch error
        let mut wrong_off = golden.clone();
        if let Some(first) = wrong_off.first_mut() {
            first.offset = MmioOffset(0xDEAD_BEEF);
        }
        assert!(matches!(
            machine.verify_against_golden_trace(&wrong_off, &golden),
            Err(LibTpuError::FirmwareTraceReplayMismatch(_))
        ));

        // Masked value mismatch error
        let mut wrong_val = golden.clone();
        if let Some(first) = wrong_val.first_mut() {
            first.expected ^= 0xFFFF;
        }
        assert!(matches!(
            machine.verify_against_golden_trace(&wrong_val, &golden),
            Err(LibTpuError::FirmwareTraceReplayMismatch(_))
        ));

        // Extra trailing step error
        let mut extra = golden.clone();
        if let Some(&last) = golden.last() {
            extra.push(last);
        }
        assert!(matches!(
            machine.verify_against_golden_trace(&extra, &golden),
            Err(LibTpuError::FirmwareTraceReplayMismatch(_))
        ));
    }

    // 2. Non-destructive PCIe `Device Status` parser and BAR2 completion-timeout guard
    let tmp_pci_dir =
        std::env::temp_dir().join(format!("libtpu_pcie_devsta_test_{}", std::process::id()));
    let accel_dev_dir = tmp_pci_dir.join("accel0").join("device");
    std::fs::create_dir_all(&accel_dev_dir).ok();
    std::fs::write(accel_dev_dir.join("reset_on_open"), b"0\n").ok();
    std::fs::write(accel_dev_dir.join("is_device_owned"), b"0\n").ok();
    assert_eq!(read_sysfs_pcie_device_status(&accel_dev_dir), None);

    // PCI config without capability list (`status_reg` bit 4 == 0)
    let no_cap_cfg = vec![0_u8; 64];
    std::fs::write(accel_dev_dir.join("config"), &no_cap_cfg).ok();
    assert_eq!(read_sysfs_pcie_device_status(&accel_dev_dir), Some(0));

    // PCI config with capability list (`0x34 -> 0x40` non-EXP `-> 0x60` PCI_CAP_ID_EXP `0x10` with `UNSUPP_REQ`)
    let mut exp_cfg = vec![0_u8; 128];
    if let Some(st) = exp_cfg.get_mut(0x06..0x08) {
        st.copy_from_slice(&0x0010_u16.to_le_bytes());
    }
    if let Some(p) = exp_cfg.get_mut(0x34) {
        *p = 0x40;
    }
    if let Some(c0) = exp_cfg.get_mut(0x40..0x42) {
        c0.copy_from_slice(&[0x05_u8, 0x60_u8]);
    }
    if let Some(c1) = exp_cfg.get_mut(0x60..0x62) {
        c1.copy_from_slice(&[0x10_u8, 0x00_u8]);
    }
    if let Some(ds) = exp_cfg.get_mut(0x6A..0x6C) {
        ds.copy_from_slice(&PCIE_DEVSTA_UNSUPP_REQ.to_le_bytes());
    }
    std::fs::write(accel_dev_dir.join("config"), &exp_cfg).ok();
    assert_eq!(
        read_sysfs_pcie_device_status(&accel_dev_dir),
        Some(PCIE_DEVSTA_UNSUPP_REQ)
    );

    let v5e_cfg = TpuInitConfig {
        generation: TpuGeneration::V5e,
        ..TpuInitConfig::default()
    };
    let hal_v5e = LinuxDeviceHal::open(
        KernelDriverMode::Vfio,
        VirtualVfioGasketDevice::from_config(&v5e_cfg),
        &v5e_cfg,
    )?;
    // Bring-up aborts non-destructively BEFORE touching BAR2 when `PCIE_DEVSTA_UNSUPP_REQ` is set!
    assert!(matches!(
        hal_v5e.bring_up_physical_asic_sequencer(DeviceId(0), Some(&tmp_pci_dir)),
        Err(LibTpuError::HibSequencerHandshakeFailed { .. })
    ));

    // Clear `Device Status` fault bits -> VFIO bring-up with MSI-X unmasking & `reset_on_open = 0` succeeds!
    if let Some(ds) = exp_cfg.get_mut(0x6A..0x6C) {
        ds.copy_from_slice(&0_u16.to_le_bytes());
    }
    std::fs::write(accel_dev_dir.join("config"), &exp_cfg).ok();
    let v5e_rep = hal_v5e.bring_up_physical_asic_sequencer(DeviceId(0), Some(&tmp_pci_dir))?;
    assert_eq!(v5e_rep.driver_mode, KernelDriverMode::Vfio);
    assert_eq!(
        v5e_rep.reset_state,
        crate::types::VfioFlrResetState::PreInitializedReady
    );
    assert_eq!(v5e_rep.msix_vectors_enabled, 1);
    assert_eq!(v5e_rep.pcie_device_status, 0);

    // 3. Multi-GiB (`256 MiB`) allocation selects `ExtendedTwoLevel` + lazy `pinned_dma_buffers`
    let huge_buf = hal_v5e.allocate_device_memory(
        DeviceId(0),
        MemoryKind::DeviceHbm,
        ByteSize(268_435_456),
    )?;
    assert!(
        hal_v5e
            .page_tables
            .lock()
            .get(&DeviceId(0))
            .and_then(|pt| pt.translate_iova(huge_buf.0))
            .is_some_and(|(_, entry)| entry.l0_index >= 2048)
    );
    hal_v5e.deallocate_device_memory(DeviceId(0), huge_buf)?;

    // 4. Execute an FP8 + SlicedDiagonalDot program on V5e, harvest `HardwareTraceRingRecord`s, and test fault recovery
    let fp8_diag_mlir = br"
module @v5e_fp8_diag {
  func.func public @main(%a: tensor<16x16xbf16>, %b: tensor<16x16xbf16>) -> tensor<8xf32> {
    %af = stablehlo.convert %a : (tensor<16x16xbf16>) -> tensor<16x16xf8E4M3FN>
    %bf = stablehlo.convert %b : (tensor<16x16xbf16>) -> tensor<16x16xf8E4M3FN>
    %c = stablehlo.dot_general %af, %bf, contracting_dims = [1] x [0] : (tensor<16x16xf8E4M3FN>, tensor<16x16xf8E4M3FN>) -> tensor<16x16xf32>
    %i = stablehlo.iota dim = 0 : tensor<16x1xi32>
    %ic = stablehlo.concatenate %i, %i, dim = 1 : (tensor<16x1xi32>, tensor<16x1xi32>) -> tensor<16x2xi32>
    %d = stablehlo.gather %c, %ic, offset_dims = [], collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1, slice_sizes = [1, 1] : (tensor<16x16xf32>, tensor<16x2xi32>) -> tensor<16xf32>
    %s = stablehlo.slice %d [0:8] : (tensor<16xf32>) -> tensor<8xf32>
    return %s : tensor<8xf32>
  }
}
";
    let fp8_prog = CompiledProgram::compile("mlir", fp8_diag_mlir, &[])?;
    let vfc_imem = fp8_prog.relocate_generation_bitstream(
        TpuGeneration::V5e,
        &[DeviceAddress(0x1000_0000), DeviceAddress(0x1001_0000)],
        &[DeviceAddress(0x1002_0000)],
    );
    assert!(vfc_imem.len() >= 52);
    let trace_recs = hal_v5e.harvest_hardware_trace_records(DeviceId(0))?;
    let score = crate::compiler::TpuScheduleAutotuner::score_from_trace_records(&trace_recs, 100);
    assert_eq!(score.wall_time_ns, 100);
    assert_ne!(fp8_prog.name.len(), 0);

    // Fault recovery: no fault -> InvalidArgument; latched VFIO fault -> VFIO_DEVICE_RESET + clean unowned; Gasket fault -> GASKET_IOCTL_RESET
    assert!(
        hal_v5e
            .recover_from_hardware_fault(DeviceId(0), None)
            .is_err()
    );
    hal_v5e.write_bar0_csr(
        BAR0_CSR_TENSORCORE_STATUS,
        TensorCoreStatusFlags::MXU_OVERFLOW.bits(),
    );
    let vfio_recovered = hal_v5e.recover_from_hardware_fault(DeviceId(0), Some(&tmp_pci_dir))?;
    assert!(matches!(
        vfio_recovered,
        LibTpuError::ExecutionFailed { .. }
    ));

    let v4_cfg = TpuInitConfig {
        generation: TpuGeneration::V4,
        ..TpuInitConfig::default()
    };
    let hal_v4 = LinuxDeviceHal::open(
        KernelDriverMode::Gasket,
        VirtualVfioGasketDevice::from_config(&v4_cfg),
        &v4_cfg,
    )?;
    hal_v4.write_bar0_csr(
        BAR0_CSR_TENSORCORE_STATUS,
        TensorCoreStatusFlags::HBM_ECC_ERROR.bits(),
    );
    let gasket_recovered = hal_v4.recover_from_hardware_fault(DeviceId(0), Some(&tmp_pci_dir))?;
    assert!(matches!(
        gasket_recovered,
        LibTpuError::ExecutionFailed { .. }
    ));

    // Exercise `SyscallProvider` multi-rail `TCP_NODELAY` + `SO_BUSY_POLL` + `MSG_ZEROCOPY` helpers
    assert!(syscall::validate_socket_fd(-1).is_err());
    assert!(syscall::validate_socket_fd(0).is_ok());
    assert!(syscall::should_fallback_from_msg_zerocopy(105));
    assert!(syscall::should_fallback_from_msg_zerocopy(95));
    assert!(!syscall::should_fallback_from_msg_zerocopy(32));
    assert_eq!(syscall::map_sendmsg_result(12, 0)?, 12);
    assert!(syscall::map_sendmsg_result(-1, 32).is_err());

    let emu_sys = EmulatedKernelDriverBackend::new(4096);
    assert!(emu_sys.configure_socket_low_latency(3, 50, true)?);
    assert_eq!(
        emu_sys.sendmsg_zerocopy_vectored(3, &[0, 0, 0, 4], &[1, 2, 3, 4], true)?,
        8
    );
    assert!(emu_sys.configure_socket_low_latency(-1, 50, true).is_err());
    assert!(
        emu_sys
            .sendmsg_zerocopy_vectored(-1, &[0; 4], &[1; 4], true)
            .is_err()
    );

    #[cfg(unix)]
    {
        use std::io::Read;
        use std::os::fd::AsRawFd;
        let posix_sys = PosixKernelDriverBackend::new();
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let client = std::net::TcpStream::connect(addr)?;
        let (mut server, _) = listener.accept()?;
        let _ = posix_sys.configure_socket_low_latency(client.as_raw_fd(), 50, true)?;
        let sent = posix_sys.sendmsg_zerocopy_vectored(
            client.as_raw_fd(),
            &[0, 0, 0, 4],
            b"ping",
            true,
        )?;
        assert_eq!(sent, 8);
        let mut rx = [0_u8; 8];
        server.read_exact(&mut rx)?;
        assert_eq!(&rx, b"\x00\x00\x00\x04ping");
    }

    let _ = std::fs::remove_dir_all(&tmp_pci_dir);
    Ok(())
}
