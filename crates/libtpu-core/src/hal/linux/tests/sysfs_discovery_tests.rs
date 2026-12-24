//! Page-table hashing, pinned DMA inspection, resident `IMEM` invalidation, and ICI fault tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::proto::{ProgramRelocationProtoExt as _, ProtoSchemaMessage as _};

use crate::hal::MockKernelSyscalls;

/// Covers `GasketTwoLevelPageTable::register_large_weight_tensor` small `dmabuf` branch, `compute_program_resident_hash64` `reduce_dims` loop,
///
/// and `harvest_hardware_xplane_traces` `TensorCore` (`unit_tag = 1`) + `SparseCore` (`unit_tag = 2`) event buckets.
#[test]
fn test_linux_hal_page_table_hash_and_xplane_sc_tc_events() -> LibTpuResult<()> {
    let mut pt = GasketTwoLevelPageTable::new(0, 4096, 2048);
    let small_dmabuf = pt.register_large_weight_tensor(0x1000, 0x2000, 4096, Some(9));
    assert_eq!(small_dmabuf.dmabuf_fd, Some(9));
    assert!(small_dmabuf.l0_index >= 2048);
    assert_eq!(small_dmabuf.host_vaddr, 0x2000);

    let gather_mlir = br#"module @sc { func.func @main(%x: tensor<4xf32>, %i: tensor<2x1xi32>) -> tensor<2xf32> { %0 = "stablehlo.gather"(%x, %i) {dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>} : (tensor<4xf32>, tensor<2x1xi32>) -> tensor<2xf32> return %0 : tensor<2xf32> } }"#;
    let mut prog = CompiledProgram::compile("mlir", gather_mlir, b"")?;
    if let Some(first_bundle) = prog.instruction_bundles.first_mut() {
        first_bundle.attrs.reduce_dims = vec![0, 1];
    }
    let h1 = compute_program_resident_hash64(&prog);
    assert_ne!(h1, 0);

    let cfg = TpuInitConfig {
        generation: TpuGeneration::V5p,
        chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
        ..TpuInitConfig::default()
    };
    let hal = LinuxDeviceHal::open(
        KernelDriverMode::Gasket,
        VirtualVfioGasketDevice::from_config(&cfg),
        &cfg,
    )?;
    let a = hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(64))?;
    let b = hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(64))?;
    let out = hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(64))?;
    hal.write_device_memory(DeviceId(0), a, &[0_u8; 16])?;
    hal.write_device_memory(DeviceId(0), b, &[0_u8; 8])?;

    let (exec_res, trace_res) = {
        let _prof_guard = emulator::core_engine::PROFILER_TEST_SERIAL_LOCK.lock();
        ArchitecturalBitStreamEngine::begin_profiler_session();
        let er = hal.execute_program(DeviceId(0), &prog, &[a, b], &[out]);
        let tr = hal.harvest_hardware_xplane_traces(DeviceId(0));
        ArchitecturalBitStreamEngine::end_profiler_session();
        (er, tr)
    };
    exec_res?;
    let xspace = trace_res?;
    assert_ne!(xspace.planes.len(), 0);
    Ok(())
}

/// Covers `inspect_pinned_dma_buffer` across non-emulated empty mirror, emulated lazy D2H sync
/// success, and emulated lazy D2H sync failure when staging buffer is unmapped.
#[test]
fn test_inspect_pinned_dma_buffer_emulated_and_mock_branches() -> LibTpuResult<()> {
    let cfg = TpuInitConfig {
        generation: TpuGeneration::V5e,
        chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
        ..TpuInitConfig::default()
    };
    let mock_hal = LinuxDeviceHal::with_raw_fd(
        KernelDriverMode::Gasket,
        MockKernelSyscalls::default(),
        3,
        &cfg,
    );
    let m_addr =
        mock_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(256))?;
    mock_hal
        .pinned_dma_buffers
        .lock()
        .get_mut(&(DeviceId(0), m_addr))
        .into_iter()
        .for_each(Vec::clear);
    assert_eq!(
        mock_hal.inspect_pinned_dma_buffer(DeviceId(0), m_addr),
        Some(Vec::new())
    );

    let emu_hal = LinuxDeviceHal::open(
        KernelDriverMode::Gasket,
        VirtualVfioGasketDevice::from_config(&cfg),
        &cfg,
    )?;
    let e_addr =
        emu_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(256))?;
    emu_hal.write_device_memory(DeviceId(0), e_addr, &[7_u8, 8, 9, 10])?;
    emu_hal
        .pinned_dma_buffers
        .lock()
        .get_mut(&(DeviceId(0), e_addr))
        .into_iter()
        .for_each(Vec::clear);
    let synced_ok = emu_hal.inspect_pinned_dma_buffer(DeviceId(0), e_addr);
    assert!(
        synced_ok
            .as_ref()
            .is_some_and(|v| v.starts_with(&[7, 8, 9, 10]))
    );

    emu_hal
        .pinned_dma_buffers
        .lock()
        .get_mut(&(DeviceId(0), e_addr))
        .into_iter()
        .for_each(Vec::clear);
    let taken = emu_hal
        .hugepage_pool
        .lock()
        .take_buffer(DeviceId(0), e_addr);
    assert!(taken.is_some());
    let synced_err_fallback = emu_hal.inspect_pinned_dma_buffer(DeviceId(0), e_addr);
    assert!(synced_err_fallback.is_some());
    assert_eq!(
        emu_hal.inspect_pinned_dma_buffer(DeviceId(0), DeviceAddress(0xDEAD_0000)),
        None
    );
    emu_hal
        .pinned_dma_buffers
        .lock()
        .insert((DeviceId(99), DeviceAddress(0xBEEF_0000)), Vec::new());
    assert_eq!(
        emu_hal.inspect_pinned_dma_buffer(DeviceId(99), DeviceAddress(0xBEEF_0000)),
        None
    );
    emu_hal.deallocate_device_memory(DeviceId(0), e_addr)?;
    Ok(())
}

/// Covers `stage_persistent_program_region` empty payload, `preload_physical_asic_executable` input/output mismatch & V2 zero-`SparseCore` guard,
///
/// `program_sparsecore_subcore_csrs` empty bitstream, and `execute_program` resident-program binding invalidation & missing mirror entry.
#[test]
fn test_linux_hal_persistent_and_resident_program_invalidation() -> LibTpuResult<()> {
    let cfg_v5p = TpuInitConfig {
        generation: TpuGeneration::V5p,
        chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
        ..TpuInitConfig::default()
    };
    let hal = LinuxDeviceHal::open(
        KernelDriverMode::Gasket,
        VirtualVfioGasketDevice::from_config(&cfg_v5p),
        &cfg_v5p,
    )?;
    assert_eq!(hal.program_sparsecore_subcore_csrs(&[])?, 0);
    let empty_stage = hal.stage_persistent_program_region(
        DeviceId(0),
        DeviceAddress(HBM_IMEM_TENSORCORE_BASE),
        HBM_IMEM_TENSORCORE_BASE,
        &[],
    )?;
    assert!(empty_stage.1 >= 4096);

    let add_mlir = b"module @m { func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32> return %0 : tensor<4xf32> } }";
    let mut prog = CompiledProgram::compile("mlir", add_mlir, b"")?;
    let in0 = hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;
    let in1 = hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;
    let out0 = hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;
    let out1 = hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;

    let _ = hal.preload_physical_asic_executable(DeviceId(0), &prog, &[in0], &[out0])?;
    let _ = hal.preload_physical_asic_executable(DeviceId(0), &prog, &[in1], &[out0])?;
    let _ = hal.preload_physical_asic_executable(DeviceId(0), &prog, &[in1], &[out1])?;

    prog.parameter_shapes.clear();
    hal.execute_program(DeviceId(0), &prog, &[in0], &[out0])?;
    hal.execute_program(DeviceId(0), &prog, &[in1], &[out0])?;

    let hal_len = LinuxDeviceHal::open(
        KernelDriverMode::Gasket,
        VirtualVfioGasketDevice::from_config(&cfg_v5p),
        &cfg_v5p,
    )?;
    let fixed_out =
        hal_len.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(8192))?;
    let base_in_4k =
        hal_len.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;
    hal_len.execute_program(DeviceId(0), &prog, &[base_in_4k], &[fixed_out])?;
    hal_len.deallocate_device_memory(DeviceId(0), base_in_4k)?;
    let base_in_8k =
        hal_len.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(8192))?;
    assert_eq!(base_in_4k, base_in_8k);
    let _ = hal_len
        .pinned_dma_buffers
        .lock()
        .remove(&(DeviceId(0), fixed_out));
    hal_len.execute_program(DeviceId(0), &prog, &[base_in_8k], &[fixed_out])?;

    let cfg_v2 = TpuInitConfig {
        generation: TpuGeneration::V2,
        chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
        ..TpuInitConfig::default()
    };
    let hal_v2 = LinuxDeviceHal::open(
        KernelDriverMode::Gasket,
        VirtualVfioGasketDevice::from_config(&cfg_v2),
        &cfg_v2,
    )?;
    let gather_mlir = br#"module @sc { func.func @main(%x: tensor<4xf32>, %i: tensor<2x1xi32>) -> tensor<2xf32> { %0 = "stablehlo.gather"(%x, %i) {dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>} : (tensor<4xf32>, tensor<2x1xi32>) -> tensor<2xf32> return %0 : tensor<2xf32> } }"#;
    let gather_prog = CompiledProgram::compile("mlir", gather_mlir, b"")?;
    let v2_a = hal_v2.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(256))?;
    let v2_b = hal_v2.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(256))?;
    let v2_o = hal_v2.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(256))?;
    let _ = hal_v2.preload_physical_asic_executable(
        DeviceId(0),
        &gather_prog,
        &[v2_a, v2_b],
        &[v2_o],
    )?;
    Ok(())
}

/// Covers `poll_ici_link_health_and_reroute` `u64::MAX` combined mask, non-emulated `register_large_llm_weight_tensor`, `sleep_backoff_us` during bring-up timeout,
///
/// and `ring_and_poll_bar2_tensorcore` post-spin hardware fault detection.
#[test]
#[allow(clippy::too_many_lines)]
fn test_linux_hal_ici_mock_weights_backoff_and_bar2_fault() -> LibTpuResult<()> {
    let cfg_v5p = TpuInitConfig {
        generation: TpuGeneration::V5p,
        chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
        ..TpuInitConfig::default()
    };
    let hal = LinuxDeviceHal::open(
        KernelDriverMode::Gasket,
        VirtualVfioGasketDevice::from_config(&cfg_v5p),
        &cfg_v5p,
    )?;
    let num_ports = hal.topology.generation.ici_link_count().min(6);
    for port in 0..num_ports {
        let base = BAR0_CSR_ICI_PORT_HEALTH_BASE
            .saturating_add(u64::from(port) * BAR0_CSR_ICI_PORT_HEALTH_STRIDE);
        hal.write_bar0_csr(base, u64::MAX);
    }
    let mut router = DeadlockFreeIciRouter::new(TpuGeneration::V5p, ChipCoordinates::new(1, 1, 1));
    let _ = hal.poll_ici_link_health_and_reroute(&mut router, ChipCoordinates::new(0, 0, 0));

    let mock_hal = LinuxDeviceHal::with_raw_fd(
        KernelDriverMode::Gasket,
        MockKernelSyscalls::default(),
        3,
        &cfg_v5p,
    );
    let weight_entry = mock_hal.register_large_llm_weight_tensor(
        DeviceId(0),
        DeviceAddress(0x2000_0000),
        0x7000_0000,
        4096,
        None,
    )?;
    assert_eq!(weight_entry.iova, 0x2000_0000);

    let rmap = ChipRegisterMap::for_generation(TpuGeneration::V5p);
    mock_hal.write_bar0_csr(rmap.hib_revision_csr, 1);
    mock_hal.write_bar0_csr(rmap.pll_lock_status_csr, 0);
    let bringup_err = mock_hal.bring_up_physical_asic_sequencer(DeviceId(0), None);
    assert!(matches!(
        bringup_err,
        Err(LibTpuError::ClockIslandUngateTimeout { .. })
    ));

    let add_mlir = b"module @m { func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32> return %0 : tensor<4xf32> } }";
    let prog = CompiledProgram::compile("mlir", add_mlir, b"")?;
    let min_span = usize::try_from(
        rmap.tc0_run_status_csr
            .max(rmap.tc0_pc_csr)
            .max(rmap.tc0_program_location_csr)
            .max(rmap.tc0_vwait_sync_flag_state_csr)
            .saturating_add(64),
    )
    .unwrap_or(65_536);
    let ap_buf = PinnedDmaBuffer::allocate(min_span)?;
    let ap2 = MappedBarAperture {
        bar_index: 2,
        base_vaddr: usize::try_from(ap_buf.host_vaddr()).unwrap_or(0),
        size: ByteSize(ap_buf.capacity()),
        writable: true,
    };
    mock_hal.write_bar0_csr(BAR0_CSR_TENSORCORE_STATUS, 0);
    mock_hal.write_bar0_csr(BAR0_CSR_ERROR_COLLECTOR_SOURCES, 0);
    let poll_res = std::thread::scope(|s| {
        let hal_ref = &mock_hal;
        s.spawn(move || {
            while ap2
                .read_csr_u64(MmioOffset(rmap.tc0_run_status_csr))
                .unwrap_or(0)
                == 0
            {
                std::thread::yield_now();
            }
            std::thread::sleep(std::time::Duration::from_millis(3));
            hal_ref.write_bar0_csr(
                BAR0_CSR_TENSORCORE_STATUS,
                TensorCoreStatusFlags::HBM_ECC_ERROR.bits(),
            );
        });
        mock_hal.ring_and_poll_bar2_tensorcore(ap2, DeviceId(0), &prog, 1, 500)
    });
    assert!(poll_res.is_err());

    // Cover remaining `LinuxDeviceHal` branches:
    // 1. `program_sparsecore_subcore_csrs` on `sc_bitstream.is_empty()` and on `V3` (`sparse_cores_per_chip == 0`),
    //    plus `stage_persistent_asic_program` with a sparse `Gather` program
    assert_eq!(mock_hal.program_sparsecore_subcore_csrs(&[])?, 0);
    let v3_cfg = TpuInitConfig {
        generation: TpuGeneration::V3,
        ..TpuInitConfig::default()
    };
    let v3_hal = LinuxDeviceHal::open(
        KernelDriverMode::Gasket,
        VirtualVfioGasketDevice::from_config(&v3_cfg),
        &v3_cfg,
    )?;
    assert_eq!(v3_hal.program_sparsecore_subcore_csrs(&[1_u8; 16])?, 0);

    let sparse_prog = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%t: tensor<8x4xf32>, %i: tensor<2x1xi32>) -> tensor<2x4xf32> { %g = \"stablehlo.gather\"(%t, %i) {dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>} : (tensor<8x4xf32>, tensor<2x1xi32>) -> tensor<2x4xf32> return %g : tensor<2x4xf32> } }",
            &[],
        )?;
    let sp_in0 =
        mock_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(128))?;
    let sp_in1 =
        mock_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16))?;
    let sp_out =
        mock_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(64))?;
    let _ = mock_hal.preload_physical_asic_executable(
        DeviceId(0),
        &sparse_prog,
        &[sp_in0, sp_in1],
        &[sp_out],
    )?;
    mock_hal.deallocate_device_memory(DeviceId(0), sp_in0)?;
    mock_hal.deallocate_device_memory(DeviceId(0), sp_in1)?;
    mock_hal.deallocate_device_memory(DeviceId(0), sp_out)?;

    // 2. `verify_optical_serdes_link_training` via `IciLinkHealthFlags` (`PCS_ALIGN_LOCKED | LLR_CREDITS_READY`)
    //    and `handle_ici_link_fault_and_emit_diagnostics` with `credit_stall_cycles > 0`
    let v5e_cfg = TpuInitConfig {
        generation: TpuGeneration::V5e,
        chips_per_host_bounds: ChipCoordinates::new(2, 2, 1),
        ..TpuInitConfig::default()
    };
    let v5e_hal = LinuxDeviceHal::open(
        KernelDriverMode::Vfio,
        VirtualVfioGasketDevice::from_config(&v5e_cfg),
        &v5e_cfg,
    )?;
    let health_lock_bits =
        (IciLinkHealthFlags::PCS_ALIGN_LOCKED | IciLinkHealthFlags::LLR_CREDITS_READY).bits();
    for port in 0..6_u64 {
        let base = BAR0_CSR_ICI_PORT_HEALTH_BASE + port * BAR0_CSR_ICI_PORT_HEALTH_STRIDE;
        v5e_hal.write_bar0_csr(base, health_lock_bits);
    }
    assert!(
        v5e_hal
            .verify_optical_serdes_link_training(0, 2, 50)
            .is_ok()
    );
    let full_health_bits = (IciLinkHealthFlags::PCS_ALIGN_LOCKED
        | IciLinkHealthFlags::FEC_SYNCED
        | IciLinkHealthFlags::LLR_CREDITS_READY)
        .bits();
    for port in 0..6_u64 {
        let base = BAR0_CSR_ICI_PORT_HEALTH_BASE + port * BAR0_CSR_ICI_PORT_HEALTH_STRIDE;
        v5e_hal.write_bar0_csr(base, full_health_bits);
        if port == 0 {
            v5e_hal.write_bar0_csr(base + 16, 5); // `credit_stall_cycles > 0`
        }
    }
    let mut router_v5e =
        DeadlockFreeIciRouter::new(TpuGeneration::V5e, ChipCoordinates::new(2, 2, 1));
    let diag_stall = v5e_hal.handle_ici_link_fault_and_emit_diagnostics(
        &mut router_v5e,
        ChipCoordinates::new(0, 0, 0),
    )?;
    assert!(diag_stall.newly_faulted_links >= 1);

    // 3. `execute_program` same-program-different-buffers (`same_program && !same_bindings`) and second-device `encoded_program_cache` hit
    let b0 = v5e_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(64))?;
    let b1 = v5e_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(64))?;
    let b2 = v5e_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(64))?;
    v5e_hal.execute_program(DeviceId(0), &prog, &[b0], &[b1])?;
    v5e_hal.execute_program(DeviceId(0), &prog, &[b0], &[b2])?;
    let d1_in = v5e_hal.allocate_device_memory(DeviceId(1), MemoryKind::DeviceHbm, ByteSize(64))?;
    let d1_out =
        v5e_hal.allocate_device_memory(DeviceId(1), MemoryKind::DeviceHbm, ByteSize(64))?;
    v5e_hal.execute_program(DeviceId(1), &prog, &[d1_in], &[d1_out])?;
    v5e_hal.deallocate_device_memory(DeviceId(0), b0)?;
    v5e_hal.deallocate_device_memory(DeviceId(0), b1)?;
    v5e_hal.deallocate_device_memory(DeviceId(0), b2)?;
    v5e_hal.deallocate_device_memory(DeviceId(1), d1_in)?;
    v5e_hal.deallocate_device_memory(DeviceId(1), d1_out)?;

    // 4. `harvest_hardware_trace_records`, `recover_from_hardware_fault(..., None)`,
    //    `verify_optical_serdes_link_training` direct `OpticalPcsLockFlags` + `LINK_FAULT` + `UNCORRECTABLE_CRC_FAULT`,
    //    `handle_ici_link_fault_and_emit_diagnostics` with `FEC_SYMBOL_WARN`, VFIO `bring_up_physical_asic_sequencer`,
    //    and `256 MiB` `ExtendedTwoLevel` + lazy untouched deallocation (`3135 F`, `3690..3696`, `3753 T`, `3811`, `4205 F`, `4305 T`, `4395 T`, `4501 F`)
    let _ = mock_hal.harvest_hardware_trace_records(DeviceId(0))?;
    let mut evt_empty = crate::runtime_state::build_megascale_error_digest_test_event(false);
    evt_empty.event = None;

    // Direct `OpticalPcsLockFlags` ready (`3690 T`, `3691 T -> 3693`)
    let direct_ready = (OpticalPcsLockFlags::PCS_ALIGNED
        | OpticalPcsLockFlags::LANE_DESKEWED
        | OpticalPcsLockFlags::CREDIT_READY)
        .bits();
    for port in 0..6_u64 {
        let base = BAR0_CSR_ICI_PORT_HEALTH_BASE + port * BAR0_CSR_ICI_PORT_HEALTH_STRIDE;
        v5e_hal.write_bar0_csr(base, direct_ready);
    }
    assert!(
        v5e_hal
            .verify_optical_serdes_link_training(0, 1, 10)
            .is_ok()
    );

    // `direct_pcs` with `LINK_FAULT` (`3691 F`) and `health_view` with `UNCORRECTABLE_CRC_FAULT` (`3696 F`)
    v5e_hal.write_bar0_csr(
        BAR0_CSR_ICI_PORT_HEALTH_BASE,
        direct_ready | OpticalPcsLockFlags::LINK_FAULT.bits(),
    );
    assert!(
        v5e_hal
            .verify_optical_serdes_link_training(0, 1, 10)
            .is_err()
    );
    v5e_hal.write_bar0_csr(
        BAR0_CSR_ICI_PORT_HEALTH_BASE,
        (IciLinkHealthFlags::PCS_ALIGN_LOCKED
            | IciLinkHealthFlags::LLR_CREDITS_READY
            | IciLinkHealthFlags::UNCORRECTABLE_CRC_FAULT)
            .bits(),
    );
    assert!(
        v5e_hal
            .verify_optical_serdes_link_training(0, 1, 10)
            .is_err()
    );

    // `FEC_SYMBOL_WARN` without `credit_stall_cycles` (`3753 T`)
    for port in 0..6_u64 {
        let base = BAR0_CSR_ICI_PORT_HEALTH_BASE + port * BAR0_CSR_ICI_PORT_HEALTH_STRIDE;
        let bits = if port == 0 {
            full_health_bits | IciLinkHealthFlags::FEC_SYMBOL_WARN.bits()
        } else {
            full_health_bits
        };
        v5e_hal.write_bar0_csr(base, bits);
        v5e_hal.write_bar0_csr(base + 16, 0);
    }
    let diag_fec = v5e_hal.handle_ici_link_fault_and_emit_diagnostics(
        &mut router_v5e,
        ChipCoordinates::new(0, 0, 0),
    )?;
    assert!(diag_fec.megascale_error_digest.is_some());

    // `recover_from_hardware_fault(DeviceId(0), None)` (`3135 F`) and VFIO `bring_up_physical_asic_sequencer` (`4205 F -> 4230`)
    v5e_hal.write_bar0_csr(
        BAR0_CSR_TENSORCORE_STATUS,
        TensorCoreStatusFlags::HBM_ECC_ERROR.bits(),
    );
    assert!(
        v5e_hal
            .recover_from_hardware_fault(DeviceId(0), None)
            .is_ok()
    );
    let _ = v5e_hal.bring_up_physical_asic_sequencer(DeviceId(0), None)?;

    // `256 MiB` `ExtendedTwoLevel` lazy buffer (`4305 T -> 4306`, `4395 T` on non-emulated `mock_hal`) + untouched lazy dealloc (`4501 F`)
    let huge_mock = mock_hal.allocate_device_memory(
        DeviceId(0),
        MemoryKind::DeviceHbm,
        ByteSize(16_777_216),
    )?;
    let mock_16m_src = vec![0x11_u8; 16_777_216];
    mock_hal.write_device_memory(DeviceId(0), huge_mock, &mock_16m_src)?;
    let mut mock_16m_dst = vec![0_u8; 16_777_216];
    mock_hal.read_device_memory(DeviceId(0), huge_mock, &mut mock_16m_dst)?;
    mock_hal.deallocate_device_memory(DeviceId(0), huge_mock)?;
    let huge_256m = v5e_hal.allocate_device_memory(
        DeviceId(0),
        MemoryKind::DeviceHbm,
        ByteSize(268_435_456),
    )?;
    v5e_hal.write_device_memory(DeviceId(0), huge_256m, &[1_u8; 16])?;
    v5e_hal.deallocate_device_memory(DeviceId(0), huge_256m)?;
    let untouched_16m =
        v5e_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16_777_216))?;
    v5e_hal.deallocate_device_memory(DeviceId(0), untouched_16m)?;
    let detached_small =
        v5e_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;
    let _ = v5e_hal
        .hugepage_pool
        .lock()
        .take_buffer(DeviceId(0), detached_small);
    v5e_hal.deallocate_device_memory(DeviceId(0), detached_small)?;

    // Exercise `ConservativeHostFallback`, `VerifiedTraceAuto`, `ForcedSilicon` (empty dir fallback + file read),
    // `active_bar_vmas_per_chip`, `schedule_and_stage_unelided_gemm`, and `>= 16 MiB` direct H2D/D2H streaming
    let cons = v5e_hal.graduate_post_flr_sequencer_with_policy(
        DeviceId(0),
        crate::types::SequencerGraduationPolicy::ConservativeHostFallback,
        None,
        None,
    )?;
    assert!(cons.is_none());

    let direct_16m =
        v5e_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16_777_216))?;
    let src_16m = vec![0x42_u8; 16_777_216];
    v5e_hal.write_device_memory(DeviceId(0), direct_16m, &src_16m)?;
    let mut dst_16m = vec![0_u8; 16_777_216];
    v5e_hal.read_device_memory(DeviceId(0), direct_16m, &mut dst_16m)?;
    assert_eq!(dst_16m.first().copied(), Some(0x42));
    assert_eq!(dst_16m.last().copied(), Some(0x42));
    v5e_hal.deallocate_device_memory(DeviceId(0), direct_16m)?;

    let auto_rep = v5e_hal.graduate_post_flr_sequencer_with_policy(
        DeviceId(0),
        crate::types::SequencerGraduationPolicy::VerifiedTraceAuto,
        None,
        None,
    )?;
    assert_eq!(auto_rep.map(|r| r.physical_mxu_graduated), Some(true));
    // Now `should_use_physical_hw_dispatch(DeviceId(0))` is `true`: exercise `>= 16 MiB` staged H2D/D2H path
    let hw_staged_16m =
        v5e_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16_777_216))?;
    v5e_hal.write_device_memory(DeviceId(0), hw_staged_16m, &src_16m)?;
    v5e_hal.read_device_memory(DeviceId(0), hw_staged_16m, &mut dst_16m)?;
    v5e_hal.deallocate_device_memory(DeviceId(0), hw_staged_16m)?;

    let fw_dir = std::env::temp_dir().join(format!("libtpu_post_flr_fw_{}", std::process::id()));
    std::fs::create_dir_all(&fw_dir).ok();
    let absent_rep = v5e_hal.graduate_post_flr_sequencer_with_policy(
        DeviceId(0),
        crate::types::SequencerGraduationPolicy::ForcedSilicon,
        None,
        Some(&fw_dir),
    )?;
    assert_eq!(absent_rep.map(|r| r.firmware_staged), Some(false));
    assert!(
        mock_hal
            .graduate_post_flr_sequencer_with_policy(
                DeviceId(0),
                crate::types::SequencerGraduationPolicy::VerifiedTraceAuto,
                None,
                None,
            )?
            .is_some_and(|r| !r.firmware_staged)
    );
    let fw_desc = PostFlrMicrocodeDescriptor::for_generation(TpuGeneration::V5e);
    let fw_file = fw_dir.join(format!(
        "tpu_{}_slot{}.bin",
        TpuGeneration::V5e.short_name(),
        fw_desc.firmware_slot.as_u8()
    ));
    std::fs::write(
        &fw_file,
        PostFlrMicrocodeDescriptor::canonical_microcode_image(TpuGeneration::V5e),
    )
    .ok();
    let file_rep = v5e_hal.graduate_post_flr_sequencer_with_policy(
        DeviceId(0),
        crate::types::SequencerGraduationPolicy::VerifiedTraceAuto,
        None,
        Some(&fw_dir),
    )?;
    assert_eq!(file_rep.map(|r| r.firmware_staged), Some(true));
    std::fs::remove_file(&fw_file).ok();
    std::fs::create_dir_all(&fw_file).ok();
    assert!(
        v5e_hal
            .graduate_post_flr_sequencer_with_policy(
                DeviceId(0),
                crate::types::SequencerGraduationPolicy::VerifiedTraceAuto,
                None,
                Some(&fw_dir),
            )
            .is_err()
    );
    std::fs::remove_dir_all(&fw_dir).ok();

    assert!(v5e_hal.active_bar_vmas_per_chip(DeviceId(0)) <= 2);
    assert!(mock_hal.active_bar_vmas_per_chip(DeviceId(0)) <= 2);
    let unelided_plan = v5e_hal.schedule_and_stage_unelided_gemm(
        DeviceId(0),
        4096,
        4096,
        4096,
        crate::types::ElementType::Bf16,
    )?;
    assert_eq!(unelided_plan.tile_dim, 128);
    assert!(unelided_plan.max_bar_vmas_per_chip <= 2);
    let v5p_cfg_epi = TpuInitConfig {
        generation: TpuGeneration::V5p,
        ..TpuInitConfig::default()
    };
    let v5p_hal_epi = LinuxDeviceHal::open(
        KernelDriverMode::Vfio,
        VirtualVfioGasketDevice::from_config(&v5p_cfg_epi),
        &v5p_cfg_epi,
    )?;
    let epi_staged = v5p_hal_epi.schedule_and_stage_unelided_gemm_with_epilogue(
        DeviceId(0),
        4096,
        4096,
        4096,
        crate::types::ElementType::Bf16,
        crate::compiler::llo::UnelidedVpuEpilogueKind::BiasSilu,
        crate::compiler::llo::UnelidedOutputDowncastKind::RneBf16,
    )?;
    assert_eq!(epi_staged.tensor_cores_per_chip, 2);
    assert!(epi_staged.tc1_output_tiles > 0);
    let huge_emu = v5e_hal.allocate_device_memory(
        DeviceId(0),
        MemoryKind::DeviceHbm,
        ByteSize(64 * 1024 * 1024),
    )?;
    v5e_hal.deallocate_device_memory(DeviceId(0), huge_emu)?;
    let huge_mock = mock_hal.allocate_device_memory(
        DeviceId(0),
        MemoryKind::DeviceHbm,
        ByteSize(64 * 1024 * 1024),
    )?;
    mock_hal.deallocate_device_memory(DeviceId(0), huge_mock)?;

    // Exercise `execute_hardware_ici_ring_collective` happy path + deadline timeout
    let ici_coords = [
        ChipCoordinates::new(0, 0, 0),
        ChipCoordinates::new(1, 0, 0),
        ChipCoordinates::new(1, 1, 0),
        ChipCoordinates::new(0, 1, 0),
    ];
    let ici_iovas = [0x1000_0000_u64, 0x2000_0000, 0x3000_0000, 0x4000_0000];
    let ring_ok = v5e_hal.execute_hardware_ici_ring_collective(
        DeviceId(0),
        &router_v5e,
        IciHardwareCollectiveKind::AllReduce,
        CollectiveReductionOp::Sum,
        crate::types::IciRingEpochId(1),
        0,
        &ici_coords,
        &ici_iovas,
        32_768,
        crate::types::SyncFlagId(2),
        false,
    )?;
    assert_eq!(ring_ok.chunk_descriptors.len(), 6);
    let pipe_ov = v5e_hal.execute_pipelined_mxu_ici_collective_overlap(
        DeviceId(0),
        &router_v5e,
        crate::types::ComputeCollectiveOverlapGranularity::HardwareAsyncDmaRing,
        IciHardwareCollectiveKind::AllReduce,
        CollectiveReductionOp::Sum,
        crate::types::IciRingEpochId(10),
        0,
        &ici_coords,
        &ici_iovas,
        64,
        262_144,
        crate::types::SyncFlagId(4),
        None,
    )?;
    assert_eq!(pipe_ov.num_pipeline_chunks, 4);
    assert!(pipe_ov.hidden_ici_latency_bps.as_u16() >= 8_500);
    assert!(matches!(
        v5e_hal.execute_hardware_ici_ring_collective(
            DeviceId(0),
            &router_v5e,
            IciHardwareCollectiveKind::AllReduce,
            CollectiveReductionOp::Sum,
            crate::types::IciRingEpochId(2),
            0,
            &ici_coords,
            &ici_iovas,
            32_768,
            crate::types::SyncFlagId(2),
            true,
        ),
        Err(LibTpuError::IciHardwareRingCollectiveError(_))
    ));

    // Exercise `stage_unelided_sparsecore_coo_dma_plan` happy path + empty/no-SC error branch
    let sc_eng =
        crate::compiler::sparsecore::SparseCoreCooDmaQueueEngine::new(TpuGeneration::V5e, 0);
    let sc_opt = crate::compiler::sparsecore::SparseCoreOptimizerConfig::new(
        crate::compiler::sparsecore::SparseCoreGradientOptimizer::Adagrad { epsilon: 1.0e-8 },
        0.05,
    );
    let mut sc_tbl = vec![1.0_f32; 16];
    let mut sc_s0 = vec![0.1_f32; 16];
    let mut sc_s1 = Vec::new();
    let mut sc_s2 = Vec::new();
    let sc_entries = [crate::compiler::sparsecore::CooSparseEntry {
        sample_id: 0,
        row_id: 1,
        weight: 1.0,
    }];
    let sc_plan = sc_eng.plan_and_execute_unelided_update(
        4,
        4,
        2,
        crate::types::CooDedupBucketCount::new(16)?,
        crate::types::SparseCoreDmaQueueId::new(0)?,
        crate::types::EmbeddingMutationResidency::PhysicalSparseCoreDma,
        &sc_entries,
        &[0.5_f32; 4],
        1,
        &sc_opt,
        &mut sc_tbl,
        &mut sc_s0,
        &mut sc_s1,
        &mut sc_s2,
        crate::types::SyncFlagId(4),
    )?;
    let staged_mask = v5e_hal.stage_unelided_sparsecore_coo_dma_plan(&sc_plan)?;
    assert_ne!(staged_mask, 0);
    let mut empty_sc_plan = sc_plan;
    empty_sc_plan.subcore_descriptors.clear();
    assert!(matches!(
        v5e_hal.stage_unelided_sparsecore_coo_dma_plan(&empty_sc_plan),
        Err(LibTpuError::SparseCoreCooDmaQueueError(_))
    ));

    // Cover `HybridPosixHardwareBackend` (`is_hardware_emulated_device && is_real_posix_kernel_driver`) post-FLR guest fallback
    let (_, hybrid_sys) = HybridPosixHardwareBackend::open_with_syscalls(
        VirtualVfioGasketDevice::from_config(&v5e_cfg),
        "/dev/accel0",
        KernelDriverMode::Gasket,
        &v5e_cfg,
    )?;
    let hybrid_hal = LinuxDeviceHal::open_with_path(
        KernelDriverMode::Gasket,
        "/dev/accel0",
        hybrid_sys,
        &v5e_cfg,
    )?;
    let guest_rep = hybrid_hal.graduate_post_flr_sequencer_with_policy(
        DeviceId(0),
        crate::types::SequencerGraduationPolicy::VerifiedTraceAuto,
        None,
        None,
    )?;
    assert_eq!(guest_rep.map(|r| r.firmware_staged), Some(false));

    // Exercise `graduate_warm_or_post_flr_with_dispatch_mode` across `ForceDisable`, `Auto`
    // fallback, `ForceEnable` `MicrocodeFirmwareDiscoveryError`, and `sysfs` warm attach
    assert!(
        hybrid_hal
            .graduate_warm_or_post_flr_with_dispatch_mode(
                DeviceId(0),
                crate::types::ResetOnOpenPolicy::PreserveUngatedClockIslands,
                crate::config::HardwareDispatchMode::ForceDisable,
                None,
                None,
            )?
            .is_none()
    );
    let auto_guest = hybrid_hal.graduate_warm_or_post_flr_with_dispatch_mode(
        DeviceId(0),
        crate::types::ResetOnOpenPolicy::PreserveUngatedClockIslands,
        crate::config::HardwareDispatchMode::Auto,
        None,
        None,
    )?;
    assert_eq!(auto_guest.map(|r| r.physical_mxu_graduated), Some(false));
    assert!(matches!(
        hybrid_hal.graduate_warm_or_post_flr_with_dispatch_mode(
            DeviceId(0),
            crate::types::ResetOnOpenPolicy::PreserveUngatedClockIslands,
            crate::config::HardwareDispatchMode::ForceEnable,
            None,
            None,
        ),
        Err(LibTpuError::MicrocodeFirmwareDiscoveryError(_))
    ));

    let warm_sysfs = std::env::temp_dir().join(format!("libtpu_warm_sysfs_{}", std::process::id()));
    let warm_dev0 = warm_sysfs.join("accel0").join("device");
    std::fs::create_dir_all(&warm_dev0).ok();
    std::fs::write(warm_dev0.join("reset_on_open"), b"1\n").ok();
    std::fs::write(warm_dev0.join("is_device_owned"), b"0\n").ok();
    let v5e_rmap = ChipRegisterMap::for_generation(TpuGeneration::V5e);
    let v5e_desc = PostFlrMicrocodeDescriptor::for_generation(TpuGeneration::V5e);
    hybrid_hal.syscalls.mmio_write_u64(
        0,
        MmioOffset(v5e_rmap.clock_island_status_csr),
        v5e_desc.pxc_clock_island_mask.0,
    )?;
    let warm_ok = hybrid_hal.graduate_warm_or_post_flr_with_dispatch_mode(
        DeviceId(0),
        crate::types::ResetOnOpenPolicy::PreserveUngatedClockIslands,
        crate::config::HardwareDispatchMode::ForceEnable,
        Some(&warm_sysfs),
        None,
    )?;
    assert_eq!(warm_ok.map(|r| r.physical_mxu_graduated), Some(true));
    assert_eq!(
        warm_ok.and_then(|r| r.firmware_source),
        Some(crate::types::FirmwareBlobSourceKind::PreUngatedHardware)
    );
    // Verify `reset_on_open` was restored to `1` and `is_device_owned` remains `0`
    assert_eq!(
        read_sysfs_accel_flag(&warm_sysfs, 0, "reset_on_open"),
        Some(1)
    );
    verify_sysfs_devices_unowned(&warm_sysfs, 1)?;
    let empty_fw = warm_sysfs.join("empty_fw");
    std::fs::create_dir_all(&empty_fw).ok();
    assert!(matches!(
        hybrid_hal.graduate_warm_or_post_flr_with_dispatch_mode(
            DeviceId(0),
            crate::types::ResetOnOpenPolicy::TriggerKernelReset,
            crate::config::HardwareDispatchMode::ForceEnable,
            Some(&warm_sysfs),
            Some(&empty_fw),
        ),
        Err(LibTpuError::MicrocodeFirmwareDiscoveryError(_))
    ));
    hybrid_hal
        .sequencer_ready_devices
        .lock()
        .remove(&DeviceId(0));
    std::fs::remove_dir_all(&warm_sysfs).ok();
    let hyb_addr = TpuHal::allocate_device_memory(
        &hybrid_hal,
        DeviceId(0),
        MemoryKind::DeviceHbm,
        ByteSize(256),
    )?;
    TpuHal::write_device_memory(&hybrid_hal, DeviceId(0), hyb_addr, &[42_u8; 64])?;
    let mut hyb_readback = [0_u8; 64];
    TpuHal::read_device_memory(&hybrid_hal, DeviceId(0), hyb_addr, &mut hyb_readback)?;
    assert_eq!(hyb_readback, [42_u8; 64]);
    let id_prog = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> { return %arg0 : tensor<4xf32> } }",
            &[],
        )?;
    TpuHal::execute_program(&hybrid_hal, DeviceId(0), &id_prog, &[hyb_addr], &[hyb_addr])?;
    TpuHal::deallocate_device_memory(&hybrid_hal, DeviceId(0), hyb_addr)?;

    // Exercise bare-metal `SC0..SC3` silicon queue on `hybrid_hal` (happy, invalid device, timeout)
    let sc_entries = [crate::compiler::sparsecore::CooSparseEntry {
        sample_id: 0,
        row_id: 3,
        weight: 1.0,
    }];
    let sc_opt = crate::compiler::sparsecore::SparseCoreOptimizerConfig {
        optimizer: crate::compiler::sparsecore::SparseCoreGradientOptimizer::Adagrad {
            epsilon: 1.0e-8,
        },
        learning_rate: 0.1,
        weight_decay_factor: 0.0,
        multiply_weight_decay_by_lr: false,
        gradient_clip: None,
        weight_clip: None,
    };
    let sc_spec = crate::compiler::sparsecore::OverlappedSparseCoreStepSpec {
        table_rows: 16,
        embedding_dim: 2,
        batch_size: 1,
        unsplit_tile_rows: 8,
        dedup_buckets: crate::types::CooDedupBucketCount::new(16)?,
        base_dma_queue: crate::types::SparseCoreDmaQueueId(0),
        step_t_scatter_entries: &sc_entries,
        step_t_upstream_grad: &[0.5_f32, -0.25],
        next_step_gather_entries: Some(&sc_entries),
        combiner: crate::compiler::sparsecore::EmbeddingCombiner::Sum,
        opt_config: &sc_opt,
        base_sync_flag: crate::types::SyncFlagId(4),
        timeout_us: 1_000,
    };
    let mut sc_tbl = vec![1.0_f32; 32];
    let mut sc_acc = vec![0.1_f32; 32];
    let sc_rep = hybrid_hal.execute_bare_metal_sparsecore_silicon_queue(
        DeviceId(0),
        &sc_spec,
        false,
        || Ok(()),
        &mut sc_tbl,
        &mut sc_acc,
        &mut [],
        &mut [],
    )?;
    assert_eq!(sc_rep.total_unique_rows_updated, 1);
    assert!(
        hybrid_hal
            .execute_bare_metal_sparsecore_silicon_queue(
                DeviceId(99),
                &sc_spec,
                false,
                || Ok(()),
                &mut sc_tbl,
                &mut sc_acc,
                &mut [],
                &mut [],
            )
            .is_err()
    );
    assert!(matches!(
        hybrid_hal.execute_bare_metal_sparsecore_silicon_queue(
            DeviceId(0),
            &sc_spec,
            true,
            || Ok(()),
            &mut sc_tbl,
            &mut sc_acc,
            &mut [],
            &mut [],
        ),
        Err(LibTpuError::SparseCoreSiliconQueueTimeout(_))
    ));
    assert!(
        VirtualVfioGasketDevice::default()
            .try_fast_execute_imem(DeviceId(0), 0, 64, 0, 3, &[], &[], 1, true)
            .is_err()
    );
    assert!(
        PosixKernelDriverBackend
            .sendmsg_zerocopy_vectored(9999, &[0_u8; 4], &[1_u8, 2], false)
            .is_err()
    );

    // Cover `is_live_silicon` true & false branches, `ForcedSilicon` on clock-gated chip,
    // single-TC & 1-tile dual-TC `schedule_and_stage_unelided_gemm_with_epilogue`,
    // non-emulated `pre_pin_bar2_hugepage_windows`, pre-populated `pinned_dma_buffers` striped P2P,
    // and `already_resident` `uploaded_imem_slots` re-entry (`prog_a -> prog_b -> prog_a`).
    let cfg_v6 = TpuInitConfig {
        generation: TpuGeneration::V6e,
        ..TpuInitConfig::default()
    };
    let plain_vdev = VirtualVfioGasketDevice::from_config(&cfg_v6);
    let hal_v6 = LinuxDeviceHal::open(KernelDriverMode::Vfio, plain_vdev, &cfg_v6)?;
    hal_v6.write_bar0_csr(0x0403_A000, 0);
    let forced_rep = hal_v6.graduate_post_flr_sequencer_with_policy(
        DeviceId(0),
        crate::types::SequencerGraduationPolicy::ForcedSilicon,
        None,
        None,
    )?;
    assert!(forced_rep.is_some());
    let _ = hal_v6.schedule_and_stage_unelided_gemm_with_epilogue(
        DeviceId(0),
        256,
        256,
        256,
        crate::types::ElementType::Bf16,
        crate::compiler::llo::UnelidedVpuEpilogueKind::Relu,
        crate::compiler::llo::UnelidedOutputDowncastKind::RneBf16,
    )?;

    let cfg_v7 = TpuInitConfig {
        generation: TpuGeneration::V7x,
        ..TpuInitConfig::default()
    };
    let hal_v7 = LinuxDeviceHal::open(
        KernelDriverMode::Vfio,
        VirtualVfioGasketDevice::from_config(&cfg_v7),
        &cfg_v7,
    )?;
    // 1-tile `256x256` on dual-TC `V7x` -> `tc1_output_tiles == 0`, then `512x512` -> `tc1_output_tiles > 0`
    let _ = hal_v7.schedule_and_stage_unelided_gemm_with_epilogue(
        DeviceId(0),
        256,
        256,
        256,
        crate::types::ElementType::Bf16,
        crate::compiler::llo::UnelidedVpuEpilogueKind::BiasGelu,
        crate::compiler::llo::UnelidedOutputDowncastKind::RneBf16,
    )?;
    let _ = hal_v7.schedule_and_stage_unelided_gemm_with_epilogue(
        DeviceId(0),
        512,
        512,
        512,
        crate::types::ElementType::Bf16,
        crate::compiler::llo::UnelidedVpuEpilogueKind::BiasGelu,
        crate::compiler::llo::UnelidedOutputDowncastKind::RneBf16,
    )?;

    // `is_live_silicon == true` on `hybrid_hal` + `is_live_silicon == false` on `hal_v7`
    hybrid_hal
        .sequencer_ready_devices
        .lock()
        .insert(DeviceId(0));
    hybrid_hal.write_bar0_csr(BAR0_CSR_SYNC_FLAG_BASE + 6 * 8, 1);
    let _ = hybrid_hal.execute_bare_metal_sparsecore_silicon_queue(
        DeviceId(0),
        &sc_spec,
        false,
        || Ok(()),
        &mut sc_tbl,
        &mut sc_acc,
        &mut [],
        &mut [],
    )?;
    let _ = hal_v7.execute_bare_metal_sparsecore_silicon_queue(
        DeviceId(0),
        &sc_spec,
        false,
        || Ok(()),
        &mut sc_tbl,
        &mut sc_acc,
        &mut [],
        &mut [],
    )?;

    let forced_guest = hybrid_hal.graduate_post_flr_sequencer_with_policy(
        DeviceId(0),
        crate::types::SequencerGraduationPolicy::ForcedSilicon,
        None,
        None,
    )?;
    assert!(forced_guest.is_some());

    {
        /// Minimal non-emulated [`SyscallProvider`] mock exercising `is_hardware_emulated_device() == false` BAR2 pinning and striped P2P error propagation.
        #[derive(Debug)]
        struct NonEmulatedBar2MockSys {
            /// Whether `mmio_write_u64` should inject a ring dispatch error.
            fail_mmio: Arc<std::sync::atomic::AtomicBool>,
        }
        impl SyscallProvider for NonEmulatedBar2MockSys {
            fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
                Ok(10)
            }
            fn ioctl_device(&self, _fd: i32, _req: u64, _sz: usize) -> LibTpuResult<i32> {
                Ok(0)
            }
            fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
                Ok(())
            }
            fn is_hardware_emulated_device(&self) -> bool {
                self.fail_mmio.load(Ordering::Relaxed)
            }
            fn mmio_write_u64(
                &self,
                _bar_index: u8,
                _offset: MmioOffset,
                _value: u64,
            ) -> LibTpuResult<()> {
                if self.fail_mmio.load(Ordering::Relaxed) {
                    return Err(LibTpuError::ExecutionFailed {
                        device_id: 0,
                        reason: String::from("mock striped ring mmio fault"),
                    });
                }
                Ok(())
            }
        }
        let fail_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let hal_non_emu = LinuxDeviceHal::open(
            KernelDriverMode::Vfio,
            NonEmulatedBar2MockSys {
                fail_mmio: Arc::clone(&fail_flag),
            },
            &cfg_v6,
        )?;
        assert!(hal_non_emu.pre_pin_bar2_hugepage_windows(2_097_152)? >= 1);
        hal_non_emu
            .sequencer_ready_devices
            .lock()
            .insert(DeviceId(0));
        let ne_addr = TpuHal::allocate_device_memory(
            &hal_non_emu,
            DeviceId(0),
            MemoryKind::DeviceHbm,
            ByteSize(16_777_216),
        )?;
        // 1. `16 MiB` (`DIRECT_BAR2_P2P_THRESHOLD_BYTES`) striped BAR2 P2P write with non-empty `pinned_dma_buffers` (`5274-5278`)
        hal_non_emu
            .pinned_dma_buffers
            .lock()
            .insert((DeviceId(0), ne_addr), vec![0_u8; 16_777_216]);
        TpuHal::write_device_memory(
            &hal_non_emu,
            DeviceId(0),
            ne_addr,
            &vec![0x11_u8; 16_777_216],
        )?;
        // 2. Remove `pinned_dma_buffers` entry and write `16 MiB` (`5271 None`) + `64 KiB` (`5550 None`)
        let _ = hal_non_emu
            .pinned_dma_buffers
            .lock()
            .remove(&(DeviceId(0), ne_addr));
        TpuHal::write_device_memory(
            &hal_non_emu,
            DeviceId(0),
            ne_addr,
            &vec![0x5A_u8; 16_777_216],
        )?;
        TpuHal::write_device_memory(&hal_non_emu, DeviceId(0), ne_addr, &vec![0x33_u8; 65_536])?;
        // 3. Inject ring MMIO fault on `16 MiB` striped BAR2 P2P write (`5266 ?`)
        fail_flag.store(true, Ordering::Relaxed);
        assert!(
            TpuHal::write_device_memory(
                &hal_non_emu,
                DeviceId(0),
                ne_addr,
                &vec![0x77_u8; 16_777_216]
            )
            .is_err()
        );
        TpuHal::deallocate_device_memory(&hal_non_emu, DeviceId(0), ne_addr)?;
    }

    // Pre-populated `pinned_dma_buffers` + striped BAR2 P2P write (`line 5240`)
    let _ = hal_v7.pre_pin_bar2_hugepage_windows(2_097_152)?;
    let p2p_addr = TpuHal::allocate_device_memory(
        &hal_v7,
        DeviceId(0),
        MemoryKind::DeviceHbm,
        ByteSize(16_777_216),
    )?;
    hal_v7
        .pinned_dma_buffers
        .lock()
        .insert((DeviceId(0), p2p_addr), vec![0_u8; 16_777_216]);
    TpuHal::write_device_memory(&hal_v7, DeviceId(0), p2p_addr, &vec![0x5A_u8; 16_777_216])?;
    TpuHal::deallocate_device_memory(&hal_v7, DeviceId(0), p2p_addr)?;

    // `already_resident == true` (`prog_a -> prog_b -> prog_a` on `hal_v6` with host fallback)
    hal_v6.sequencer_ready_devices.lock().clear();
    let prog_a = CompiledProgram::compile(
            "mlir",
            br"module @pa { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %x, %x : tensor<4xf32> return %0 : tensor<4xf32> } }",
            b"",
        )?;
    let prog_b = CompiledProgram::compile(
            "mlir",
            br"module @pb { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.multiply %x, %x : tensor<4xf32> return %0 : tensor<4xf32> } }",
            b"",
        )?;
    let buf_in =
        TpuHal::allocate_device_memory(&hal_v6, DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16))?;
    let buf_out =
        TpuHal::allocate_device_memory(&hal_v6, DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16))?;
    TpuHal::execute_program(&hal_v6, DeviceId(0), &prog_a, &[buf_in], &[buf_out])?;
    TpuHal::execute_program(&hal_v6, DeviceId(0), &prog_b, &[buf_in], &[buf_out])?;
    TpuHal::execute_program(&hal_v6, DeviceId(0), &prog_a, &[buf_in], &[buf_out])?;
    TpuHal::deallocate_device_memory(&hal_v6, DeviceId(0), buf_in)?;
    TpuHal::deallocate_device_memory(&hal_v6, DeviceId(0), buf_out)?;
    std::fs::remove_dir_all(&fw_dir).ok();
    Ok(())
}
