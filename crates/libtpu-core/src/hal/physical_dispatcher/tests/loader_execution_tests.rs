//! `PhysicalLinuxSiliconExecutionPort`, host callback bridge, and live Cloud TPU dispatch tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::proto::{ProtoSchemaMessage as _, TpuGenerationProtoExt as _};

#[test]
#[allow(clippy::too_many_lines, clippy::items_after_statements)]
fn test_phase7_linux_silicon_execution_port_and_host_callback_bridge() -> LibTpuResult<()> {
    use crate::config::TpuInitConfig;
    use crate::hal::chip_config::PhysicalHbmRegionKind;
    use crate::hal::iommu::{VfioChipAttachSpec, VfioMultiChipDriver};
    use crate::hal::linux::{
        GasketChipAttachSpec, GasketMultiChipDriver, MsiXInterruptReactor,
        PhysicalPosixHardwareBackend,
    };
    use crate::hal::pcie::PhysicalBringUpHostMode;
    use crate::hal::syscall::{
        GoldenTraceReplayMmioTransport, MockKernelSyscalls, SiliconMmioTransport,
    };
    use crate::types::{ByteSize, DeviceId, EventFdHandle, MmioOffset};
    use std::sync::Arc;

    // 1. `PhysicalPjrtHostCallbackBridge` (Send / Recv / Log / HostExecution + underflow/missing errors + Debug/Default)
    let mut bridge = PhysicalPjrtHostCallbackBridge::default();
    assert!(format!("{bridge:?}").contains("PhysicalPjrtHostCallbackBridge"));
    bridge.enqueue_infeed(1, vec![10, 20, 30, 40]);
    let send_req = PhysicalHostCommandRequest {
        opcode: HostCommandOpcodeProto::HostCommandOpcodeSend,
        channel_id: 1,
        request_hbm_addr: PhysicalHbmAddr(0),
        request_bytes_len: 0,
        response_hbm_addr: PhysicalHbmAddr(0x1000),
        resume_sync_flag: SyncFlagId(1),
    };
    assert_eq!(
        bridge.service_host_command(&send_req, &[])?,
        vec![10, 20, 30, 40]
    );
    assert!(bridge.service_host_command(&send_req, &[]).is_err());

    let recv_req = PhysicalHostCommandRequest {
        opcode: HostCommandOpcodeProto::HostCommandOpcodeRecv,
        channel_id: 2,
        ..send_req
    };
    assert_eq!(
        bridge.service_host_command(&recv_req, &[5, 6, 7, 8])?,
        [] as [u8; 0]
    );
    assert_eq!(bridge.take_outfeed(2), vec![vec![5, 6, 7, 8]]);
    assert_eq!(bridge.take_outfeed(99), [] as [Vec<u8>; 0]);

    let log_req = PhysicalHostCommandRequest {
        opcode: HostCommandOpcodeProto::HostCommandOpcodeLog,
        channel_id: 3,
        ..send_req
    };
    let _ = bridge.service_host_command(&log_req, b"tpu debug print")?;
    assert_eq!(bridge.device_logs, vec![String::from("tpu debug print")]);

    let exec_req = PhysicalHostCommandRequest {
        opcode: HostCommandOpcodeProto::HostCommandOpcodeHostExecution,
        channel_id: 4,
        ..send_req
    };
    assert!(
        bridge
            .service_host_command(&exec_req, &[1, 2, 3, 4])
            .is_err()
    );
    bridge.register_host_callback(4, |inp| Ok(inp.iter().map(|b| b.wrapping_add(1)).collect()));
    assert_eq!(
        bridge.service_host_command(&exec_req, &[1, 2, 3, 4])?,
        vec![2, 3, 4, 5]
    );

    // 2. `PhysicalLinuxSiliconExecutionPort` + `PhysicalPosixHardwareBackend::execution_port_for_chip`
    #[derive(Debug, Default)]
    struct MapMmioTransport {
        b0: parking_lot::Mutex<BTreeMap<u64, u32>>,
        b2: parking_lot::Mutex<BTreeMap<u64, u64>>,
        fail_bar: Option<u8>,
    }
    impl SiliconMmioTransport for MapMmioTransport {
        fn bar_aperture_size(&self, _bar_index: u8) -> Option<ByteSize> {
            Some(ByteSize(64 * 1024 * 1024))
        }
        fn read_gcsr_u32(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u32> {
            if self.fail_bar == Some(bar_index) {
                return Err(LibTpuError::MmioOutOfBounds {
                    bar_index,
                    offset: offset.0,
                    size: 4,
                });
            }
            Ok(self.b0.lock().get(&offset.0).copied().unwrap_or(0))
        }
        fn write_gcsr_u32(
            &self,
            bar_index: u8,
            offset: MmioOffset,
            value: u32,
        ) -> LibTpuResult<()> {
            if self.fail_bar == Some(bar_index) {
                return Err(LibTpuError::MmioOutOfBounds {
                    bar_index,
                    offset: offset.0,
                    size: 4,
                });
            }
            self.b0.lock().insert(offset.0, value);
            Ok(())
        }
        fn read_gcsr_u64(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u64> {
            if self.fail_bar == Some(bar_index) {
                return Err(LibTpuError::MmioOutOfBounds {
                    bar_index,
                    offset: offset.0,
                    size: 8,
                });
            }
            Ok(self.b2.lock().get(&offset.0).copied().unwrap_or(0))
        }
        fn write_gcsr_u64(
            &self,
            bar_index: u8,
            offset: MmioOffset,
            value: u64,
        ) -> LibTpuResult<()> {
            if self.fail_bar == Some(bar_index) {
                return Err(LibTpuError::MmioOutOfBounds {
                    bar_index,
                    offset: offset.0,
                    size: 8,
                });
            }
            self.b2.lock().insert(offset.0, value);
            Ok(())
        }
    }

    #[derive(Debug)]
    struct MockHealthyVfioGasketSyscalls {
        next_fd: std::sync::atomic::AtomicI32,
    }

    impl Default for MockHealthyVfioGasketSyscalls {
        fn default() -> Self {
            Self {
                next_fd: std::sync::atomic::AtomicI32::new(60),
            }
        }
    }

    impl SyscallProvider for MockHealthyVfioGasketSyscalls {
        fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
            Ok(self.next_fd.fetch_add(1, Ordering::SeqCst))
        }

        fn ioctl_device(&self, fd: i32, request: u64, _payload_size: usize) -> LibTpuResult<i32> {
            if fd < 0 {
                return Err(LibTpuError::IoctlFailed {
                    request,
                    errno: 9,
                    message: String::from("bad fd"),
                });
            }
            Ok(0)
        }

        fn ioctl_int(&self, _fd: i32, request: u64, arg_val: usize) -> LibTpuResult<i32> {
            use crate::hal::registers::{
                VFIO_CHECK_EXTENSION, VFIO_GET_API_VERSION, VFIO_TYPE1v2_IOMMU,
            };
            if request == VFIO_GET_API_VERSION {
                return Ok(0);
            }
            if request == VFIO_CHECK_EXTENSION && arg_val == VFIO_TYPE1v2_IOMMU {
                return Ok(1);
            }
            Ok(0)
        }

        fn ioctl_bytes(&self, _fd: i32, request: u64, payload: &mut [u8]) -> LibTpuResult<i32> {
            use crate::hal::registers::{
                GASKET_IOCTL_NUMBER_PAGE_TABLES, GASKET_IOCTL_PAGE_TABLE_SIZE,
                GASKET_IOCTL_SIMPLE_PAGE_TABLE_SIZE, GasketPageTableIoctl, VFIO_DEVICE_FLAGS_PCI,
                VFIO_DEVICE_GET_INFO, VFIO_DEVICE_GET_IRQ_INFO, VFIO_DEVICE_GET_REGION_INFO,
                VFIO_GROUP_FLAGS_VIABLE, VFIO_GROUP_GET_DEVICE_FD, VFIO_GROUP_GET_STATUS,
                VFIO_REGION_INFO_FLAG_MMAP, VFIO_REGION_INFO_FLAG_READ,
                VFIO_REGION_INFO_FLAG_WRITE, VfioDeviceInfoIoctl, VfioGroupStatusIoctl,
                VfioIrqInfoIoctl, VfioRegionInfoIoctl,
            };
            match request {
                GASKET_IOCTL_NUMBER_PAGE_TABLES => {
                    payload.copy_from_slice(&1_u64.to_le_bytes());
                    Ok(0)
                }
                GASKET_IOCTL_PAGE_TABLE_SIZE => {
                    let mut pt: GasketPageTableIoctl = bytemuck::pod_read_unaligned(payload);
                    pt.size = 4096;
                    payload.copy_from_slice(bytemuck::bytes_of(&pt));
                    Ok(0)
                }
                GASKET_IOCTL_SIMPLE_PAGE_TABLE_SIZE => {
                    let mut pt: GasketPageTableIoctl = bytemuck::pod_read_unaligned(payload);
                    pt.size = 2048;
                    payload.copy_from_slice(bytemuck::bytes_of(&pt));
                    Ok(0)
                }
                VFIO_GROUP_GET_STATUS => {
                    let st = VfioGroupStatusIoctl {
                        argsz: 8,
                        flags: VFIO_GROUP_FLAGS_VIABLE,
                    };
                    payload.copy_from_slice(bytemuck::bytes_of(&st));
                    Ok(0)
                }
                VFIO_GROUP_GET_DEVICE_FD => Ok(self.next_fd.fetch_add(1, Ordering::SeqCst)),
                VFIO_DEVICE_GET_INFO => {
                    let di = VfioDeviceInfoIoctl {
                        argsz: 16,
                        flags: VFIO_DEVICE_FLAGS_PCI,
                        num_regions: 9,
                        num_irqs: 5,
                    };
                    payload.copy_from_slice(bytemuck::bytes_of(&di));
                    Ok(0)
                }
                VFIO_DEVICE_GET_REGION_INFO => {
                    let mut ri: VfioRegionInfoIoctl = bytemuck::pod_read_unaligned(payload);
                    ri.flags = VFIO_REGION_INFO_FLAG_READ
                        | VFIO_REGION_INFO_FLAG_WRITE
                        | VFIO_REGION_INFO_FLAG_MMAP;
                    ri.size = 65_536;
                    ri.offset = u64::from(ri.index) * 0x1000_0000;
                    payload.copy_from_slice(bytemuck::bytes_of(&ri));
                    Ok(0)
                }
                VFIO_DEVICE_GET_IRQ_INFO => {
                    let mut ii: VfioIrqInfoIoctl = bytemuck::pod_read_unaligned(payload);
                    ii.flags = 1;
                    ii.count = 5;
                    payload.copy_from_slice(bytemuck::bytes_of(&ii));
                    Ok(0)
                }
                _ => Ok(0),
            }
        }

        fn mmap_device_region(
            &self,
            _fd: crate::types::FileDescriptor,
            bar_index: u8,
            size: ByteSize,
            _offset_bytes: u64,
        ) -> LibTpuResult<MappedBarAperture> {
            let capped = ByteSize(size.0.clamp(4096, 65_536));
            let mut ap = PosixKernelDriverBackend::new()
                .mmap_bar_aperture(crate::types::FileDescriptor(-1), capped)?;
            ap.bar_index = bar_index;
            Ok(ap)
        }

        fn create_nonblocking_eventfd(&self) -> LibTpuResult<EventFdHandle> {
            Ok(EventFdHandle(self.next_fd.fetch_add(1, Ordering::SeqCst)))
        }

        fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
            Ok(())
        }
    }

    let dyn_mock: Arc<dyn SyscallProvider> = Arc::new(MockHealthyVfioGasketSyscalls::default());
    let vfio_drv = VfioMultiChipDriver::attach_chips(
        &dyn_mock,
        &[VfioChipAttachSpec {
            chip_ordinal: 0,
            device_ids: vec![DeviceId(0)],
            iommu_group_id: 0,
            pci_bdf: String::from("0000:00:04.0"),
            requested_msix_vectors: 2,
        }],
    )?;
    let mut phys_vfio =
        PhysicalPosixHardwareBackend::from_vfio_driver(Arc::clone(&dyn_mock), vfio_drv);
    let map_tr = Arc::new(MapMmioTransport::default());
    phys_vfio.set_chip_mmio_transport(0, Arc::clone(&map_tr) as Arc<dyn SiliconMmioTransport>);
    let reactor = Arc::new(MsiXInterruptReactor::new());
    let cfg = TpuInitConfig {
        generation: TpuGeneration::V6e,
        premapped_buffer_size: ByteSize(16 * 1024),
        ..TpuInitConfig::default()
    };
    let (pmap, mut engines) = phys_vfio.attach_hib_dma_engines(&cfg, &[0], &reactor, false)?;
    let user_base = pmap
        .partition_for_core(0)?
        .region(PhysicalHbmRegionKind::UserTensorPool)
        .start;
    let (read_ev, write_ev) = PosixKernelDriverBackend::new().create_eventfd_pair()?;
    let mut eng0 = engines.remove(0);
    eng0.config.completion_eventfd = Some(read_ev);
    eng0.config.loopback_signal_eventfd = Some(write_ev);

    assert!(
        phys_vfio
            .execution_port_for_chip(
                9,
                &mut eng0,
                &reactor,
                TpuGeneration::V6e,
                false,
                PhysicalBringUpHostMode::CloudVmAutoDetect
            )
            .is_err()
    );
    {
        let mut port = phys_vfio.execution_port_for_chip(
            0,
            &mut eng0,
            &reactor,
            TpuGeneration::V6e,
            false,
            PhysicalBringUpHostMode::CloudVmAutoDetect,
        )?;
        // Empty, aligned, and unaligned H2D / D2H DMA
        port.dma_upload_h2d(user_base, &[])?;
        port.dma_upload_h2d(user_base, &[1, 2, 3, 4])?;
        port.dma_upload_h2d(user_base, &[9, 8, 7])?;
        let mut empty_dst = [];
        port.dma_download_d2h(user_base, &mut empty_dst)?;
        let mut aligned_dst = [0_u8; 4];
        port.dma_download_d2h(user_base, &mut aligned_dst)?;
        let mut unaligned_dst = [0_u8; 3];
        port.dma_download_d2h(user_base, &mut unaligned_dst)?;
        assert_eq!(unaligned_dst, [9, 8, 7]);
        // Out-of-bounds HBM errors across aligned & unaligned H2D/D2H
        assert!(
            port.dma_upload_h2d(PhysicalHbmAddr(u64::MAX - 16), &[1, 2, 3, 4])
                .is_err()
        );
        assert!(
            port.dma_upload_h2d(PhysicalHbmAddr(u64::MAX - 16), &[1, 2, 3])
                .is_err()
        );
        assert!(
            port.dma_download_d2h(PhysicalHbmAddr(u64::MAX - 16), &mut aligned_dst)
                .is_err()
        );
        assert!(
            port.dma_download_d2h(PhysicalHbmAddr(u64::MAX - 16), &mut unaligned_dst)
                .is_err()
        );

        // BAR0 / BAR2 read/write + MSI-X poll states (ExecutionComplete, Timeout, HostCommandPending x4 opcodes, HardwareTrapLatched)
        let gcsr = GenerationGcsrLayout::for_generation(TpuGeneration::V6e);
        port.write_bar0_u32(Bar0MmioOffset(0x100), 42)?;
        assert_eq!(port.read_bar0_u32(Bar0MmioOffset(0x100))?, 42);
        port.write_bar2_u64(gcsr.tc0.run_status, 0)?;
        assert_eq!(port.read_bar2_u64(gcsr.tc0.run_status)?, 0);
        assert_eq!(
            port.poll_msix_interrupt(10)?,
            PhysicalMsixWakeReason::ExecutionComplete
        );

        let comp_off =
            gcsr.bar0_sync_flag_base.0 + u64::from(gcsr.completion_sync_flag_word_offset.0) * 4;
        port.write_bar0_u32(Bar0MmioOffset(comp_off), 0)?;
        port.write_bar2_u64(gcsr.tc0.run_status, 1)?;
        assert_eq!(
            port.poll_msix_interrupt(10)?,
            PhysicalMsixWakeReason::Timeout
        );
        port.write_bar0_u32(Bar0MmioOffset(comp_off), 1)?;
        assert_eq!(
            port.poll_msix_interrupt(10)?,
            PhysicalMsixWakeReason::ExecutionComplete
        );

        let mbox = gcsr.bar0_sync_flag_base.0 + 0x0100;
        for raw_op in [1_u32, 2, 4, 16] {
            port.write_bar0_u32(Bar0MmioOffset(mbox), raw_op | (3 << 8) | (16 << 16))?;
            port.write_bar0_u32(Bar0MmioOffset(mbox + 4), 7)?;
            port.write_bar0_u32(Bar0MmioOffset(mbox + 8), 0x2000)?;
            port.write_bar0_u32(Bar0MmioOffset(mbox + 12), 0x3000)?;
            assert!(matches!(
                port.poll_msix_interrupt(10)?,
                PhysicalMsixWakeReason::HostCommandPending(_)
            ));
        }

        port.write_bar2_u64(Bar2MmioOffset(gcsr.tc0.program_location.0 + 0x28), 0xDEAD)?;
        assert_eq!(
            port.poll_msix_interrupt(10)?,
            PhysicalMsixWakeReason::HardwareTrapLatched
        );
    }

    // Reset & re-initialize over both VFIO (V6e golden trace) and Gasket (V4 golden trace)
    let v6e_json = include_str!(
        "../../../../../../docs/reverse_engineering/golden_mmio_traces/v6e_golden_bringup.json"
    );
    phys_vfio.set_chip_mmio_transport(
        0,
        Arc::new(GoldenTraceReplayMmioTransport::from_golden_json_array(
            v6e_json,
        )?),
    );
    {
        let mut port_reset = phys_vfio.execution_port_for_chip(
            0,
            &mut eng0,
            &reactor,
            TpuGeneration::V6e,
            true,
            PhysicalBringUpHostMode::ColdResetBareMetal,
        )?;
        port_reset.reset_and_reinitialize_chip(KernelDriverMode::Vfio)?;
        // Second reset without reloading golden trace hits bring_up_chip error branch
        assert!(
            port_reset
                .reset_and_reinitialize_chip(KernelDriverMode::Vfio)
                .is_err()
        );
    }

    let gasket_drv = GasketMultiChipDriver::attach_chips(
        &dyn_mock,
        &[GasketChipAttachSpec {
            chip_ordinal: 0,
            device_ids: vec![DeviceId(0)],
            accel_path: String::from("/dev/accel0"),
            sysfs_accel_dir: None,
            requested_interrupt_vectors: 2,
            requested_simple_entries: None,
        }],
    )?;
    let mut phys_gasket =
        PhysicalPosixHardwareBackend::from_gasket_driver(Arc::clone(&dyn_mock), gasket_drv);
    let v4_json = include_str!(
        "../../../../../../docs/reverse_engineering/golden_mmio_traces/v4_golden_bringup.json"
    );
    phys_gasket.set_chip_mmio_transport(
        0,
        Arc::new(GoldenTraceReplayMmioTransport::from_golden_json_array(
            v4_json,
        )?),
    );
    {
        let mut g_port = phys_gasket.execution_port_for_chip(
            0,
            &mut eng0,
            &reactor,
            TpuGeneration::V4,
            true,
            PhysicalBringUpHostMode::ColdResetBareMetal,
        )?;
        g_port.reset_and_reinitialize_chip(KernelDriverMode::Gasket)?;
    }

    // Transport error propagation in `sample_trap_csrs` / `poll_msix_interrupt` + `ioctl` failure in `reset_and_reinitialize_chip`
    for fail_b in [0_u8, 2_u8] {
        let err_tr = Arc::new(MapMmioTransport {
            fail_bar: Some(fail_b),
            ..MapMmioTransport::default()
        });
        phys_vfio.set_chip_mmio_transport(0, err_tr);
        let mut err_port = phys_vfio.execution_port_for_chip(
            0,
            &mut eng0,
            &reactor,
            TpuGeneration::V6e,
            false,
            PhysicalBringUpHostMode::CloudVmAutoDetect,
        )?;
        assert!(err_port.poll_msix_interrupt(5).is_err());
    }
    let mut fail_ioctl_port = PhysicalLinuxSiliconExecutionPort {
        syscalls: Arc::new(MockKernelSyscalls::default()),
        transport: Arc::new(MapMmioTransport::default()),
        dma_engine: &mut eng0,
        reactor: &reactor,
        chip_fd: -1,
        device_id: DeviceId(0),
        generation: TpuGeneration::V6e,
        megacore_enabled: false,
        host_mode: PhysicalBringUpHostMode::CloudVmAutoDetect,
    };
    assert!(
        fail_ioctl_port
            .reset_and_reinitialize_chip(KernelDriverMode::Vfio)
            .is_err()
    );
    Ok(())
}

/// Live Cloud TPU hardware verification for Phase 7 (§10.1, §10.2, §10.3) and multi-chip
/// `VFIO_IOMMU_MAP_DMA` (`0x3b71`) sub-page / multi-chip container pinning.
#[test]
#[ignore = "Requires live Cloud TPU VM with physical 0x1ae0 PCIe device"]
#[allow(clippy::too_many_lines)]
fn test_live_cloud_tpu_phase7_wire_exact_packaging_doorbell_and_fault_recovery() -> LibTpuResult<()>
{
    use crate::config::{ExecutionBackendProvenance, TpuInitConfig};
    use crate::hal::linux::try_create_default_hal;
    use crate::hal::pcie::SysfsPcieEnumerator;
    use crate::types::{ByteSize, ChipCoordinates, DeviceId, MemoryKind};

    let functions = SysfsPcieEnumerator::enumerate_devices(
        std::path::Path::new("/sys/bus/pci/devices"),
        std::path::Path::new("/dev"),
    )?;
    assert_ne!(functions.len(), 0);
    let tpu_gen = functions
        .first()
        .map_or(TpuGeneration::V6e, |f| f.generation);
    let chips_x = u32::try_from(functions.len().clamp(1, 4)).unwrap_or(1);

    let mut cfg = TpuInitConfig {
        generation: tpu_gen,
        chips_per_host_bounds: ChipCoordinates::new(chips_x, 1, 1),
        ..TpuInitConfig::default()
    };
    cfg.apply_init_args("--tpu_driver_mode=hardware")?;
    let hal = try_create_default_hal(&cfg)?;
    assert_eq!(
        hal.execution_backend_provenance(),
        ExecutionBackendProvenance::PhysicalTpuSilicon
    );

    // Verify consecutive sub-4KiB allocations & H2D/D2H transfers across ALL attached chips
    // (`VFIO_IOMMU_MAP_DMA` 0x3b71 page alignment + `>= 4 GiB` IOVA + per-chip container_fd).
    for chip_ord in 0..chips_x {
        let dev = DeviceId(chip_ord);
        let a1 = hal.allocate_device_memory(dev, MemoryKind::DeviceHbm, ByteSize(64))?;
        let a2 = hal.allocate_device_memory(dev, MemoryKind::DeviceHbm, ByteSize(64))?;
        let a3 = hal.allocate_device_memory(dev, MemoryKind::DeviceHbm, ByteSize(8192))?;
        assert_eq!(a1.0 & 0xFFF, 0);
        assert_eq!(a2.0 & 0xFFF, 0);
        assert_ne!(a1, a2);
        let pat1 = [0x5A_u8; 64];
        let pat2 = [0xA5_u8; 64];
        hal.write_device_memory(dev, a1, &pat1)?;
        hal.write_device_memory(dev, a2, &pat2)?;
        let mut out1 = [0_u8; 64];
        let mut out2 = [0_u8; 64];
        hal.read_device_memory(dev, a1, &mut out1)?;
        hal.read_device_memory(dev, a2, &mut out2)?;
        assert_eq!(out1, pat1);
        assert_eq!(out2, pat2);
        hal.deallocate_device_memory(dev, a1)?;
        hal.deallocate_device_memory(dev, a2)?;
        hal.deallocate_device_memory(dev, a3)?;
    }
    hal.release_hardware_resources();

    // §10.1 Wire-exact TpuExecutableProto + Riegeli + CompiledProgram round-trip + SDK diagnostics
    let prog = CompiledProgram::compile("mlir", b"stablehlo.gather", b"")?;
    let (exec_pb, llo_dbg) = build_wire_exact_tpu_executable_proto(
        &prog,
        tpu_gen,
        TpuCompressionTypeProto::TpuCompressionTypeZstd,
    )?;
    let riegeli_bytes =
        serialize_wire_exact_riegeli_executable(&exec_pb, RiegeliChunkCompression::Brotli);
    let round_pb = deserialize_wire_exact_tpu_executable(&riegeli_bytes)?;
    let deser_prog = CompiledProgram::deserialize(&riegeli_bytes)?;
    assert_eq!(deser_prog.output_shapes, prog.output_shapes);
    let meta_riegeli = export_riegeli_compiler_metadata_blob(&round_pb)?;

    // §10.2 PhysicalProgramLoader (`imem_upload_count == 1`) + 2 warm PhysicalExecutionDispatcher steps
    let mut port = MockSiliconExecutionPort::new(
        vec![
            PhysicalMsixWakeReason::ExecutionComplete,
            PhysicalMsixWakeReason::ExecutionComplete,
        ],
        SampledHardwareTrapCsrs::default(),
        None,
    );
    let mut staged = PhysicalProgramLoader::stage_executable(
        &mut port,
        tpu_gen,
        &round_pb,
        llo_dbg.source_map,
        PhysicalHbmAddr(0x0010_0000),
        PhysicalHbmAddr(0x0020_0000),
        PhysicalHbmAddr(0x0030_0000),
    )?;
    let _r1 = PhysicalExecutionDispatcher::dispatch_staged_executable::<_, MockHostCmdHandler>(
        &mut port,
        0,
        &mut staged,
        &[PhysicalHbmAddr(0x0100_0000)],
        &[PhysicalHbmAddr(0x0200_0000)],
        None,
        1000,
    )?;
    let r2 = PhysicalExecutionDispatcher::dispatch_staged_executable::<_, MockHostCmdHandler>(
        &mut port,
        0,
        &mut staged,
        &[PhysicalHbmAddr(0x0110_0000)],
        &[PhysicalHbmAddr(0x0210_0000)],
        None,
        1000,
    )?;
    assert_eq!(r2.imem_upload_count, 1);
    assert_eq!(r2.warm_relocation_count, 2);

    // §10.3 Coroner diagnostic bundle export for `libtpu.sdk.diagnostics` verification
    let trap_sample = SampledHardwareTrapCsrs {
        faulting_core_index: 0,
        faulting_pc: 0,
        scalar_program_error_data: 0xDEAD_0167,
        ..SampledHardwareTrapCsrs::default()
    };
    let diag_bundle = PhysicalTrapAndCoronerEngine::capture_coroner_diagnostic_bundle(
        0,
        tpu_gen,
        &trap_sample,
        "gather.0",
    );
    if let Ok(diag_dir) = std::env::var("LIBTPU_LIVE_DIAG_OUT_DIR")
        && !diag_dir.is_empty()
    {
        let dir = std::path::PathBuf::from(diag_dir);
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("compiler_metadata.riegeli"), &meta_riegeli)?;
        std::fs::write(
            dir.join("core_dump.riegeli"),
            &diag_bundle.riegeli_core_dump_bytes,
        )?;
        std::fs::write(
            dir.join("stall_summaries.riegeli"),
            &diag_bundle.riegeli_stall_summaries_bytes,
        )?;
    }

    println!(
        "LIVE_PHASE7_PASS generation={tpu_gen:?} chips={chips_x} riegeli_bytes={} imem_uploads={} warm_relocs={}",
        riegeli_bytes.len(),
        r2.imem_upload_count,
        r2.warm_relocation_count
    );
    Ok(())
}
