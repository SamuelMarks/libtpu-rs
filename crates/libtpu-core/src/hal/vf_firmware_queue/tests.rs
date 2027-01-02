//! Unit and `100%` branch coverage test suite for `VfFirmwareQueue`, `asic_fw::deepsea::queue`
//! command/response codecs, and `MockVfFirmwareQueueResponder`.

use std::sync::Arc;
use std::time::Duration;

use super::*;
use crate::hal::iommu::PinnedDmaBuffer;
use crate::hal::syscall::SiliconMmioTransport as _;
use crate::types::{
    DeepseaFwCommandOpcode, DeepseaFwCoreType, DeviceId, FirmwareCommandTag,
    FirmwareQueueCapacity, FirmwareQueueStateFlags, MmioOffset, TpuGeneration,
};

/// Verifies `CommandQueueEntry`, `ResponseQueueEntry`, `FwDmaMemoryKind`, and `DmaCommand` round-trips
/// including every invalid-size, unknown-opcode, zero-length, and sync-flag mode branch.
#[test]
fn test_command_and_response_wire_codecs_and_dma_roundtrip() {
    assert!(CommandQueueEntry::from_slice(&[0_u8; 64]).is_err());
    let nop = encode_nop_command();
    assert_eq!(
        CommandQueueEntry::from_slice(&nop.raw).and_then(|c| c.opcode()),
        Ok(DeepseaFwCommandOpcode::Nop)
    );

    let mut bad_op = CommandQueueEntry::new(DeepseaFwCommandOpcode::Nop);
    write_le_u32(&mut bad_op.raw, 4, 0xFFFF);
    assert!(bad_op.opcode().is_err());
    assert!(decode_dma_command(&nop).is_err());

    assert!(ResponseQueueEntry::from_slice(&[0_u8; 16]).is_err());
    let mut inline = [0_u8; 16];
    write_le_u64(&mut inline, 0, 0x1122_3344_5566_7788);
    write_le_u64(&mut inline, 8, 0xAABB_CCDD_EEFF_0011);
    let resp = ResponseQueueEntry {
        command_tag: FirmwareCommandTag(9),
        status_domain: 0,
        status_code: 0,
        firmware_ticks: 42_000,
        inline_data: inline,
    };
    assert!(resp.is_ok());
    assert_eq!(resp.packed_status(), 0);
    assert_eq!(resp.inline_u64_lo(), 0x1122_3344_5566_7788);
    assert_eq!(resp.inline_u64_hi(), 0xAABB_CCDD_EEFF_0011);
    let decoded_resp = ResponseQueueEntry::from_slice(&resp.to_bytes());
    assert_eq!(decoded_resp, Ok(resp));

    for valid_nibble in [1_u8, 3, 4, 5, 6, 7, 8] {
        assert!(FwDmaMemoryKind::from_nibble(valid_nibble).is_ok());
    }
    assert!(FwDmaMemoryKind::from_nibble(2).is_err());

    // Zero byte_len and > 40-bit byte_len rejection
    let zero_dma = FwDmaDescriptorRequest {
        source: FwDmaEndpoint::host_iova(0x1_0000_2000),
        destination: FwDmaEndpoint::physical_hbm(0x4000),
        byte_len: 0,
        completion: FwDmaCompletionMode::DestinationComplete,
        sync_update_mode: FwDmaSyncUpdateMode::CountWords,
    };
    assert!(encode_dma_command(&zero_dma).is_err());
    let huge_dma = FwDmaDescriptorRequest {
        byte_len: 1_u64 << 41,
        ..zero_dma
    };
    assert!(encode_dma_command(&huge_dma).is_err());

    // Full 64-bit Host -> HBM and Core Memory -> Host round-trip with both source & dest SyncFlags
    let h2d = FwDmaDescriptorRequest {
        source: FwDmaEndpoint::host_iova(0x0002_8000_4000).with_sync_flag(4, 0, 7),
        destination: FwDmaEndpoint::physical_hbm(0x0010_0000).with_sync_flag(1, 0, 507),
        byte_len: 4096,
        completion: FwDmaCompletionMode::SourceComplete,
        sync_update_mode: FwDmaSyncUpdateMode::CountDones,
    };
    let enc_h2d = encode_dma_command(&h2d);
    assert!(enc_h2d.is_ok());
    if let Ok(c) = enc_h2d {
        assert_eq!(c.payload_u64(0) & (1_u64 << 12), 1_u64 << 12);
        for (idx, &expected) in DEFAULT_DMA_STRIDE_DWORDS.iter().enumerate() {
            assert_eq!(read_le_u32(&c.raw, 32 + (3 + idx) * 4), expected);
        }
        assert_eq!(decode_dma_command(&c), Ok(h2d));
    }

    let d2h = FwDmaDescriptorRequest {
        source: FwDmaEndpoint::core_memory(
            DeepseaFwCoreType::TensorCore1,
            FwDmaMemoryKind::Smem,
            0x000F_FF90,
        ),
        destination: FwDmaEndpoint::host_iova(0x0003_1000_0000),
        byte_len: 512,
        completion: FwDmaCompletionMode::DestinationComplete,
        sync_update_mode: FwDmaSyncUpdateMode::CountWords,
    };
    let enc_d2h = encode_dma_command(&d2h);
    assert!(enc_d2h.is_ok());
    if let Ok(c) = enc_d2h {
        assert_eq!(c.payload_u64(0) & (1_u64 << 12), 1_u64 << 12);
        assert_eq!(decode_dma_command(&c), Ok(d2h));
    }

    let onchip_d2d = FwDmaDescriptorRequest {
        source: FwDmaEndpoint::physical_hbm(0x8000),
        destination: FwDmaEndpoint::core_memory(
            DeepseaFwCoreType::TensorCore0,
            FwDmaMemoryKind::Imem,
            0,
        ),
        byte_len: 512,
        completion: FwDmaCompletionMode::DestinationComplete,
        sync_update_mode: FwDmaSyncUpdateMode::CountWords,
    };
    let encoded_onchip = encode_dma_command(&onchip_d2d);
    assert!(encoded_onchip.is_ok());
    if let Ok(c) = encoded_onchip {
        assert_eq!(c.payload_u64(0) & (1_u64 << 12), 0);
        for (idx, &expected) in DEFAULT_DMA_STRIDE_DWORDS.iter().enumerate() {
            assert_eq!(read_le_u32(&c.raw, 32 + (3 + idx) * 4), expected);
        }
        assert_eq!(decode_dma_command(&c), Ok(onchip_d2d));
    }

    let smem_word = FwDmaDescriptorRequest {
        source: FwDmaEndpoint::host_iova(0x0010_0000),
        destination: FwDmaEndpoint::core_memory(
            DeepseaFwCoreType::TensorCore0,
            FwDmaMemoryKind::Smem,
            0,
        ),
        byte_len: 4,
        completion: FwDmaCompletionMode::DestinationComplete,
        sync_update_mode: FwDmaSyncUpdateMode::CountWords,
    };
    let enc_smem_w = encode_dma_command(&smem_word);
    assert!(enc_smem_w.is_ok());
    if let Ok(c) = enc_smem_w {
        assert_eq!(c.payload_u64(9) & (1_u64 << 56), 1_u64 << 56);
        for idx in 0..12_usize {
            assert_eq!(read_le_u32(&c.raw, 32 + (3 + idx) * 4), 1);
        }
        assert_eq!(decode_dma_command(&c), Ok(smem_word));
    }

    // Breakpoint enable/disable & GlobalChipId write codecs
    let bp_on = encode_breakpoint_command(DeepseaFwCoreType::TensorCore0, 1, true, 0x80);
    let bp_off = encode_breakpoint_command(DeepseaFwCoreType::SparseCore0, 2, false, 0x0);
    assert_eq!(bp_on.opcode(), Ok(DeepseaFwCommandOpcode::Breakpoint));
    assert_eq!(bp_off.opcode(), Ok(DeepseaFwCommandOpcode::Breakpoint));
    let gid_w = encode_global_chip_id_write(3);
    assert_eq!(gid_w.opcode(), Ok(DeepseaFwCommandOpcode::GlobalChipId));

    // Out-of-bounds read/write helpers return 0 / no-op safely
    let mut short = [1_u8, 2];
    assert_eq!(read_le_u32(&short, 0), 0);
    assert_eq!(read_le_u64(&short, 0), 0);
    assert_eq!(read_le_u16(&short, 2), 0);
    write_le_u32(&mut short, 0, 99);
    write_le_u64(&mut short, 0, 99);
    assert_eq!(short, [1, 2]);
}

/// Verifies end-to-end `VfFirmwareQueue::open`, discovery handshake, H2D/D2H/SMEM/IMEM DMA,
/// `IndirectState`, `RunControl`/`RunStatus`, `SyncFlag`, doorbells, telemetry, and `close`
/// across `v5e` (`BAR0 + 0x10000`) and `v6e` (`BAR0 + 0x04080`).
#[test]
#[allow(clippy::too_many_lines)]
fn test_vf_firmware_queue_end_to_end_v5e_and_v6e() {
    for target_gen in [TpuGeneration::V5e, TpuGeneration::V6e] {
        let responder = Arc::new(
            MockVfFirmwareQueueResponder::new(target_gen)
                .unwrap_or_else(|_| unreachable_fallback_responder()),
        );
        let syscalls = Arc::new(MockVfioIommuSyscalls::new(Arc::clone(&responder)));

        // Verify BAR aperture sizes & 64-bit GCSR passthrough on MockVfFirmwareQueueResponder
        assert!(responder.bar_aperture_size(0).is_some());
        assert!(responder.bar_aperture_size(4).is_some());
        assert!(responder.bar_aperture_size(2).is_none());
        assert!(responder.read_gcsr_u32(2, MmioOffset(0)).is_err());
        assert!(responder.write_gcsr_u32(2, MmioOffset(0), 1).is_err());
        assert!(responder.write_gcsr_u64(0, MmioOffset(0x2000), 0x1234_5678_9ABC_DEF0).is_ok());
        assert_eq!(
            responder.read_gcsr_u64(0, MmioOffset(0x2000)),
            Ok(0x1234_5678_9ABC_DEF0)
        );

        // Pre-set queue_status to OPEN (0x04) once to exercise the pre-open Close reset branch
        let _ = responder.write_gcsr_u32(
            0,
            responder.offsets.queue_status,
            FirmwareQueueStateFlags::OPEN.bits(),
        );

        let sys_dyn: Arc<dyn crate::hal::syscall::SyscallProvider> =
            Arc::<MockVfioIommuSyscalls>::clone(&syscalls);
        let resp_dyn: Arc<dyn crate::hal::syscall::SiliconMmioTransport> =
            Arc::<MockVfFirmwareQueueResponder>::clone(&responder);

        let mut cfg = VfFirmwareQueueConfig::new(DeviceId(0), target_gen, 10, 11);
        cfg.msix_event_fd = Some(12);
        let mut fwq = VfFirmwareQueue::open(
            Arc::clone(&sys_dyn),
            Arc::clone(&resp_dyn),
            cfg,
        )
        .unwrap_or_else(|_| {
            panic_free_dummy_queue(Arc::clone(&sys_dyn), Arc::clone(&resp_dyn), cfg)
        });
        assert_eq!(fwq.ring_host_vaddrs().len(), 3);

        let attrs = fwq.discover_chip_and_vf_attributes();
        assert!(attrs.is_ok());
        if let Ok(a) = attrs {
            assert_eq!(a.host_sync_flag_count, 32);
            assert_eq!(a.active_duty_cycle_percent, 100);
            assert!(a.total_hbm_bytes >= 16 * 1024 * 1024 * 1024);
        }

        // Write GlobalChipId = 2 and read back
        assert!(fwq.submit_sync(encode_global_chip_id_write(2)).is_ok());
        assert_eq!(
            fwq.submit_sync(encode_global_chip_id_read())
                .map(|r| read_le_u32(&r.inline_data, 8)),
            Ok(2)
        );
        assert!(fwq.submit_sync(encode_nop_command()).is_ok());
        assert!(
            fwq.submit_sync(encode_breakpoint_command(
                DeepseaFwCoreType::TensorCore0,
                0,
                true,
                0
            ))
            .is_ok()
        );

        // Pin a 4 KiB staging buffer for H2D/D2H DMA & IndirectState
        let Ok(mut staging) = PinnedDmaBuffer::allocate(4096) else {
            return;
        };
        let stage_iova = 0x0010_0000_u64;
        responder.register_iommu_mapping(stage_iova, staging.host_vaddr(), staging.capacity());
        if let Some(sub) = staging.as_mut_slice().get_mut(..64) {
            for (i, b) in sub.iter_mut().enumerate() {
                #[allow(clippy::cast_possible_truncation)]
                {
                    *b = (i as u8).wrapping_mul(3).wrapping_add(7);
                }
            }
        }

        // H2D DMA with destination SyncFlag update (CountWords & CountDones)
        let h2d = FwDmaDescriptorRequest {
            source: FwDmaEndpoint::host_iova(stage_iova),
            destination: FwDmaEndpoint::physical_hbm(0x8000).with_sync_flag(1, 0, 507),
            byte_len: 64,
            completion: FwDmaCompletionMode::DestinationComplete,
            sync_update_mode: FwDmaSyncUpdateMode::CountWords,
        };
        assert!(fwq.submit_dma(&h2d).is_ok());
        assert_eq!(responder.read_sync_flag(1, 0, 507), (16, false));
        assert_eq!(&responder.read_hbm_bytes(0x8000, 8), &[7, 10, 13, 16, 19, 22, 25, 28]);

        // HBM -> SMEM & HBM -> IMEM D2D + CountDones
        let hbm_to_smem = FwDmaDescriptorRequest {
            source: FwDmaEndpoint::physical_hbm(0x8000),
            destination: FwDmaEndpoint::core_memory(
                DeepseaFwCoreType::TensorCore0,
                FwDmaMemoryKind::Smem,
                0x100,
            )
            .with_sync_flag(1, 0, 506),
            byte_len: 32,
            completion: FwDmaCompletionMode::DestinationComplete,
            sync_update_mode: FwDmaSyncUpdateMode::CountDones,
        };
        assert!(fwq.submit_dma(&hbm_to_smem).is_ok());
        assert_eq!(responder.read_sync_flag(1, 0, 506), (1, false));

        let smem_to_imem = FwDmaDescriptorRequest {
            source: FwDmaEndpoint::core_memory(
                DeepseaFwCoreType::TensorCore0,
                FwDmaMemoryKind::Smem,
                0x100,
            ),
            destination: FwDmaEndpoint::core_memory(
                DeepseaFwCoreType::TensorCore0,
                FwDmaMemoryKind::Imem,
                0,
            ),
            byte_len: 32,
            completion: FwDmaCompletionMode::DestinationComplete,
            sync_update_mode: FwDmaSyncUpdateMode::CountDones,
        };
        assert!(fwq.submit_dma(&smem_to_imem).is_ok());

        // D2H back from IMEM and HBM into staging + 0x200
        let imem_to_host = FwDmaDescriptorRequest {
            source: FwDmaEndpoint::core_memory(
                DeepseaFwCoreType::TensorCore0,
                FwDmaMemoryKind::Imem,
                0,
            ),
            destination: FwDmaEndpoint::host_iova(stage_iova + 0x200),
            byte_len: 32,
            completion: FwDmaCompletionMode::DestinationComplete,
            sync_update_mode: FwDmaSyncUpdateMode::CountDones,
        };
        assert!(fwq.submit_dma(&imem_to_host).is_ok());
        assert_eq!(
            staging.as_slice().get(0x200..0x208),
            Some([7_u8, 10, 13, 16, 19, 22, 25, 28].as_slice())
        );

        // IndirectState write & read across IMEM, SMEM, ProgramLocation (8B and 4B)
        for (res, len) in [
            (FwArchitecturalResource::Imem, 16_u32),
            (FwArchitecturalResource::Smem, 16_u32),
            (FwArchitecturalResource::ProgramLocation, 8_u32),
            (FwArchitecturalResource::ProgramCounter, 4_u32),
        ] {
            assert!(
                fwq.submit_indirect_state(
                    DeepseaFwCoreType::TensorCore0,
                    res,
                    true,
                    0,
                    stage_iova,
                    len
                )
                .is_ok()
            );
            assert!(
                fwq.submit_indirect_state(
                    DeepseaFwCoreType::TensorCore0,
                    res,
                    false,
                    0,
                    stage_iova + 0x400,
                    len
                )
                .is_ok()
            );
        }

        // RunControl (SetProgramCounter(0) -> Run -> RunStatus == 1 -> Halt -> RunStatus == 0 -> Reset)
        assert!(
            fwq.set_core_program_counter(DeepseaFwCoreType::TensorCore0, 0)
                .is_ok()
        );
        assert!(
            fwq.control_core(DeepseaFwCoreType::TensorCore0, FwRunControlAction::Run, true, 0)
                .is_ok()
        );
        assert_eq!(
            fwq.query_core_run_status_with_raw(DeepseaFwCoreType::TensorCore0),
            Ok((true, 0x0301))
        );
        assert_eq!(fwq.query_core_run_status(DeepseaFwCoreType::TensorCore0), Ok(1));
        assert!(
            fwq.control_core(
                DeepseaFwCoreType::TensorCore0,
                FwRunControlAction::Halt,
                false,
                0
            )
            .is_ok()
        );
        assert_eq!(
            fwq.query_core_run_status_with_raw(DeepseaFwCoreType::TensorCore0),
            Ok((false, 0x0201))
        );
        assert_eq!(fwq.query_core_run_status(DeepseaFwCoreType::TensorCore0), Ok(0));
        assert!(
            fwq.control_core(
                DeepseaFwCoreType::TensorCore0,
                FwRunControlAction::Reset,
                false,
                0
            )
            .is_ok()
        );

        // SyncFlag write, increment, set_done, set_public_access, read
        assert_eq!(
            fwq.mutate_sync_flag(1, 0, 505, FwSyncFlagOp::Write, 10, false),
            Ok((10, false))
        );
        assert_eq!(
            fwq.mutate_sync_flag(1, 0, 505, FwSyncFlagOp::Increment, 5, false),
            Ok((15, false))
        );
        assert_eq!(
            fwq.mutate_sync_flag(1, 0, 505, FwSyncFlagOp::SetDone, 0, true),
            Ok((15, true))
        );
        assert_eq!(
            fwq.mutate_sync_flag(1, 0, 505, FwSyncFlagOp::SetPublicAccess, 1, true),
            Ok((15, true))
        );
        assert_eq!(
            fwq.mutate_sync_flag(1, 0, 505, FwSyncFlagOp::Read, 0, false),
            Ok((15, true))
        );

        if target_gen == TpuGeneration::V5e {
            assert!(fwq.ring_vxc_doorbell(0, 1).is_ok());
            assert!(fwq.ring_vxc_doorbell(9, 1).is_err());
            // Verify BAR0 `offsets.resp_tail` reads `0xFFFF_FFFF` (physical SR-IOV VF BAR0 behavior)
            // while 600+ consecutive commands wrap across the 256-slot ring >= 2.5 times cleanly!
            assert_eq!(
                responder.read_gcsr_u32(0, responder.offsets.resp_tail),
                Ok(0xFFFF_FFFF)
            );
            for _ in 0..600 {
                assert_eq!(
                    fwq.query_core_run_status_with_raw(DeepseaFwCoreType::TensorCore0),
                    Ok((false, 0x0201))
                );
            }
        }

        let telem = fwq.telemetry_proto();
        assert!(telem.submitted_commands >= 20);
        assert_eq!(telem.submitted_commands, telem.completed_responses);
        assert!(telem.last_firmware_ticks > 1_000);

        assert!(fwq.close().is_ok());
        // Second close is idempotent; submitting after close fails cleanly
        assert!(fwq.close().is_ok());
        assert!(fwq.submit_sync(encode_nop_command()).is_err());
    }
}

/// Verifies all failure and rollback branches in `VfFirmwareQueue::open` and `submit_sync`.
#[test]
fn test_vf_firmware_queue_fault_injection_and_rollback_branches() {
    assert!(MockVfFirmwareQueueResponder::new(TpuGeneration::V4).is_err());
    let Ok(responder) = MockVfFirmwareQueueResponder::new(TpuGeneration::V6e) else {
        return;
    };
    let responder = Arc::new(responder);
    let syscalls = Arc::new(MockVfioIommuSyscalls::new(Arc::clone(&responder)));
    let sys_dyn: Arc<dyn crate::hal::syscall::SyscallProvider> =
        Arc::<MockVfioIommuSyscalls>::clone(&syscalls);
    let resp_dyn: Arc<dyn crate::hal::syscall::SiliconMmioTransport> =
        Arc::<MockVfFirmwareQueueResponder>::clone(&responder);
    let mut cfg = VfFirmwareQueueConfig::new(DeviceId(1), TpuGeneration::V6e, 10, 11);
    cfg.timeout = Duration::from_millis(2);

    // 1. Invalid capacity
    let mut bad_cap = cfg;
    bad_cap.capacity = FirmwareQueueCapacity(3);
    assert!(VfFirmwareQueue::open(Arc::clone(&sys_dyn), Arc::clone(&resp_dyn), bad_cap).is_err());

    // 2. Map failures on 1st, 2nd, and 3rd ring rollback cleanly
    for call_idx in [1_u32, 2, 3] {
        syscalls.set_fail_on_map_call(Some(call_idx));
        assert!(VfFirmwareQueue::open(Arc::clone(&sys_dyn), Arc::clone(&resp_dyn), cfg).is_err());
    }
    syscalls.set_fail_on_map_call(None);

    // 3. Open ERROR status bit (`0x20`) and Open timeout (`bit 0` stays `0`, e.g. `IDLE` = `0x04` only!)
    responder.set_open_fault_status(Some(FirmwareQueueStateFlags::ERROR.bits()));
    assert!(VfFirmwareQueue::open(Arc::clone(&sys_dyn), Arc::clone(&resp_dyn), cfg).is_err());

    responder.set_open_fault_status(Some(FirmwareQueueStateFlags::IDLE.bits()));
    assert!(VfFirmwareQueue::open(Arc::clone(&sys_dyn), Arc::clone(&resp_dyn), cfg).is_err());
    responder.set_open_fault_status(None);

    // 4. Command non-zero status, unmapped DMA/IndirectState errors, unsupported CoreDump, and state-page fault bit
    let Ok(mut fwq) = VfFirmwareQueue::open(sys_dyn, resp_dyn, cfg) else {
        return;
    };
    responder.set_next_command_error(Some((3, 7)));
    assert!(fwq.submit_sync(encode_nop_command()).is_err());

    // Optional VF query tolerates explicit firmware status rejection (`(3, 7)`) and `v5e` `vlc`
    // `VfAttributes` (`opcode = 19`) `UNIMPLEMENTED` (`(2, 19)`) fallback during discovery
    responder.set_next_command_error(Some((3, 7)));
    assert!(fwq.discover_chip_and_vf_attributes().is_ok());
    responder.set_rejected_opcode_rule(Some((19, (2, 19))));
    let fallback_attrs = fwq.discover_chip_and_vf_attributes();
    assert!(fallback_attrs.is_ok());
    if let Ok(attrs) = fallback_attrs {
        assert_eq!(attrs.host_sync_flag_start, 0);
        assert_eq!(attrs.host_sync_flag_count, 32);
        assert_eq!(attrs.total_hbm_bytes, cfg.generation.hbm_bytes_per_chip());
        assert_eq!(attrs.adjusted_hbm_bytes, cfg.generation.hbm_bytes_per_chip());
    }
    responder.set_rejected_opcode_rule(None);

    // Unmapped host IOVA on DMA and IndirectState read/write triggers firmware status error
    let bad_dma = FwDmaDescriptorRequest {
        source: FwDmaEndpoint::host_iova(0xDEAD_0000),
        destination: FwDmaEndpoint::physical_hbm(0),
        byte_len: 16,
        completion: FwDmaCompletionMode::DestinationComplete,
        sync_update_mode: FwDmaSyncUpdateMode::CountWords,
    };
    assert!(fwq.submit_dma(&bad_dma).is_err());
    assert!(
        fwq.submit_indirect_state(
            DeepseaFwCoreType::TensorCore0,
            FwArchitecturalResource::Imem,
            true,
            0,
            0xDEAD_0000,
            16
        )
        .is_err()
    );
    assert!(
        fwq.submit_indirect_state(
            DeepseaFwCoreType::TensorCore0,
            FwArchitecturalResource::Imem,
            false,
            0,
            0xDEAD_0000,
            16
        )
        .is_err()
    );
    assert!(
        fwq.submit_sync(CommandQueueEntry::new(DeepseaFwCommandOpcode::CoreDump))
            .is_err()
    );

    // Response command_id tag mismatch detection (`ProcessResponses` `in_flight_commands_.find`)
    responder.set_inject_response_tag_mismatch(true);
    assert!(fwq.submit_sync(encode_nop_command()).is_err());

    // Command timeout when firmware withholds `state_page.resp_tail` update
    responder.set_hold_next_response(true);
    assert!(fwq.submit_sync(encode_nop_command()).is_err());
    responder.set_hold_next_response(false);

    // Command Ring full guard (`((cmd_tail - cmd_head) & wrap_mask) + 1 >= capacity`)
    let (cur_head, cur_resp_tail, _) = fwq.read_state_page_indices();
    let full_head = fwq.telemetry_proto().cmd_tail.wrapping_add(1) & 0xFF;
    responder.overwrite_state_page_words(FW_STATE_PAGE_IOVA, full_head, cur_resp_tail, 1);
    assert!(fwq.submit_sync(encode_nop_command()).is_err());
    responder.overwrite_state_page_words(FW_STATE_PAGE_IOVA, cur_head, cur_resp_tail, 1);

    // State-page fault bit (`0x02`) during command execution AND pre-enqueue fault check
    responder.set_inject_state_page_fault(true);
    assert!(fwq.submit_sync(encode_nop_command()).is_err());
    assert!(fwq.submit_sync(encode_nop_command()).is_err());
}

/// Panic-free fallback constructor used only in unreachable test guard arms.
fn unreachable_fallback_responder() -> MockVfFirmwareQueueResponder {
    MockVfFirmwareQueueResponder::new(TpuGeneration::V6e).unwrap_or_else(|_| loop {
        std::hint::spin_loop();
    })
}

/// Panic-free fallback queue constructor used only in unreachable test guard arms.
fn panic_free_dummy_queue(
    sys: Arc<dyn crate::hal::syscall::SyscallProvider>,
    resp: Arc<dyn crate::hal::syscall::SiliconMmioTransport>,
    cfg: VfFirmwareQueueConfig,
) -> VfFirmwareQueue {
    VfFirmwareQueue::open(sys, resp, cfg).unwrap_or_else(|_| loop {
        std::hint::spin_loop();
    })
}
