//! Wire-exact `TpuExecutableProto` packaging, source map, loader, and Coroner recovery tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::proto::{ProtoSchemaMessage as _, TpuGenerationProtoExt as _};

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase7_wire_exact_packaging_compression_and_source_maps() -> LibTpuResult<()> {
    // 1. Segment compression & error branches
    let raw_seg = b"authentic_deepsea_imem_and_cmem_segment_payload_0123456789";
    let none_enc =
        encode_memory_segment_payload(raw_seg, TpuCompressionTypeProto::TpuCompressionTypeNone);
    assert_eq!(decode_memory_segment_payload(&none_enc, 0)?, raw_seg);
    let zstd_enc =
        encode_memory_segment_payload(raw_seg, TpuCompressionTypeProto::TpuCompressionTypeZstd);
    assert_eq!(decode_memory_segment_payload(&zstd_enc, 1)?, raw_seg);

    assert!(decode_memory_segment_payload(&zstd_enc, 99).is_err());
    assert!(decode_memory_segment_payload(b"bad_magic", 1).is_err());
    assert!(decode_memory_segment_payload(&[0x28, 0xB5, 0x2F, 0xFD, 1, 2], 1).is_err());
    let mut corrupt_body = Vec::from(ZSTD_SEGMENT_ENVELOPE_MAGIC);
    corrupt_body.extend_from_slice(&16_u64.to_le_bytes());
    corrupt_body.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
    assert!(decode_memory_segment_payload(&corrupt_body, 1).is_err());
    let mut wrong_len = zstd_enc;
    for (dst, &b) in wrong_len.iter_mut().skip(4).zip(&999_u64.to_le_bytes()) {
        *dst = b;
    }
    assert!(decode_memory_segment_payload(&wrong_len, 1).is_err());
    let code_reg = build_code_segment_region_proto(0, 64);
    assert_eq!(code_reg.byte_count, 64);

    // 2. Wire-exact TpuExecutableProto across all 8 generations, None/Zstd, dense & sparse & host ops
    let dense_mlir = br"
module @dense_k {
  func.func @main(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<8xf32> {
    %cst = stablehlo.constant dense<1.0> : tensor<8xf32>
    %sum = stablehlo.add %a, %b : tensor<8xf32>
    %out = stablehlo.multiply %sum, %cst : tensor<8xf32>
    return %out : tensor<8xf32>
  }
}";
    let mut dense_prog = CompiledProgram::compile("mlir", dense_mlir, b"")?;
    dense_prog.num_partitions = 2;

    let sparse_prog = CompiledProgram::compile("mlir", b"stablehlo.gather", b"")?;
    let mut host_prog = dense_prog.clone();
    if let Some(template_b) = host_prog.instruction_bundles.first().cloned() {
        let mut inf_b = template_b.clone();
        inf_b.opcode = TpuOpCode::Infeed;
        host_prog.instruction_bundles.push(inf_b);

        let mut outf_b = template_b.clone();
        outf_b.opcode = TpuOpCode::Outfeed;
        host_prog.instruction_bundles.push(outf_b);

        let mut cb = template_b.clone();
        cb.opcode = TpuOpCode::CustomCall;
        cb.attrs.custom_call_target = String::from("HostExecuteCallback");
        host_prog.instruction_bundles.push(cb);

        let mut non_host_cb = template_b;
        non_host_cb.opcode = TpuOpCode::CustomCall;
        non_host_cb.attrs.custom_call_target = String::from("DeviceCustomOp");
        host_prog.instruction_bundles.push(non_host_cb);
    }

    for tpu_gen in [
        TpuGeneration::V2,
        TpuGeneration::V3,
        TpuGeneration::V4,
        TpuGeneration::V4Lite,
        TpuGeneration::V5e,
        TpuGeneration::V5p,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        for comp in [
            TpuCompressionTypeProto::TpuCompressionTypeNone,
            TpuCompressionTypeProto::TpuCompressionTypeZstd,
        ] {
            let (exec_pb, llo_dbg) =
                build_wire_exact_tpu_executable_proto(&dense_prog, tpu_gen, comp)?;
            let riegeli_b =
                serialize_wire_exact_riegeli_executable(&exec_pb, RiegeliChunkCompression::Brotli);
            let round_pb = deserialize_wire_exact_tpu_executable(&riegeli_b)?;
            assert_eq!(round_pb.source_uri, exec_pb.source_uri);
            let mut ifrt_framed =
                Vec::from(b"IFRT\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00");
            ifrt_framed.extend_from_slice(&riegeli_b);
            let ifrt_pb = deserialize_wire_exact_tpu_executable(&ifrt_framed)?;
            assert_eq!(ifrt_pb.source_uri, exec_pb.source_uri);
            let meta_blob = export_riegeli_compiler_metadata_blob(&round_pb)?;
            assert!(meta_blob.len() > 64);

            // Verify PC -> HLO resolution via CompilerMetadata, SourceMapProto, and fallback
            let meta_ref = round_pb
                .ds_executable
                .as_ref()
                .and_then(|d| d.compiler_metadata.as_ref());
            assert!(
                resolve_faulting_pc_to_hlo_op(64, meta_ref, llo_dbg.source_map.as_ref(), 64)
                    .contains("dense_k")
                    || resolve_faulting_pc_to_hlo_op(0, meta_ref, llo_dbg.source_map.as_ref(), 64)
                        .contains('@')
            );
            assert!(
                !resolve_faulting_pc_to_hlo_op(0, None, llo_dbg.source_map.as_ref(), 64)
                    .starts_with("unknown_")
            );
            assert!(
                resolve_faulting_pc_to_hlo_op(99_999, None, None, 64)
                    .starts_with("unknown_hlo_op@pc=")
            );
        }

        let (sp_pb, _) = build_wire_exact_tpu_executable_proto(
            &sparse_prog,
            tpu_gen,
            TpuCompressionTypeProto::TpuCompressionTypeNone,
        )?;
        assert!(
            sp_pb
                .ds_executable
                .as_ref()
                .and_then(|d| d.sparse_core_program.as_ref())
                .is_some()
        );
    }

    let (host_pb, _) = build_wire_exact_tpu_executable_proto(
        &host_prog,
        TpuGeneration::V6e,
        TpuCompressionTypeProto::TpuCompressionTypeNone,
    )?;
    assert_eq!(host_pb.host_transfers.len(), 2);
    assert_eq!(host_pb.host_executions.len(), 1);

    // Cover empty instruction_bundles error propagation + CustomCall("SparseCore" / "TpuEmbedding") detection
    let mut empty_bundles_prog = dense_prog.clone();
    empty_bundles_prog.instruction_bundles.clear();
    assert!(
        build_wire_exact_tpu_executable_proto(
            &empty_bundles_prog,
            TpuGeneration::V6e,
            TpuCompressionTypeProto::TpuCompressionTypeNone,
        )
        .is_err()
    );
    for sc_target in ["SparseCoreLookup", "TpuEmbeddingLookup"] {
        let mut cc_sc_prog = dense_prog.clone();
        if let Some(first_b) = cc_sc_prog.instruction_bundles.first_mut() {
            first_b.opcode = TpuOpCode::CustomCall;
            first_b.attrs.custom_call_target = String::from(sc_target);
        }
        let (cc_sc_pb, _) = build_wire_exact_tpu_executable_proto(
            &cc_sc_prog,
            TpuGeneration::V6e,
            TpuCompressionTypeProto::TpuCompressionTypeNone,
        )?;
        assert!(
            cc_sc_pb
                .ds_executable
                .as_ref()
                .and_then(|d| d.sparse_core_program.as_ref())
                .is_some()
        );
    }

    // Cover all remaining edge branches in `resolve_faulting_pc_to_hlo_op`
    {
        use crate::proto::generated_prost_schemas::platforms_deepsea::jellyfish::xdb::{
            TagAndPc, TrapEntry, TrapMetadata,
        };
        let meta_no_trap = CompilerMetadataProto {
            trap_metadata: None,
            ..CompilerMetadataProto::default()
        };
        assert!(
            resolve_faulting_pc_to_hlo_op(0, Some(&meta_no_trap), None, 64).starts_with("unknown_")
        );
        let meta_empty_msgs = CompilerMetadataProto {
            trap_metadata: Some(TrapMetadata {
                success_tag_and_pc: None,
                trap_entries: vec![
                    TrapEntry {
                        tag_and_pc: Some(TagAndPc {
                            sequencer_type: Some(0),
                            tag: Some(1),
                            pc: Some(0),
                        }),
                        display_message: None,
                        ..TrapEntry::default()
                    },
                    TrapEntry {
                        tag_and_pc: Some(TagAndPc {
                            sequencer_type: Some(0),
                            tag: Some(2),
                            pc: Some(0),
                        }),
                        display_message: Some(String::new()),
                        ..TrapEntry::default()
                    },
                ],
                compressed_trap_entries: None,
            }),
            ..CompilerMetadataProto::default()
        };
        let edge_smap = SourceMapProto {
            strings: vec![String::new()],
            locations: vec![
                SourceInfoProto {
                    primitive: 99,
                    ..SourceInfoProto::default()
                },
                SourceInfoProto {
                    primitive: 0,
                    ..SourceInfoProto::default()
                },
            ],
        };
        for pc in [0_u64, 1_u64] {
            assert!(
                resolve_faulting_pc_to_hlo_op(pc, Some(&meta_empty_msgs), Some(&edge_smap), 64)
                    .starts_with("unknown_")
            );
        }
    }

    // 3. Deserialization & metadata export error branches (including short IFRT prefix, corrupt Riegeli, missing ds_executable, abi: None)
    assert!(deserialize_wire_exact_tpu_executable(b"").is_err());
    assert!(deserialize_wire_exact_tpu_executable(b"IFRTshort").is_err());
    let mut corrupt_riegeli = Vec::from(RIEGELI_BLOCK_MAGIC);
    corrupt_riegeli.extend_from_slice(&[0xFF_u8; 24]);
    assert!(deserialize_wire_exact_tpu_executable(&corrupt_riegeli).is_err());
    let bad_pb_in_riegeli = encode_riegeli_record_container(&[0xFF, 0xFF, 0xFF, 0xFF]);
    assert!(deserialize_wire_exact_tpu_executable(&bad_pb_in_riegeli).is_err());
    let empty_exec = TpuExecutableProto::default();
    assert!(deserialize_wire_exact_tpu_executable(&empty_exec.encode_proto()).is_err());
    assert!(export_riegeli_compiler_metadata_blob(&empty_exec).is_err());
    let non_empty_no_ds = TpuExecutableProto {
        source_uri: String::from("embed://missing_ds"),
        ..TpuExecutableProto::default()
    };
    assert!(deserialize_wire_exact_tpu_executable(&non_empty_no_ds.encode_proto()).is_err());
    let no_abi_exec = TpuExecutableProto {
        ds_executable: Some(DeepseaExecutableProto {
            core_program: Some(TpuCoreProgramProto {
                abi: None,
                ..TpuCoreProgramProto::default()
            }),
            ..DeepseaExecutableProto::default()
        }),
        ..TpuExecutableProto::default()
    };
    assert!(deserialize_wire_exact_tpu_executable(&no_abi_exec.encode_proto()).is_ok());

    let no_cp = TpuExecutableProto {
        ds_executable: Some(DeepseaExecutableProto::default()),
        ..TpuExecutableProto::default()
    };
    assert!(deserialize_wire_exact_tpu_executable(&no_cp.encode_proto()).is_err());

    let zero_abi = TpuExecutableProto {
        ds_executable: Some(DeepseaExecutableProto {
            core_program: Some(TpuCoreProgramProto {
                abi: Some(TpuCoreProgramAbiProto {
                    base_abi_version: 0,
                    ..TpuCoreProgramAbiProto::default()
                }),
                ..TpuCoreProgramProto::default()
            }),
            ..DeepseaExecutableProto::default()
        }),
        ..TpuExecutableProto::default()
    };
    assert!(deserialize_wire_exact_tpu_executable(&zero_abi.encode_proto()).is_ok());

    let bad_abi = TpuExecutableProto {
        ds_executable: Some(DeepseaExecutableProto {
            core_program: Some(TpuCoreProgramProto {
                abi: Some(TpuCoreProgramAbiProto {
                    base_abi_version: 99,
                    ..TpuCoreProgramAbiProto::default()
                }),
                ..TpuCoreProgramProto::default()
            }),
            ..DeepseaExecutableProto::default()
        }),
        ..TpuExecutableProto::default()
    };
    assert!(deserialize_wire_exact_tpu_executable(&bad_abi.encode_proto()).is_err());
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase7_physical_loader_dispatcher_host_commands_and_coroner_recovery() -> LibTpuResult<()> {
    let sparse_prog = CompiledProgram::compile("mlir", b"stablehlo.gather", b"")?;
    let (exec_pb, llo_dbg) = build_wire_exact_tpu_executable_proto(
        &sparse_prog,
        TpuGeneration::V5p,
        TpuCompressionTypeProto::TpuCompressionTypeZstd,
    )?;

    // 1. Stage once, then execute 3 warm steps (1 with host commands, 1 without handler, 1 Megacore)
    let host_req = PhysicalHostCommandRequest {
        opcode: HostCommandOpcodeProto::HostCommandOpcodeHostExecution,
        channel_id: 1,
        request_hbm_addr: PhysicalHbmAddr(0x0100_0000),
        request_bytes_len: 16,
        response_hbm_addr: PhysicalHbmAddr(0x0100_1000),
        resume_sync_flag: SyncFlagId(5),
    };
    let empty_host_req = PhysicalHostCommandRequest {
        opcode: HostCommandOpcodeProto::HostCommandOpcodeLog,
        channel_id: 2,
        request_hbm_addr: PhysicalHbmAddr(0x0100_0000),
        request_bytes_len: 0,
        response_hbm_addr: PhysicalHbmAddr(0x0100_1000),
        resume_sync_flag: SyncFlagId(6),
    };
    let mut port = MockSiliconExecutionPort::new(
        vec![
            PhysicalMsixWakeReason::HostCommandPending(host_req.clone()),
            PhysicalMsixWakeReason::ExecutionComplete,
            PhysicalMsixWakeReason::HostCommandPending(empty_host_req),
            PhysicalMsixWakeReason::ExecutionComplete,
        ],
        SampledHardwareTrapCsrs::default(),
        None,
    );

    let mut staged = PhysicalProgramLoader::stage_executable(
        &mut port,
        TpuGeneration::V5p,
        &exec_pb,
        llo_dbg.source_map,
        PhysicalHbmAddr(0x0010_0000),
        PhysicalHbmAddr(0x0020_0000),
        PhysicalHbmAddr(0x0030_0000),
    )?;
    assert_eq!(staged.imem_upload_count, 1);
    assert!(staged.sc_code_hbm_base.is_some());

    let mut handler = MockHostCmdHandler { fail: false };
    let rep1 = PhysicalExecutionDispatcher::dispatch_staged_executable(
        &mut port,
        0,
        &mut staged,
        &[PhysicalHbmAddr(0x0200_0000)],
        &[PhysicalHbmAddr(0x0300_0000)],
        Some(&mut handler),
        500,
    )?;
    assert_eq!(rep1.imem_upload_count, 1);
    assert_eq!(rep1.warm_relocation_count, 1);
    assert_eq!(rep1.serviced_host_commands, 1);
    assert_eq!(rep1.triggered_run_status_gcsrs.len(), 3); // SC0 + TC0 + TC1

    staged.enable_megacore_tc1 = false;
    let rep2 = PhysicalExecutionDispatcher::dispatch_staged_executable::<_, MockHostCmdHandler>(
        &mut port,
        0,
        &mut staged,
        &[],
        &[],
        None,
        500,
    )?;
    assert_eq!(rep2.imem_upload_count, 1);
    assert_eq!(rep2.warm_relocation_count, 2);
    assert_eq!(rep2.serviced_host_commands, 1);

    // Host callback returning Err propagates cleanly
    let mut fail_handler = MockHostCmdHandler { fail: true };
    let mut fail_hc_port = MockSiliconExecutionPort::new(
        vec![PhysicalMsixWakeReason::HostCommandPending(host_req)],
        SampledHardwareTrapCsrs::default(),
        None,
    );
    assert!(
        PhysicalExecutionDispatcher::dispatch_staged_executable(
            &mut fail_hc_port,
            0,
            &mut staged,
            &[],
            &[],
            Some(&mut fail_handler),
            100,
        )
        .is_err()
    );

    // Timeout wake reason returns HardwareTimeout
    let mut timeout_port = MockSiliconExecutionPort::new(
        vec![PhysicalMsixWakeReason::Timeout],
        SampledHardwareTrapCsrs::default(),
        None,
    );
    assert!(matches!(
        PhysicalExecutionDispatcher::dispatch_staged_executable::<_, MockHostCmdHandler>(
            &mut timeout_port,
            0,
            &mut staged,
            &[],
            &[],
            None,
            50,
        ),
        Err(LibTpuError::HardwareTimeout { .. })
    ));

    // HardwareTrapLatched wake reason AND ExecutionComplete with latched fault return HardwareAsicTrapError
    let trap_sample = SampledHardwareTrapCsrs {
        faulting_core_index: 0,
        faulting_pc: 0,
        scalar_program_error_data: 0xDEAD_0001,
        vector_program_error_data: 0,
        sync_flag_overflow_error_data: 0,
        hbm_ecc_uncorrectable_syndrome: 0,
    };
    for wake in [
        PhysicalMsixWakeReason::HardwareTrapLatched,
        PhysicalMsixWakeReason::ExecutionComplete,
    ] {
        let mut trap_port = MockSiliconExecutionPort::new(vec![wake], trap_sample, None);
        assert!(matches!(
            PhysicalExecutionDispatcher::dispatch_staged_executable::<_, MockHostCmdHandler>(
                &mut trap_port,
                0,
                &mut staged,
                &[],
                &[],
                None,
                50,
            ),
            Err(LibTpuError::HardwareAsicTrapError(_))
        ));
    }

    // Step-by-step port failure injection across stage_executable and dispatch_staged_executable
    let mut baseline_stage_port =
        MockSiliconExecutionPort::new(Vec::new(), SampledHardwareTrapCsrs::default(), None);
    let _ = PhysicalProgramLoader::stage_executable(
        &mut baseline_stage_port,
        TpuGeneration::V5p,
        &exec_pb,
        None,
        PhysicalHbmAddr(0x0010_0000),
        PhysicalHbmAddr(0x0020_0000),
        PhysicalHbmAddr(0x0030_0000),
    )?;
    for fail_step in 0..baseline_stage_port.step_idx {
        let mut err_port = MockSiliconExecutionPort::new(
            Vec::new(),
            SampledHardwareTrapCsrs::default(),
            Some(fail_step),
        );
        assert!(
            PhysicalProgramLoader::stage_executable(
                &mut err_port,
                TpuGeneration::V5p,
                &exec_pb,
                None,
                PhysicalHbmAddr(0x0010_0000),
                PhysicalHbmAddr(0x0020_0000),
                PhysicalHbmAddr(0x0030_0000),
            )
            .is_err()
        );
    }

    staged.enable_megacore_tc1 = true;
    let mut baseline_disp_port = MockSiliconExecutionPort::new(
        vec![PhysicalMsixWakeReason::ExecutionComplete],
        SampledHardwareTrapCsrs::default(),
        None,
    );
    let _ = PhysicalExecutionDispatcher::dispatch_staged_executable::<_, MockHostCmdHandler>(
        &mut baseline_disp_port,
        0,
        &mut staged,
        &[PhysicalHbmAddr(0x1000)],
        &[PhysicalHbmAddr(0x2000)],
        None,
        100,
    )?;
    for fail_step in 0..baseline_disp_port.step_idx {
        let mut err_port = MockSiliconExecutionPort::new(
            vec![PhysicalMsixWakeReason::ExecutionComplete],
            SampledHardwareTrapCsrs::default(),
            Some(fail_step),
        );
        assert!(
            PhysicalExecutionDispatcher::dispatch_staged_executable::<_, MockHostCmdHandler>(
                &mut err_port,
                0,
                &mut staged,
                &[PhysicalHbmAddr(0x1000)],
                &[PhysicalHbmAddr(0x2000)],
                None,
                100,
            )
            .is_err()
        );
    }

    // Step-by-step port failure injection across HostCommandPending, HardwareTrapLatched, and Timeout arms
    let hc_step_req = PhysicalHostCommandRequest {
        opcode: HostCommandOpcodeProto::HostCommandOpcodeSend,
        channel_id: 9,
        request_hbm_addr: PhysicalHbmAddr(0x0100_0000),
        request_bytes_len: 8,
        response_hbm_addr: PhysicalHbmAddr(0x0100_1000),
        resume_sync_flag: SyncFlagId(7),
    };
    for fail_step in 0..16 {
        let mut ok_handler = MockHostCmdHandler { fail: false };
        let mut hc_err_port = MockSiliconExecutionPort::new(
            vec![
                PhysicalMsixWakeReason::HostCommandPending(hc_step_req.clone()),
                PhysicalMsixWakeReason::ExecutionComplete,
            ],
            SampledHardwareTrapCsrs::default(),
            Some(fail_step),
        );
        let _ = PhysicalExecutionDispatcher::dispatch_staged_executable(
            &mut hc_err_port,
            0,
            &mut staged,
            &[],
            &[],
            Some(&mut ok_handler),
            50,
        );

        let mut trap_err_port = MockSiliconExecutionPort::new(
            vec![PhysicalMsixWakeReason::HardwareTrapLatched],
            trap_sample,
            Some(fail_step),
        );
        assert!(
            PhysicalExecutionDispatcher::dispatch_staged_executable::<_, MockHostCmdHandler>(
                &mut trap_err_port,
                0,
                &mut staged,
                &[],
                &[],
                None,
                50,
            )
            .is_err()
        );

        let mut to_err_port = MockSiliconExecutionPort::new(
            vec![PhysicalMsixWakeReason::Timeout],
            SampledHardwareTrapCsrs::default(),
            Some(fail_step),
        );
        assert!(
            PhysicalExecutionDispatcher::dispatch_staged_executable::<_, MockHostCmdHandler>(
                &mut to_err_port,
                0,
                &mut staged,
                &[],
                &[],
                None,
                50,
            )
            .is_err()
        );
    }

    // 2. Loader segment edge branches (`segments.is_empty()`, `Segment::None`, out-of-bounds, empty CODE, empty SC)
    assert!(
        PhysicalProgramLoader::stage_executable(
            &mut port,
            TpuGeneration::V6e,
            &TpuExecutableProto::default(),
            None,
            PhysicalHbmAddr(0x1000),
            PhysicalHbmAddr(0x2000),
            PhysicalHbmAddr(0x3000),
        )
        .is_err()
    );
    assert!(
        PhysicalProgramLoader::stage_executable(
            &mut port,
            TpuGeneration::V6e,
            &TpuExecutableProto {
                ds_executable: Some(DeepseaExecutableProto::default()),
                ..TpuExecutableProto::default()
            },
            None,
            PhysicalHbmAddr(0x1000),
            PhysicalHbmAddr(0x2000),
            PhysicalHbmAddr(0x3000),
        )
        .is_err()
    );
    let bad_abi_exec = TpuExecutableProto {
        ds_executable: Some(DeepseaExecutableProto {
            core_program: Some(TpuCoreProgramProto {
                abi: Some(TpuCoreProgramAbiProto {
                    base_abi_version: 42,
                    ..TpuCoreProgramAbiProto::default()
                }),
                ..TpuCoreProgramProto::default()
            }),
            ..DeepseaExecutableProto::default()
        }),
        ..TpuExecutableProto::default()
    };
    assert!(
        PhysicalProgramLoader::stage_executable(
            &mut port,
            TpuGeneration::V6e,
            &bad_abi_exec,
            None,
            PhysicalHbmAddr(0x1000),
            PhysicalHbmAddr(0x2000),
            PhysicalHbmAddr(0x3000),
        )
        .is_err()
    );

    let empty_code_exec = TpuExecutableProto {
        ds_executable: Some(DeepseaExecutableProto {
            core_program: Some(TpuCoreProgramProto::default()),
            ..DeepseaExecutableProto::default()
        }),
        ..TpuExecutableProto::default()
    };
    assert!(
        PhysicalProgramLoader::stage_executable(
            &mut port,
            TpuGeneration::V6e,
            &empty_code_exec,
            None,
            PhysicalHbmAddr(0x1000),
            PhysicalHbmAddr(0x2000),
            PhysicalHbmAddr(0x3000),
        )
        .is_err()
    );

    let oob_range_exec = TpuExecutableProto {
        ds_executable: Some(DeepseaExecutableProto {
            core_program: Some(TpuCoreProgramProto {
                memory_segments: vec![TpuMemorySegmentSetProto {
                    memory_type: 1,
                    segments: vec![TpuMemorySegmentProto {
                        segment_type: 1,
                        memory_type: 1,
                        segment: Some(tpu_memory_segment_proto::Segment::InitializedDataRange(
                            tpu_memory_segment_proto::Range {
                                start_byte_offset: 0,
                                size: 1024,
                            },
                        )),
                    }],
                    initialized_data: vec![0_u8; 64],
                    ..TpuMemorySegmentSetProto::default()
                }],
                ..TpuCoreProgramProto::default()
            }),
            ..DeepseaExecutableProto::default()
        }),
        ..TpuExecutableProto::default()
    };
    assert!(
        PhysicalProgramLoader::stage_executable(
            &mut port,
            TpuGeneration::V6e,
            &oob_range_exec,
            None,
            PhysicalHbmAddr(0x1000),
            PhysicalHbmAddr(0x2000),
            PhysicalHbmAddr(0x3000),
        )
        .is_err()
    );

    let unsegmented_and_empty_sc_exec = TpuExecutableProto {
        ds_executable: Some(DeepseaExecutableProto {
            core_program: Some(TpuCoreProgramProto {
                memory_segments: vec![
                    TpuMemorySegmentSetProto {
                        memory_type: TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeHbm as i32,
                        segments: Vec::new(),
                        initialized_data: vec![0x53_u8; 64],
                        ..TpuMemorySegmentSetProto::default()
                    },
                    TpuMemorySegmentSetProto {
                        memory_type: TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeCmem as i32,
                        segments: Vec::new(),
                        initialized_data: Vec::new(),
                        ..TpuMemorySegmentSetProto::default()
                    },
                    TpuMemorySegmentSetProto {
                        memory_type: TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeHbm as i32,
                        segments: vec![TpuMemorySegmentProto {
                            segment_type: 0,
                            memory_type: 0,
                            segment: None,
                        }],
                        initialized_data: Vec::new(),
                        ..TpuMemorySegmentSetProto::default()
                    },
                ],
                ..TpuCoreProgramProto::default()
            }),
            sparse_core_program: Some(TpuCoreProgramProto::default()),
            ..DeepseaExecutableProto::default()
        }),
        ..TpuExecutableProto::default()
    };
    let mut unseg_staged = PhysicalProgramLoader::stage_executable(
        &mut port,
        TpuGeneration::V6e,
        &unsegmented_and_empty_sc_exec,
        None,
        PhysicalHbmAddr(0x1000),
        PhysicalHbmAddr(0x2000),
        PhysicalHbmAddr(0x3000),
    )?;
    assert_eq!(unseg_staged.module_name, "tpu_executable");
    assert!(unseg_staged.sc_code_hbm_base.is_none());
    // Dispatching `unseg_staged` (`V6e`, `sc_code_hbm_base == None`, `enable_megacore_tc1 = true` with `gcsr.tc1 == None`)
    unseg_staged.enable_megacore_tc1 = true;
    let mut dense_v6e_port = MockSiliconExecutionPort::new(
        vec![PhysicalMsixWakeReason::ExecutionComplete],
        SampledHardwareTrapCsrs::default(),
        None,
    );
    let dense_v6e_rep =
        PhysicalExecutionDispatcher::dispatch_staged_executable::<_, MockHostCmdHandler>(
            &mut dense_v6e_port,
            0,
            &mut unseg_staged,
            &[],
            &[],
            None,
            50,
        )?;
    assert_eq!(dense_v6e_rep.triggered_run_status_gcsrs.len(), 1);

    // Cover `abi.base_abi_version == 0` AND `sparse_core_program: None` in `stage_executable`
    let mut zero_abi_with_seg = unsegmented_and_empty_sc_exec.clone();
    if let Some(ds_mut) = zero_abi_with_seg.ds_executable.as_mut() {
        ds_mut.sparse_core_program = None;
        if let Some(cp_mut) = ds_mut.core_program.as_mut() {
            cp_mut.abi = Some(TpuCoreProgramAbiProto {
                base_abi_version: 0,
                ..TpuCoreProgramAbiProto::default()
            });
        }
    }
    assert!(
        PhysicalProgramLoader::stage_executable(
            &mut port,
            TpuGeneration::V6e,
            &zero_abi_with_seg,
            None,
            PhysicalHbmAddr(0x1000),
            PhysicalHbmAddr(0x2000),
            PhysicalHbmAddr(0x3000),
        )
        .is_ok()
    );
    let mut bad_tc_comp_exec = unsegmented_and_empty_sc_exec.clone();
    if let Some(ds_mut) = bad_tc_comp_exec.ds_executable.as_mut()
        && let Some(cp_mut) = ds_mut.core_program.as_mut()
        && let Some(seg0) = cp_mut.memory_segments.first_mut()
    {
        seg0.compression = 99;
    }
    assert!(
        PhysicalProgramLoader::stage_executable(
            &mut port,
            TpuGeneration::V6e,
            &bad_tc_comp_exec,
            None,
            PhysicalHbmAddr(0x1000),
            PhysicalHbmAddr(0x2000),
            PhysicalHbmAddr(0x3000),
        )
        .is_err()
    );
    let mut bad_sparse_comp_exec = unsegmented_and_empty_sc_exec;
    if let Some(ds_mut) = bad_sparse_comp_exec.ds_executable.as_mut()
        && let Some(sc_mut) = ds_mut.sparse_core_program.as_mut()
    {
        sc_mut.memory_segments.push(TpuMemorySegmentSetProto {
            compression: 99,
            initialized_data: vec![1, 2, 3],
            ..TpuMemorySegmentSetProto::default()
        });
    }
    assert!(
        PhysicalProgramLoader::stage_executable(
            &mut port,
            TpuGeneration::V6e,
            &bad_sparse_comp_exec,
            None,
            PhysicalHbmAddr(0x1000),
            PhysicalHbmAddr(0x2000),
            PhysicalHbmAddr(0x3000),
        )
        .is_err()
    );

    // 3. §10.3 Coroner diagnostic capture & clean reset recovery across all trap types & generations
    let mut clean_port =
        MockSiliconExecutionPort::new(Vec::new(), SampledHardwareTrapCsrs::default(), None);
    assert!(
        PhysicalTrapAndCoronerEngine::recover_faulted_chip(
            &mut clean_port,
            0,
            TpuGeneration::V6e,
            KernelDriverMode::Vfio,
            None,
            None,
            None,
        )
        .is_err()
    );

    let sysfs_tmp = std::env::temp_dir().join(format!("libtpu_p7_sysfs_{}", std::process::id()));
    let accel0_dir = sysfs_tmp.join("accel0").join("device");
    std::fs::create_dir_all(&accel0_dir)?;
    std::fs::write(accel0_dir.join("is_device_owned"), b"0\n")?;

    for (tpu_gen, mode, sample, expected_arch) in [
        (
            TpuGeneration::V2,
            KernelDriverMode::Gasket,
            SampledHardwareTrapCsrs {
                faulting_core_index: 0,
                faulting_pc: 32,
                hbm_ecc_uncorrectable_syndrome: 0xECC0_0001,
                ..SampledHardwareTrapCsrs::default()
            },
            TpuCoreDumpArchState::Tc,
        ),
        (
            TpuGeneration::V4,
            KernelDriverMode::Vfio,
            SampledHardwareTrapCsrs {
                faulting_core_index: 1,
                faulting_pc: 51,
                vector_program_error_data: 0xBEEF_0002,
                ..SampledHardwareTrapCsrs::default()
            },
            TpuCoreDumpArchState::Tc,
        ),
        (
            TpuGeneration::V5p,
            KernelDriverMode::Vfio,
            SampledHardwareTrapCsrs {
                faulting_core_index: 2,
                faulting_pc: 64,
                vector_program_error_data: 0xCAFE_0003,
                ..SampledHardwareTrapCsrs::default()
            },
            TpuCoreDumpArchState::ScTec,
        ),
        (
            TpuGeneration::V6e,
            KernelDriverMode::Vfio,
            SampledHardwareTrapCsrs {
                faulting_core_index: 2,
                faulting_pc: 0,
                sync_flag_overflow_error_data: 0xF1A6_0004,
                ..SampledHardwareTrapCsrs::default()
            },
            TpuCoreDumpArchState::Scs,
        ),
    ] {
        let mut fault_port = MockSiliconExecutionPort::new(Vec::new(), sample, None);
        let (err, bundle) = PhysicalTrapAndCoronerEngine::recover_faulted_chip(
            &mut fault_port,
            0,
            tpu_gen,
            mode,
            staged.compiler_metadata.as_ref(),
            staged.source_map.as_ref(),
            Some(&sysfs_tmp),
        )?;
        assert!(matches!(err, LibTpuError::HardwareAsicTrapError(_)));
        assert_eq!(bundle.arch_state, expected_arch);
        assert_ne!(bundle.error_sources.general_error_sources.len(), 0);
        assert_ne!(bundle.coroner_collection.core_dumps.len(), 0);
        assert!(bundle.riegeli_core_dump_bytes.len() > 64);
        assert!(bundle.riegeli_stall_summaries_bytes.len() > 64);
        assert_eq!(fault_port.resets, vec![mode]);
    }

    // Cover `recover_faulted_chip` with `sysfs_accel_root = None` on a trapped chip
    let mut no_sysfs_fault_port = MockSiliconExecutionPort::new(Vec::new(), trap_sample, None);
    let _ = PhysicalTrapAndCoronerEngine::recover_faulted_chip(
        &mut no_sysfs_fault_port,
        0,
        TpuGeneration::V6e,
        KernelDriverMode::Vfio,
        None,
        None,
        None,
    )?;

    // Owned sysfs leak detection & port step errors in recover_faulted_chip
    std::fs::write(accel0_dir.join("is_device_owned"), b"1\n")?;
    let mut leaked_port = MockSiliconExecutionPort::new(Vec::new(), trap_sample, None);
    assert!(
        PhysicalTrapAndCoronerEngine::recover_faulted_chip(
            &mut leaked_port,
            0,
            TpuGeneration::V6e,
            KernelDriverMode::Gasket,
            None,
            None,
            Some(&sysfs_tmp),
        )
        .is_err()
    );
    let _ = std::fs::remove_dir_all(&sysfs_tmp);

    for fail_step in 0..3 {
        let mut err_rec_port =
            MockSiliconExecutionPort::new(Vec::new(), trap_sample, Some(fail_step));
        assert!(
            PhysicalTrapAndCoronerEngine::recover_faulted_chip(
                &mut err_rec_port,
                0,
                TpuGeneration::V6e,
                KernelDriverMode::Vfio,
                None,
                None,
                None,
            )
            .is_err()
        );
    }
    Ok(())
}
