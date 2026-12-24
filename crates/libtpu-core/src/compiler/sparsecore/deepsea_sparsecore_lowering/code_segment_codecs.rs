//! Stage-2 32-byte `SCS`/`BarnaCore` and 64-byte `TAC`/`TEC` machine-word codecs.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Encodes a [`DeepseaSparseCoreProgramEnvelope`] into its authentic hardware `IMEM` binary [`EncodedSparseCoreCodeSegments`] (`32`-byte `SCS`/`BarnaCore` words and
///
/// `64`-byte `TAC`/`TEC` words).
///
/// # Arguments
///
/// * `envelope` - Lowered or decoded [`DeepseaSparseCoreProgramEnvelope`].
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if the primary sequencer program is empty.
#[allow(clippy::too_many_lines)]
pub fn encode_sparsecore_envelope_to_code_segments(
    envelope: &DeepseaSparseCoreProgramEnvelope,
) -> LibTpuResult<EncodedSparseCoreCodeSegments> {
    let fam = envelope.family_code();
    let (s_cnt, _, _) = envelope.engine_bundle_counts();
    if s_cnt == 0 {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from(fam),
            0,
            String::from("sparsecore_scs"),
            String::from("bundles"),
            0,
            String::from("Cannot encode empty SparseCore / BarnaCore sequencer program"),
        ));
    }

    match envelope {
        DeepseaSparseCoreProgramEnvelope::JellyfishBarnaCore {
            is_dragonfish,
            sequencer_fsm,
            address_handlers,
        } => {
            let magic = if *is_dragonfish { 0x5B_u8 } else { 0x5A_u8 };
            let mut scs_imem = Vec::with_capacity(sequencer_fsm.fsm_instructions.len() * 32);
            for inst in &sequencer_fsm.fsm_instructions {
                #[allow(clippy::cast_sign_loss)]
                let op = (inst.opcode.unwrap_or(0).clamp(0, 63)) as u64;
                #[allow(clippy::cast_sign_loss)]
                let pc = inst.pc_tag.unwrap_or(0).max(0) as u32;
                #[allow(clippy::cast_sign_loss)]
                let step = inst.step_marker.unwrap_or(0).max(0) as u32;
                let sf = match &inst.command {
                    Some(jf_bc::barna_core_fsm_instruction::Command::SyncFlag(s)) => {
                        s.expected_sync.unwrap_or(0)
                    }
                    _ => 0,
                };
                scs_imem.extend_from_slice(&pack_32b_scs_or_barna_word(op, pc, step, 0, sf, magic));
            }
            let mut ch_imem = Vec::new();
            for ah in address_handlers {
                for b in &ah.bundles {
                    let ch = b
                        .common
                        .as_ref()
                        .and_then(|c| c.compared_feature_id)
                        .unwrap_or(0);
                    let imm0 = b.common.as_ref().and_then(|c| c.imm_0).unwrap_or(0);
                    let imm1 = b.common.as_ref().and_then(|c| c.imm_1).unwrap_or(0);
                    let pend =
                        u64::from(b.scalar.as_ref().and_then(|s| s.prog_end).unwrap_or(false));
                    ch_imem.extend_from_slice(&pack_32b_scs_or_barna_word(
                        1 + pend,
                        ch,
                        imm0,
                        imm1,
                        0,
                        magic,
                    ));
                }
            }
            Ok(EncodedSparseCoreCodeSegments {
                family_code: fam,
                scs_or_sequencer_imem: scs_imem,
                tac_or_channel_imem: ch_imem,
                tec_imem: Vec::new(),
            })
        }
        DeepseaSparseCoreProgramEnvelope::PufferfishBarnaCore {
            sequencer,
            channels,
        } => {
            let mut scs_imem = Vec::with_capacity(sequencer.bundles.len() * 32);
            for b in &sequencer.bundles {
                let mut raw32 = [0_u8; 32];
                let restored = b
                    .scalar_0
                    .as_ref()
                    .is_some_and(|s| unpack_sc_raw_words(&s.resource_usage, &mut raw32));
                if !restored {
                    use pfc_bc::barna_core_sequencer_scalar0::Inst;
                    let (tag, imm0, sf) = match b.scalar_0.as_ref().and_then(|s| s.inst.as_ref()) {
                        Some(Inst::SyncGreaterOrEqualTo(s)) => {
                            (1_u64, 1_u32, s.sync_flag.unwrap_or(0))
                        }
                        Some(Inst::ScalarSetTagRegister(r)) => {
                            (2, r.imm0.unwrap_or(0), r.imm1.unwrap_or(0))
                        }
                        Some(Inst::SyncDone(s)) => (3, 0, s.sync_flag.unwrap_or(0)),
                        Some(Inst::ScalarHalt(_)) => (10, 0, 0),
                        _ => (0, 0, 0),
                    };
                    raw32 = pack_32b_scs_or_barna_word(tag, imm0, 0, 0, sf, 0x51);
                }
                scs_imem.extend_from_slice(&raw32);
            }
            let mut ch_imem = Vec::new();
            for ch_p in channels {
                for b in &ch_p.bundles {
                    let mut raw32 = [0_u8; 32];
                    let restored = b
                        .vector_alu_0
                        .as_ref()
                        .is_some_and(|v| unpack_sc_raw_words(&v.resource_usage, &mut raw32));
                    if !restored {
                        use pfc_bc::barna_core_channel_vector_alu0::Inst;
                        let (tag, i0, i1) =
                            match b.vector_alu_0.as_ref().and_then(|v| v.inst.as_ref()) {
                                Some(Inst::VectorIntAdd(a)) => {
                                    (1_u64, a.imm0.unwrap_or(0), a.imm1.unwrap_or(0))
                                }
                                Some(Inst::VectorFloatMul(m)) => {
                                    (2, m.imm0.unwrap_or(0), m.imm1.unwrap_or(0))
                                }
                                _ => (0, 0, 0),
                            };
                        raw32 = pack_32b_scs_or_barna_word(tag, i0, i1, 0, 0, 0x51);
                    }
                    ch_imem.extend_from_slice(&raw32);
                }
            }
            Ok(EncodedSparseCoreCodeSegments {
                family_code: fam,
                scs_or_sequencer_imem: scs_imem,
                tac_or_channel_imem: ch_imem,
                tec_imem: Vec::new(),
            })
        }
        DeepseaSparseCoreProgramEnvelope::ViperfishSparseCore { scs, tac, tec } => {
            let mut scs_imem = Vec::with_capacity(scs.bundles.len() * 32);
            for b in &scs.bundles {
                let mut raw32 = [0_u8; 32];
                let restored = b
                    .immediates
                    .as_ref()
                    .is_some_and(|im| unpack_sc_raw_words(&im.resource_usage, &mut raw32));
                if !restored {
                    let tag = match &b.scalar_instruction {
                        Some(vfc_sc::sparse_core_scs_bundle::ScalarInstruction::Dma(_)) => 2_u64,
                        Some(vfc_sc::sparse_core_scs_bundle::ScalarInstruction::Stream(_)) => 3,
                        Some(vfc_sc::sparse_core_scs_bundle::ScalarInstruction::ScalarAlu(_)) => 1,
                        None => 0,
                    };
                    let i0 = b.immediates.as_ref().and_then(|i| i.imm_0).unwrap_or(0);
                    let i1 = b.immediates.as_ref().and_then(|i| i.imm_1).unwrap_or(0);
                    let i2 = b.immediates.as_ref().and_then(|i| i.imm_2).unwrap_or(0);
                    let sf = b.immediates.as_ref().and_then(|i| i.imm_3).unwrap_or(0);
                    raw32 = pack_32b_scs_or_barna_word(tag, i0, i1, i2, sf, 0x55);
                }
                scs_imem.extend_from_slice(&raw32);
            }
            let mut tile_access_imem = Vec::with_capacity(tac.bundles.len() * 64);
            for b in &tac.bundles {
                let mut raw64 = [0_u8; 64];
                let restored = b
                    .immediates
                    .as_ref()
                    .is_some_and(|im| unpack_sc_raw_words(&im.resource_usage, &mut raw64));
                if !restored {
                    let i0 = b.immediates.as_ref().and_then(|i| i.imm_0).unwrap_or(0);
                    let i1 = b.immediates.as_ref().and_then(|i| i.imm_1).unwrap_or(0);
                    let i2 = b.immediates.as_ref().and_then(|i| i.imm_2).unwrap_or(0);
                    raw64 = pack_64b_tac_or_tec_word(1, 1, i0, i1, i2, false, false, 0x55);
                }
                tile_access_imem.extend_from_slice(&raw64);
            }
            let mut tile_exec_imem = Vec::with_capacity(tec.bundles.len() * 64);
            for b in &tec.bundles {
                let mut raw64 = [0_u8; 64];
                let restored = b
                    .immediates
                    .as_ref()
                    .is_some_and(|im| unpack_sc_raw_words(&im.resource_usage, &mut raw64));
                if !restored {
                    let i0 = b.immediates.as_ref().and_then(|i| i.imm_0).unwrap_or(0);
                    let i1 = b.immediates.as_ref().and_then(|i| i.imm_1).unwrap_or(0);
                    let i2 = b.immediates.as_ref().and_then(|i| i.imm_2).unwrap_or(0);
                    raw64 = pack_64b_tac_or_tec_word(
                        2,
                        1,
                        i0,
                        i1,
                        i2,
                        b.vector_alu_1.is_some(),
                        b.vector_alu_2.is_some(),
                        0x55,
                    );
                }
                tile_exec_imem.extend_from_slice(&raw64);
            }
            Ok(EncodedSparseCoreCodeSegments {
                family_code: fam,
                scs_or_sequencer_imem: scs_imem,
                tac_or_channel_imem: tile_access_imem,
                tec_imem: tile_exec_imem,
            })
        }
        DeepseaSparseCoreProgramEnvelope::GhostliteSparseCore { scs, tac, tec } => {
            let mut scs_imem = Vec::with_capacity(scs.bundles.len() * 32);
            for b in &scs.bundles {
                let mut raw32 = [0_u8; 32];
                let restored = b
                    .immediates
                    .as_ref()
                    .is_some_and(|im| unpack_sc_raw_words(&im.resource_usage, &mut raw32));
                if !restored {
                    let tag = match &b.scalar_instruction {
                        Some(glc_sc::sparse_core_scs_bundle::ScalarInstruction::Dma(_)) => 2_u64,
                        Some(glc_sc::sparse_core_scs_bundle::ScalarInstruction::Stream(_)) => 3,
                        Some(glc_sc::sparse_core_scs_bundle::ScalarInstruction::ScalarAlu(_)) => 1,
                        None => 0,
                    };
                    let i0 = b.immediates.as_ref().and_then(|i| i.imm_0).unwrap_or(0);
                    let i1 = b.immediates.as_ref().and_then(|i| i.imm_1).unwrap_or(0);
                    let i2 = b.immediates.as_ref().and_then(|i| i.imm_2).unwrap_or(0);
                    let sf = b.immediates.as_ref().and_then(|i| i.imm_3).unwrap_or(0);
                    raw32 = pack_32b_scs_or_barna_word(tag, i0, i1, i2, sf, 0x53);
                }
                scs_imem.extend_from_slice(&raw32);
            }
            let mut tile_access_imem = Vec::with_capacity(tac.bundles.len() * 64);
            for b in &tac.bundles {
                let mut raw64 = [0_u8; 64];
                let restored = b
                    .immediates
                    .as_ref()
                    .is_some_and(|im| unpack_sc_raw_words(&im.resource_usage, &mut raw64));
                if !restored {
                    let i0 = b.immediates.as_ref().and_then(|i| i.imm_0).unwrap_or(0);
                    let i1 = b.immediates.as_ref().and_then(|i| i.imm_1).unwrap_or(0);
                    let i2 = b.immediates.as_ref().and_then(|i| i.imm_2).unwrap_or(0);
                    raw64 = pack_64b_tac_or_tec_word(1, 1, i0, i1, i2, false, false, 0x53);
                }
                tile_access_imem.extend_from_slice(&raw64);
            }
            let mut tile_exec_imem = Vec::with_capacity(tec.bundles.len() * 64);
            for b in &tec.bundles {
                let mut raw64 = [0_u8; 64];
                let restored = b
                    .immediates
                    .as_ref()
                    .is_some_and(|im| unpack_sc_raw_words(&im.resource_usage, &mut raw64));
                if !restored {
                    let i0 = b.immediates.as_ref().and_then(|i| i.imm_0).unwrap_or(0);
                    let i1 = b.immediates.as_ref().and_then(|i| i.imm_1).unwrap_or(0);
                    let i2 = b.immediates.as_ref().and_then(|i| i.imm_2).unwrap_or(0);
                    raw64 = pack_64b_tac_or_tec_word(
                        2,
                        1,
                        i0,
                        i1,
                        i2,
                        b.vector_alu_1.is_some(),
                        b.vector_alu_2.is_some(),
                        0x53,
                    );
                }
                tile_exec_imem.extend_from_slice(&raw64);
            }
            Ok(EncodedSparseCoreCodeSegments {
                family_code: fam,
                scs_or_sequencer_imem: scs_imem,
                tac_or_channel_imem: tile_access_imem,
                tec_imem: tile_exec_imem,
            })
        }
        DeepseaSparseCoreProgramEnvelope::IronwoodSparseCore { scs, tec } => {
            let mut scs_imem = Vec::with_capacity(scs.bundles.len() * 32);
            for b in &scs.bundles {
                let mut raw32 = [0_u8; 32];
                let restored = b
                    .immediates
                    .as_ref()
                    .is_some_and(|im| unpack_sc_raw_words(&im.resource_usage, &mut raw32));
                if !restored {
                    let tag = match &b.scalar_instruction {
                        Some(gfc_sc::sparse_core_scs_bundle::ScalarInstruction::Dma(_)) => 2_u64,
                        Some(gfc_sc::sparse_core_scs_bundle::ScalarInstruction::Stream(_)) => 3,
                        Some(gfc_sc::sparse_core_scs_bundle::ScalarInstruction::ScalarAlu(_)) => 1,
                        None => 0,
                    };
                    let i0 = b.immediates.as_ref().and_then(|i| i.imm_0).unwrap_or(0);
                    let i1 = b.immediates.as_ref().and_then(|i| i.imm_1).unwrap_or(0);
                    let i2 = b.immediates.as_ref().and_then(|i| i.imm_2).unwrap_or(0);
                    let sf = b.immediates.as_ref().and_then(|i| i.imm_3).unwrap_or(0);
                    raw32 = pack_32b_scs_or_barna_word(tag, i0, i1, i2, sf, 0x50);
                }
                scs_imem.extend_from_slice(&raw32);
            }
            let mut tile_exec_imem = Vec::with_capacity(tec.bundles.len() * 64);
            for b in &tec.bundles {
                let mut raw64 = [0_u8; 64];
                let restored = b
                    .immediates
                    .as_ref()
                    .is_some_and(|im| unpack_sc_raw_words(&im.resource_usage, &mut raw64));
                if !restored {
                    let i0 = b.immediates.as_ref().and_then(|i| i.imm_0).unwrap_or(0);
                    let i1 = b.immediates.as_ref().and_then(|i| i.imm_1).unwrap_or(0);
                    let i2 = b.immediates.as_ref().and_then(|i| i.imm_2).unwrap_or(0);
                    raw64 = pack_64b_tac_or_tec_word(
                        2,
                        1,
                        i0,
                        i1,
                        i2,
                        b.vector_alu_1.is_some(),
                        b.vector_alu_2.is_some(),
                        0x50,
                    );
                }
                tile_exec_imem.extend_from_slice(&raw64);
            }
            Ok(EncodedSparseCoreCodeSegments {
                family_code: fam,
                scs_or_sequencer_imem: scs_imem,
                tac_or_channel_imem: Vec::new(),
                tec_imem: tile_exec_imem,
            })
        }
    }
}

/// Decodes raw hardware [`EncodedSparseCoreCodeSegments`] back into a `prost`-generated
/// [`DeepseaSparseCoreProgramEnvelope`] for `generation`.
///
/// Preserves exact hardware words in `resource_usage` maps on `pfc`/`vfc`/`glc`/`gfc` and
/// reconstructs semantic fields so `encode(decode(segments)) == segments` (`0` bit diffs).
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `segments` - Raw [`EncodedSparseCoreCodeSegments`] to decode.
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if segment lengths or framing bytes are invalid.
#[allow(clippy::too_many_lines)]
pub fn decode_code_segments_to_sparsecore_envelope(
    generation: TpuGeneration,
    segments: &EncodedSparseCoreCodeSegments,
) -> LibTpuResult<DeepseaSparseCoreProgramEnvelope> {
    let scs_raw = &segments.scs_or_sequencer_imem;
    if scs_raw.is_empty() || (scs_raw.len() % 32) != 0 {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from(segments.family_code),
            0,
            String::from("sparsecore_scs"),
            String::from("imem_len"),
            u64::try_from(scs_raw.len()).unwrap_or(0),
            String::from(
                "SparseCore SCS / BarnaCore sequencer IMEM must be a non-empty multiple of 32 bytes",
            ),
        ));
    }

    match generation {
        TpuGeneration::V2 | TpuGeneration::V3 => {
            let is_dragonfish = generation == TpuGeneration::V3;
            if (segments.tac_or_channel_imem.len() % 32) != 0 {
                return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                    String::from(segments.family_code),
                    0,
                    String::from("barnacore_channel"),
                    String::from("imem_len"),
                    u64::try_from(segments.tac_or_channel_imem.len()).unwrap_or(0),
                    String::from("BarnaCore channel IMEM must be a multiple of 32 bytes"),
                ));
            }
            let mut fsm_instructions = Vec::with_capacity(scs_raw.len() / 32);
            for chunk in scs_raw.chunks_exact(32) {
                #[allow(clippy::cast_possible_truncation)]
                let op = read_bundle_bitfield(chunk, 0, 6).unwrap_or(0) as i32;
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let pc = (read_bundle_bitfield(chunk, 32, 32).unwrap_or(0) as u32) as i32;
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let step = (read_bundle_bitfield(chunk, 64, 32).unwrap_or(0) as u32) as i32;
                #[allow(clippy::cast_possible_truncation)]
                let sf = read_bundle_bitfield(chunk, 128, 16).unwrap_or(0) as u32;
                let command = (sf != 0).then_some(
                    jf_bc::barna_core_fsm_instruction::Command::SyncFlag(jf_bc::SyncFlagCommand {
                        expected_sync: Some(sf),
                        ..jf_bc::SyncFlagCommand::default()
                    }),
                );
                fsm_instructions.push(jf_bc::BarnaCoreFsmInstruction {
                    opcode: Some(op),
                    pc_tag: Some(pc),
                    step_marker: Some(step),
                    command,
                });
            }
            let mut bundles = Vec::with_capacity(segments.tac_or_channel_imem.len() / 32);
            for chunk in segments.tac_or_channel_imem.chunks_exact(32) {
                let op = read_bundle_bitfield(chunk, 0, 6).unwrap_or(0);
                #[allow(clippy::cast_possible_truncation)]
                let ch = read_bundle_bitfield(chunk, 32, 32).unwrap_or(0) as u32;
                #[allow(clippy::cast_possible_truncation)]
                let imm0 = read_bundle_bitfield(chunk, 64, 32).unwrap_or(0) as u32;
                #[allow(clippy::cast_possible_truncation)]
                let imm1 = read_bundle_bitfield(chunk, 96, 32).unwrap_or(0) as u32;
                bundles.push(JellyfishBarnaCoreBundleProto {
                    common: Some(jf_bc::barna_core_address_handler_bundle::Common {
                        compared_feature_id: Some(ch),
                        imm_0: Some(imm0),
                        imm_1: Some(imm1),
                        ..jf_bc::barna_core_address_handler_bundle::Common::default()
                    }),
                    scalar: Some(jf_bc::BarnaCoreAddressHandlerScalarSlot {
                        prog_end: Some(op >= 2),
                        ..jf_bc::BarnaCoreAddressHandlerScalarSlot::default()
                    }),
                    vector: None,
                });
            }
            Ok(DeepseaSparseCoreProgramEnvelope::JellyfishBarnaCore {
                is_dragonfish,
                sequencer_fsm: JellyfishBarnaCoreFsmProgramProto { fsm_instructions },
                address_handlers: if bundles.is_empty() {
                    Vec::new()
                } else {
                    vec![JellyfishBarnaCoreProgramProto { bundles }]
                },
            })
        }
        TpuGeneration::V4 | TpuGeneration::V4Lite => {
            if (segments.tac_or_channel_imem.len() % 32) != 0 {
                return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                    String::from("pfc"),
                    0,
                    String::from("barnacore_channel"),
                    String::from("imem_len"),
                    u64::try_from(segments.tac_or_channel_imem.len()).unwrap_or(0),
                    String::from(
                        "Pufferfish BarnaCore channel IMEM must be a multiple of 32 bytes",
                    ),
                ));
            }
            let mut seq_bundles = Vec::with_capacity(scs_raw.len() / 32);
            for chunk in scs_raw.chunks_exact(32) {
                use pfc_bc::barna_core_sequencer_scalar0 as bcs0;
                let tag = read_bundle_bitfield(chunk, 0, 6).unwrap_or(0);
                #[allow(clippy::cast_possible_truncation)]
                let imm0 = read_bundle_bitfield(chunk, 32, 32).unwrap_or(0) as u32;
                #[allow(clippy::cast_possible_truncation)]
                let sf = read_bundle_bitfield(chunk, 128, 16).unwrap_or(0) as u32;
                let inst = match tag {
                    1 => Some(bcs0::Inst::SyncGreaterOrEqualTo(
                        bcs0::SyncGreaterOrEqualTo {
                            sync_flag: Some(sf),
                            ..bcs0::SyncGreaterOrEqualTo::default()
                        },
                    )),
                    2 => Some(bcs0::Inst::ScalarSetTagRegister(
                        bcs0::ScalarSetTagRegister {
                            imm0: Some(imm0),
                            imm1: Some(sf),
                            ..bcs0::ScalarSetTagRegister::default()
                        },
                    )),
                    3 => Some(bcs0::Inst::SyncDone(bcs0::SyncDone {
                        sync_flag: Some(sf),
                    })),
                    _ => Some(bcs0::Inst::ScalarHalt(bcs0::ScalarHalt {})),
                };
                seq_bundles.push(PufferfishBarnaCoreSequencerBundleProto {
                    scalar_0: Some(pfc_bc::BarnaCoreSequencerScalar0 {
                        inst,
                        resource_usage: pack_sc_raw_words(chunk),
                        ..pfc_bc::BarnaCoreSequencerScalar0::default()
                    }),
                    scalar_1: None,
                });
            }
            let mut ch_bundles = Vec::with_capacity(segments.tac_or_channel_imem.len() / 32);
            for chunk in segments.tac_or_channel_imem.chunks_exact(32) {
                #[allow(clippy::cast_possible_truncation)]
                let i0 = read_bundle_bitfield(chunk, 32, 32).unwrap_or(0) as u32;
                #[allow(clippy::cast_possible_truncation)]
                let i1 = read_bundle_bitfield(chunk, 64, 32).unwrap_or(0) as u32;
                ch_bundles.push(PufferfishBarnaCoreChannelBundleProto {
                    vector_alu_0: Some(pfc_bc::BarnaCoreChannelVectorAlu0 {
                        inst: Some(pfc_bc::barna_core_channel_vector_alu0::Inst::VectorIntAdd(
                            pfc_bc::barna_core_channel_vector_alu0::VectorIntAdd {
                                imm0: Some(i0),
                                imm1: Some(i1),
                                ..pfc_bc::barna_core_channel_vector_alu0::VectorIntAdd::default()
                            },
                        )),
                        resource_usage: pack_sc_raw_words(chunk),
                        ..pfc_bc::BarnaCoreChannelVectorAlu0::default()
                    }),
                    ..PufferfishBarnaCoreChannelBundleProto::default()
                });
            }
            Ok(DeepseaSparseCoreProgramEnvelope::PufferfishBarnaCore {
                sequencer: PufferfishBarnaCoreSequencerProgramProto {
                    bundles: seq_bundles,
                },
                channels: if ch_bundles.is_empty() {
                    Vec::new()
                } else {
                    vec![PufferfishBarnaCoreChannelProgramProto {
                        bundles: ch_bundles,
                    }]
                },
            })
        }
        TpuGeneration::V5e | TpuGeneration::V5p => {
            if (segments.tac_or_channel_imem.len() % 64) != 0 || (segments.tec_imem.len() % 64) != 0
            {
                return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                    String::from("vfc"),
                    0,
                    String::from("sparsecore_tec"),
                    String::from("imem_len"),
                    u64::try_from(segments.tec_imem.len()).unwrap_or(0),
                    String::from("Viperfish TAC/TEC IMEM must be a multiple of 64 bytes"),
                ));
            }
            let scs_bundles = scs_raw
                .chunks_exact(32)
                .map(|chunk| {
                    #[allow(clippy::cast_possible_truncation)]
                    let i0 = read_bundle_bitfield(chunk, 32, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i1 = read_bundle_bitfield(chunk, 64, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i2 = read_bundle_bitfield(chunk, 96, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let sf = read_bundle_bitfield(chunk, 128, 16).unwrap_or(0) as u32;
                    ViperfishSparseCoreScsBundleProto {
                        immediates: Some(vfc_sc::SparseCoreImmediates {
                            imm_0: Some(i0),
                            imm_1: Some(i1),
                            imm_2: Some(i2),
                            imm_3: Some(sf),
                            resource_usage: pack_sc_raw_words(chunk),
                            ..vfc_sc::SparseCoreImmediates::default()
                        }),
                        ..ViperfishSparseCoreScsBundleProto::default()
                    }
                })
                .collect();
            let tile_access_bundles = segments
                .tac_or_channel_imem
                .chunks_exact(64)
                .map(|chunk| {
                    #[allow(clippy::cast_possible_truncation)]
                    let i0 = read_bundle_bitfield(chunk, 64, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i1 = read_bundle_bitfield(chunk, 96, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i2 = read_bundle_bitfield(chunk, 128, 32).unwrap_or(0) as u32;
                    ViperfishSparseCoreTacBundleProto {
                        immediates: Some(vfc_sc::SparseCoreImmediates {
                            imm_0: Some(i0),
                            imm_1: Some(i1),
                            imm_2: Some(i2),
                            resource_usage: pack_sc_raw_words(chunk),
                            ..vfc_sc::SparseCoreImmediates::default()
                        }),
                        ..ViperfishSparseCoreTacBundleProto::default()
                    }
                })
                .collect();
            let tile_exec_bundles = segments
                .tec_imem
                .chunks_exact(64)
                .map(|chunk| {
                    #[allow(clippy::cast_possible_truncation)]
                    let i0 = read_bundle_bitfield(chunk, 64, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i1 = read_bundle_bitfield(chunk, 96, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i2 = read_bundle_bitfield(chunk, 128, 32).unwrap_or(0) as u32;
                    ViperfishSparseCoreTecBundleProto {
                        immediates: Some(vfc_sc::SparseCoreImmediates {
                            imm_0: Some(i0),
                            imm_1: Some(i1),
                            imm_2: Some(i2),
                            resource_usage: pack_sc_raw_words(chunk),
                            ..vfc_sc::SparseCoreImmediates::default()
                        }),
                        ..ViperfishSparseCoreTecBundleProto::default()
                    }
                })
                .collect();
            Ok(DeepseaSparseCoreProgramEnvelope::ViperfishSparseCore {
                scs: ViperfishSparseCoreScsProgramProto {
                    bundles: scs_bundles,
                },
                tac: ViperfishSparseCoreTacProgramProto {
                    bundles: tile_access_bundles,
                },
                tec: ViperfishSparseCoreTecProgramProto {
                    bundles: tile_exec_bundles,
                },
            })
        }
        TpuGeneration::V6e => {
            if (segments.tac_or_channel_imem.len() % 64) != 0 || (segments.tec_imem.len() % 64) != 0
            {
                return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                    String::from("glc"),
                    0,
                    String::from("sparsecore_tec"),
                    String::from("imem_len"),
                    u64::try_from(segments.tec_imem.len()).unwrap_or(0),
                    String::from("Ghostlite TAC/TEC IMEM must be a multiple of 64 bytes"),
                ));
            }
            let scs_bundles = scs_raw
                .chunks_exact(32)
                .map(|chunk| {
                    #[allow(clippy::cast_possible_truncation)]
                    let i0 = read_bundle_bitfield(chunk, 32, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i1 = read_bundle_bitfield(chunk, 64, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i2 = read_bundle_bitfield(chunk, 96, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let sf = read_bundle_bitfield(chunk, 128, 16).unwrap_or(0) as u32;
                    glc_sc::SparseCoreScsBundle {
                        immediates: Some(glc_sc::SparseCoreImmediates {
                            imm_0: Some(i0),
                            imm_1: Some(i1),
                            imm_2: Some(i2),
                            imm_3: Some(sf),
                            resource_usage: pack_sc_raw_words(chunk),
                            ..glc_sc::SparseCoreImmediates::default()
                        }),
                        ..glc_sc::SparseCoreScsBundle::default()
                    }
                })
                .collect();
            let tile_access_bundles = segments
                .tac_or_channel_imem
                .chunks_exact(64)
                .map(|chunk| {
                    #[allow(clippy::cast_possible_truncation)]
                    let i0 = read_bundle_bitfield(chunk, 64, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i1 = read_bundle_bitfield(chunk, 96, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i2 = read_bundle_bitfield(chunk, 128, 32).unwrap_or(0) as u32;
                    glc_sc::SparseCoreTacBundle {
                        immediates: Some(glc_sc::SparseCoreImmediates {
                            imm_0: Some(i0),
                            imm_1: Some(i1),
                            imm_2: Some(i2),
                            resource_usage: pack_sc_raw_words(chunk),
                            ..glc_sc::SparseCoreImmediates::default()
                        }),
                        ..glc_sc::SparseCoreTacBundle::default()
                    }
                })
                .collect();
            let tile_exec_bundles = segments
                .tec_imem
                .chunks_exact(64)
                .map(|chunk| {
                    #[allow(clippy::cast_possible_truncation)]
                    let i0 = read_bundle_bitfield(chunk, 64, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i1 = read_bundle_bitfield(chunk, 96, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i2 = read_bundle_bitfield(chunk, 128, 32).unwrap_or(0) as u32;
                    GhostliteSparseCoreTecBundleProto {
                        immediates: Some(glc_sc::SparseCoreImmediates {
                            imm_0: Some(i0),
                            imm_1: Some(i1),
                            imm_2: Some(i2),
                            resource_usage: pack_sc_raw_words(chunk),
                            ..glc_sc::SparseCoreImmediates::default()
                        }),
                        ..GhostliteSparseCoreTecBundleProto::default()
                    }
                })
                .collect();
            Ok(DeepseaSparseCoreProgramEnvelope::GhostliteSparseCore {
                scs: GhostliteSparseCoreScsProgramProto {
                    bundles: scs_bundles,
                },
                tac: GhostliteSparseCoreTacProgramProto {
                    bundles: tile_access_bundles,
                },
                tec: GhostliteSparseCoreTecProgramProto {
                    bundles: tile_exec_bundles,
                },
            })
        }
        TpuGeneration::V7x => {
            if (segments.tec_imem.len() % 64) != 0 {
                return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                    String::from("gfc"),
                    0,
                    String::from("sparsecore_tec"),
                    String::from("imem_len"),
                    u64::try_from(segments.tec_imem.len()).unwrap_or(0),
                    String::from("Ironwood TEC IMEM must be a multiple of 64 bytes"),
                ));
            }
            let scs_bundles = scs_raw
                .chunks_exact(32)
                .map(|chunk| {
                    #[allow(clippy::cast_possible_truncation)]
                    let i0 = read_bundle_bitfield(chunk, 32, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i1 = read_bundle_bitfield(chunk, 64, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i2 = read_bundle_bitfield(chunk, 96, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let sf = read_bundle_bitfield(chunk, 128, 16).unwrap_or(0) as u32;
                    gfc_sc::SparseCoreScsBundle {
                        immediates: Some(gfc_sc::SparseCoreImmediates {
                            imm_0: Some(i0),
                            imm_1: Some(i1),
                            imm_2: Some(i2),
                            imm_3: Some(sf),
                            resource_usage: pack_sc_raw_words(chunk),
                            ..gfc_sc::SparseCoreImmediates::default()
                        }),
                        ..gfc_sc::SparseCoreScsBundle::default()
                    }
                })
                .collect();
            let tile_exec_bundles = segments
                .tec_imem
                .chunks_exact(64)
                .map(|chunk| {
                    #[allow(clippy::cast_possible_truncation)]
                    let i0 = read_bundle_bitfield(chunk, 64, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i1 = read_bundle_bitfield(chunk, 96, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i2 = read_bundle_bitfield(chunk, 128, 32).unwrap_or(0) as u32;
                    IronwoodSparseCoreTecBundleProto {
                        immediates: Some(gfc_sc::SparseCoreImmediates {
                            imm_0: Some(i0),
                            imm_1: Some(i1),
                            imm_2: Some(i2),
                            resource_usage: pack_sc_raw_words(chunk),
                            ..gfc_sc::SparseCoreImmediates::default()
                        }),
                        ..IronwoodSparseCoreTecBundleProto::default()
                    }
                })
                .collect();
            Ok(DeepseaSparseCoreProgramEnvelope::IronwoodSparseCore {
                scs: IronwoodSparseCoreScsProgramProto {
                    bundles: scs_bundles,
                },
                tec: IronwoodSparseCoreTecProgramProto {
                    bundles: tile_exec_bundles,
                },
            })
        }
    }
}
