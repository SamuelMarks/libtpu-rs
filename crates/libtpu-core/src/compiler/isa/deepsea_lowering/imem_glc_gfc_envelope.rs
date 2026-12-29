//! Stage-2 `IMEM` binary encoders/decoders for `Ghostlite`, `Ironwood`, and `DeepseaProgramEnvelope`.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Encodes an `asic_sw.deepsea.gxc.glc.isa.TensorCoreProgram` (`glc`, Trillium `v6e`) into `64`-byte `0x53`-framed machine words.
///
/// # Arguments
///
/// * `program` - Source [`GhostliteTensorCoreProgramProto`].
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `program.bundles` is empty.
pub fn encode_ghostlite_program_to_imem(
    program: &GhostliteTensorCoreProgramProto,
) -> LibTpuResult<Vec<u8>> {
    if program.bundles.is_empty() {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from("glc"),
            0,
            String::from("tensorcore"),
            String::from("bundles"),
            0,
            String::from("Cannot encode empty Ghostlite TensorCoreProgram"),
        ));
    }
    let mut out = Vec::with_capacity(program.bundles.len() * 64);
    for pb in &program.bundles {
        let mut raw64 = [0_u8; 64];
        let restored = pb
            .immediates
            .as_ref()
            .is_some_and(|im| unpack_raw_words_map(&im.resource_usage, &mut raw64));
        if !restored {
            let (is_dma, s0_tag) = match &pb.scalar_instruction {
                Some(glc_pb::tensor_core_bundle::ScalarInstruction::Dma(_)) => (1_u64, 0_u64),
                Some(glc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(sub)) => {
                    use glc_pb::tensor_core_scalar_alu::Inst;
                    let t = match sub.scalar_alu_0.as_ref().and_then(|s| s.inst.as_ref()) {
                        Some(Inst::Halt(_)) => 10,
                        Some(Inst::MoveY(_)) => 2,
                        Some(Inst::BranchRelative(_)) => 3,
                        Some(Inst::Delay(_)) => 5,
                        Some(Inst::IntegerAdd(_)) => 1,
                        _ => 4,
                    };
                    (0, t)
                }
                None => (0, 0),
            };
            let _ = write_bundle_bitfield(&mut raw64, 285, 6, is_dma);
            let _ = write_bundle_bitfield(&mut raw64, 485, 6, s0_tag);
            if let Some(im) = &pb.immediates {
                let _ =
                    write_bundle_bitfield(&mut raw64, 332, 32, u64::from(im.imm_0.unwrap_or(0)));
                let _ =
                    write_bundle_bitfield(&mut raw64, 364, 32, u64::from(im.imm_1.unwrap_or(0)));
                let _ =
                    write_bundle_bitfield(&mut raw64, 396, 32, u64::from(im.imm_2.unwrap_or(0)));
                let _ = write_bundle_bitfield(
                    &mut raw64,
                    428,
                    16,
                    u64::from(im.imm_3.unwrap_or(0) & 0xFFFF),
                );
            }
            let (k, d) = match pb
                .vector_result_0
                .as_ref()
                .and_then(|vr0| vr0.inst.as_ref())
            {
                Some(glc_pb::tensor_core_vector_result::Inst::PopMxuResult(m)) => {
                    (1_u64, m.dest.unwrap_or(0))
                }
                Some(glc_pb::tensor_core_vector_result::Inst::TransposeResult(t)) => {
                    (2, t.dest.unwrap_or(0))
                }
                _ => (0, 0),
            };
            let _ = write_bundle_bitfield(&mut raw64, 14, 6, u64::from(d & 63));
            let _ = write_bundle_bitfield(&mut raw64, 20, 3, k);
            if pb.vector_load_0.is_some() {
                let _ = write_bundle_bitfield(&mut raw64, 126, 3, 1);
            }
            if pb.vector_store.is_some() {
                let _ = write_bundle_bitfield(&mut raw64, 151, 3, 1);
            }
            if pb.vector_misc.is_some() {
                let _ = write_bundle_bitfield(&mut raw64, 70, 4, 1);
            }
            raw64[63] = 0x53;
        }
        out.extend_from_slice(&raw64);
    }
    Ok(out)
}

/// Decodes `64`-byte `0x5x`-framed `Ghostlite` (`glc`, Trillium `v6e`) `IMEM` words into an
/// `asic_sw.deepsea.gxc.glc.isa.TensorCoreProgram`.
///
/// # Arguments
///
/// * `imem` - Raw `64`-byte-aligned `Ghostlite` `IMEM` slice.
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `imem` is empty, misaligned, or fails `0x5x` framing.
#[allow(clippy::too_many_lines)]
pub fn decode_imem_to_ghostlite_program(
    imem: &[u8],
) -> LibTpuResult<GhostliteTensorCoreProgramProto> {
    if imem.is_empty() || (imem.len() % 64) != 0 {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from("glc"),
            0,
            String::from("tensorcore"),
            String::from("imem_len"),
            u64::try_from(imem.len()).unwrap_or(0),
            String::from("Ghostlite TensorCore IMEM must be a non-empty multiple of 64 bytes"),
        ));
    }
    let mut bundles = Vec::with_capacity(imem.len() / 64);
    for (b_idx, chunk) in imem.chunks_exact(64).enumerate() {
        let tag = chunk.get(63).copied().unwrap_or(0);
        if (tag & 0xF0) != 0x50 {
            return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                String::from("glc"),
                u64::try_from(b_idx).unwrap_or(0),
                String::from("tensorcore"),
                String::from("byte63_tag"),
                u64::from(tag),
                format!("Expected Ghostlite 0x5x framing nibble at byte 63, got {tag:#04x}"),
            ));
        }
        let is_dma = read_bundle_bitfield(chunk, 285, 6).unwrap_or(0) != 0;
        let s0_tag = read_bundle_bitfield(chunk, 485, 6).unwrap_or(0);
        #[allow(clippy::cast_possible_truncation)]
        let imm0 = read_bundle_bitfield(chunk, 332, 32).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let imm1 = read_bundle_bitfield(chunk, 364, 32).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let imm2 = read_bundle_bitfield(chunk, 396, 32).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let imm3 = read_bundle_bitfield(chunk, 428, 16).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let vres_dst = read_bundle_bitfield(chunk, 14, 6).unwrap_or(0) as u32;
        let vres_kind = read_bundle_bitfield(chunk, 20, 3).unwrap_or(0);
        let vld_tag = read_bundle_bitfield(chunk, 126, 3).unwrap_or(0);
        let vst_tag = read_bundle_bitfield(chunk, 151, 3).unwrap_or(0);
        let vmisc_tag = read_bundle_bitfield(chunk, 70, 4).unwrap_or(0);

        let scalar_instruction = if is_dma {
            Some(glc_pb::tensor_core_bundle::ScalarInstruction::Dma(
                glc_pb::TensorCoreDma {
                    inst: Some(glc_pb::tensor_core_dma::Inst::SimpleDma(
                        glc_pb::tensor_core_dma::SimpleDma::default(),
                    )),
                    ..glc_pb::TensorCoreDma::default()
                },
            ))
        } else if s0_tag != 0 {
            use glc_pb::tensor_core_scalar_alu as sa;
            let inst = match s0_tag {
                10 => sa::Inst::Halt(sa::Empty {}),
                2 => sa::Inst::MoveY(sa::DestY::default()),
                3 => sa::Inst::BranchRelative(sa::Empty {}),
                5 => sa::Inst::Delay(sa::DelayCount {
                    delay_count: Some(imm0.max(1)),
                }),
                _ => sa::Inst::IntegerAdd(sa::DestYx::default()),
            };
            Some(glc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(
                glc_pb::ScalarSubBundle {
                    scalar_alu_0: Some(glc_pb::TensorCoreScalarAlu {
                        inst: Some(inst),
                        ..glc_pb::TensorCoreScalarAlu::default()
                    }),
                    scalar_alu_1: None,
                },
            ))
        } else {
            None
        };

        let (vector_extended_0, vector_result_0) = if vres_kind == 1 {
            (
                Some(glc_pb::TensorCoreVectorExtended {
                    inst: Some(
                        glc_pb::tensor_core_vector_extended::Inst::MatrixMultiplyBf16(
                            glc_pb::tensor_core_vector_extended::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default(),
                        ),
                    ),
                    ..glc_pb::TensorCoreVectorExtended::default()
                }),
                Some(glc_pb::TensorCoreVectorResult {
                    inst: Some(glc_pb::tensor_core_vector_result::Inst::PopMxuResult(
                        glc_pb::tensor_core_vector_result::PopMxuResult {
                            unit: Some(0),
                            dest: Some(vres_dst),
                        },
                    )),
                    ..glc_pb::TensorCoreVectorResult::default()
                }),
            )
        } else if vres_kind == 2 {
            (
                Some(glc_pb::TensorCoreVectorExtended {
                    inst: Some(
                        glc_pb::tensor_core_vector_extended::Inst::TransposeStartEnd(
                            glc_pb::tensor_core_vector_extended::VexSourceXluUnitMatrixWidthVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default(),
                        ),
                    ),
                    ..glc_pb::TensorCoreVectorExtended::default()
                }),
                Some(glc_pb::TensorCoreVectorResult {
                    inst: Some(glc_pb::tensor_core_vector_result::Inst::TransposeResult(
                        glc_pb::tensor_core_vector_result::TransposeResult {
                            unit: Some(0),
                            dest: Some(vres_dst),
                        },
                    )),
                    ..glc_pb::TensorCoreVectorResult::default()
                }),
            )
        } else {
            (None, None)
        };

        bundles.push(GhostliteTensorCoreBundleProto {
            scalar_instruction,
            immediates: Some(glc_pb::TensorCoreImmediates {
                imm_0: Some(imm0),
                imm_1: Some(imm1),
                imm_2: Some(imm2),
                imm_3: Some(imm3),
                resource_usage: pack_raw_words_map(chunk),
                ..glc_pb::TensorCoreImmediates::default()
            }),
            vector_alu_0: (imm1 != 0).then(|| glc_pb::TensorCoreVectorAlu {
                inst: Some(glc_pb::tensor_core_vector_alu::Inst::VectorF32Add(
                    glc_pb::tensor_core_vector_alu::DestXySrcYVreg {
                        dest: Some(imm2),
                        ..glc_pb::tensor_core_vector_alu::DestXySrcYVreg::default()
                    },
                )),
                ..glc_pb::TensorCoreVectorAlu::default()
            }),
            vector_load_0: (vld_tag != 0).then(glc_pb::TensorCoreVectorLoad::default),
            vector_store: (vst_tag != 0).then(glc_pb::TensorCoreVectorStore::default),
            vector_misc: (vmisc_tag != 0).then(glc_pb::TensorCoreVectorMisc::default),
            vector_extended_0,
            vector_result_0,
            ..GhostliteTensorCoreBundleProto::default()
        });
    }
    Ok(GhostliteTensorCoreProgramProto { bundles })
}

/// Encodes an `asic_sw.deepsea.gxc.gfc.isa.TensorCoreProgram` (`gfc`, Ironwood `v7x`) into `64`-byte `0x50`-framed machine words.
///
/// # Arguments
///
/// * `program` - Source [`IronwoodTensorCoreProgramProto`].
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `program.bundles` is empty.
#[allow(clippy::too_many_lines)]
pub fn encode_ironwood_program_to_imem(
    program: &IronwoodTensorCoreProgramProto,
) -> LibTpuResult<Vec<u8>> {
    if program.bundles.is_empty() {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from("gfc"),
            0,
            String::from("tensorcore"),
            String::from("bundles"),
            0,
            String::from("Cannot encode empty Ironwood TensorCoreProgram"),
        ));
    }
    let mut out = Vec::with_capacity(program.bundles.len() * 64);
    for pb in &program.bundles {
        let mut raw64 = [0_u8; 64];
        let restored = pb
            .immediates
            .as_ref()
            .is_some_and(|im| unpack_raw_words_map(&im.resource_usage, &mut raw64));
        if !restored {
            let (is_dma, s0_tag) = match &pb.scalar_instruction {
                Some(gfc_pb::tensor_core_bundle::ScalarInstruction::Dma(_)) => (1_u64, 0_u64),
                Some(gfc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(sub)) => {
                    use gfc_pb::tensor_core_scalar_alu::Inst;
                    let t = match sub.scalar_alu_0.as_ref().and_then(|s| s.inst.as_ref()) {
                        Some(Inst::Halt(_)) => 10,
                        Some(Inst::MoveY(_)) => 2,
                        Some(Inst::BranchRelative(_)) => 3,
                        Some(Inst::Delay(_)) => 5,
                        Some(Inst::IntegerAdd(_)) => 1,
                        _ => 4,
                    };
                    (0, t)
                }
                None => (0, 0),
            };
            let _ = write_bundle_bitfield(&mut raw64, 308, 5, is_dma);
            let _ = write_bundle_bitfield(&mut raw64, 483, 6, s0_tag);
            if let Some(pr) = &pb.predicates {
                #[allow(clippy::cast_sign_loss)]
                let p0 = (pr.pred_0.unwrap_or(14) as u64) & 0x0F;
                let _ = write_bundle_bitfield(&mut raw64, 501, 4, p0);
            }
            if let Some(im) = &pb.immediates {
                let _ =
                    write_bundle_bitfield(&mut raw64, 340, 32, u64::from(im.imm_0.unwrap_or(0)));
                let _ =
                    write_bundle_bitfield(&mut raw64, 372, 32, u64::from(im.imm_1.unwrap_or(0)));
                let _ = write_bundle_bitfield(
                    &mut raw64,
                    404,
                    16,
                    u64::from(im.imm_2.unwrap_or(0) & 0xFFFF),
                );
                let _ = write_bundle_bitfield(
                    &mut raw64,
                    420,
                    12,
                    u64::from(im.imm_3.unwrap_or(0) & 0xFFF),
                );
            }
            let (k, d) = match pb
                .vector_result_0
                .as_ref()
                .and_then(|vr0| vr0.inst.as_ref())
            {
                Some(gfc_pb::tensor_core_vector_result::Inst::PopMxuResult(m)) => {
                    (1_u64, m.dest.unwrap_or(0))
                }
                Some(gfc_pb::tensor_core_vector_result::Inst::TransposeResult(t)) => {
                    (2, t.dest.unwrap_or(0))
                }
                _ => (0, 0),
            };
            let _ = write_bundle_bitfield(&mut raw64, 11, 6, u64::from(d & 63));
            let _ = write_bundle_bitfield(&mut raw64, 17, 3, k);
            if pb.vector_load_0.is_some() {
                let _ = write_bundle_bitfield(&mut raw64, 127, 2, 1);
            }
            if pb.vector_store.is_some() {
                let _ = write_bundle_bitfield(&mut raw64, 143, 4, 1);
            }
            if pb.vector_misc.is_some() {
                let _ = write_bundle_bitfield(&mut raw64, 76, 5, 1);
            }
            raw64[63] = 0x50;
        }
        out.extend_from_slice(&raw64);
    }
    Ok(out)
}

/// Decodes `64`-byte `0x5x`-framed `Ghostfish` / Ironwood (`gfc`, `v7x`) `IMEM` words into an
/// `asic_sw.deepsea.gxc.gfc.isa.TensorCoreProgram`.
///
/// # Arguments
///
/// * `imem` - Raw `64`-byte-aligned `Ironwood` `IMEM` slice.
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `imem` is empty, misaligned, or fails `0x5x` framing.
#[allow(clippy::too_many_lines)]
pub fn decode_imem_to_ironwood_program(
    imem: &[u8],
) -> LibTpuResult<IronwoodTensorCoreProgramProto> {
    if imem.is_empty() || (imem.len() % 64) != 0 {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from("gfc"),
            0,
            String::from("tensorcore"),
            String::from("imem_len"),
            u64::try_from(imem.len()).unwrap_or(0),
            String::from("Ironwood TensorCore IMEM must be a non-empty multiple of 64 bytes"),
        ));
    }
    let mut bundles = Vec::with_capacity(imem.len() / 64);
    for (b_idx, chunk) in imem.chunks_exact(64).enumerate() {
        let tag = chunk.get(63).copied().unwrap_or(0);
        if (tag & 0xF0) != 0x50 {
            return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                String::from("gfc"),
                u64::try_from(b_idx).unwrap_or(0),
                String::from("tensorcore"),
                String::from("byte63_tag"),
                u64::from(tag),
                format!("Expected Ironwood 0x5x framing nibble at byte 63, got {tag:#04x}"),
            ));
        }
        let is_dma = read_bundle_bitfield(chunk, 308, 5).unwrap_or(0) != 0;
        let s0_tag = read_bundle_bitfield(chunk, 483, 6).unwrap_or(0);
        #[allow(clippy::cast_possible_truncation)]
        let pred0 = read_bundle_bitfield(chunk, 501, 4).unwrap_or(0) as i32;
        #[allow(clippy::cast_possible_truncation)]
        let imm0 = read_bundle_bitfield(chunk, 340, 32).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let imm1 = read_bundle_bitfield(chunk, 372, 32).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let imm2 = read_bundle_bitfield(chunk, 404, 16).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let imm3 = read_bundle_bitfield(chunk, 420, 12).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let vres_dst = read_bundle_bitfield(chunk, 11, 6).unwrap_or(0) as u32;
        let vres_kind = read_bundle_bitfield(chunk, 17, 3).unwrap_or(0);
        let vld_tag = read_bundle_bitfield(chunk, 127, 2).unwrap_or(0);
        let vst_tag = read_bundle_bitfield(chunk, 143, 4).unwrap_or(0);
        let vmisc_tag = read_bundle_bitfield(chunk, 76, 5).unwrap_or(0);

        let scalar_instruction = if is_dma {
            Some(gfc_pb::tensor_core_bundle::ScalarInstruction::Dma(
                gfc_pb::TensorCoreDma {
                    inst: Some(gfc_pb::tensor_core_dma::Inst::SimpleDma(
                        gfc_pb::tensor_core_dma::SimpleDma::default(),
                    )),
                    ..gfc_pb::TensorCoreDma::default()
                },
            ))
        } else if s0_tag != 0 {
            use gfc_pb::tensor_core_scalar_alu as sa;
            let inst = match s0_tag {
                10 => sa::Inst::Halt(sa::Empty {}),
                2 => sa::Inst::MoveY(sa::DestY::default()),
                3 => sa::Inst::BranchRelative(sa::DelaySlots {
                    delay_slots: Some(3),
                }),
                5 => sa::Inst::Delay(sa::DelayCount {
                    delay_count: Some(imm0.max(1)),
                }),
                _ => sa::Inst::IntegerAdd(sa::DestYx::default()),
            };
            Some(gfc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(
                gfc_pb::ScalarSubBundle {
                    scalar_alu_0: Some(gfc_pb::TensorCoreScalarAlu {
                        inst: Some(inst),
                        ..gfc_pb::TensorCoreScalarAlu::default()
                    }),
                    scalar_alu_1: None,
                },
            ))
        } else {
            None
        };

        let (vector_extended_0, vector_result_0) = if vres_kind == 1 {
            (
                Some(gfc_pb::TensorCoreVectorExtended {
                    inst: Some(
                        gfc_pb::tensor_core_vector_extended::Inst::MatrixMultiplyE4m3(
                            gfc_pb::tensor_core_vector_extended::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVregMrbDest::default(),
                        ),
                    ),
                    ..gfc_pb::TensorCoreVectorExtended::default()
                }),
                Some(gfc_pb::TensorCoreVectorResult {
                    inst: Some(gfc_pb::tensor_core_vector_result::Inst::PopMxuResult(
                        gfc_pb::tensor_core_vector_result::PopMxuResult {
                            unit: Some(0),
                            mrb_address: Some(0),
                            dest: Some(vres_dst),
                        },
                    )),
                    ..gfc_pb::TensorCoreVectorResult::default()
                }),
            )
        } else if vres_kind == 2 {
            (
                Some(gfc_pb::TensorCoreVectorExtended {
                    inst: Some(
                        gfc_pb::tensor_core_vector_extended::Inst::TransposeStartEnd(
                            gfc_pb::tensor_core_vector_extended::VexSourceXluUnitMatrixWidthVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default(),
                        ),
                    ),
                    ..gfc_pb::TensorCoreVectorExtended::default()
                }),
                Some(gfc_pb::TensorCoreVectorResult {
                    inst: Some(gfc_pb::tensor_core_vector_result::Inst::TransposeResult(
                        gfc_pb::tensor_core_vector_result::TransposeResult {
                            unit: Some(1),
                            dest: Some(vres_dst),
                        },
                    )),
                    ..gfc_pb::TensorCoreVectorResult::default()
                }),
            )
        } else {
            (None, None)
        };

        bundles.push(IronwoodTensorCoreBundleProto {
            scalar_instruction,
            predicates: Some(gfc_pb::TensorCorePredicates {
                pred_0: Some(pred0),
                ..gfc_pb::TensorCorePredicates::default()
            }),
            immediates: Some(gfc_pb::TensorCoreImmediates {
                imm_0: Some(imm0),
                imm_1: Some(imm1),
                imm_2: Some(imm2),
                imm_3: Some(imm3),
                resource_usage: pack_raw_words_map(chunk),
                ..gfc_pb::TensorCoreImmediates::default()
            }),
            vector_alu_0: (imm1 != 0).then(|| gfc_pb::TensorCoreVectorAlu {
                inst: Some(gfc_pb::tensor_core_vector_alu::Inst::VectorF32Add(
                    gfc_pb::tensor_core_vector_alu::DestXySrcYVreg {
                        dest: Some(imm2),
                        ..gfc_pb::tensor_core_vector_alu::DestXySrcYVreg::default()
                    },
                )),
                ..gfc_pb::TensorCoreVectorAlu::default()
            }),
            vector_load_0: (vld_tag != 0).then(gfc_pb::TensorCoreVectorLoad::default),
            vector_store: (vst_tag != 0).then(gfc_pb::TensorCoreVectorStore::default),
            vector_misc: (vmisc_tag != 0).then(gfc_pb::TensorCoreVectorMisc::default),
            vector_extended_0,
            vector_result_0,
            ..IronwoodTensorCoreBundleProto::default()
        });
    }
    Ok(IronwoodTensorCoreProgramProto { bundles })
}

/// Encodes any [`DeepseaProgramEnvelope`] into its generation-authentic hardware `IMEM` byte stream.
///
/// # Arguments
///
/// * `program` - Source [`DeepseaProgramEnvelope`].
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if the underlying program is empty.
pub fn encode_deepsea_program_to_imem(program: &DeepseaProgramEnvelope) -> LibTpuResult<Vec<u8>> {
    match program {
        DeepseaProgramEnvelope::Jellyfish(p) => encode_jellyfish_program_to_imem(p, false),
        DeepseaProgramEnvelope::Dragonfish(p) => encode_jellyfish_program_to_imem(p, true),
        DeepseaProgramEnvelope::Pufferfish(p) => encode_pufferfish_program_to_imem(p),
        DeepseaProgramEnvelope::Viperfish(p) => encode_viperfish_program_to_imem(p),
        DeepseaProgramEnvelope::Ghostlite(p) => encode_ghostlite_program_to_imem(p),
        DeepseaProgramEnvelope::Ghostfish(p) => encode_ironwood_program_to_imem(p),
    }
}

/// Decodes raw hardware `IMEM` bytes for `family` into a [`DeepseaProgramEnvelope`].
///
/// # Arguments
///
/// * `family` - Target [`DeepseaIsaFamily`].
/// * `imem` - Raw hardware `IMEM` byte stream.
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `imem` fails framing or alignment checks.
pub fn decode_imem_to_deepsea_program(
    family: DeepseaIsaFamily,
    imem: &[u8],
) -> LibTpuResult<DeepseaProgramEnvelope> {
    match family {
        DeepseaIsaFamily::Jellyfish => {
            decode_imem_to_jellyfish_program(imem, false).map(DeepseaProgramEnvelope::Jellyfish)
        }
        DeepseaIsaFamily::Dragonfish => {
            decode_imem_to_jellyfish_program(imem, true).map(DeepseaProgramEnvelope::Dragonfish)
        }
        DeepseaIsaFamily::Pufferfish => {
            decode_imem_to_pufferfish_program(imem).map(DeepseaProgramEnvelope::Pufferfish)
        }
        DeepseaIsaFamily::Viperfish => {
            decode_imem_to_viperfish_program(imem).map(DeepseaProgramEnvelope::Viperfish)
        }
        DeepseaIsaFamily::Ghostlite => {
            decode_imem_to_ghostlite_program(imem).map(DeepseaProgramEnvelope::Ghostlite)
        }
        DeepseaIsaFamily::Ghostfish => {
            decode_imem_to_ironwood_program(imem).map(DeepseaProgramEnvelope::Ghostfish)
        }
    }
}
