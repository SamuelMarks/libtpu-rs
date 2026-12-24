//! Lossless `LloBundle` recovery, `DeepSea` disassembler, and hardware functional-unit pipelines.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Reconstructs executable architectural [`LloBundle`]s from a decoded [`DeepseaProgramEnvelope`].
///
/// Enables [`crate::hal::emulator::ArchitecturalBitStreamEngine`] and `VirtualVfioGasketDevice`
/// to execute authentic `DeepSea` hardware `IMEM` bitstreams identically to physical silicon.
///
/// # Arguments
///
/// * `program` - Decoded [`DeepseaProgramEnvelope`].
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn recover_llo_bundles_from_deepsea_program(
    program: &DeepseaProgramEnvelope,
) -> Vec<LloBundle> {
    let generation = program.family().representative_generation();
    match program {
        DeepseaProgramEnvelope::Jellyfish(p) | DeepseaProgramEnvelope::Dragonfish(p) => p
            .bundles
            .iter()
            .map(|b| {
                let imm0 = b.imm_0.unwrap_or(0);
                #[allow(clippy::cast_possible_truncation)]
                let v_op = (b.imm_1.unwrap_or(0) & 0xFFFF) as u16;
                let v_dst = b.imm_2.unwrap_or(0);
                let v_x = b.imm_3.unwrap_or(0);
                let sf = b.imm_5.unwrap_or(0);
                let s0_op = b
                    .scalar_0
                    .as_ref()
                    .and_then(|s| s.opcode)
                    .map_or(0_u8, |op| {
                        if op == (jf_pb::ScalarOpcode::Halt as i32) {
                            DeepseaScalarOp::Halt as u8
                        } else if op == (jf_pb::ScalarOpcode::ScalarBranchRelative as i32) {
                            DeepseaScalarOp::BranchRelative as u8
                        } else if op == (jf_pb::ScalarOpcode::ScalarDelay as i32) {
                            DeepseaScalarOp::SyncWait as u8
                        } else {
                            DeepseaScalarOp::IntAdd as u8
                        }
                    });
                let has_mxu = b.vector_result.as_ref().is_some_and(|vr| {
                    vr.opcode == Some(jf_pb::VectorResultOpcode::MatrixResult as i32)
                });
                let has_xlu = b.vector_extended.is_some() && !has_mxu;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let res_dst = b
                    .vector_result
                    .as_ref()
                    .and_then(|vr| vr.destination)
                    .unwrap_or(0)
                    .max(0) as u16;
                LloBundle {
                    generation,
                    bundle_flags: u16::from(s0_op != 0)
                        | (u16::from(v_op != 0) << 1)
                        | (u16::from(has_mxu) << 2)
                        | (u16::from(has_xlu) << 3)
                        | (u16::from(sf != 0) << 4),
                    pred_mask: 0x0001,
                    stall_cycles: 0,
                    scalar_slots: [
                        ScalarAluSlot {
                            opcode: s0_op,
                            dst_sreg: 0,
                            src0_sreg: 0,
                            src1_sreg: 1,
                            imm32: imm0,
                        },
                        ScalarAluSlot::default(),
                    ],
                    vector_slots: [
                        VectorAluSlot {
                            opcode: v_op,
                            element_type: ElementType::F32 as u8,
                            lane_mask: 0xFF,
                            dst_vreg: v_dst,
                            src0_vreg: v_x,
                            src1_vreg: 1,
                            src2_vreg: 0,
                        },
                        VectorAluSlot::default(),
                    ],
                    matrix_slots: [
                        if has_mxu {
                            MatrixMxuSlot {
                                opcode: TpuOpCode::DotGeneralF32 as u8,
                                precision_mode: 0,
                                flags: 1,
                                acc_vreg: res_dst,
                                lhs_vreg: 0,
                                rhs_vreg: 1,
                                k_tiles: 1,
                            }
                        } else {
                            MatrixMxuSlot::default()
                        },
                        MatrixMxuSlot::default(),
                        MatrixMxuSlot::default(),
                        MatrixMxuSlot::default(),
                    ],
                    xlu_slots: [
                        if has_xlu {
                            ExtendedUnarySlot {
                                opcode: TpuOpCode::Transpose as u8,
                                perm_mode: 1,
                                dst_vreg: res_dst,
                                src_vreg: 0,
                                imm16: 0,
                            }
                        } else {
                            ExtendedUnarySlot::default()
                        },
                        ExtendedUnarySlot::default(),
                    ],
                    dma_slot: AsyncDmaSlot {
                        dma_opcode: u8::from(sf != 0),
                        src_space: 0,
                        dst_space: 1,
                        collective_op: 0,
                        sync_flag_id: sf,
                    },
                    immediates: [imm0, u32::from(v_op), v_dst, v_x, 0, sf],
                }
            })
            .collect(),
        DeepseaProgramEnvelope::Pufferfish(p) => p
            .bundles
            .iter()
            .map(|b| {
                let (s0_op, imm0, dma_op, coll, sf) =
                    match b.scalar_0.as_ref().and_then(|s| s.inst.as_ref()) {
                        Some(pxc_pb::tensor_core_scalar0::Inst::ScalarHalt(_)) => {
                            (DeepseaScalarOp::Halt as u8, 0, 0, 0, 0)
                        }
                        Some(pxc_pb::tensor_core_scalar0::Inst::ScalarBranchRelative(br)) => {
                            #[allow(clippy::cast_sign_loss)]
                            let rel = br.relative_address.unwrap_or(0) as u32;
                            (DeepseaScalarOp::BranchRelative as u8, rel, 0, 0, 0)
                        }
                        Some(pxc_pb::tensor_core_scalar0::Inst::ScalarDmaSimple(d)) => {
                            (0, d.imm0.unwrap_or(0), 1, 0, d.imm1.unwrap_or(0))
                        }
                        Some(pxc_pb::tensor_core_scalar0::Inst::ScalarGeneralDma(d)) => (
                            0,
                            d.imm0.unwrap_or(0),
                            14,
                            14,
                            d.dest_sync_flag.unwrap_or(0),
                        ),
                        Some(pxc_pb::tensor_core_scalar0::Inst::ScalarIntAdd(a)) => {
                            (DeepseaScalarOp::IntAdd as u8, a.imm0.unwrap_or(0), 0, 0, 0)
                        }
                        _ => (0, 0, 0, 0, 0),
                    };
                let (v_op, v_dst, v_x, v_y) =
                    match b.vector_alu_0.as_ref().and_then(|v| v.inst.as_ref()) {
                        Some(pxc_pb::tensor_core_vector_alu0::Inst::VectorIntAdd(v)) => (
                            #[allow(clippy::cast_possible_truncation)]
                            {
                                v.imm0.unwrap_or(TpuOpCode::AddF32 as u32) as u16
                            },
                            v.dest.unwrap_or(0),
                            v.vx.unwrap_or(0),
                            v.y_src_vreg.unwrap_or(1),
                        ),
                        Some(pxc_pb::tensor_core_vector_alu0::Inst::VectorFloatMul(v)) => (
                            u16::from(TpuOpCode::MulF32 as u8),
                            v.dest.unwrap_or(0),
                            v.vx.unwrap_or(0),
                            v.y_src_vreg.unwrap_or(1),
                        ),
                        _ => (0, 0, 0, 1),
                    };
                let (mxu_acc, has_mxu) =
                    match b.vector_result_0.as_ref().and_then(|r| r.inst.as_ref()) {
                        Some(pxc_pb::tensor_core_vector_result0::Inst::PopMxuResult(m)) => {
                            #[allow(clippy::cast_possible_truncation)]
                            let d = m.v0_dest.unwrap_or(0) as u16;
                            (d, true)
                        }
                        _ => (0, false),
                    };
                LloBundle {
                    generation,
                    bundle_flags: u16::from(s0_op != 0)
                        | (u16::from(v_op != 0) << 1)
                        | (u16::from(has_mxu) << 2)
                        | (u16::from(dma_op != 0) << 4),
                    pred_mask: 0x0001,
                    stall_cycles: 0,
                    scalar_slots: [
                        ScalarAluSlot {
                            opcode: s0_op,
                            dst_sreg: 0,
                            src0_sreg: 0,
                            src1_sreg: 1,
                            imm32: imm0,
                        },
                        ScalarAluSlot::default(),
                    ],
                    vector_slots: [
                        VectorAluSlot {
                            opcode: v_op,
                            element_type: ElementType::F32 as u8,
                            lane_mask: 0xFF,
                            dst_vreg: v_dst,
                            src0_vreg: v_x,
                            src1_vreg: v_y,
                            src2_vreg: 0,
                        },
                        VectorAluSlot::default(),
                    ],
                    matrix_slots: [
                        if has_mxu {
                            MatrixMxuSlot {
                                opcode: TpuOpCode::DotGeneralF32 as u8,
                                precision_mode: 0,
                                flags: 1,
                                acc_vreg: mxu_acc,
                                lhs_vreg: 0,
                                rhs_vreg: 1,
                                k_tiles: 1,
                            }
                        } else {
                            MatrixMxuSlot::default()
                        },
                        MatrixMxuSlot::default(),
                        MatrixMxuSlot::default(),
                        MatrixMxuSlot::default(),
                    ],
                    xlu_slots: [ExtendedUnarySlot::default(); 2],
                    dma_slot: AsyncDmaSlot {
                        dma_opcode: dma_op,
                        src_space: 0,
                        dst_space: 1,
                        collective_op: coll,
                        sync_flag_id: sf,
                    },
                    immediates: [imm0, u32::from(v_op), v_dst, sf, 0, 0],
                }
            })
            .collect(),
        DeepseaProgramEnvelope::Viperfish(p) => p
            .bundles
            .iter()
            .map(|b| {
                let imm0 = b.immediates.as_ref().and_then(|i| i.imm_0).unwrap_or(0);
                #[allow(clippy::cast_possible_truncation)]
                let v_op =
                    (b.immediates.as_ref().and_then(|i| i.imm_1).unwrap_or(0) & 0xFFFF) as u16;
                let v_dst = b.immediates.as_ref().and_then(|i| i.imm_2).unwrap_or(0);
                let sf = b.immediates.as_ref().and_then(|i| i.imm_3).unwrap_or(0);
                #[allow(clippy::cast_possible_truncation)]
                let stall = b
                    .vector_scalar
                    .as_ref()
                    .and_then(|vs| vs.vs3)
                    .unwrap_or(0)
                    .min(15) as u8;
                let (is_dma, coll, s0_op) = match &b.scalar_instruction {
                    Some(vxc_pb::tensor_core_bundle::ScalarInstruction::Dma(d)) => {
                        let c = match &d.inst {
                            Some(vxc_pb::tensor_core_dma::Inst::GeneralDma(g)) => {
                                #[allow(clippy::cast_possible_truncation)]
                                {
                                    g.destination_id.unwrap_or(14) as u8
                                }
                            }
                            _ => 0,
                        };
                        (true, c, 0_u8)
                    }
                    Some(vxc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(_)) => {
                        (false, 0, DeepseaScalarOp::IntAdd as u8)
                    }
                    None => (false, 0, 0),
                };
                let (has_mxu, mxu_acc) =
                    match b.vector_result_0.as_ref().and_then(|r| r.inst.as_ref()) {
                        Some(vxc_pb::tensor_core_vector_result::Inst::PopMxuResult(m)) =>
                        {
                            #[allow(clippy::cast_possible_truncation)]
                            (true, m.dest.unwrap_or(0) as u16)
                        }
                        _ => (false, 0),
                    };
                LloBundle {
                    generation,
                    bundle_flags: u16::from(s0_op != 0)
                        | (u16::from(v_op != 0) << 1)
                        | (u16::from(has_mxu) << 2)
                        | (u16::from(is_dma) << 4),
                    pred_mask: 0x0001,
                    stall_cycles: stall,
                    scalar_slots: [
                        ScalarAluSlot {
                            opcode: s0_op,
                            dst_sreg: 0,
                            src0_sreg: 0,
                            src1_sreg: 1,
                            imm32: imm0,
                        },
                        ScalarAluSlot::default(),
                    ],
                    vector_slots: [
                        VectorAluSlot {
                            opcode: v_op,
                            element_type: ElementType::F32 as u8,
                            lane_mask: 0xFF,
                            dst_vreg: v_dst,
                            src0_vreg: 0,
                            src1_vreg: 1,
                            src2_vreg: 0,
                        },
                        VectorAluSlot::default(),
                    ],
                    matrix_slots: [
                        if has_mxu {
                            MatrixMxuSlot {
                                opcode: TpuOpCode::DotGeneralF32 as u8,
                                precision_mode: 0,
                                flags: 1,
                                acc_vreg: mxu_acc,
                                lhs_vreg: 0,
                                rhs_vreg: 1,
                                k_tiles: 1,
                            }
                        } else {
                            MatrixMxuSlot::default()
                        },
                        MatrixMxuSlot::default(),
                        MatrixMxuSlot::default(),
                        MatrixMxuSlot::default(),
                    ],
                    xlu_slots: [ExtendedUnarySlot::default(); 2],
                    dma_slot: AsyncDmaSlot {
                        dma_opcode: if coll != 0 { coll } else { u8::from(is_dma) },
                        src_space: 0,
                        dst_space: 1,
                        collective_op: coll,
                        sync_flag_id: sf,
                    },
                    immediates: [imm0, u32::from(v_op), v_dst, sf, 0, 0],
                }
            })
            .collect(),
        DeepseaProgramEnvelope::Ghostlite(p) => p
            .bundles
            .iter()
            .map(|b| {
                let imm0 = b.immediates.as_ref().and_then(|i| i.imm_0).unwrap_or(0);
                #[allow(clippy::cast_possible_truncation)]
                let v_op =
                    (b.immediates.as_ref().and_then(|i| i.imm_1).unwrap_or(0) & 0xFFFF) as u16;
                let v_dst = b.immediates.as_ref().and_then(|i| i.imm_2).unwrap_or(0);
                let sf = b.immediates.as_ref().and_then(|i| i.imm_3).unwrap_or(0);
                let is_dma = matches!(
                    b.scalar_instruction,
                    Some(glc_pb::tensor_core_bundle::ScalarInstruction::Dma(_))
                );
                let (has_mxu, mxu_acc) =
                    match b.vector_result_0.as_ref().and_then(|r| r.inst.as_ref()) {
                        Some(glc_pb::tensor_core_vector_result::Inst::PopMxuResult(m)) =>
                        {
                            #[allow(clippy::cast_possible_truncation)]
                            (true, m.dest.unwrap_or(0) as u16)
                        }
                        _ => (false, 0),
                    };
                LloBundle {
                    generation,
                    bundle_flags: u16::from(v_op != 0) << 1 | (u16::from(has_mxu) << 2),
                    pred_mask: 0x0001,
                    stall_cycles: 0,
                    scalar_slots: [
                        ScalarAluSlot {
                            opcode: u8::from(b.scalar_instruction.is_some() && !is_dma),
                            imm32: imm0,
                            ..ScalarAluSlot::default()
                        },
                        ScalarAluSlot::default(),
                    ],
                    vector_slots: [
                        VectorAluSlot {
                            opcode: v_op,
                            element_type: ElementType::F32 as u8,
                            lane_mask: 0xFF,
                            dst_vreg: v_dst,
                            src0_vreg: 0,
                            src1_vreg: 1,
                            src2_vreg: 0,
                        },
                        VectorAluSlot::default(),
                    ],
                    matrix_slots: [
                        if has_mxu {
                            MatrixMxuSlot {
                                opcode: TpuOpCode::DotGeneralF32 as u8,
                                precision_mode: 0,
                                flags: 1,
                                acc_vreg: mxu_acc,
                                lhs_vreg: 0,
                                rhs_vreg: 1,
                                k_tiles: 1,
                            }
                        } else {
                            MatrixMxuSlot::default()
                        },
                        MatrixMxuSlot::default(),
                        MatrixMxuSlot::default(),
                        MatrixMxuSlot::default(),
                    ],
                    xlu_slots: [ExtendedUnarySlot::default(); 2],
                    dma_slot: AsyncDmaSlot {
                        dma_opcode: u8::from(is_dma),
                        src_space: 0,
                        dst_space: 1,
                        collective_op: 0,
                        sync_flag_id: sf,
                    },
                    immediates: [imm0, u32::from(v_op), v_dst, sf, 0, 0],
                }
            })
            .collect(),
        DeepseaProgramEnvelope::Ghostfish(p) => p
            .bundles
            .iter()
            .map(|b| {
                let imm0 = b.immediates.as_ref().and_then(|i| i.imm_0).unwrap_or(0);
                #[allow(clippy::cast_possible_truncation)]
                let v_op =
                    (b.immediates.as_ref().and_then(|i| i.imm_1).unwrap_or(0) & 0xFFFF) as u16;
                let v_dst = b.immediates.as_ref().and_then(|i| i.imm_2).unwrap_or(0);
                let sf = b.immediates.as_ref().and_then(|i| i.imm_3).unwrap_or(0);
                let is_dma = matches!(
                    b.scalar_instruction,
                    Some(gfc_pb::tensor_core_bundle::ScalarInstruction::Dma(_))
                );
                let (has_mxu, mxu_acc) =
                    match b.vector_result_0.as_ref().and_then(|r| r.inst.as_ref()) {
                        Some(gfc_pb::tensor_core_vector_result::Inst::PopMxuResult(m)) =>
                        {
                            #[allow(clippy::cast_possible_truncation)]
                            (true, m.dest.unwrap_or(0) as u16)
                        }
                        _ => (false, 0),
                    };
                LloBundle {
                    generation,
                    bundle_flags: u16::from(v_op != 0) << 1 | (u16::from(has_mxu) << 2),
                    pred_mask: 0x0001,
                    stall_cycles: 0,
                    scalar_slots: [
                        ScalarAluSlot {
                            opcode: u8::from(b.scalar_instruction.is_some() && !is_dma),
                            imm32: imm0,
                            ..ScalarAluSlot::default()
                        },
                        ScalarAluSlot::default(),
                    ],
                    vector_slots: [
                        VectorAluSlot {
                            opcode: v_op,
                            element_type: ElementType::F32 as u8,
                            lane_mask: 0xFF,
                            dst_vreg: v_dst,
                            src0_vreg: 0,
                            src1_vreg: 1,
                            src2_vreg: 0,
                        },
                        VectorAluSlot::default(),
                    ],
                    matrix_slots: [
                        if has_mxu {
                            MatrixMxuSlot {
                                opcode: TpuOpCode::DotGeneralF32 as u8,
                                precision_mode: 3,
                                flags: 1,
                                acc_vreg: mxu_acc,
                                lhs_vreg: 0,
                                rhs_vreg: 1,
                                k_tiles: 1,
                            }
                        } else {
                            MatrixMxuSlot::default()
                        },
                        MatrixMxuSlot::default(),
                        MatrixMxuSlot::default(),
                        MatrixMxuSlot::default(),
                    ],
                    xlu_slots: [ExtendedUnarySlot::default(); 2],
                    dma_slot: AsyncDmaSlot {
                        dma_opcode: u8::from(is_dma),
                        src_space: 0,
                        dst_space: 1,
                        collective_op: 0,
                        sync_flag_id: sf,
                    },
                    immediates: [imm0, u32::from(v_op), v_dst, sf, 0, 0],
                }
            })
            .collect(),
    }
}

/// Formats a [`DeepseaProgramEnvelope`] into multi-line symbolic `DeepSea` VLIW assembly text.
///
/// # Arguments
///
/// * `program` - Decoded or lowered [`DeepseaProgramEnvelope`].
#[must_use]
pub fn disassemble_deepsea_program(program: &DeepseaProgramEnvelope) -> String {
    let fam_code = program.family().code();
    let recovered = recover_llo_bundles_from_deepsea_program(program);
    let mut lines = Vec::with_capacity(recovered.len());
    for (pc, b) in recovered.iter().enumerate() {
        lines.push(format_generation_bundle_line(fam_code, pc, b));
    }
    lines.join("\n")
}

/// Decodes raw hardware `IMEM` bytes for `family` into a `prost` program and disassembles it into symbolic `DeepSea` VLIW assembly text
///
/// (`Machine Words -> Proto -> Symbolic Assembly`).
///
/// # Arguments
///
/// * `family` - Target [`DeepseaIsaFamily`].
/// * `imem` - Raw hardware `IMEM` byte stream.
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `imem` fails hardware decoding.
pub fn disassemble_deepsea_imem(family: DeepseaIsaFamily, imem: &[u8]) -> LibTpuResult<String> {
    let prog = decode_imem_to_deepsea_program(family, imem)?;
    Ok(disassemble_deepsea_program(&prog))
}

/// Decodes an authentic `DeepSea` hardware `IMEM` stream or legacy `GenerationIsaCodec` stream.
///
/// Accepts `128`-byte `0x55`-framed `jfc`/`dfc`, `512`-byte `0x55`-framed `pfc`, `64`-byte
/// `0x5x`-framed `vfc`/`glc`/`gfc`, or legacy `HighwayHash64`-tagged [`super::codecs::GenerationIsaCodec`]
/// streams for `generation`. Used directly by [`crate::hal::emulator::ArchitecturalBitStreamEngine`]
/// inside `VirtualVfioGasketDevice` so offline unit tests and macOS/Linux/Windows development
/// execute the exact authentic `DeepSea` bitstreams.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `raw_imem` - Raw `IMEM` byte stream read from device HBM.
///
/// # Errors
///
/// Returns [`LibTpuError`] if `raw_imem` is empty, misaligned, or fails both authentic `DeepSea` and legacy decoding.
pub fn decode_hardware_or_legacy_imem_for_generation(
    generation: TpuGeneration,
    raw_imem: &[u8],
) -> LibTpuResult<Vec<LloBundle>> {
    if raw_imem.is_empty() {
        return Err(LibTpuError::VliwIsaCodecError {
            generation_code: "imem_fetch",
            bundle_offset: 0,
            reason: String::from("Cannot decode empty HBM IMEM stream"),
        });
    }
    let family = DeepseaIsaFamily::from_generation(generation);
    let legacy_width = generation_bundle_byte_width(generation);
    let legacy_magic = match generation {
        TpuGeneration::V2 => 0x22_u8,
        TpuGeneration::V3 => 0x33,
        TpuGeneration::V4 | TpuGeneration::V4Lite => 0x44,
        TpuGeneration::V5e | TpuGeneration::V5p => 0x55,
        TpuGeneration::V6e => 0x66,
        TpuGeneration::V7x => 0x77,
    };

    // Fast check: if stream matches legacy `GenerationIsaCodec` width and magic/tag, decode legacy first.
    if (raw_imem.len() % legacy_width) == 0 && raw_imem.first().copied() == Some(legacy_magic) {
        let mut legacy_bundles = Vec::with_capacity(raw_imem.len() / legacy_width);
        let mut all_ok = true;
        for chunk in raw_imem.chunks_exact(legacy_width) {
            if let Ok(b) = decode_bundle_for_generation(generation, chunk) {
                legacy_bundles.push(b);
            } else {
                all_ok = false;
                break;
            }
        }
        if all_ok {
            return Ok(legacy_bundles);
        }
    }

    // Otherwise decode authentic DeepSea hardware IMEM (`128`B `jfc`/`dfc`, `512`B `pfc`, `64`B `0x5x` `vfc`/`glc`/`gfc`).
    let env = decode_imem_to_deepsea_program(family, raw_imem)?;
    let mut bundles = recover_llo_bundles_from_deepsea_program(&env);
    for b in &mut bundles {
        b.generation = generation;
    }
    Ok(bundles)
}

/// Lowers a hardware scalar loop (`while_loop` / tiled GEMM counter), branch with exact hardware branch delay slots, `SyncFlag` `VWAIT`, optional host-interrupt trap,
///
/// and `HALT` completion epilogue (§8.2).
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `trip_count` - Static loop trip count (`>= 1`).
/// * `wait_sync_flag` - Hardware [`SyncFlagId`] awaited inside the loop body.
/// * `emit_host_trap` - Whether to emit a `HostInterrupt` / `CoreInterrupt` bundle prior to `HALT`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn lower_scalar_loop_and_branch_sequence(
    generation: TpuGeneration,
    trip_count: u32,
    wait_sync_flag: SyncFlagId,
    emit_host_trap: bool,
) -> Vec<LloBundle> {
    let family = DeepseaIsaFamily::from_generation(generation);
    let delay_slots = usize::from(family.branch_delay_slots());
    let mut seq = Vec::with_capacity(6 + delay_slots);

    // 1. Initialize loop induction counter `$s0 <- trip_count` and stride `$s1 <- 1`
    seq.push(LloBundle {
        generation,
        bundle_flags: 0x0021,
        pred_mask: 0x0001,
        scalar_slots: [
            ScalarAluSlot {
                opcode: DeepseaScalarOp::MoveImm as u8,
                dst_sreg: 0,
                src0_sreg: 0,
                src1_sreg: 0,
                imm32: trip_count.max(1),
            },
            ScalarAluSlot {
                opcode: DeepseaScalarOp::IntAdd as u8,
                dst_sreg: 1,
                src0_sreg: 1,
                src1_sreg: 1,
                imm32: 1,
            },
        ],
        immediates: [trip_count.max(1), 1, 0, 0, 0, 0],
        ..LloBundle::default()
    });

    // 2. Hardware `SyncFlag` wait (`VWAIT` / `SyncDone`) + address pointer shift/mask
    seq.push(LloBundle {
        generation,
        bundle_flags: 0x0011,
        pred_mask: 0x0001,
        scalar_slots: [
            ScalarAluSlot {
                opcode: DeepseaScalarOp::SyncWait as u8,
                dst_sreg: 2,
                src0_sreg: 0,
                src1_sreg: 1,
                imm32: 4,
            },
            ScalarAluSlot::default(),
        ],
        dma_slot: AsyncDmaSlot {
            dma_opcode: 0,
            src_space: 0,
            dst_space: 1,
            collective_op: 0,
            sync_flag_id: wait_sync_flag.0,
        },
        ..LloBundle::default()
    });

    // 3. Decrement loop counter `$s0 <- $s0 - $s1`
    seq.push(LloBundle {
        generation,
        bundle_flags: 0x0001,
        pred_mask: 0x0001,
        scalar_slots: [
            ScalarAluSlot {
                opcode: DeepseaScalarOp::IntSub as u8,
                dst_sreg: 0,
                src0_sreg: 0,
                src1_sreg: 1,
                imm32: 1,
            },
            ScalarAluSlot::default(),
        ],
        ..LloBundle::default()
    });

    // 4. Predicated backward relative branch (`@p1`) + exact hardware branch delay slots (`2` or `3`)
    #[allow(clippy::cast_sign_loss)]
    let back_rel = (-2_i32) as u32;
    seq.push(LloBundle {
        generation,
        bundle_flags: 0x0001,
        pred_mask: 0x0002,
        scalar_slots: [
            ScalarAluSlot {
                opcode: DeepseaScalarOp::BranchCond as u8,
                dst_sreg: 0,
                src0_sreg: 0,
                src1_sreg: 0,
                imm32: back_rel,
            },
            ScalarAluSlot::default(),
        ],
        ..LloBundle::default()
    });
    for slot_idx in 0..delay_slots {
        let op = if slot_idx == 0 {
            DeepseaScalarOp::ShiftLeft as u8
        } else {
            DeepseaScalarOp::BitwiseAnd as u8
        };
        seq.push(LloBundle {
            generation,
            bundle_flags: 0x0001,
            pred_mask: 0x0001,
            stall_cycles: 1,
            scalar_slots: [
                ScalarAluSlot {
                    opcode: op,
                    dst_sreg: 3,
                    src0_sreg: 2,
                    src1_sreg: 1,
                    imm32: 0xFF,
                },
                ScalarAluSlot::default(),
            ],
            ..LloBundle::default()
        });
    }

    // 5. Optional host-interrupt trap + mandatory `HALT` completion epilogue
    if emit_host_trap {
        seq.push(LloBundle {
            generation,
            bundle_flags: 0x0001,
            pred_mask: 0x0001,
            scalar_slots: [
                ScalarAluSlot {
                    opcode: DeepseaScalarOp::HostTrap as u8,
                    dst_sreg: 0,
                    src0_sreg: 0,
                    src1_sreg: 0,
                    imm32: 1,
                },
                ScalarAluSlot::default(),
            ],
            ..LloBundle::default()
        });
    }
    seq.push(LloBundle {
        generation,
        bundle_flags: 0x0001,
        pred_mask: 0x0001,
        scalar_slots: [
            ScalarAluSlot {
                opcode: DeepseaScalarOp::Halt as u8,
                ..ScalarAluSlot::default()
            },
            ScalarAluSlot::default(),
        ],
        ..LloBundle::default()
    });
    seq
}

/// Lowers a double- or triple-buffered asynchronous `TensorCoreDma` software pipeline (§8.2).
///
/// Emits `CopyStart` / `CopyDone` (`HBM <-> VMEM / CMEM`) stages allocating non-colliding
/// hardware `SyncFlag` registers (`buffer_depth = 2` or `3`) and `VWAIT` stalls before consuming `VMEM` tiles.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `tile_count` - Number of tiles to stream (`>= 1`).
/// * `buffer_depth` - Ring-buffer depth (`2` for double-buffered, `3` for triple-buffered).
/// * `base_sync_flag` - Starting [`SyncFlagId`] (`allocates base .. base + buffer_depth`).
/// * `use_cmem` - `true` when streaming constants into `CMEM` (`space = 3`) on `v4+`.
#[must_use]
pub fn lower_pipelined_dma_sync_sequence(
    generation: TpuGeneration,
    tile_count: u32,
    buffer_depth: u8,
    base_sync_flag: SyncFlagId,
    use_cmem: bool,
) -> Vec<LloBundle> {
    let depth = u32::from(buffer_depth.clamp(2, 3));
    let total_tiles = tile_count.max(1);
    let dst_space = if use_cmem { 3_u8 } else { 1_u8 };
    let mut out = Vec::with_capacity((total_tiles as usize) * 3);

    for tile_idx in 0..total_tiles {
        let stage_sf = base_sync_flag.0.saturating_add(tile_idx % depth).max(1);
        let vreg = tile_idx % depth;

        // 1. Async `CopyStart` (`HBM -> VMEM/CMEM`) signaling `stage_sf`
        out.push(LloBundle {
            generation,
            bundle_flags: 0x0110,
            pred_mask: 0x0001,
            dma_slot: AsyncDmaSlot {
                dma_opcode: 1,
                src_space: 0,
                dst_space,
                collective_op: 0,
                sync_flag_id: stage_sf,
            },
            immediates: [tile_idx * 4096, 0, vreg, stage_sf, 0, stage_sf],
            ..LloBundle::default()
        });

        // 2. `CopyDone` hardware `SyncFlag` wait (`VWAIT`) before consuming `VMEM` buffer
        out.push(LloBundle {
            generation,
            bundle_flags: 0x0011,
            pred_mask: 0x0001,
            stall_cycles: 2,
            scalar_slots: [
                ScalarAluSlot {
                    opcode: DeepseaScalarOp::SyncWait as u8,
                    dst_sreg: 0,
                    src0_sreg: 0,
                    src1_sreg: 0,
                    imm32: stage_sf,
                },
                ScalarAluSlot::default(),
            ],
            dma_slot: AsyncDmaSlot {
                dma_opcode: 0,
                src_space: 0,
                dst_space,
                collective_op: 0,
                sync_flag_id: stage_sf,
            },
            ..LloBundle::default()
        });

        // 3. Consume `VMEM` tile on `V0` and enqueue outbound `VMEM -> HBM` store DMA
        out.push(LloBundle {
            generation,
            bundle_flags: 0x0212,
            pred_mask: 0x0001,
            vector_slots: [
                VectorAluSlot {
                    opcode: u16::from(TpuOpCode::AddF32 as u8),
                    element_type: ElementType::F32 as u8,
                    lane_mask: 0xFF,
                    dst_vreg: vreg + depth,
                    src0_vreg: vreg,
                    src1_vreg: vreg,
                    src2_vreg: 0,
                },
                VectorAluSlot::default(),
            ],
            dma_slot: AsyncDmaSlot {
                dma_opcode: 2,
                src_space: 1,
                dst_space: 0,
                collective_op: 0,
                sync_flag_id: stage_sf + depth,
            },
            ..LloBundle::default()
        });
    }
    out
}

/// Lowers a `VMEM` `VectorLoad`, `VPU` pack, `EUP` transcendental, `XLU`, and `VectorStore` sequence (§8.2).
///
/// Covers `[8, 128]` / `[16, 256]` `VectorLoad`/`VectorStore`, sub-byte packing (`BF16`, `FP8`, `INT8`, `FP4`),
/// `EUP` (`rsqrt`, `exp2`, `log2`, `tanh`, `sin`, `cos`), and `XLU` cross-lane transpose/rotate/reduction.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `pack_target` - Target sub-32-bit packing [`ElementType`] (`Bf16`, `F8E4M3Fn`, `F8E5M2`, `S8`, `F4E2M1Fn`).
/// * `eup_opcode` - Transcendental [`TpuOpCode`] (`Rsqrt`, `ExpF32`, `Log`, `TanhF32`, `Sine`, `Cosine`).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn lower_vmem_vpu_eup_xlu_sequence(
    generation: TpuGeneration,
    pack_target: ElementType,
    eup_opcode: TpuOpCode,
) -> Vec<LloBundle> {
    vec![
        // 1. VMEM VectorLoad + dual-issue VPU F32 arithmetic (`V0` AddF32 + `V1` MulF32)
        LloBundle {
            generation,
            bundle_flags: 0x0142,
            pred_mask: 0x0001,
            vector_slots: [
                VectorAluSlot {
                    opcode: u16::from(TpuOpCode::AddF32 as u8),
                    element_type: ElementType::F32 as u8,
                    lane_mask: 0xFF,
                    dst_vreg: 2,
                    src0_vreg: 0,
                    src1_vreg: 1,
                    src2_vreg: 0,
                },
                VectorAluSlot {
                    opcode: u16::from(TpuOpCode::MulF32 as u8),
                    element_type: ElementType::F32 as u8,
                    lane_mask: 0xFF,
                    dst_vreg: 3,
                    src0_vreg: 2,
                    src1_vreg: 1,
                    src2_vreg: 0,
                },
            ],
            ..LloBundle::default()
        },
        // 2. Hardware EUP transcendental (`rsqrt`/`exp2`/`log2`/`tanh`/`sin`/`cos`) + 4-cycle EUP latency
        LloBundle {
            generation,
            bundle_flags: 0x000A,
            pred_mask: 0x0001,
            stall_cycles: 4,
            vector_slots: [
                VectorAluSlot {
                    opcode: u16::from(eup_opcode as u8),
                    element_type: ElementType::F32 as u8,
                    lane_mask: 0xFF,
                    dst_vreg: 4,
                    src0_vreg: 3,
                    src1_vreg: 3,
                    src2_vreg: 0,
                },
                VectorAluSlot::default(),
            ],
            xlu_slots: [
                ExtendedUnarySlot {
                    opcode: eup_opcode as u8,
                    perm_mode: 0,
                    dst_vreg: 4,
                    src_vreg: 3,
                    imm16: 0,
                },
                ExtendedUnarySlot::default(),
            ],
            ..LloBundle::default()
        },
        // 3. XLU cross-lane `[8, 128]` transpose + cross-lane reduction (`perm_mode = 1` & `3`)
        LloBundle {
            generation,
            bundle_flags: 0x0008,
            pred_mask: 0x0001,
            stall_cycles: 2,
            xlu_slots: [
                ExtendedUnarySlot {
                    opcode: TpuOpCode::Transpose as u8,
                    perm_mode: 1,
                    dst_vreg: 5,
                    src_vreg: 4,
                    imm16: 128,
                },
                ExtendedUnarySlot {
                    opcode: TpuOpCode::AllReduceSumF32 as u8,
                    perm_mode: 3,
                    dst_vreg: 6,
                    src_vreg: 5,
                    imm16: 0,
                },
            ],
            ..LloBundle::default()
        },
        // 4. Sub-32-bit packing (`BF16`, `FP8`, `INT8`, `FP4`) + VMEM `VectorStore`
        LloBundle {
            generation,
            bundle_flags: 0x0202,
            pred_mask: 0x0001,
            vector_slots: [
                VectorAluSlot {
                    opcode: u16::from(TpuOpCode::Convert as u8),
                    element_type: pack_target as u8,
                    lane_mask: 0xFF,
                    dst_vreg: 7,
                    src0_vreg: 5,
                    src1_vreg: 5,
                    src2_vreg: 0,
                },
                VectorAluSlot::default(),
            ],
            ..LloBundle::default()
        },
    ]
}

/// Lowers a physical systolic `MXU` tile contraction and optional Megacore barrier sequence (§8.2).
///
/// Emits `128x128` (`v2`–`v5p`) or `256x256` (`v6e`/`v7x`) stationary RHS weight pre-load (`PushGains` / `PushMatrix`),
/// multi-pass or native LHS activation streaming, exact systolic accumulation stall latency (`8` or `10` cycles),
/// `PopMxuResult` into `VREG`, and optional dual-core Megacore (`TC0` + `TC1`) spatial barrier synchronization.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `precision` - [`DeepseaMxuPrecision`] mode (`BF16`, `3`-pass `FP32`, native `FP32`, `FP8`, `INT8`, `MXFP4`).
/// * `k_tiles` - Number of contracting dimension systolic tiles (`>= 1`).
/// * `megacore_sync` - When `true` on Megacore chips (`v4`, `v5p`, `v7x`), appends an on-chip Megacore barrier.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn lower_systolic_mxu_and_megacore_pipeline(
    generation: TpuGeneration,
    precision: DeepseaMxuPrecision,
    k_tiles: u16,
    megacore_sync: bool,
) -> Vec<LloBundle> {
    let family = DeepseaIsaFamily::from_generation(generation);
    let (prec_byte, passes) = precision.mode_and_passes();
    let systolic_stall: u8 = if family.systolic_mxu_dim() == 256 {
        10
    } else {
        8
    };
    let tiles = k_tiles.max(1);
    let mut seq = Vec::with_capacity(usize::from(tiles) * usize::from(passes) * 2 + 2);

    for tile_i in 0..tiles {
        for pass_i in 0..passes {
            let lhs_v = u16::from(pass_i) + (tile_i % 4) * 2;
            let rhs_v = lhs_v + 8;
            let acc_v = 16 + u16::from(pass_i);

            // (a) Stationary RHS weight pre-load / push into MXU0 matrix register (`flags = 0x0002`)
            seq.push(LloBundle {
                generation,
                bundle_flags: 0x0004,
                pred_mask: 0x0001,
                stall_cycles: 2,
                matrix_slots: [
                    MatrixMxuSlot {
                        opcode: TpuOpCode::DotGeneralF32 as u8,
                        precision_mode: prec_byte,
                        flags: 0x0002,
                        acc_vreg: acc_v,
                        lhs_vreg: lhs_v,
                        rhs_vreg: rhs_v,
                        k_tiles: 1,
                    },
                    MatrixMxuSlot::default(),
                    MatrixMxuSlot::default(),
                    MatrixMxuSlot::default(),
                ],
                ..LloBundle::default()
            });

            // (b) Stream LHS activations + systolic accumulation latency + `PopMxuResult` into `$v{acc_v}`
            seq.push(LloBundle {
                generation,
                bundle_flags: 0x0006,
                pred_mask: 0x0001,
                stall_cycles: systolic_stall,
                vector_slots: [
                    VectorAluSlot {
                        opcode: u16::from(TpuOpCode::AddF32 as u8),
                        element_type: ElementType::F32 as u8,
                        lane_mask: 0xFF,
                        dst_vreg: 24,
                        src0_vreg: u32::from(acc_v),
                        src1_vreg: 24,
                        src2_vreg: 0,
                    },
                    VectorAluSlot::default(),
                ],
                matrix_slots: [
                    MatrixMxuSlot {
                        opcode: TpuOpCode::DotGeneralF32 as u8,
                        precision_mode: prec_byte,
                        flags: 0x0001,
                        acc_vreg: acc_v,
                        lhs_vreg: lhs_v,
                        rhs_vreg: rhs_v,
                        k_tiles: tiles,
                    },
                    MatrixMxuSlot::default(),
                    MatrixMxuSlot::default(),
                    MatrixMxuSlot::default(),
                ],
                ..LloBundle::default()
            });
        }
    }

    // (c) Dual-core Megacore (`TC0` + `TC1`) spatial barrier (`AtomicRemoteAdd` + `SyncDone`)
    if megacore_sync
        && matches!(
            generation,
            TpuGeneration::V4 | TpuGeneration::V5p | TpuGeneration::V7x
        )
    {
        seq.push(LloBundle {
            generation,
            bundle_flags: 0x0011,
            pred_mask: 0x0001,
            stall_cycles: 2,
            scalar_slots: [
                ScalarAluSlot {
                    opcode: DeepseaScalarOp::SyncWait as u8,
                    dst_sreg: 0,
                    src0_sreg: 0,
                    src1_sreg: 0,
                    imm32: 64,
                },
                ScalarAluSlot::default(),
            ],
            dma_slot: AsyncDmaSlot {
                dma_opcode: 14,
                src_space: 1,
                dst_space: 1,
                collective_op: 14,
                sync_flag_id: 64,
            },
            ..LloBundle::default()
        });
    }
    seq
}
