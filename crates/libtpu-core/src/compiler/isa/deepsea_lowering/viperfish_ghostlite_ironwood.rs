//! Stage-1 `DeepSea` proto lowering for `Viperfish` (`v5`), `Ghostlite` (`v6e`), and `Ironwood` (`v7x`).

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Maps a [`ScalarAluSlot`] into a `vxc` `TensorCoreScalarAlu` instruction.
///
/// # Arguments
///
/// * `slot` - Source [`ScalarAluSlot`].
pub(super) fn lower_vxc_scalar_alu(slot: ScalarAluSlot) -> Option<vxc_pb::TensorCoreScalarAlu> {
    use vxc_pb::tensor_core_scalar_alu as sa;
    let dst = Some(u32::from(slot.dst_sreg));
    let x = Some(u32::from(slot.src0_sreg));
    let y = Some(i32::from(slot.src1_sreg & 31));
    let inst = match DeepseaScalarOp::from_raw(slot.opcode) {
        DeepseaScalarOp::Nop => return None,
        DeepseaScalarOp::Halt => sa::Inst::Halt(sa::Empty {}),
        DeepseaScalarOp::MoveImm => sa::Inst::MoveY(sa::DestY {
            dest: dst,
            y: Some(CommonScalarY::Imm1Imm0 as i32),
        }),
        DeepseaScalarOp::BranchRelative | DeepseaScalarOp::BranchCond => {
            sa::Inst::BranchRelative(sa::Empty {})
        }
        DeepseaScalarOp::SyncWait => sa::Inst::Delay(sa::DelayCount {
            delay_count: Some(slot.imm32.max(1)),
        }),
        DeepseaScalarOp::IntSub => sa::Inst::IntegerSubtractYX(sa::DestYx { dest: dst, y, x }),
        DeepseaScalarOp::BitwiseAnd => sa::Inst::BitwiseAnd(sa::DestYx { dest: dst, y, x }),
        DeepseaScalarOp::ShiftLeft => {
            sa::Inst::LogicalShiftLeftXByYPlaces(sa::DestYx { dest: dst, y, x })
        }
        DeepseaScalarOp::IntAdd | DeepseaScalarOp::HostTrap => {
            sa::Inst::IntegerAdd(sa::DestYx { dest: dst, y, x })
        }
    };
    Some(vxc_pb::TensorCoreScalarAlu {
        inst: Some(inst),
        latency: Some(1),
        ..vxc_pb::TensorCoreScalarAlu::default()
    })
}

/// Maps a [`VectorAluSlot`] into a `vxc` `TensorCoreVectorAlu` instruction.
///
/// # Arguments
///
/// * `slot` - Source [`VectorAluSlot`].
#[allow(clippy::too_many_lines)]
pub(super) fn lower_vxc_vector_alu(slot: &VectorAluSlot) -> Option<vxc_pb::TensorCoreVectorAlu> {
    use vxc_pb::tensor_core_vector_alu as va;
    if slot.opcode == 0 {
        return None;
    }
    let dest = Some(slot.dst_vreg);
    let x = Some(slot.src0_vreg);
    let y_vreg = Some(slot.src1_vreg);
    #[allow(clippy::cast_possible_truncation)]
    let op = TpuOpCode::from_byte(slot.opcode as u8).unwrap_or(TpuOpCode::AddF32);
    let inst = match op {
        TpuOpCode::SubF32 => va::Inst::VectorFloatSubtract(va::DestXySrcYVreg {
            dest,
            x,
            y_src: None,
            y_vreg,
        }),
        TpuOpCode::MulF32 => va::Inst::VectorFloatMultiply(va::DestXySrcYVreg {
            dest,
            x,
            y_src: None,
            y_vreg,
        }),
        TpuOpCode::MaxF32 => va::Inst::VectorFloatMax(va::DestXySrcYVreg {
            dest,
            x,
            y_src: None,
            y_vreg,
        }),
        TpuOpCode::MinF32 => va::Inst::VectorFloatMin(va::DestXySrcYVreg {
            dest,
            x,
            y_src: None,
            y_vreg,
        }),
        TpuOpCode::AddS32 => va::Inst::VectorIntegerAdd(va::DestXySrcYVreg {
            dest,
            x,
            y_src: None,
            y_vreg,
        }),
        TpuOpCode::And => va::Inst::VectorBitwiseAnd(va::DestXySrcYVreg {
            dest,
            x,
            y_src: None,
            y_vreg,
        }),
        TpuOpCode::Or => va::Inst::VectorBitwiseOr(va::DestXySrcYVreg {
            dest,
            x,
            y_src: None,
            y_vreg,
        }),
        TpuOpCode::XorBytes => va::Inst::VectorBitwiseXor(va::DestXySrcYVreg {
            dest,
            x,
            y_src: None,
            y_vreg,
        }),
        TpuOpCode::ShiftLeft => va::Inst::VectorLogicalShiftLeft(va::DestXySrcYVreg {
            dest,
            x,
            y_src: None,
            y_vreg,
        }),
        TpuOpCode::ShiftRightLogical => va::Inst::VectorLogicalShiftRight(va::DestXySrcYVreg {
            dest,
            x,
            y_src: None,
            y_vreg,
        }),
        TpuOpCode::ShiftRightArithmetic => {
            va::Inst::VectorArithmeticShiftRight(va::DestXySrcYVreg {
                dest,
                x,
                y_src: None,
                y_vreg,
            })
        }
        TpuOpCode::PopulationCount => va::Inst::VectorPopulationCount(va::DestX { dest, x }),
        TpuOpCode::CountLeadingZeros => va::Inst::VectorCountLeadingZeros(va::DestX { dest, x }),
        TpuOpCode::Convert => {
            if slot.element_type == (ElementType::F8E4M3Fn as u8) {
                va::Inst::VectorConvertF32ToIf8(va::DestX { dest, x })
            } else if slot.element_type == (ElementType::F8E5M2 as u8) {
                va::Inst::VectorConvertF32ToBf8(va::DestX { dest, x })
            } else if slot.element_type == (ElementType::Bf16 as u8) {
                va::Inst::VectorConvertF32ToBf16(va::DestX { dest, x })
            } else {
                va::Inst::VectorConvertF32ToInt32(va::DestX { dest, x })
            }
        }
        TpuOpCode::Select => va::Inst::VectorSelectVmsk0(va::DestXySrcYVreg {
            dest,
            x,
            y_src: None,
            y_vreg,
        }),
        TpuOpCode::Clamp => va::Inst::VectorClamp(va::DestXySrcYVreg {
            dest,
            x,
            y_src: None,
            y_vreg,
        }),
        TpuOpCode::Ceil => va::Inst::VectorCeiling(va::DestX { dest, x }),
        TpuOpCode::Floor => va::Inst::VectorFloor(va::DestX { dest, x }),
        TpuOpCode::Rsqrt => va::Inst::ReciprocalSqrt(va::X { x }),
        TpuOpCode::ExpF32 => va::Inst::PowTwo(va::X { x }),
        TpuOpCode::Log => va::Inst::LogTwo(va::X { x }),
        TpuOpCode::TanhF32 => va::Inst::Tanh(va::X { x }),
        TpuOpCode::DivF32 => va::Inst::Reciprocal(va::X { x }),
        _ => va::Inst::VectorFloatAdd(va::DestXySrcYVreg {
            dest,
            x,
            y_src: None,
            y_vreg,
        }),
    };
    Some(vxc_pb::TensorCoreVectorAlu {
        inst: Some(inst),
        latency: Some(2),
        ..vxc_pb::TensorCoreVectorAlu::default()
    })
}

/// Lowers a slice of [`LloBundle`]s into an `asic_sw.deepsea.vxc.isa.TensorCoreProgram` (`vfc`).
///
/// # Arguments
///
/// * `bundles` - Architectural [`LloBundle`] slice.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn lower_bundles_to_viperfish_program(
    bundles: &[LloBundle],
) -> ViperfishTensorCoreProgramProto {
    let mut pb_bundles = Vec::with_capacity(bundles.len());
    for b in bundles {
        let s0 = &b.scalar_slots[0];
        let s1 = &b.scalar_slots[1];
        let scalar_instruction = if b.dma_slot.dma_opcode != 0 && s0.opcode == 0 {
            let dma_inst = if b.dma_slot.collective_op != 0 {
                vxc_pb::tensor_core_dma::Inst::GeneralDma(vxc_pb::tensor_core_dma::GeneralDma {
                    dma_sreg_source_offset: Some(u32::from(s0.src0_sreg)),
                    dma_sreg_dest_offset: Some(u32::from(s0.dst_sreg)),
                    dest_sync_flags_vs1: Some(b.dma_slot.sync_flag_id),
                    destination_id: Some(u32::from(b.dma_slot.collective_op)),
                    ..vxc_pb::tensor_core_dma::GeneralDma::default()
                })
            } else {
                vxc_pb::tensor_core_dma::Inst::SimpleDma(vxc_pb::tensor_core_dma::SimpleDma {
                    dma_sreg_source_offset: Some(u32::from(s0.src0_sreg)),
                    dma_sreg_dest_offset: Some(u32::from(s0.dst_sreg)),
                    ..vxc_pb::tensor_core_dma::SimpleDma::default()
                })
            };
            Some(vxc_pb::tensor_core_bundle::ScalarInstruction::Dma(
                vxc_pb::TensorCoreDma {
                    inst: Some(dma_inst),
                    latency: Some(12),
                    ..vxc_pb::TensorCoreDma::default()
                },
            ))
        } else {
            let sa0 = lower_vxc_scalar_alu(*s0);
            let sa1 = lower_vxc_scalar_alu(*s1);
            (sa0.is_some() || sa1.is_some()).then_some(
                vxc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(vxc_pb::ScalarSubBundle {
                    scalar_alu_0: sa0,
                    scalar_alu_1: sa1,
                }),
            )
        };

        let vector_alu_0 = lower_vxc_vector_alu(&b.vector_slots[0]);
        let vector_alu_1 = lower_vxc_vector_alu(&b.vector_slots[1]);

        let m0 = &b.matrix_slots[0];
        let x0 = &b.xlu_slots[0];
        let (vector_extended_0, vector_result_0) = if m0.opcode != 0 {
            use vxc_pb::tensor_core_vector_extended as ve;
            let vex_inst = if (m0.flags & 0x0002) != 0 {
                ve::Inst::PushmatrixBf16(ve::VexSourceMxuUnitTransposeTargetVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default())
            } else {
                match m0.precision_mode {
                    0 => ve::Inst::MatrixMultiplyBf16(ve::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg {
                        mxu: Some(0),
                        v0_x: Some(u32::from(m0.lhs_vreg)),
                        v0_y_vreg: Some(u32::from(m0.rhs_vreg)),
                        ..ve::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default()
                    }),
                    2 => ve::Inst::MatrixMultiplyS8(ve::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg {
                        mxu: Some(0),
                        v0_x: Some(u32::from(m0.lhs_vreg)),
                        v0_y_vreg: Some(u32::from(m0.rhs_vreg)),
                        ..ve::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default()
                    }),
                    3 => ve::Inst::MatrixMultiplyIf8Bf16(ve::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg {
                        mxu: Some(0),
                        v0_x: Some(u32::from(m0.lhs_vreg)),
                        v0_y_vreg: Some(u32::from(m0.rhs_vreg)),
                        ..ve::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default()
                    }),
                    4 => ve::Inst::MatrixMultiplyBf8(ve::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg {
                        mxu: Some(0),
                        v0_x: Some(u32::from(m0.lhs_vreg)),
                        v0_y_vreg: Some(u32::from(m0.rhs_vreg)),
                        ..ve::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default()
                    }),
                    _ => ve::Inst::MatrixMultiplyF32Rounded(ve::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg {
                        mxu: Some(0),
                        v0_x: Some(u32::from(m0.lhs_vreg)),
                        v0_y_vreg: Some(u32::from(m0.rhs_vreg)),
                        ..ve::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default()
                    }),
                }
            };
            (
                Some(vxc_pb::TensorCoreVectorExtended {
                    inst: Some(vex_inst),
                    latency: Some(8),
                    ..vxc_pb::TensorCoreVectorExtended::default()
                }),
                Some(vxc_pb::TensorCoreVectorResult {
                    inst: Some(vxc_pb::tensor_core_vector_result::Inst::PopMxuResult(
                        vxc_pb::tensor_core_vector_result::PopMxuResult {
                            unit: Some(0),
                            dest: Some(u32::from(m0.acc_vreg)),
                        },
                    )),
                    latency: Some(1),
                    ..vxc_pb::TensorCoreVectorResult::default()
                }),
            )
        } else if x0.opcode != 0 {
            use vxc_pb::tensor_core_vector_extended as ve;
            let vex_inst = if x0.perm_mode == 1 {
                ve::Inst::TransposeStartEnd(ve::VexSourceXluUnitMatrixWidthVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default())
            } else if x0.perm_mode == 2 {
                ve::Inst::LaneRotate(ve::VexSourceXluUnitRotateSpecifierVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default())
            } else if x0.perm_mode == 3 {
                ve::Inst::XlaneAdd(
                    ve::VexSourceXluUnitVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default(),
                )
            } else {
                ve::Inst::Permute(
                    ve::VexSourceXluUnitVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default(),
                )
            };
            let res_inst = if x0.perm_mode == 1 {
                vxc_pb::tensor_core_vector_result::Inst::TransposeResult(
                    vxc_pb::tensor_core_vector_result::TransposeResult {
                        unit: Some(0),
                        dest: Some(u32::from(x0.dst_vreg)),
                    },
                )
            } else {
                vxc_pb::tensor_core_vector_result::Inst::PopEupResult(
                    vxc_pb::tensor_core_vector_result::Dest {
                        dest: Some(u32::from(x0.dst_vreg)),
                    },
                )
            };
            (
                Some(vxc_pb::TensorCoreVectorExtended {
                    inst: Some(vex_inst),
                    latency: Some(4),
                    ..vxc_pb::TensorCoreVectorExtended::default()
                }),
                Some(vxc_pb::TensorCoreVectorResult {
                    inst: Some(res_inst),
                    latency: Some(1),
                    ..vxc_pb::TensorCoreVectorResult::default()
                }),
            )
        } else {
            (None, None)
        };

        let m1 = &b.matrix_slots[1];
        let (vector_extended_1, vector_result_1) = if m1.opcode != 0 {
            (
                Some(vxc_pb::TensorCoreVectorExtended {
                    inst: Some(
                        vxc_pb::tensor_core_vector_extended::Inst::MatrixMultiplyBf16(
                            vxc_pb::tensor_core_vector_extended::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg {
                                mxu: Some(1),
                                v0_x: Some(u32::from(m1.lhs_vreg)),
                                v0_y_vreg: Some(u32::from(m1.rhs_vreg)),
                                ..vxc_pb::tensor_core_vector_extended::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default()
                            },
                        ),
                    ),
                    latency: Some(8),
                    ..vxc_pb::TensorCoreVectorExtended::default()
                }),
                Some(vxc_pb::TensorCoreVectorResult {
                    inst: Some(vxc_pb::tensor_core_vector_result::Inst::PopMxuResult(
                        vxc_pb::tensor_core_vector_result::PopMxuResult {
                            unit: Some(1),
                            dest: Some(u32::from(m1.acc_vreg)),
                        },
                    )),
                    latency: Some(1),
                    ..vxc_pb::TensorCoreVectorResult::default()
                }),
            )
        } else {
            (None, None)
        };

        let vector_load_0 =
            ((b.bundle_flags & 0x0100) != 0 || b.dma_slot.dst_space == 1).then(|| {
                vxc_pb::TensorCoreVectorLoad {
                inst: Some(vxc_pb::tensor_core_vector_load::Inst::VectorLoad(
                    vxc_pb::tensor_core_vector_load::DestVregStrideSublaneMaskOffset {
                        dest_vreg: Some(b.vector_slots[0].dst_vreg),
                        ..vxc_pb::tensor_core_vector_load::DestVregStrideSublaneMaskOffset::default(
                        )
                    },
                )),
                latency: Some(2),
                ..vxc_pb::TensorCoreVectorLoad::default()
            }
            });

        // Use vector_load_2 for SyncDone / AtomicRemoteAdd (Megacore barrier) / CoreInterrupt / Delay
        let vector_load_2 = if DeepseaScalarOp::from_raw(s0.opcode) == DeepseaScalarOp::HostTrap {
            Some(vxc_pb::TensorCoreVectorLoad {
                inst: Some(vxc_pb::tensor_core_vector_load::Inst::CoreInterrupt(
                    vxc_pb::tensor_core_vector_load::Operand { operand: Some(5) },
                )),
                ..vxc_pb::TensorCoreVectorLoad::default()
            })
        } else if b.dma_slot.collective_op != 0 {
            Some(vxc_pb::TensorCoreVectorLoad {
                inst: Some(vxc_pb::tensor_core_vector_load::Inst::AtomicRemoteAdd(
                    vxc_pb::tensor_core_vector_load::DestinationAddressOperand {
                        destination_address: None,
                        operand: Some(5),
                    },
                )),
                ..vxc_pb::TensorCoreVectorLoad::default()
            })
        } else if DeepseaScalarOp::from_raw(s0.opcode) == DeepseaScalarOp::SyncWait {
            Some(vxc_pb::TensorCoreVectorLoad {
                inst: Some(vxc_pb::tensor_core_vector_load::Inst::SyncDone(
                    vxc_pb::tensor_core_vector_load::SyncFlagNumber {
                        sync_flag_number: None,
                    },
                )),
                ..vxc_pb::TensorCoreVectorLoad::default()
            })
        } else if b.stall_cycles != 0 {
            Some(vxc_pb::TensorCoreVectorLoad {
                inst: Some(vxc_pb::tensor_core_vector_load::Inst::DelayShortImmediate(
                    vxc_pb::tensor_core_vector_load::DelayCycles {
                        delay_cycles: Some(u32::from(b.stall_cycles)),
                    },
                )),
                ..vxc_pb::TensorCoreVectorLoad::default()
            })
        } else {
            None
        };

        let vector_store =
            ((b.bundle_flags & 0x0200) != 0 || b.dma_slot.src_space == 1).then(|| {
                vxc_pb::TensorCoreVectorStore {
                    inst: Some(vxc_pb::tensor_core_vector_store::Inst::VectorStore(
                        vxc_pb::tensor_core_vector_store::SourceVregStrideSublaneMaskOffset {
                            source_vreg: Some(b.vector_slots[0].src0_vreg),
                            ..vxc_pb::tensor_core_vector_store::SourceVregStrideSublaneMaskOffset::default()
                        },
                    )),
                    latency: Some(2),
                    ..vxc_pb::TensorCoreVectorStore::default()
                }
            });

        let imm0 = if b.immediates[0] != 0 {
            b.immediates[0]
        } else {
            s0.imm32
        };
        let imm1 = if b.immediates[1] != 0 {
            b.immediates[1]
        } else {
            u32::from(b.vector_slots[0].opcode)
        };
        let imm2 = if b.immediates[2] != 0 {
            b.immediates[2]
        } else {
            b.vector_slots[0].dst_vreg
        };
        let imm3 = if b.immediates[3] != 0 {
            b.immediates[3]
        } else {
            b.dma_slot.sync_flag_id
        };

        pb_bundles.push(ViperfishTensorCoreBundleProto {
            scalar_instruction,
            vector_alu_0,
            vector_alu_1,
            vector_alu_2: None,
            vector_alu_3: None,
            vector_extended_0,
            vector_extended_1,
            vector_result_0,
            vector_result_1,
            vector_load_0,
            vector_load_1: None,
            vector_load_2,
            vector_store,
            immediates: Some(vxc_pb::TensorCoreImmediates {
                imm_0: Some(imm0),
                imm_1: Some(imm1),
                imm_2: Some(imm2),
                imm_3: Some(imm3),
                imm_4: Some(b.immediates[4]),
                imm_5: Some(b.immediates[5]),
                ..vxc_pb::TensorCoreImmediates::default()
            }),
            vector_scalar: Some(vxc_pb::TensorCoreVectorScalar {
                vs0: Some(u32::from(s0.src0_sreg)),
                vs1: Some(u32::from(s0.src1_sreg)),
                vs2: Some(u32::from(s0.dst_sreg)),
                vs3: Some(u32::from(b.stall_cycles)),
                ..vxc_pb::TensorCoreVectorScalar::default()
            }),
        });
    }
    ViperfishTensorCoreProgramProto {
        bundles: pb_bundles,
    }
}

/// Lowers a slice of [`LloBundle`]s into an `asic_sw.deepsea.gxc.glc.isa.TensorCoreProgram` (`glc`, Trillium `v6e`).
///
/// # Arguments
///
/// * `bundles` - Architectural [`LloBundle`] slice.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn lower_bundles_to_ghostlite_program(
    bundles: &[LloBundle],
) -> GhostliteTensorCoreProgramProto {
    let mut pb_bundles = Vec::with_capacity(bundles.len());
    for b in bundles {
        let s0 = &b.scalar_slots[0];
        let s1 = &b.scalar_slots[1];
        let scalar_instruction = if b.dma_slot.dma_opcode != 0 && s0.opcode == 0 {
            let dma_inst = if b.dma_slot.collective_op != 0 {
                glc_pb::tensor_core_dma::Inst::GeneralDma(glc_pb::tensor_core_dma::GeneralDma {
                    dma_sreg_source_offset: Some(u32::from(s0.src0_sreg)),
                    dma_sreg_dest_offset: Some(u32::from(s0.dst_sreg)),
                    dest_sync_flags_vs1: Some(b.dma_slot.sync_flag_id),
                    destination_id: Some(u32::from(b.dma_slot.collective_op)),
                    ..glc_pb::tensor_core_dma::GeneralDma::default()
                })
            } else {
                glc_pb::tensor_core_dma::Inst::SimpleDma(glc_pb::tensor_core_dma::SimpleDma {
                    dma_sreg_source_offset: Some(u32::from(s0.src0_sreg)),
                    dma_sreg_dest_offset: Some(u32::from(s0.dst_sreg)),
                    ..glc_pb::tensor_core_dma::SimpleDma::default()
                })
            };
            Some(glc_pb::tensor_core_bundle::ScalarInstruction::Dma(
                glc_pb::TensorCoreDma {
                    inst: Some(dma_inst),
                    latency: Some(12),
                    ..glc_pb::TensorCoreDma::default()
                },
            ))
        } else {
            use glc_pb::tensor_core_scalar_alu as sa;
            let map_sa = |sl: &ScalarAluSlot| -> Option<glc_pb::TensorCoreScalarAlu> {
                let dst = Some(u32::from(sl.dst_sreg));
                let x = Some(u32::from(sl.src0_sreg));
                let y = Some(i32::from(sl.src1_sreg & 31));
                let inst = match DeepseaScalarOp::from_raw(sl.opcode) {
                    DeepseaScalarOp::Nop => return None,
                    DeepseaScalarOp::Halt => sa::Inst::Halt(sa::Empty {}),
                    DeepseaScalarOp::MoveImm => sa::Inst::MoveY(sa::DestY {
                        dest: dst,
                        y: Some(CommonScalarY::Imm1Imm0 as i32),
                    }),
                    DeepseaScalarOp::BranchRelative | DeepseaScalarOp::BranchCond => {
                        sa::Inst::BranchRelative(sa::Empty {})
                    }
                    DeepseaScalarOp::SyncWait => sa::Inst::Delay(sa::DelayCount {
                        delay_count: Some(sl.imm32.max(1)),
                    }),
                    DeepseaScalarOp::IntSub => {
                        sa::Inst::IntegerSubtractYX(sa::DestYx { dest: dst, y, x })
                    }
                    DeepseaScalarOp::BitwiseAnd => {
                        sa::Inst::BitwiseAnd(sa::DestYx { dest: dst, y, x })
                    }
                    DeepseaScalarOp::ShiftLeft => {
                        sa::Inst::LogicalShiftLeftXByYPlaces(sa::DestYx { dest: dst, y, x })
                    }
                    DeepseaScalarOp::IntAdd | DeepseaScalarOp::HostTrap => {
                        sa::Inst::IntegerAdd(sa::DestYx { dest: dst, y, x })
                    }
                };
                Some(glc_pb::TensorCoreScalarAlu {
                    inst: Some(inst),
                    latency: Some(1),
                    ..glc_pb::TensorCoreScalarAlu::default()
                })
            };
            let sa0 = map_sa(s0);
            let sa1 = map_sa(s1);
            (sa0.is_some() || sa1.is_some()).then_some(
                glc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(glc_pb::ScalarSubBundle {
                    scalar_alu_0: sa0,
                    scalar_alu_1: sa1,
                }),
            )
        };

        let map_valu = |sl: &VectorAluSlot| -> Option<glc_pb::TensorCoreVectorAlu> {
            use glc_pb::tensor_core_vector_alu as va;
            if sl.opcode == 0 {
                return None;
            }
            let dest = Some(sl.dst_vreg);
            let x = Some(sl.src0_vreg);
            let y_vreg = Some(sl.src1_vreg);
            #[allow(clippy::cast_possible_truncation)]
            let op = TpuOpCode::from_byte(sl.opcode as u8).unwrap_or(TpuOpCode::AddF32);
            let inst = match op {
                TpuOpCode::SubF32 => va::Inst::VectorF32Subtract(va::DestXySrcYVreg {
                    dest,
                    x,
                    y_src: None,
                    y_vreg,
                }),
                TpuOpCode::MulF32 => va::Inst::VectorF32Multiply(va::DestXySrcYVreg {
                    dest,
                    x,
                    y_src: None,
                    y_vreg,
                }),
                TpuOpCode::MaxF32 => va::Inst::VectorF32Max(va::DestXySrcYVreg {
                    dest,
                    x,
                    y_src: None,
                    y_vreg,
                }),
                TpuOpCode::MinF32 => va::Inst::VectorF32Min(va::DestXySrcYVreg {
                    dest,
                    x,
                    y_src: None,
                    y_vreg,
                }),
                TpuOpCode::AddS32 => va::Inst::VectorS32Add(va::DestXySrcYVreg {
                    dest,
                    x,
                    y_src: None,
                    y_vreg,
                }),
                TpuOpCode::Convert => va::Inst::VectorConvertF32ToBf16(va::DestX { dest, x }),
                TpuOpCode::Rsqrt => va::Inst::F32ReciprocalSqrt(va::X { x }),
                TpuOpCode::ExpF32 => va::Inst::F32PowTwo(va::X { x }),
                TpuOpCode::Log => va::Inst::F32LogTwo(va::X { x }),
                TpuOpCode::TanhF32 => va::Inst::F32Tanh(va::X { x }),
                TpuOpCode::Sine => va::Inst::F32Sinq(va::X { x }),
                TpuOpCode::Cosine => va::Inst::F32Cosq(va::X { x }),
                _ => va::Inst::VectorF32Add(va::DestXySrcYVreg {
                    dest,
                    x,
                    y_src: None,
                    y_vreg,
                }),
            };
            Some(glc_pb::TensorCoreVectorAlu {
                inst: Some(inst),
                latency: Some(2),
                ..glc_pb::TensorCoreVectorAlu::default()
            })
        };

        let m0 = &b.matrix_slots[0];
        let x0 = &b.xlu_slots[0];
        let (vector_extended_0, vector_result_0) = if m0.opcode != 0 {
            use glc_pb::tensor_core_vector_extended as ve;
            let vex_inst = if (m0.flags & 0x0002) != 0 {
                ve::Inst::PushMatrixBf16(ve::VexSourceMxuTransposeTargetVariantVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default())
            } else if m0.precision_mode == 3 {
                ve::Inst::MatrixMultiplyIf8Bf16(
                    ve::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg {
                        mxu: Some(false),
                        v0_x: Some(u32::from(m0.lhs_vreg)),
                        v0_y_vreg: Some(u32::from(m0.rhs_vreg)),
                        ..ve::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default()
                    },
                )
            } else if m0.precision_mode == 0 {
                ve::Inst::MatrixMultiplyBf16(
                    ve::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg {
                        mxu: Some(false),
                        v0_x: Some(u32::from(m0.lhs_vreg)),
                        v0_y_vreg: Some(u32::from(m0.rhs_vreg)),
                        ..ve::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default()
                    },
                )
            } else {
                ve::Inst::MatrixMultiplyF32Rounded(
                    ve::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg {
                        mxu: Some(false),
                        v0_x: Some(u32::from(m0.lhs_vreg)),
                        v0_y_vreg: Some(u32::from(m0.rhs_vreg)),
                        ..ve::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default()
                    },
                )
            };
            (
                Some(glc_pb::TensorCoreVectorExtended {
                    inst: Some(vex_inst),
                    latency: Some(10),
                    ..glc_pb::TensorCoreVectorExtended::default()
                }),
                Some(glc_pb::TensorCoreVectorResult {
                    inst: Some(glc_pb::tensor_core_vector_result::Inst::PopMxuResult(
                        glc_pb::tensor_core_vector_result::PopMxuResult {
                            unit: Some(0),
                            dest: Some(u32::from(m0.acc_vreg)),
                        },
                    )),
                    latency: Some(1),
                    ..glc_pb::TensorCoreVectorResult::default()
                }),
            )
        } else if x0.opcode != 0 {
            use glc_pb::tensor_core_vector_extended as ve;
            let vex_inst = if x0.perm_mode == 1 {
                ve::Inst::TransposeStartEnd(ve::VexSourceXluUnitMatrixWidthVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default())
            } else if x0.perm_mode == 3 {
                ve::Inst::XlaneAddF32(
                    ve::VexSourceXluUnitVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default(),
                )
            } else {
                ve::Inst::Permute(
                    ve::VexSourceXluUnitVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default(),
                )
            };
            (
                Some(glc_pb::TensorCoreVectorExtended {
                    inst: Some(vex_inst),
                    latency: Some(4),
                    ..glc_pb::TensorCoreVectorExtended::default()
                }),
                Some(glc_pb::TensorCoreVectorResult {
                    inst: Some(glc_pb::tensor_core_vector_result::Inst::TransposeResult(
                        glc_pb::tensor_core_vector_result::TransposeResult {
                            unit: Some(0),
                            dest: Some(u32::from(x0.dst_vreg)),
                        },
                    )),
                    latency: Some(1),
                    ..glc_pb::TensorCoreVectorResult::default()
                }),
            )
        } else {
            (None, None)
        };

        let vector_load_0 =
            ((b.bundle_flags & 0x0100) != 0 || b.dma_slot.dst_space == 1).then(|| {
                glc_pb::TensorCoreVectorLoad {
                inst: Some(glc_pb::tensor_core_vector_load::Inst::VectorLoad(
                    glc_pb::tensor_core_vector_load::DestVregStrideSublaneMaskOffset {
                        dest_vreg: Some(b.vector_slots[0].dst_vreg),
                        ..glc_pb::tensor_core_vector_load::DestVregStrideSublaneMaskOffset::default(
                        )
                    },
                )),
                latency: Some(2),
                ..glc_pb::TensorCoreVectorLoad::default()
            }
            });

        let vector_store =
            ((b.bundle_flags & 0x0200) != 0 || b.dma_slot.src_space == 1).then(|| {
                glc_pb::TensorCoreVectorStore {
                    inst: Some(glc_pb::tensor_core_vector_store::Inst::VectorStore(
                        glc_pb::tensor_core_vector_store::SourceVregStrideSublaneMaskOffset {
                            source_vreg: Some(b.vector_slots[0].src0_vreg),
                            ..glc_pb::tensor_core_vector_store::SourceVregStrideSublaneMaskOffset::default()
                        },
                    )),
                    latency: Some(2),
                    ..glc_pb::TensorCoreVectorStore::default()
                }
            });

        let vector_misc = if DeepseaScalarOp::from_raw(s0.opcode) == DeepseaScalarOp::HostTrap {
            Some(glc_pb::TensorCoreVectorMisc {
                inst: Some(glc_pb::tensor_core_vector_misc::Inst::CoreInterrupt(
                    glc_pb::tensor_core_vector_misc::Operand { operand: Some(5) },
                )),
                ..glc_pb::TensorCoreVectorMisc::default()
            })
        } else if b.dma_slot.collective_op != 0 {
            Some(glc_pb::TensorCoreVectorMisc {
                inst: Some(glc_pb::tensor_core_vector_misc::Inst::AtomicRemoteAdd(
                    glc_pb::tensor_core_vector_misc::DestinationAddressOperand {
                        destination_address: None,
                        operand: Some(5),
                    },
                )),
                ..glc_pb::TensorCoreVectorMisc::default()
            })
        } else if DeepseaScalarOp::from_raw(s0.opcode) == DeepseaScalarOp::SyncWait {
            Some(glc_pb::TensorCoreVectorMisc {
                inst: Some(glc_pb::tensor_core_vector_misc::Inst::SyncDone(
                    glc_pb::tensor_core_vector_misc::SyncFlagNumber {
                        sync_flag_number: None,
                    },
                )),
                ..glc_pb::TensorCoreVectorMisc::default()
            })
        } else if b.stall_cycles != 0 {
            Some(glc_pb::TensorCoreVectorMisc {
                inst: Some(glc_pb::tensor_core_vector_misc::Inst::DelayShortImmediate(
                    glc_pb::tensor_core_vector_misc::DelayCycles {
                        delay_cycles: Some(u32::from(b.stall_cycles)),
                    },
                )),
                ..glc_pb::TensorCoreVectorMisc::default()
            })
        } else {
            None
        };

        let imm0 = if b.immediates[0] != 0 {
            b.immediates[0]
        } else {
            s0.imm32
        };
        let imm1 = if b.immediates[1] != 0 {
            b.immediates[1]
        } else {
            u32::from(b.vector_slots[0].opcode)
        };
        let imm2 = if b.immediates[2] != 0 {
            b.immediates[2]
        } else {
            b.vector_slots[0].dst_vreg
        };
        let imm3 = if b.immediates[3] != 0 {
            b.immediates[3]
        } else {
            b.dma_slot.sync_flag_id
        };

        pb_bundles.push(GhostliteTensorCoreBundleProto {
            scalar_instruction,
            immediates: Some(glc_pb::TensorCoreImmediates {
                imm_0: Some(imm0),
                imm_1: Some(imm1),
                imm_2: Some(imm2),
                imm_3: Some(imm3),
                imm_4: Some(b.immediates[4]),
                imm_5: Some(b.immediates[5]),
                ..glc_pb::TensorCoreImmediates::default()
            }),
            vector_scalar: None,
            vector_alu_0: map_valu(&b.vector_slots[0]),
            vector_alu_1: map_valu(&b.vector_slots[1]),
            vector_alu_2: None,
            vector_alu_3: None,
            vector_store,
            vector_load_0,
            vector_load_1: None,
            vector_misc,
            vector_extended_0,
            vector_extended_1: None,
            vector_result_0,
            vector_result_1: None,
        });
    }
    GhostliteTensorCoreProgramProto {
        bundles: pb_bundles,
    }
}

/// Lowers a slice of [`LloBundle`]s into an `asic_sw.deepsea.gxc.gfc.isa.TensorCoreProgram` (`gfc`, Ironwood `v7x`).
///
/// # Arguments
///
/// * `bundles` - Architectural [`LloBundle`] slice.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn lower_bundles_to_ironwood_program(bundles: &[LloBundle]) -> IronwoodTensorCoreProgramProto {
    let mut pb_bundles = Vec::with_capacity(bundles.len());
    for b in bundles {
        let s0 = &b.scalar_slots[0];
        let s1 = &b.scalar_slots[1];
        let scalar_instruction = if b.dma_slot.dma_opcode != 0 && s0.opcode == 0 {
            let dma_inst = if b.dma_slot.collective_op != 0 {
                gfc_pb::tensor_core_dma::Inst::GeneralDma(gfc_pb::tensor_core_dma::GeneralDma {
                    dma_sreg_source_offset: Some(u32::from(s0.src0_sreg)),
                    dma_sreg_dest_offset: Some(u32::from(s0.dst_sreg)),
                    dest_sync_flags_vs1: Some(b.dma_slot.sync_flag_id),
                    destination_id: Some(u32::from(b.dma_slot.collective_op)),
                    ..gfc_pb::tensor_core_dma::GeneralDma::default()
                })
            } else {
                gfc_pb::tensor_core_dma::Inst::SimpleDma(gfc_pb::tensor_core_dma::SimpleDma {
                    dma_sreg_source_offset: Some(u32::from(s0.src0_sreg)),
                    dma_sreg_dest_offset: Some(u32::from(s0.dst_sreg)),
                    ..gfc_pb::tensor_core_dma::SimpleDma::default()
                })
            };
            Some(gfc_pb::tensor_core_bundle::ScalarInstruction::Dma(
                gfc_pb::TensorCoreDma {
                    inst: Some(dma_inst),
                    latency: Some(12),
                    ..gfc_pb::TensorCoreDma::default()
                },
            ))
        } else {
            use gfc_pb::tensor_core_scalar_alu as sa;
            let map_sa = |sl: &ScalarAluSlot| -> Option<gfc_pb::TensorCoreScalarAlu> {
                let dst = Some(u32::from(sl.dst_sreg));
                let x = Some(u32::from(sl.src0_sreg));
                let y = Some(i32::from(sl.src1_sreg & 31));
                let inst = match DeepseaScalarOp::from_raw(sl.opcode) {
                    DeepseaScalarOp::Nop => return None,
                    DeepseaScalarOp::Halt => sa::Inst::Halt(sa::Empty {}),
                    DeepseaScalarOp::MoveImm => sa::Inst::MoveY(sa::DestY {
                        dest: dst,
                        y: Some(CommonScalarY::Imm1Imm0 as i32),
                    }),
                    DeepseaScalarOp::BranchRelative | DeepseaScalarOp::BranchCond => {
                        sa::Inst::BranchRelative(sa::DelaySlots {
                            delay_slots: Some(3),
                        })
                    }
                    DeepseaScalarOp::SyncWait => sa::Inst::Delay(sa::DelayCount {
                        delay_count: Some(sl.imm32.max(1)),
                    }),
                    DeepseaScalarOp::IntSub => {
                        sa::Inst::IntegerSubtractYX(sa::DestYx { dest: dst, y, x })
                    }
                    DeepseaScalarOp::BitwiseAnd => {
                        sa::Inst::BitwiseAnd(sa::DestYx { dest: dst, y, x })
                    }
                    DeepseaScalarOp::ShiftLeft => {
                        sa::Inst::LogicalShiftLeftXByYPlaces(sa::DestYx { dest: dst, y, x })
                    }
                    DeepseaScalarOp::IntAdd | DeepseaScalarOp::HostTrap => {
                        sa::Inst::IntegerAdd(sa::DestYx { dest: dst, y, x })
                    }
                };
                Some(gfc_pb::TensorCoreScalarAlu {
                    inst: Some(inst),
                    latency: Some(1),
                    ..gfc_pb::TensorCoreScalarAlu::default()
                })
            };
            let sa0 = map_sa(s0);
            let sa1 = map_sa(s1);
            (sa0.is_some() || sa1.is_some()).then_some(
                gfc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(gfc_pb::ScalarSubBundle {
                    scalar_alu_0: sa0,
                    scalar_alu_1: sa1,
                }),
            )
        };

        #[allow(clippy::cast_possible_wrap)]
        let pred_slot = if b.pred_mask == 0x0001 {
            gfc_pb::PredicationSlot::Always as i32
        } else {
            b.pred_mask.trailing_zeros().min(13) as i32
        };
        let predicates = Some(gfc_pb::TensorCorePredicates {
            pred_0: Some(pred_slot),
            pred_0_inversion: Some(b.pred_mask == 0),
            ..gfc_pb::TensorCorePredicates::default()
        });

        let map_valu = |sl: &VectorAluSlot| -> Option<gfc_pb::TensorCoreVectorAlu> {
            use gfc_pb::tensor_core_vector_alu as va;
            if sl.opcode == 0 {
                return None;
            }
            let dest = Some(sl.dst_vreg);
            let x = Some(sl.src0_vreg);
            let y_vreg = Some(sl.src1_vreg);
            #[allow(clippy::cast_possible_truncation)]
            let op = TpuOpCode::from_byte(sl.opcode as u8).unwrap_or(TpuOpCode::AddF32);
            let inst = match op {
                TpuOpCode::SubF32 => va::Inst::VectorF32Subtract(va::DestXySrcYVreg {
                    dest,
                    x,
                    y_src: None,
                    y_vreg,
                }),
                TpuOpCode::MulF32 => va::Inst::VectorF32Multiply(va::DestXySrcYVreg {
                    dest,
                    x,
                    y_src: None,
                    y_vreg,
                }),
                TpuOpCode::Convert => {
                    if sl.element_type == (ElementType::F4E2M1Fn as u8) {
                        va::Inst::PackF32ToExmyCompressed(va::DestXySrcYVreg {
                            dest,
                            x,
                            y_src: None,
                            y_vreg,
                        })
                    } else if sl.element_type == (ElementType::F8E4M3Fn as u8) {
                        va::Inst::VectorConvertF32ToE4m3(va::DestX { dest, x })
                    } else {
                        va::Inst::VectorConvertF32ToBf16(va::DestX { dest, x })
                    }
                }
                TpuOpCode::Rsqrt => va::Inst::F32ReciprocalSqrt(va::X { x }),
                TpuOpCode::ExpF32 => va::Inst::F32PowTwo(va::X { x }),
                TpuOpCode::TanhF32 => va::Inst::F32Tanh(va::X { x }),
                _ => va::Inst::VectorF32Add(va::DestXySrcYVreg {
                    dest,
                    x,
                    y_src: None,
                    y_vreg,
                }),
            };
            Some(gfc_pb::TensorCoreVectorAlu {
                inst: Some(inst),
                latency: Some(2),
                ..gfc_pb::TensorCoreVectorAlu::default()
            })
        };

        let m0 = &b.matrix_slots[0];
        let x0 = &b.xlu_slots[0];
        let (vector_extended_0, vector_result_0) = if m0.opcode != 0 {
            use gfc_pb::tensor_core_vector_extended as ve;
            let vex_inst = if (m0.flags & 0x0002) != 0 {
                ve::Inst::PushMatrixBf16(ve::VexSourceMxuTransposeTargetVariantVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default())
            } else {
                match m0.precision_mode {
                    0 => ve::Inst::MatrixMultiplyBf16(ve::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVregMrbDest {
                        mxu: Some(false),
                        v0_x: Some(u32::from(m0.lhs_vreg)),
                        v0_y_vreg: Some(u32::from(m0.rhs_vreg)),
                        ..ve::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVregMrbDest::default()
                    }),
                    3 | 5 => ve::Inst::MatrixMultiplyE4m3(ve::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVregMrbDest {
                        mxu: Some(false),
                        v0_x: Some(u32::from(m0.lhs_vreg)),
                        v0_y_vreg: Some(u32::from(m0.rhs_vreg)),
                        ..ve::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVregMrbDest::default()
                    }),
                    4 => ve::Inst::MatrixMultiplyE5m2(ve::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVregMrbDest {
                        mxu: Some(false),
                        v0_x: Some(u32::from(m0.lhs_vreg)),
                        v0_y_vreg: Some(u32::from(m0.rhs_vreg)),
                        ..ve::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVregMrbDest::default()
                    }),
                    _ => ve::Inst::MatrixMultiplyF32Rounded(ve::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVregMrbDest {
                        mxu: Some(false),
                        v0_x: Some(u32::from(m0.lhs_vreg)),
                        v0_y_vreg: Some(u32::from(m0.rhs_vreg)),
                        ..ve::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVregMrbDest::default()
                    }),
                }
            };
            (
                Some(gfc_pb::TensorCoreVectorExtended {
                    inst: Some(vex_inst),
                    latency: Some(10),
                    ..gfc_pb::TensorCoreVectorExtended::default()
                }),
                Some(gfc_pb::TensorCoreVectorResult {
                    inst: Some(gfc_pb::tensor_core_vector_result::Inst::PopMxuResult(
                        gfc_pb::tensor_core_vector_result::PopMxuResult {
                            unit: Some(0),
                            mrb_address: Some(0),
                            dest: Some(u32::from(m0.acc_vreg)),
                        },
                    )),
                    latency: Some(1),
                    ..gfc_pb::TensorCoreVectorResult::default()
                }),
            )
        } else if x0.opcode != 0 {
            use gfc_pb::tensor_core_vector_extended as ve;
            let vex_inst = if x0.perm_mode == 1 {
                ve::Inst::TransposeStartEnd(ve::VexSourceXluUnitMatrixWidthVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default())
            } else {
                ve::Inst::Permute(
                    ve::VexSourceXluUnitVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default(),
                )
            };
            (
                Some(gfc_pb::TensorCoreVectorExtended {
                    inst: Some(vex_inst),
                    latency: Some(4),
                    ..gfc_pb::TensorCoreVectorExtended::default()
                }),
                Some(gfc_pb::TensorCoreVectorResult {
                    inst: Some(gfc_pb::tensor_core_vector_result::Inst::TransposeResult(
                        gfc_pb::tensor_core_vector_result::TransposeResult {
                            unit: Some(1),
                            dest: Some(u32::from(x0.dst_vreg)),
                        },
                    )),
                    latency: Some(1),
                    ..gfc_pb::TensorCoreVectorResult::default()
                }),
            )
        } else {
            (None, None)
        };

        let vector_load_0 =
            ((b.bundle_flags & 0x0100) != 0 || b.dma_slot.dst_space == 1).then(|| {
                gfc_pb::TensorCoreVectorLoad {
                inst: Some(gfc_pb::tensor_core_vector_load::Inst::VectorLoad(
                    gfc_pb::tensor_core_vector_load::DestVregStrideSublaneMaskOffset {
                        dest_vreg: Some(b.vector_slots[0].dst_vreg),
                        ..gfc_pb::tensor_core_vector_load::DestVregStrideSublaneMaskOffset::default(
                        )
                    },
                )),
                latency: Some(2),
                ..gfc_pb::TensorCoreVectorLoad::default()
            }
            });

        let vector_store =
            ((b.bundle_flags & 0x0200) != 0 || b.dma_slot.src_space == 1).then(|| {
                gfc_pb::TensorCoreVectorStore {
                    inst: Some(gfc_pb::tensor_core_vector_store::Inst::VectorStore(
                        gfc_pb::tensor_core_vector_store::SourceVregStrideSublaneMaskOffset {
                            source_vreg: Some(b.vector_slots[0].src0_vreg),
                            ..gfc_pb::tensor_core_vector_store::SourceVregStrideSublaneMaskOffset::default()
                        },
                    )),
                    latency: Some(2),
                    ..gfc_pb::TensorCoreVectorStore::default()
                }
            });

        let vector_misc = if DeepseaScalarOp::from_raw(s0.opcode) == DeepseaScalarOp::HostTrap {
            Some(gfc_pb::TensorCoreVectorMisc {
                inst: Some(gfc_pb::tensor_core_vector_misc::Inst::CoreInterrupt(
                    gfc_pb::tensor_core_vector_misc::Operand { operand: Some(5) },
                )),
                ..gfc_pb::TensorCoreVectorMisc::default()
            })
        } else if b.dma_slot.collective_op != 0 {
            Some(gfc_pb::TensorCoreVectorMisc {
                inst: Some(gfc_pb::tensor_core_vector_misc::Inst::AtomicRemoteAdd(
                    gfc_pb::tensor_core_vector_misc::DestinationAddressOperand {
                        destination_address: None,
                        operand: Some(5),
                    },
                )),
                ..gfc_pb::TensorCoreVectorMisc::default()
            })
        } else if DeepseaScalarOp::from_raw(s0.opcode) == DeepseaScalarOp::SyncWait {
            Some(gfc_pb::TensorCoreVectorMisc {
                inst: Some(gfc_pb::tensor_core_vector_misc::Inst::SyncDone(
                    gfc_pb::tensor_core_vector_misc::DisableTraceSyncFlagNumber::default(),
                )),
                ..gfc_pb::TensorCoreVectorMisc::default()
            })
        } else if b.stall_cycles != 0 {
            Some(gfc_pb::TensorCoreVectorMisc {
                inst: Some(gfc_pb::tensor_core_vector_misc::Inst::DelayShortImmediate(
                    gfc_pb::tensor_core_vector_misc::DelayCycles {
                        delay_cycles: Some(u32::from(b.stall_cycles)),
                    },
                )),
                ..gfc_pb::TensorCoreVectorMisc::default()
            })
        } else {
            None
        };

        let imm0 = if b.immediates[0] != 0 {
            b.immediates[0]
        } else {
            s0.imm32
        };
        let imm1 = if b.immediates[1] != 0 {
            b.immediates[1]
        } else {
            u32::from(b.vector_slots[0].opcode)
        };
        let imm2 = if b.immediates[2] != 0 {
            b.immediates[2]
        } else {
            b.vector_slots[0].dst_vreg
        };
        let imm3 = if b.immediates[3] != 0 {
            b.immediates[3]
        } else {
            b.dma_slot.sync_flag_id
        };

        pb_bundles.push(IronwoodTensorCoreBundleProto {
            scalar_instruction,
            predicates,
            immediates: Some(gfc_pb::TensorCoreImmediates {
                imm_0: Some(imm0),
                imm_1: Some(imm1),
                imm_2: Some(imm2),
                imm_3: Some(imm3),
                imm_4: Some(b.immediates[4]),
                imm_5: Some(b.immediates[5]),
                ..gfc_pb::TensorCoreImmediates::default()
            }),
            vector_scalar: None,
            vector_alu_0: map_valu(&b.vector_slots[0]),
            vector_alu_1: map_valu(&b.vector_slots[1]),
            vector_alu_2: None,
            vector_alu_3: None,
            vector_store,
            vector_load_0,
            vector_load_1: None,
            vector_misc,
            vector_extended_0,
            vector_extended_1: None,
            vector_result_0,
            vector_result_1: None,
        });
    }
    IronwoodTensorCoreProgramProto {
        bundles: pb_bundles,
    }
}
