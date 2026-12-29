//! Stage-2 `IMEM` binary bitstream encoders/decoders for `Jellyfish`, `Pufferfish`, and `Viperfish`.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Packs a little-endian byte slice (`<= 64` bytes) into `u32` words keyed `"raw_w0".."raw_w15"`.
///
/// # Arguments
///
/// * `bytes` - Raw hardware bundle bytes.
pub(super) fn pack_raw_words_map(bytes: &[u8]) -> BTreeMap<String, u32> {
    let mut map = BTreeMap::new();
    let word_count = bytes.len().div_ceil(4);
    for w_idx in 0..word_count {
        let base = w_idx * 4;
        let mut w_bytes = [0_u8; 4];
        for (i, dst) in w_bytes.iter_mut().enumerate() {
            *dst = bytes.get(base + i).copied().unwrap_or(0);
        }
        map.insert(format!("raw_w{w_idx}"), u32::from_le_bytes(w_bytes));
    }
    map
}

/// Restores raw hardware bundle bytes from `"raw_w0".."raw_wN"` if present in `map`.
///
/// # Arguments
///
/// * `map` - `resource_usage` map on a protobuf sub-message.
/// * `out` - Destination byte buffer initialized from `map` when `"raw_w0"` exists.
pub(super) fn unpack_raw_words_map(map: &BTreeMap<String, u32>, out: &mut [u8]) -> bool {
    if !map.contains_key("raw_w0") {
        return false;
    }
    let word_count = out.len().div_ceil(4);
    for w_idx in 0..word_count {
        let word = map
            .get(&format!("raw_w{w_idx}"))
            .copied()
            .unwrap_or(0)
            .to_le_bytes();
        let base = w_idx * 4;
        for (i, &src_b) in word.iter().enumerate() {
            out.get_mut(base + i).into_iter().for_each(|d| *d = src_b);
        }
    }
    true
}

/// Encodes a `platforms_deepsea.jellyfish.isa.Program` into `128`-byte `0x55`-framed HBM `IMEM` cachelines.
///
/// # Arguments
///
/// * `program` - Source [`JellyfishIsaProgramProto`].
/// * `is_dragonfish` - `true` for `dfc` (`v3`), `false` for `jfc` (`v2`).
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `program.bundles` is empty.
#[allow(clippy::too_many_lines)]
pub fn encode_jellyfish_program_to_imem(
    program: &JellyfishIsaProgramProto,
    is_dragonfish: bool,
) -> LibTpuResult<Vec<u8>> {
    let fam = if is_dragonfish { "dfc" } else { "jfc" };
    if program.bundles.is_empty() {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from(fam),
            0,
            String::from("tensorcore"),
            String::from("bundles"),
            0,
            String::from("Cannot encode empty Jellyfish/Dragonfish program"),
        ));
    }
    let mut raw_lookup: BTreeMap<usize, ([u8; 41], u8)> = BTreeMap::new();
    if let Some(ann) = &program.annotations {
        for bt in &ann.branch_targets {
            if let Some(b_idx) = bt.bundle_index.and_then(|i| usize::try_from(i).ok())
                && bt.power.len() == 11
            {
                let mut buf44 = [0_u8; 44];
                for (wi, &pw) in bt.power.iter().enumerate() {
                    #[allow(clippy::cast_sign_loss)]
                    let wb = (pw as u32).to_le_bytes();
                    buf44
                        .get_mut(wi * 4..wi * 4 + 4)
                        .into_iter()
                        .for_each(|dst| dst.copy_from_slice(&wb));
                }
                let mut arr41 = [0_u8; 41];
                arr41.copy_from_slice(buf44.get(..41).unwrap_or(&[0_u8; 41]));
                let pad = buf44.get(41).copied().unwrap_or(0);
                raw_lookup.insert(b_idx, (arr41, pad));
            }
        }
    }

    let chunk_count = program.bundles.len().div_ceil(3);
    let mut out = Vec::with_capacity(chunk_count * 128);
    for c_idx in 0..chunk_count {
        let mut chunk_bundles = [JellyfishBundleBytes([0_u8; 41]); 3];
        let mut pads = [0_u8; 3];
        for slot_i in 0..3 {
            let b_idx = c_idx * 3 + slot_i;
            if let Some(&(raw41, pad)) = raw_lookup.get(&b_idx) {
                chunk_bundles
                    .get_mut(slot_i)
                    .into_iter()
                    .for_each(|dst| *dst = JellyfishBundleBytes(raw41));
                pads.get_mut(slot_i).into_iter().for_each(|dst| *dst = pad);
            } else if let Some(pb) = program.bundles.get(b_idx) {
                let mut raw41 = [0_u8; 41];
                let pred0 = pb
                    .scalar_0
                    .as_ref()
                    .and_then(|s| s.predication.as_ref())
                    .and_then(|p| p.reg)
                    .unwrap_or(0)
                    .clamp(0, 15);
                #[allow(clippy::cast_sign_loss)]
                let pred_u64 = (pred0 as u64) & 0x1F;
                let _ = write_bundle_bitfield(&mut raw41, 13, 5, pred_u64);
                let s0_op = pb
                    .scalar_0
                    .as_ref()
                    .and_then(|s| s.opcode)
                    .unwrap_or(0)
                    .clamp(0, 63);
                #[allow(clippy::cast_sign_loss)]
                let _ = write_bundle_bitfield(&mut raw41, 0, 6, s0_op as u64);
                let s1_op = pb
                    .scalar_1
                    .as_ref()
                    .and_then(|s| s.opcode)
                    .unwrap_or(0)
                    .clamp(0, 63);
                #[allow(clippy::cast_sign_loss)]
                let _ = write_bundle_bitfield(&mut raw41, 6, 6, s1_op as u64);
                let _ = write_bundle_bitfield(&mut raw41, 12, 1, u64::from(is_dragonfish));
                let v0_op = pb
                    .vector_alu_0
                    .as_ref()
                    .and_then(|v| v.opcode)
                    .unwrap_or(0)
                    .clamp(0, 63);
                #[allow(clippy::cast_sign_loss)]
                let _ = write_bundle_bitfield(&mut raw41, 64, 6, v0_op as u64);
                let v0_dst = pb
                    .vector_alu_0
                    .as_ref()
                    .and_then(|v| v.destination)
                    .unwrap_or(0)
                    .clamp(0, 31);
                #[allow(clippy::cast_sign_loss)]
                let _ = write_bundle_bitfield(&mut raw41, 70, 5, v0_dst as u64);
                let v0_x = pb
                    .vector_alu_0
                    .as_ref()
                    .and_then(|v| v.x_reg)
                    .unwrap_or(0)
                    .clamp(0, 31);
                #[allow(clippy::cast_sign_loss)]
                let _ = write_bundle_bitfield(&mut raw41, 75, 5, v0_x as u64);
                let v0_y = pb
                    .vector_alu_0
                    .as_ref()
                    .and_then(|v| v.y_reg)
                    .unwrap_or(0)
                    .clamp(0, 31);
                #[allow(clippy::cast_sign_loss)]
                let _ = write_bundle_bitfield(&mut raw41, 90, 5, v0_y as u64);

                let vex_present = u64::from(pb.vector_extended.is_some());
                let vex_op = pb
                    .vector_extended
                    .as_ref()
                    .and_then(|ve| ve.opcode)
                    .unwrap_or(0)
                    .clamp(0, 63);
                let _ = write_bundle_bitfield(&mut raw41, 95, 1, vex_present);
                #[allow(clippy::cast_sign_loss)]
                let _ = write_bundle_bitfield(&mut raw41, 96, 6, vex_op as u64);
                let vres_dst = pb
                    .vector_result
                    .as_ref()
                    .and_then(|vr| vr.destination)
                    .unwrap_or(0)
                    .clamp(0, 31);
                #[allow(clippy::cast_sign_loss)]
                let _ = write_bundle_bitfield(&mut raw41, 102, 5, vres_dst as u64);
                let misc_op = pb
                    .misc
                    .as_ref()
                    .and_then(|m| m.opcode)
                    .unwrap_or(0)
                    .clamp(0, 31);
                #[allow(clippy::cast_sign_loss)]
                let _ = write_bundle_bitfield(&mut raw41, 107, 5, misc_op as u64);

                let _ =
                    write_bundle_bitfield(&mut raw41, 160, 32, u64::from(pb.imm_0.unwrap_or(0)));
                let _ =
                    write_bundle_bitfield(&mut raw41, 192, 32, u64::from(pb.imm_1.unwrap_or(0)));
                let _ =
                    write_bundle_bitfield(&mut raw41, 224, 32, u64::from(pb.imm_2.unwrap_or(0)));
                let _ =
                    write_bundle_bitfield(&mut raw41, 256, 32, u64::from(pb.imm_5.unwrap_or(0)));
                let _ = write_bundle_bitfield(&mut raw41, 322, 1, 1);
                chunk_bundles
                    .get_mut(slot_i)
                    .into_iter()
                    .for_each(|dst| *dst = JellyfishBundleBytes(raw41));
            }
        }
        out.extend_from_slice(&encode_jellyfish_hbm_chunk(&DecodedJellyfishHbmChunk {
            bundles: chunk_bundles,
            trailing_pads: pads,
        }));
    }
    Ok(out)
}

/// Decodes `128`-byte `0x55`-framed HBM `IMEM` cachelines into a `platforms_deepsea.jellyfish.isa.Program`.
///
/// # Arguments
///
/// * `imem` - Raw `128`-byte-aligned `Jellyfish` / `Dragonfish` `IMEM` slice.
/// * `is_dragonfish` - `true` for `dfc`, `false` for `jfc`.
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `imem` is empty, misaligned, or fails `0x55` framing.
#[allow(clippy::too_many_lines)]
pub fn decode_imem_to_jellyfish_program(
    imem: &[u8],
    is_dragonfish: bool,
) -> LibTpuResult<JellyfishIsaProgramProto> {
    let fam = if is_dragonfish { "dfc" } else { "jfc" };
    if imem.is_empty() || (imem.len() % 128) != 0 {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from(fam),
            0,
            String::from("tensorcore"),
            String::from("imem_len"),
            u64::try_from(imem.len()).unwrap_or(0),
            String::from("Jellyfish/Dragonfish IMEM must be a non-empty multiple of 128 bytes"),
        ));
    }
    let mut bundles = Vec::with_capacity((imem.len() / 128) * 3);
    let mut branch_targets = Vec::with_capacity((imem.len() / 128) * 3);
    for (c_idx, chunk) in imem.chunks_exact(128).enumerate() {
        let dec = decode_jellyfish_hbm_chunk(chunk, u64::try_from(c_idx).unwrap_or(0))?;
        for (slot_i, jb) in dec.bundles.iter().enumerate() {
            let b_idx = c_idx * 3 + slot_i;
            let raw = &jb.0;
            #[allow(clippy::cast_possible_truncation)]
            let s0_op = read_bundle_bitfield(raw, 0, 6).unwrap_or(0) as i32;
            #[allow(clippy::cast_possible_truncation)]
            let s1_op = read_bundle_bitfield(raw, 6, 6).unwrap_or(0) as i32;
            #[allow(clippy::cast_possible_truncation)]
            let pred0 = read_bundle_bitfield(raw, 13, 5).unwrap_or(0) as i32;
            #[allow(clippy::cast_possible_truncation)]
            let v0_op = read_bundle_bitfield(raw, 64, 6).unwrap_or(0) as i32;
            #[allow(clippy::cast_possible_truncation)]
            let v0_dst = read_bundle_bitfield(raw, 70, 5).unwrap_or(0) as i32;
            #[allow(clippy::cast_possible_truncation)]
            let v0_x = read_bundle_bitfield(raw, 75, 5).unwrap_or(0) as i32;
            #[allow(clippy::cast_possible_truncation)]
            let v0_y = read_bundle_bitfield(raw, 90, 5).unwrap_or(0) as i32;
            let vex_present = read_bundle_bitfield(raw, 95, 1).unwrap_or(0) != 0;
            #[allow(clippy::cast_possible_truncation)]
            let vex_op = read_bundle_bitfield(raw, 96, 6).unwrap_or(0) as i32;
            #[allow(clippy::cast_possible_truncation)]
            let vres_dst = read_bundle_bitfield(raw, 102, 5).unwrap_or(0) as i32;
            #[allow(clippy::cast_possible_truncation)]
            let misc_op = read_bundle_bitfield(raw, 107, 5).unwrap_or(0) as i32;
            #[allow(clippy::cast_possible_truncation)]
            let imm0 = read_bundle_bitfield(raw, 160, 32).unwrap_or(0) as u32;
            #[allow(clippy::cast_possible_truncation)]
            let imm1 = read_bundle_bitfield(raw, 192, 32).unwrap_or(0) as u32;
            #[allow(clippy::cast_possible_truncation)]
            let imm2 = read_bundle_bitfield(raw, 224, 32).unwrap_or(0) as u32;
            #[allow(clippy::cast_possible_truncation)]
            let imm5 = read_bundle_bitfield(raw, 256, 32).unwrap_or(0) as u32;

            let pred = (pred0 != 0).then_some(jf_pb::Predication {
                reg: Some(pred0.min(14)),
                value: Some(true),
            });
            let scalar_0 = (s0_op != 0).then_some(jf_pb::ScalarInstruction {
                opcode: Some(s0_op),
                predication: pred,
                ..jf_pb::ScalarInstruction::default()
            });
            let scalar_1 = (s1_op != 0).then_some(jf_pb::ScalarInstruction {
                opcode: Some(s1_op),
                predication: pred,
                ..jf_pb::ScalarInstruction::default()
            });
            let vector_alu_0 = (v0_op != 0 || imm1 != 0).then_some(jf_pb::VectorAluInstruction {
                opcode: Some(v0_op),
                destination: Some(v0_dst),
                x_reg: Some(v0_x),
                y_reg: Some(v0_y),
                predication: pred,
                ..jf_pb::VectorAluInstruction::default()
            });
            let vector_extended = vex_present.then_some(jf_pb::VectorExtendedInstruction {
                opcode: Some(vex_op),
                data: Some(v0_x),
                mxu_num: Some(0),
                predication: pred,
                ..jf_pb::VectorExtendedInstruction::default()
            });
            let vector_result = vex_present.then_some(jf_pb::VectorResultInstruction {
                opcode: Some(if vex_op <= 12 {
                    jf_pb::VectorResultOpcode::MatrixResult as i32
                } else {
                    jf_pb::VectorResultOpcode::TransposeRpuResult as i32
                }),
                destination: Some(vres_dst),
                mxu_num: Some(0),
                predication: pred,
                ..jf_pb::VectorResultInstruction::default()
            });
            let misc = (misc_op != 0).then_some(jf_pb::MiscInstruction {
                opcode: Some(misc_op),
                predication: pred,
                ..jf_pb::MiscInstruction::default()
            });

            let mut buf44 = [0_u8; 44];
            buf44
                .get_mut(..41)
                .into_iter()
                .for_each(|dst| dst.copy_from_slice(raw));
            buf44[41] = dec.trailing_pads.get(slot_i).copied().unwrap_or(0);
            let mut power = Vec::with_capacity(11);
            for w in buf44.chunks_exact(4) {
                let mut wb = [0_u8; 4];
                wb.copy_from_slice(w);
                #[allow(clippy::cast_possible_wrap)]
                power.push(u32::from_le_bytes(wb) as i32);
            }
            branch_targets.push(jf_pb::BranchTargetAnnotation {
                bundle_index: Some(i64::try_from(b_idx).unwrap_or(0)),
                power,
            });

            bundles.push(JellyfishIsaBundleProto {
                scalar_0,
                scalar_1,
                imm_0: Some(imm0),
                imm_1: Some(imm1),
                imm_2: Some(imm2),
                imm_4: Some(u32::from(is_dragonfish) << 16),
                imm_5: Some(imm5),
                vector_alu_0,
                vector_extended,
                vector_result,
                misc,
                ..JellyfishIsaBundleProto::default()
            });
        }
    }
    Ok(JellyfishIsaProgramProto {
        bundles,
        annotations: Some(jf_pb::Annotations {
            branch_targets,
            branches: Vec::new(),
            overlays: Vec::new(),
        }),
    })
}

/// Encodes an `asic_sw.deepsea.pxc.isa.TensorCoreProgram` into `512`-byte `0x55`-framed HBM `IMEM` chunks.
///
/// # Arguments
///
/// * `program` - Source [`PufferfishTensorCoreProgramProto`].
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `program.bundles` is empty.
#[allow(clippy::too_many_lines)]
pub fn encode_pufferfish_program_to_imem(
    program: &PufferfishTensorCoreProgramProto,
) -> LibTpuResult<Vec<u8>> {
    if program.bundles.is_empty() {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from("pfc"),
            0,
            String::from("tensorcore"),
            String::from("bundles"),
            0,
            String::from("Cannot encode empty Pufferfish TensorCoreProgram"),
        ));
    }
    let chunk_count = program.bundles.len().div_ceil(10);
    let mut out = Vec::with_capacity(chunk_count * 512);
    for c_idx in 0..chunk_count {
        let mut chunk_bundles = [PufferfishBundleBytes([0_u8; 51]); 10];
        for (slot_i, dst_b) in chunk_bundles.iter_mut().enumerate() {
            let b_idx = c_idx * 10 + slot_i;
            if let Some(pb) = program.bundles.get(b_idx) {
                let mut raw51 = [0_u8; 51];
                let restored = pb
                    .misc
                    .as_ref()
                    .is_some_and(|m| unpack_raw_words_map(&m.resource_usage, &mut raw51));
                if !restored {
                    let (s0_tag, s0_imm0, s0_sf) =
                        match pb.scalar_0.as_ref().and_then(|s| s.inst.as_ref()) {
                            Some(pxc_pb::tensor_core_scalar0::Inst::ScalarHalt(_)) => {
                                (10_u64, 0, 0)
                            }
                            Some(pxc_pb::tensor_core_scalar0::Inst::ScalarSetRegister(r)) => {
                                (2, r.imm0.unwrap_or(0), 0)
                            }
                            Some(pxc_pb::tensor_core_scalar0::Inst::ScalarBranchRelative(br)) => {
                                #[allow(clippy::cast_sign_loss)]
                                let imm = br.relative_address.unwrap_or(0) as u32;
                                (3, imm, 0)
                            }
                            Some(pxc_pb::tensor_core_scalar0::Inst::ScalarDelay(d)) => {
                                (5, d.count.unwrap_or(1), 0)
                            }
                            Some(pxc_pb::tensor_core_scalar0::Inst::ScalarDmaSimple(d)) => {
                                (16, d.imm0.unwrap_or(0), d.imm1.unwrap_or(0))
                            }
                            Some(pxc_pb::tensor_core_scalar0::Inst::ScalarGeneralDma(d)) => {
                                (17, d.imm0.unwrap_or(0), d.dest_sync_flag.unwrap_or(0))
                            }
                            Some(pxc_pb::tensor_core_scalar0::Inst::ScalarIntSub(a)) => {
                                (6, a.imm0.unwrap_or(0), 0)
                            }
                            Some(pxc_pb::tensor_core_scalar0::Inst::ScalarAnd(a)) => {
                                (7, a.imm0.unwrap_or(0), 0)
                            }
                            Some(pxc_pb::tensor_core_scalar0::Inst::ScalarLogicalShiftLeft(a)) => {
                                (8, a.imm0.unwrap_or(0), 0)
                            }
                            Some(pxc_pb::tensor_core_scalar0::Inst::ScalarIntAdd(a)) => {
                                (1, a.imm0.unwrap_or(0), 0)
                            }
                            _ => (0, 0, 0),
                        };
                    let _ = write_bundle_bitfield(&mut raw51, 359, 6, s0_tag & 0x3F);
                    let _ = write_bundle_bitfield(&mut raw51, 0, 32, u64::from(s0_imm0));
                    let _ = write_bundle_bitfield(&mut raw51, 48, 16, u64::from(s0_sf & 0xFFFF));

                    let s1_active = u64::from(pb.scalar_1.is_some());
                    let _ = write_bundle_bitfield(&mut raw51, 354, 5, s1_active);

                    let (v0_tag, v0_dst, v0_x, v0_y) =
                        match pb.vector_alu_0.as_ref().and_then(|v| v.inst.as_ref()) {
                            Some(pxc_pb::tensor_core_vector_alu0::Inst::VectorFloatMul(v)) => (
                                u64::from(TpuOpCode::MulF32 as u8),
                                v.dest.unwrap_or(0),
                                v.vx.unwrap_or(0),
                                v.y_src_vreg.unwrap_or(0),
                            ),
                            Some(pxc_pb::tensor_core_vector_alu0::Inst::VectorFloatMax(v)) => (
                                u64::from(TpuOpCode::MaxF32 as u8),
                                v.dest.unwrap_or(0),
                                v.vx.unwrap_or(0),
                                v.y_src_vreg.unwrap_or(0),
                            ),
                            Some(
                                pxc_pb::tensor_core_vector_alu0::Inst::VectorReciprocalSquareRoot(
                                    v,
                                ),
                            ) => (u64::from(TpuOpCode::Rsqrt as u8), 0, v.vx.unwrap_or(0), 0),
                            Some(pxc_pb::tensor_core_vector_alu0::Inst::VectorPow2(v)) => {
                                (u64::from(TpuOpCode::ExpF32 as u8), 0, v.vx.unwrap_or(0), 0)
                            }
                            Some(pxc_pb::tensor_core_vector_alu0::Inst::VectorTanh(v)) => {
                                (u64::from(TpuOpCode::TanhF32 as u8), 0, v.vx.unwrap_or(0), 0)
                            }
                            Some(pxc_pb::tensor_core_vector_alu0::Inst::VectorIntAdd(v)) => (
                                u64::from(v.imm0.unwrap_or(TpuOpCode::AddF32 as u32)),
                                v.dest.unwrap_or(0),
                                v.vx.unwrap_or(0),
                                v.y_src_vreg.unwrap_or(0),
                            ),
                            _ => (0, 0, 0, 0),
                        };
                    let _ = write_bundle_bitfield(&mut raw51, 64, 8, v0_tag & 0xFF);
                    let _ = write_bundle_bitfield(&mut raw51, 236, 5, u64::from(v0_dst & 31));
                    let _ = write_bundle_bitfield(&mut raw51, 72, 6, u64::from(v0_x & 63));
                    let _ = write_bundle_bitfield(&mut raw51, 78, 6, u64::from(v0_y & 63));

                    if pb.cmem_load.is_some() {
                        let _ = write_bundle_bitfield(&mut raw51, 103, 3, 1);
                    }
                    if pb.vector_load.is_some() {
                        let _ = write_bundle_bitfield(&mut raw51, 119, 3, 1);
                    }
                    if pb.vector_store.is_some() {
                        let _ = write_bundle_bitfield(&mut raw51, 142, 3, 1);
                    }
                    let (kind, dst_v) = match pb
                        .vector_result_0
                        .as_ref()
                        .and_then(|vr0| vr0.inst.as_ref())
                    {
                        Some(pxc_pb::tensor_core_vector_result0::Inst::PopMxuResult(m)) => {
                            (1_u64, m.v0_dest.unwrap_or(0))
                        }
                        Some(pxc_pb::tensor_core_vector_result0::Inst::PopTransposeResult(t)) => {
                            (2_u64, t.v0_dest.unwrap_or(0))
                        }
                        _ => (0_u64, 0),
                    };
                    let _ = write_bundle_bitfield(&mut raw51, 84, 2, kind);
                    let _ = write_bundle_bitfield(&mut raw51, 167, 5, u64::from(dst_v & 31));
                    let m_tag = match pb.misc.as_ref().and_then(|m| m.inst.as_ref()) {
                        Some(pxc_pb::tensor_core_misc::Inst::AddSyncFlag(_)) => 1_u64,
                        Some(pxc_pb::tensor_core_misc::Inst::DelayUntilDone(_)) => 2,
                        Some(pxc_pb::tensor_core_misc::Inst::AtomicRemoteAdd(_)) => 3,
                        Some(pxc_pb::tensor_core_misc::Inst::HostInterrupt(_)) => 4,
                        Some(pxc_pb::tensor_core_misc::Inst::DelayFixed(d)) => {
                            let _ = write_bundle_bitfield(
                                &mut raw51,
                                36,
                                5,
                                u64::from(d.delay_count.unwrap_or(0) & 31),
                            );
                            5
                        }
                        _ => 0,
                    };
                    let _ = write_bundle_bitfield(&mut raw51, 22, 3, m_tag);
                    let _ = write_bundle_bitfield(&mut raw51, 400, 8, 0x51);
                }
                *dst_b = PufferfishBundleBytes(raw51);
            }
        }
        out.extend_from_slice(&encode_pufferfish_hbm_chunk(&chunk_bundles));
    }
    Ok(out)
}

/// Decodes `512`-byte `0x55`-framed `Pufferfish` HBM `IMEM` chunks into an `asic_sw.deepsea.pxc.isa.TensorCoreProgram`.
///
/// # Arguments
///
/// * `imem` - Raw `512`-byte-aligned `Pufferfish` `IMEM` slice.
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `imem` is empty, misaligned, or fails `0x55` framing.
#[allow(clippy::too_many_lines)]
pub fn decode_imem_to_pufferfish_program(
    imem: &[u8],
) -> LibTpuResult<PufferfishTensorCoreProgramProto> {
    if imem.is_empty() || (imem.len() % 512) != 0 {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from("pfc"),
            0,
            String::from("tensorcore"),
            String::from("imem_len"),
            u64::try_from(imem.len()).unwrap_or(0),
            String::from("Pufferfish IMEM must be a non-empty multiple of 512 bytes"),
        ));
    }
    let mut bundles = Vec::with_capacity((imem.len() / 512) * 10);
    for (c_idx, chunk) in imem.chunks_exact(512).enumerate() {
        let dec = decode_pufferfish_hbm_chunk(chunk, u64::try_from(c_idx).unwrap_or(0))?;
        for pb_bytes in &dec {
            let raw = &pb_bytes.0;
            let s0_tag = read_bundle_bitfield(raw, 359, 6).unwrap_or(0);
            #[allow(clippy::cast_possible_truncation)]
            let s0_imm0 = read_bundle_bitfield(raw, 0, 32).unwrap_or(0) as u32;
            #[allow(clippy::cast_possible_truncation)]
            let s0_sf = read_bundle_bitfield(raw, 48, 16).unwrap_or(0) as u32;
            let s1_tag = read_bundle_bitfield(raw, 354, 5).unwrap_or(0);
            #[allow(clippy::cast_possible_truncation)]
            let v0_tag = read_bundle_bitfield(raw, 64, 8).unwrap_or(0) as u32;
            #[allow(clippy::cast_possible_truncation)]
            let v0_dst = read_bundle_bitfield(raw, 236, 5).unwrap_or(0) as u32;
            #[allow(clippy::cast_possible_truncation)]
            let v0_x = read_bundle_bitfield(raw, 72, 6).unwrap_or(0) as u32;
            #[allow(clippy::cast_possible_truncation)]
            let v0_y = read_bundle_bitfield(raw, 78, 6).unwrap_or(0) as u32;
            let vres_kind = read_bundle_bitfield(raw, 84, 2).unwrap_or(0);
            #[allow(clippy::cast_possible_truncation)]
            let vres_dst = read_bundle_bitfield(raw, 167, 5).unwrap_or(0) as u32;
            let cmem_tag = read_bundle_bitfield(raw, 103, 3).unwrap_or(0);
            let vld_tag = read_bundle_bitfield(raw, 119, 3).unwrap_or(0);
            let vst_tag = read_bundle_bitfield(raw, 142, 3).unwrap_or(0);
            let misc_tag = read_bundle_bitfield(raw, 22, 3).unwrap_or(0);
            #[allow(clippy::cast_possible_truncation)]
            let delay_cnt = read_bundle_bitfield(raw, 36, 5).unwrap_or(0) as u32;

            let scalar_0 = (s0_tag != 0).then(|| {
                let inst = match s0_tag {
                    10 => pxc_pb::tensor_core_scalar0::Inst::ScalarHalt(
                        pxc_pb::tensor_core_scalar0::ScalarHalt {},
                    ),
                    2 => pxc_pb::tensor_core_scalar0::Inst::ScalarSetRegister(
                        pxc_pb::tensor_core_scalar0::ScalarSetRegister {
                            imm0: Some(s0_imm0),
                            ..pxc_pb::tensor_core_scalar0::ScalarSetRegister::default()
                        },
                    ),
                    3 => {
                        #[allow(clippy::cast_possible_wrap)]
                        let rel = s0_imm0 as i32;
                        pxc_pb::tensor_core_scalar0::Inst::ScalarBranchRelative(
                            pxc_pb::tensor_core_scalar0::ScalarBranchRelative {
                                relative_address: Some(rel),
                            },
                        )
                    }
                    5 => pxc_pb::tensor_core_scalar0::Inst::ScalarDelay(
                        pxc_pb::tensor_core_scalar0::ScalarDelay {
                            count: Some(s0_imm0.max(1)),
                        },
                    ),
                    16 => pxc_pb::tensor_core_scalar0::Inst::ScalarDmaSimple(
                        pxc_pb::tensor_core_scalar0::ScalarDmaSimple {
                            imm0: Some(s0_imm0),
                            imm1: Some(s0_sf),
                            ..pxc_pb::tensor_core_scalar0::ScalarDmaSimple::default()
                        },
                    ),
                    17 => pxc_pb::tensor_core_scalar0::Inst::ScalarGeneralDma(
                        pxc_pb::tensor_core_scalar0::ScalarGeneralDma {
                            imm0: Some(s0_imm0),
                            dest_sync_flag: Some(s0_sf),
                            ici_dest: Some(14),
                            ..pxc_pb::tensor_core_scalar0::ScalarGeneralDma::default()
                        },
                    ),
                    _ => pxc_pb::tensor_core_scalar0::Inst::ScalarIntAdd(
                        pxc_pb::tensor_core_scalar0::ScalarIntAdd {
                            imm0: Some(s0_imm0),
                            ..pxc_pb::tensor_core_scalar0::ScalarIntAdd::default()
                        },
                    ),
                };
                pxc_pb::TensorCoreScalar0 {
                    inst: Some(inst),
                    ..pxc_pb::TensorCoreScalar0::default()
                }
            });

            let scalar_1 = (s1_tag != 0).then(|| pxc_pb::TensorCoreScalar1 {
                inst: Some(pxc_pb::tensor_core_scalar1::Inst::ScalarIntAdd(
                    pxc_pb::tensor_core_scalar1::ScalarIntAdd::default(),
                )),
                ..pxc_pb::TensorCoreScalar1::default()
            });

            let vector_alu_0 = (v0_tag != 0).then(|| pxc_pb::TensorCoreVectorAlu0 {
                inst: Some(pxc_pb::tensor_core_vector_alu0::Inst::VectorIntAdd(
                    pxc_pb::tensor_core_vector_alu0::VectorIntAdd {
                        vx: Some(v0_x),
                        y_src_vreg: Some(v0_y),
                        dest: Some(v0_dst),
                        imm0: Some(v0_tag),
                        ..pxc_pb::tensor_core_vector_alu0::VectorIntAdd::default()
                    },
                )),
                ..pxc_pb::TensorCoreVectorAlu0::default()
            });

            let (vector_extended_0, vector_result_0) = if vres_kind == 1 {
                (
                    Some(pxc_pb::TensorCoreVectorExtended0 {
                        inst: Some(
                            pxc_pb::tensor_core_vector_extended0::Inst::MatrixMultiplyRoundedMxu0(
                                pxc_pb::tensor_core_vector_extended0::MatrixMultiplyRoundedMxu0 {
                                    v0_x: Some(v0_x),
                                    v0_y_vreg: Some(v0_y),
                                    ..pxc_pb::tensor_core_vector_extended0::MatrixMultiplyRoundedMxu0::default()
                                },
                            ),
                        ),
                        ..pxc_pb::TensorCoreVectorExtended0::default()
                    }),
                    Some(pxc_pb::TensorCoreVectorResult0 {
                        inst: Some(pxc_pb::tensor_core_vector_result0::Inst::PopMxuResult(
                            pxc_pb::tensor_core_vector_result0::PopMxuResult {
                                mrf_number: Some(0),
                                v0_dest: Some(vres_dst),
                                ..pxc_pb::tensor_core_vector_result0::PopMxuResult::default()
                            },
                        )),
                        ..pxc_pb::TensorCoreVectorResult0::default()
                    }),
                )
            } else if vres_kind == 2 {
                (
                    Some(pxc_pb::TensorCoreVectorExtended0 {
                        inst: Some(pxc_pb::tensor_core_vector_extended0::Inst::Transpose(
                            pxc_pb::tensor_core_vector_extended0::Transpose::default(),
                        )),
                        ..pxc_pb::TensorCoreVectorExtended0::default()
                    }),
                    Some(pxc_pb::TensorCoreVectorResult0 {
                        inst: Some(
                            pxc_pb::tensor_core_vector_result0::Inst::PopTransposeResult(
                                pxc_pb::tensor_core_vector_result0::PopTransposeResult {
                                    v0_dest: Some(vres_dst),
                                    ..pxc_pb::tensor_core_vector_result0::PopTransposeResult::default()
                                },
                            ),
                        ),
                        ..pxc_pb::TensorCoreVectorResult0::default()
                    }),
                )
            } else {
                (None, None)
            };

            let misc_inst = match misc_tag {
                1 => Some(pxc_pb::tensor_core_misc::Inst::AddSyncFlag(
                    pxc_pb::tensor_core_misc::AddSyncFlag {
                        vs0: Some(s0_sf),
                        ..pxc_pb::tensor_core_misc::AddSyncFlag::default()
                    },
                )),
                2 => Some(pxc_pb::tensor_core_misc::Inst::DelayUntilDone(
                    pxc_pb::tensor_core_misc::DelayUntilDone::default(),
                )),
                3 => Some(pxc_pb::tensor_core_misc::Inst::AtomicRemoteAdd(
                    pxc_pb::tensor_core_misc::AtomicRemoteAdd::default(),
                )),
                4 => Some(pxc_pb::tensor_core_misc::Inst::HostInterrupt(
                    pxc_pb::tensor_core_misc::HostInterrupt::default(),
                )),
                5 => Some(pxc_pb::tensor_core_misc::Inst::DelayFixed(
                    pxc_pb::tensor_core_misc::DelayFixed {
                        delay_count: Some(delay_cnt),
                    },
                )),
                _ => None,
            };

            bundles.push(PufferfishTensorCoreBundleProto {
                scalar_0,
                scalar_1,
                vector_alu_0,
                vector_load: (vld_tag != 0).then(|| pxc_pb::TensorCoreVectorLoad {
                    inst: Some(pxc_pb::tensor_core_vector_load::Inst::VmemLoad(
                        pxc_pb::tensor_core_vector_load::VmemLoad {
                            dest: Some(v0_dst),
                            ..pxc_pb::tensor_core_vector_load::VmemLoad::default()
                        },
                    )),
                    ..pxc_pb::TensorCoreVectorLoad::default()
                }),
                vector_store: (vst_tag != 0).then(|| pxc_pb::TensorCoreVectorStore {
                    inst: Some(pxc_pb::tensor_core_vector_store::Inst::VmemStore(
                        pxc_pb::tensor_core_vector_store::VmemStore {
                            source: Some(v0_x),
                            ..pxc_pb::tensor_core_vector_store::VmemStore::default()
                        },
                    )),
                    ..pxc_pb::TensorCoreVectorStore::default()
                }),
                cmem_load: (cmem_tag != 0).then(pxc_pb::TensorCoreCmemLoad::default),
                vector_extended_0,
                vector_result_0,
                misc: Some(pxc_pb::TensorCoreMisc {
                    inst: misc_inst,
                    resource_usage: pack_raw_words_map(raw),
                    ..pxc_pb::TensorCoreMisc::default()
                }),
                ..PufferfishTensorCoreBundleProto::default()
            });
        }
    }
    Ok(PufferfishTensorCoreProgramProto { bundles })
}

/// Encodes an `asic_sw.deepsea.vxc.isa.TensorCoreProgram` (`vfc`, `v5e`/`v5p`) into `64`-byte `0x5x`-framed machine words.
///
/// # Arguments
///
/// * `program` - Source [`ViperfishTensorCoreProgramProto`].
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `program.bundles` is empty.
#[allow(clippy::too_many_lines)]
pub fn encode_viperfish_program_to_imem(
    program: &ViperfishTensorCoreProgramProto,
) -> LibTpuResult<Vec<u8>> {
    if program.bundles.is_empty() {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from("vfc"),
            0,
            String::from("tensorcore"),
            String::from("bundles"),
            0,
            String::from("Cannot encode empty Viperfish TensorCoreProgram"),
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
            let (is_dma, s0_tag, s0_dst, s0_x, dma_coll) = match &pb.scalar_instruction {
                Some(vxc_pb::tensor_core_bundle::ScalarInstruction::Dma(d)) => {
                    if let Some(vxc_pb::tensor_core_dma::Inst::GeneralDma(g)) = &d.inst {
                        (
                            1_u64,
                            0,
                            g.dma_sreg_dest_offset.unwrap_or(0),
                            g.dma_sreg_source_offset.unwrap_or(0),
                            g.destination_id.unwrap_or(14),
                        )
                    } else {
                        let (dst, src) = match &d.inst {
                            Some(vxc_pb::tensor_core_dma::Inst::SimpleDma(s)) => (
                                s.dma_sreg_dest_offset.unwrap_or(0),
                                s.dma_sreg_source_offset.unwrap_or(0),
                            ),
                            _ => (0, 0),
                        };
                        (1, 0, dst, src, 0)
                    }
                }
                Some(vxc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(sub)) => {
                    use vxc_pb::tensor_core_scalar_alu::Inst;
                    let (tag, dst, sx) =
                        match sub.scalar_alu_0.as_ref().and_then(|s| s.inst.as_ref()) {
                            Some(Inst::Halt(_)) => (10_u64, 0, 0),
                            Some(Inst::MoveY(m)) => (2, m.dest.unwrap_or(0), 0),
                            Some(Inst::BranchRelative(_)) => (3, 0, 0),
                            Some(Inst::Delay(_)) => (5, 0, 0),
                            Some(Inst::IntegerSubtractYX(a)) => {
                                (6, a.dest.unwrap_or(0), a.x.unwrap_or(0))
                            }
                            Some(Inst::BitwiseAnd(a)) => (7, a.dest.unwrap_or(0), a.x.unwrap_or(0)),
                            Some(Inst::LogicalShiftLeftXByYPlaces(a)) => {
                                (8, a.dest.unwrap_or(0), a.x.unwrap_or(0))
                            }
                            Some(Inst::IntegerAdd(a)) => (1, a.dest.unwrap_or(0), a.x.unwrap_or(0)),
                            _ => (0, 0, 0),
                        };
                    (0, tag, dst, sx, 0)
                }
                None => (0, 0, 0, 0, 0),
            };
            let _ = write_bundle_bitfield(
                &mut raw64,
                293,
                6,
                is_dma | ((u64::from(dma_coll) & 31) << 1),
            );
            let _ = write_bundle_bitfield(&mut raw64, 477, 6, s0_tag & 63);
            let _ = write_bundle_bitfield(&mut raw64, 485, 6, u64::from(s0_dst & 63));
            let _ = write_bundle_bitfield(&mut raw64, 493, 6, u64::from(s0_x & 63));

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
                    12,
                    u64::from(im.imm_3.unwrap_or(0) & 0xFFF),
                );
            }
            if let Some(vs) = &pb.vector_scalar {
                let _ =
                    write_bundle_bitfield(&mut raw64, 310, 5, u64::from(vs.vs3.unwrap_or(0) & 31));
            }
            let (k, d) = match pb
                .vector_result_0
                .as_ref()
                .and_then(|vr0| vr0.inst.as_ref())
            {
                Some(vxc_pb::tensor_core_vector_result::Inst::PopMxuResult(m)) => {
                    (1_u64, m.dest.unwrap_or(0))
                }
                Some(vxc_pb::tensor_core_vector_result::Inst::TransposeResult(t)) => {
                    (2, t.dest.unwrap_or(0))
                }
                Some(vxc_pb::tensor_core_vector_result::Inst::PopEupResult(e)) => {
                    (3, e.dest.unwrap_or(0))
                }
                _ => (0, 0),
            };
            let _ = write_bundle_bitfield(&mut raw64, 14, 6, u64::from(d & 63));
            let _ = write_bundle_bitfield(&mut raw64, 20, 3, k);
            if pb.vector_load_0.is_some() {
                let _ = write_bundle_bitfield(&mut raw64, 119, 4, 1);
            }
            let tag2 = match pb.vector_load_2.as_ref().and_then(|vl2| vl2.inst.as_ref()) {
                Some(vxc_pb::tensor_core_vector_load::Inst::SyncDone(_)) => 1_u64,
                Some(vxc_pb::tensor_core_vector_load::Inst::AtomicRemoteAdd(_)) => 2,
                Some(vxc_pb::tensor_core_vector_load::Inst::CoreInterrupt(_)) => 3,
                Some(vxc_pb::tensor_core_vector_load::Inst::DelayShortImmediate(_)) => 4,
                _ => 0,
            };
            let _ = write_bundle_bitfield(&mut raw64, 77, 4, tag2);
            if pb.vector_store.is_some() {
                let _ = write_bundle_bitfield(&mut raw64, 151, 2, 1);
            }
            raw64[63] = 0x55;
        }
        out.extend_from_slice(&raw64);
    }
    Ok(out)
}

/// Decodes `64`-byte `0x5x`-framed `Viperfish` (`vfc`, `v5e`/`v5p`) `IMEM` words into an
/// `asic_sw.deepsea.vxc.isa.TensorCoreProgram`.
///
/// # Arguments
///
/// * `imem` - Raw `64`-byte-aligned `Viperfish` `IMEM` slice.
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `imem` is empty, misaligned, or
/// any bundle's `byte[63]` lacks the authentic `0x5x` framing nibble.
#[allow(clippy::too_many_lines)]
pub fn decode_imem_to_viperfish_program(
    imem: &[u8],
) -> LibTpuResult<ViperfishTensorCoreProgramProto> {
    if imem.is_empty() || (imem.len() % 64) != 0 {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from("vfc"),
            0,
            String::from("tensorcore"),
            String::from("imem_len"),
            u64::try_from(imem.len()).unwrap_or(0),
            String::from("Viperfish TensorCore IMEM must be a non-empty multiple of 64 bytes"),
        ));
    }
    let mut bundles = Vec::with_capacity(imem.len() / 64);
    for (b_idx, chunk) in imem.chunks_exact(64).enumerate() {
        let tag = chunk.get(63).copied().unwrap_or(0);
        if (tag & 0xF0) != 0x50 {
            return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                String::from("vfc"),
                u64::try_from(b_idx).unwrap_or(0),
                String::from("tensorcore"),
                String::from("byte63_tag"),
                u64::from(tag),
                format!("Expected Viperfish 0x5x framing nibble at byte 63, got {tag:#04x}"),
            ));
        }
        let dma_bits = read_bundle_bitfield(chunk, 293, 6).unwrap_or(0);
        let s0_tag = read_bundle_bitfield(chunk, 477, 6).unwrap_or(0);
        #[allow(clippy::cast_possible_truncation)]
        let s0_dst = read_bundle_bitfield(chunk, 485, 6).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let s0_x = read_bundle_bitfield(chunk, 493, 6).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let imm0 = read_bundle_bitfield(chunk, 332, 32).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let imm1 = read_bundle_bitfield(chunk, 364, 32).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let imm2 = read_bundle_bitfield(chunk, 396, 32).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let imm3 = read_bundle_bitfield(chunk, 428, 12).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let vs3_stall = read_bundle_bitfield(chunk, 310, 5).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let vres_dst = read_bundle_bitfield(chunk, 14, 6).unwrap_or(0) as u32;
        let vres_kind = read_bundle_bitfield(chunk, 20, 3).unwrap_or(0);
        let vld0_tag = read_bundle_bitfield(chunk, 119, 4).unwrap_or(0);
        let vld2_tag = read_bundle_bitfield(chunk, 77, 4).unwrap_or(0);
        let vst_tag = read_bundle_bitfield(chunk, 151, 2).unwrap_or(0);

        let scalar_instruction = if (dma_bits & 1) != 0 && s0_tag == 0 {
            #[allow(clippy::cast_possible_truncation)]
            let coll = (dma_bits >> 1) as u32;
            let dma_inst = if coll != 0 {
                vxc_pb::tensor_core_dma::Inst::GeneralDma(vxc_pb::tensor_core_dma::GeneralDma {
                    dma_sreg_source_offset: Some(s0_x),
                    dma_sreg_dest_offset: Some(s0_dst),
                    dest_sync_flags_vs1: Some(imm3),
                    destination_id: Some(coll),
                    ..vxc_pb::tensor_core_dma::GeneralDma::default()
                })
            } else {
                vxc_pb::tensor_core_dma::Inst::SimpleDma(vxc_pb::tensor_core_dma::SimpleDma {
                    dma_sreg_source_offset: Some(s0_x),
                    dma_sreg_dest_offset: Some(s0_dst),
                    ..vxc_pb::tensor_core_dma::SimpleDma::default()
                })
            };
            Some(vxc_pb::tensor_core_bundle::ScalarInstruction::Dma(
                vxc_pb::TensorCoreDma {
                    inst: Some(dma_inst),
                    ..vxc_pb::TensorCoreDma::default()
                },
            ))
        } else if s0_tag != 0 {
            use vxc_pb::tensor_core_scalar_alu as sa;
            let inst = match s0_tag {
                10 => sa::Inst::Halt(sa::Empty {}),
                2 => sa::Inst::MoveY(sa::DestY {
                    dest: Some(s0_dst),
                    y: Some(CommonScalarY::Imm1Imm0 as i32),
                }),
                3 => sa::Inst::BranchRelative(sa::Empty {}),
                5 => sa::Inst::Delay(sa::DelayCount {
                    delay_count: Some(imm0.max(1)),
                }),
                6 => sa::Inst::IntegerSubtractYX(sa::DestYx {
                    dest: Some(s0_dst),
                    x: Some(s0_x),
                    y: None,
                }),
                7 => sa::Inst::BitwiseAnd(sa::DestYx {
                    dest: Some(s0_dst),
                    x: Some(s0_x),
                    y: None,
                }),
                8 => sa::Inst::LogicalShiftLeftXByYPlaces(sa::DestYx {
                    dest: Some(s0_dst),
                    x: Some(s0_x),
                    y: None,
                }),
                _ => sa::Inst::IntegerAdd(sa::DestYx {
                    dest: Some(s0_dst),
                    x: Some(s0_x),
                    y: None,
                }),
            };
            Some(vxc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(
                vxc_pb::ScalarSubBundle {
                    scalar_alu_0: Some(vxc_pb::TensorCoreScalarAlu {
                        inst: Some(inst),
                        ..vxc_pb::TensorCoreScalarAlu::default()
                    }),
                    scalar_alu_1: None,
                },
            ))
        } else {
            None
        };

        let vector_alu_0 = (imm1 != 0).then(|| {
            let slot = VectorAluSlot {
                #[allow(clippy::cast_possible_truncation)]
                opcode: (imm1 & 0xFFFF) as u16,
                element_type: ElementType::F32 as u8,
                lane_mask: 0xFF,
                dst_vreg: imm2,
                src0_vreg: 0,
                src1_vreg: 1,
                src2_vreg: 0,
            };
            lower_vxc_vector_alu(&slot).unwrap_or_default()
        });

        let (vector_extended_0, vector_result_0) = match vres_kind {
            1 => (
                Some(vxc_pb::TensorCoreVectorExtended {
                    inst: Some(
                        vxc_pb::tensor_core_vector_extended::Inst::MatrixMultiplyBf16(
                            vxc_pb::tensor_core_vector_extended::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg {
                                mxu: Some(0),
                                ..vxc_pb::tensor_core_vector_extended::VexSourceMxuVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default()
                            },
                        ),
                    ),
                    ..vxc_pb::TensorCoreVectorExtended::default()
                }),
                Some(vxc_pb::TensorCoreVectorResult {
                    inst: Some(vxc_pb::tensor_core_vector_result::Inst::PopMxuResult(
                        vxc_pb::tensor_core_vector_result::PopMxuResult {
                            unit: Some(0),
                            dest: Some(vres_dst),
                        },
                    )),
                    ..vxc_pb::TensorCoreVectorResult::default()
                }),
            ),
            2 | 3 => (
                Some(vxc_pb::TensorCoreVectorExtended {
                    inst: Some(
                        vxc_pb::tensor_core_vector_extended::Inst::TransposeStartEnd(
                            vxc_pb::tensor_core_vector_extended::VexSourceXluUnitMatrixWidthVstSourceV0yVregV0xv1yVregV1xv2yVregV2xv3yVreg::default(),
                        ),
                    ),
                    ..vxc_pb::TensorCoreVectorExtended::default()
                }),
                Some(vxc_pb::TensorCoreVectorResult {
                    inst: Some(vxc_pb::tensor_core_vector_result::Inst::TransposeResult(
                        vxc_pb::tensor_core_vector_result::TransposeResult {
                            unit: Some(0),
                            dest: Some(vres_dst),
                        },
                    )),
                    ..vxc_pb::TensorCoreVectorResult::default()
                }),
            ),
            _ => (None, None),
        };

        let vector_load_2 = match vld2_tag {
            1 => Some(vxc_pb::TensorCoreVectorLoad {
                inst: Some(vxc_pb::tensor_core_vector_load::Inst::SyncDone(
                    vxc_pb::tensor_core_vector_load::SyncFlagNumber {
                        sync_flag_number: None,
                    },
                )),
                ..vxc_pb::TensorCoreVectorLoad::default()
            }),
            2 => Some(vxc_pb::TensorCoreVectorLoad {
                inst: Some(vxc_pb::tensor_core_vector_load::Inst::AtomicRemoteAdd(
                    vxc_pb::tensor_core_vector_load::DestinationAddressOperand::default(),
                )),
                ..vxc_pb::TensorCoreVectorLoad::default()
            }),
            3 => Some(vxc_pb::TensorCoreVectorLoad {
                inst: Some(vxc_pb::tensor_core_vector_load::Inst::CoreInterrupt(
                    vxc_pb::tensor_core_vector_load::Operand { operand: Some(5) },
                )),
                ..vxc_pb::TensorCoreVectorLoad::default()
            }),
            4 => Some(vxc_pb::TensorCoreVectorLoad {
                inst: Some(vxc_pb::tensor_core_vector_load::Inst::DelayShortImmediate(
                    vxc_pb::tensor_core_vector_load::DelayCycles {
                        delay_cycles: Some(vs3_stall.max(1)),
                    },
                )),
                ..vxc_pb::TensorCoreVectorLoad::default()
            }),
            _ => None,
        };

        bundles.push(ViperfishTensorCoreBundleProto {
            scalar_instruction,
            vector_alu_0,
            vector_extended_0,
            vector_result_0,
            vector_load_0: (vld0_tag != 0).then(|| vxc_pb::TensorCoreVectorLoad {
                inst: Some(vxc_pb::tensor_core_vector_load::Inst::VectorLoad(
                    vxc_pb::tensor_core_vector_load::DestVregStrideSublaneMaskOffset {
                        dest_vreg: Some(imm2),
                        ..vxc_pb::tensor_core_vector_load::DestVregStrideSublaneMaskOffset::default(
                        )
                    },
                )),
                ..vxc_pb::TensorCoreVectorLoad::default()
            }),
            vector_load_2,
            vector_store: (vst_tag != 0).then(|| vxc_pb::TensorCoreVectorStore {
                inst: Some(vxc_pb::tensor_core_vector_store::Inst::VectorStore(
                    vxc_pb::tensor_core_vector_store::SourceVregStrideSublaneMaskOffset::default(),
                )),
                ..vxc_pb::TensorCoreVectorStore::default()
            }),
            immediates: Some(vxc_pb::TensorCoreImmediates {
                imm_0: Some(imm0),
                imm_1: Some(imm1),
                imm_2: Some(imm2),
                imm_3: Some(imm3),
                resource_usage: pack_raw_words_map(chunk),
                ..vxc_pb::TensorCoreImmediates::default()
            }),
            vector_scalar: Some(vxc_pb::TensorCoreVectorScalar {
                vs0: Some(s0_x),
                vs2: Some(s0_dst),
                vs3: Some(vs3_stall),
                ..vxc_pb::TensorCoreVectorScalar::default()
            }),
            ..ViperfishTensorCoreBundleProto::default()
        });
    }
    Ok(ViperfishTensorCoreProgramProto { bundles })
}
