//! Unit tests for 2-stage `DeepSea` ISA lowering, 0-bit-diff `IMEM` round-trips, and pipelines.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use crate::compiler::isa::codecs::{
    DragonfishIsaCodec, GhostfishIsaCodec, IronwoodIsaCodec, JellyfishIsaCodec, PufferfishIsaCodec,
    ViperfishIsaCodec, encode_bundle_for_generation,
};
use crate::compiler::llo::{
    LloBankCapacities, LloBasicBlock, LloFunctionalUnit, LloMicroOp, LloRegClass, LloRegOperand,
};
use crate::hal::emulator::{
    ArchitecturalBitStreamEngine, HBM_IMEM_TENSORCORE_BASE, SparseHbmStore,
};
use crate::proto::LloOpcodeProto;
use crate::types::DeviceId;
use parking_lot::Mutex;
use std::sync::Arc;

/// Builds an exhaustive synthetic [`LloBundle`] sweep exercising every Stage-1 and Stage-2
/// branch across `jfc`, `dfc`, `pfc`, `vfc`, `glc`, and `gfc`.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
#[allow(clippy::too_many_lines)]
fn build_exhaustive_bundle_sweep(generation: TpuGeneration) -> Vec<LloBundle> {
    let mut bundles = Vec::new();

    // 1. Sweep every VectorAlu TpuOpCode and Convert target ElementType
    let valu_ops: &[(TpuOpCode, ElementType)] = &[
        (TpuOpCode::AddF32, ElementType::F32),
        (TpuOpCode::SubF32, ElementType::F32),
        (TpuOpCode::MulF32, ElementType::F32),
        (TpuOpCode::MaxF32, ElementType::F32),
        (TpuOpCode::MinF32, ElementType::F32),
        (TpuOpCode::AddS32, ElementType::S32),
        (TpuOpCode::And, ElementType::U32),
        (TpuOpCode::Or, ElementType::U32),
        (TpuOpCode::XorBytes, ElementType::U32),
        (TpuOpCode::ShiftLeft, ElementType::U32),
        (TpuOpCode::ShiftRightLogical, ElementType::U32),
        (TpuOpCode::ShiftRightArithmetic, ElementType::S32),
        (TpuOpCode::PopulationCount, ElementType::U32),
        (TpuOpCode::CountLeadingZeros, ElementType::U32),
        (TpuOpCode::Convert, ElementType::Bf16),
        (TpuOpCode::Convert, ElementType::F16),
        (TpuOpCode::Convert, ElementType::S32),
        (TpuOpCode::Convert, ElementType::F32),
        (TpuOpCode::Convert, ElementType::F8E4M3Fn),
        (TpuOpCode::Convert, ElementType::F8E5M2),
        (TpuOpCode::Convert, ElementType::F4E2M1Fn),
        (TpuOpCode::Select, ElementType::F32),
        (TpuOpCode::Clamp, ElementType::F32),
        (TpuOpCode::Ceil, ElementType::F32),
        (TpuOpCode::Floor, ElementType::F32),
        (TpuOpCode::CompareEq, ElementType::Pred),
        (TpuOpCode::CompareLt, ElementType::Pred),
        (TpuOpCode::CompareGt, ElementType::Pred),
        (TpuOpCode::Rsqrt, ElementType::F32),
        (TpuOpCode::ExpF32, ElementType::F32),
        (TpuOpCode::Log, ElementType::F32),
        (TpuOpCode::TanhF32, ElementType::F32),
        (TpuOpCode::Sine, ElementType::F32),
        (TpuOpCode::Cosine, ElementType::F32),
        (TpuOpCode::DivF32, ElementType::F32),
        (TpuOpCode::RngBitGenerator, ElementType::U32),
    ];
    for (idx, &(op, et)) in valu_ops.iter().enumerate() {
        #[allow(clippy::cast_possible_truncation)]
        let sc_op = (idx % 12) as u8;
        let pred_mask = match idx % 4 {
            0 => 0x0001,
            1 => 0x0000,
            2 => 0x0004,
            _ => 0x8000,
        };
        bundles.push(LloBundle {
            generation,
            bundle_flags: if idx % 2 == 0 { 0x0302 } else { 0x0002 },
            pred_mask,
            stall_cycles: if sc_op == 0 && idx % 3 == 0 { 3 } else { 0 },
            scalar_slots: [
                ScalarAluSlot {
                    opcode: sc_op,
                    dst_sreg: 2,
                    src0_sreg: 1,
                    src1_sreg: 3,
                    imm32: 16,
                },
                ScalarAluSlot {
                    opcode: if idx % 5 == 0 {
                        DeepseaScalarOp::IntAdd as u8
                    } else {
                        0
                    },
                    dst_sreg: 4,
                    src0_sreg: 2,
                    src1_sreg: 1,
                    imm32: 8,
                },
            ],
            vector_slots: [
                VectorAluSlot {
                    opcode: u16::from(op as u8),
                    element_type: et as u8,
                    lane_mask: 0xFF,
                    dst_vreg: 5,
                    src0_vreg: 2,
                    src1_vreg: 3,
                    src2_vreg: 4,
                },
                if idx % 3 == 0 {
                    VectorAluSlot {
                        opcode: u16::from(TpuOpCode::MulF32 as u8),
                        element_type: ElementType::F32 as u8,
                        lane_mask: 0xFF,
                        dst_vreg: 6,
                        src0_vreg: 5,
                        src1_vreg: 1,
                        src2_vreg: 0,
                    }
                } else {
                    VectorAluSlot::default()
                },
            ],
            immediates: if idx % 2 == 0 {
                [100, 200, 7, 9, 11, 13]
            } else {
                [0; 6]
            },
            ..LloBundle::default()
        });
    }

    // 2. Sweep invalid/out-of-range vector opcode (> 255 fallback to AddF32) + completely idle bundle
    bundles.push(LloBundle {
        generation,
        pred_mask: 0x0001,
        vector_slots: [
            VectorAluSlot {
                opcode: 0x00FF,
                element_type: ElementType::F32 as u8,
                lane_mask: 0xFF,
                dst_vreg: 1,
                src0_vreg: 0,
                src1_vreg: 0,
                src2_vreg: 0,
            },
            VectorAluSlot::default(),
        ],
        ..LloBundle::default()
    });
    bundles.push(LloBundle {
        generation,
        pred_mask: 0x0001,
        ..LloBundle::default()
    });
    bundles.push(LloBundle {
        generation,
        pred_mask: 0x0001,
        stall_cycles: 5,
        ..LloBundle::default()
    });

    // 3. Sweep DMA modes: SimpleDma HBM->VMEM, VMEM->HBM, CMEM src=3, CMEM dst=3, GeneralDma collective
    for (dma_op, src_sp, dst_sp, coll, sf) in [
        (1_u8, 0_u8, 1_u8, 0_u8, 3_u32),
        (2, 1, 0, 0, 4),
        (1, 3, 1, 0, 5),
        (1, 0, 3, 0, 6),
        (14, 1, 1, 14, 7),
    ] {
        bundles.push(LloBundle {
            generation,
            pred_mask: 0x0001,
            dma_slot: AsyncDmaSlot {
                dma_opcode: dma_op,
                src_space: src_sp,
                dst_space: dst_sp,
                collective_op: coll,
                sync_flag_id: sf,
            },
            ..LloBundle::default()
        });
    }

    // 4. Sweep MXU precision modes (0..=5), push-weights flag (0x0002), and dual-MXU (matrix_slots[1])
    for prec in 0..=5_u8 {
        for flags in [0x0001_u16, 0x0002_u16] {
            bundles.push(LloBundle {
                generation,
                pred_mask: 0x0001,
                matrix_slots: [
                    MatrixMxuSlot {
                        opcode: TpuOpCode::DotGeneralF32 as u8,
                        precision_mode: prec,
                        flags,
                        acc_vreg: 10,
                        lhs_vreg: 2,
                        rhs_vreg: 3,
                        k_tiles: 2,
                    },
                    if prec == 0 {
                        MatrixMxuSlot {
                            opcode: TpuOpCode::DotGeneralF32 as u8,
                            precision_mode: 0,
                            flags: 1,
                            acc_vreg: 12,
                            lhs_vreg: 4,
                            rhs_vreg: 5,
                            k_tiles: 1,
                        }
                    } else {
                        MatrixMxuSlot::default()
                    },
                    MatrixMxuSlot::default(),
                    MatrixMxuSlot::default(),
                ],
                ..LloBundle::default()
            });
        }
    }

    // 5. Sweep XLU / EUP perm_modes (0, 1, 2, 3) when M0 is idle
    for perm in 0..=3_u8 {
        bundles.push(LloBundle {
            generation,
            pred_mask: 0x0001,
            xlu_slots: [
                ExtendedUnarySlot {
                    opcode: TpuOpCode::Transpose as u8,
                    perm_mode: perm,
                    dst_vreg: 9,
                    src_vreg: 8,
                    imm16: 64,
                },
                ExtendedUnarySlot::default(),
            ],
            ..LloBundle::default()
        });
    }

    bundles
}

/// Verifies [`DeepseaIsaFamily`], [`DeepseaScalarOp`], [`DeepseaMxuPrecision`], and Stage-1/Stage-2 lowering, encoding, decoding, recovery,
///
/// and disassembly across all 8 [`TpuGeneration`]s.
#[test]
#[allow(clippy::too_many_lines)]
fn test_phase5_stage1_and_stage2_exhaustive_generations() -> LibTpuResult<()> {
    let all_gens = [
        (
            TpuGeneration::V2,
            DeepseaIsaFamily::Jellyfish,
            "jfc",
            41,
            128,
            2,
            128,
        ),
        (
            TpuGeneration::V3,
            DeepseaIsaFamily::Dragonfish,
            "dfc",
            41,
            128,
            2,
            128,
        ),
        (
            TpuGeneration::V4,
            DeepseaIsaFamily::Pufferfish,
            "pfc",
            51,
            512,
            2,
            128,
        ),
        (
            TpuGeneration::V4Lite,
            DeepseaIsaFamily::Pufferfish,
            "pfc",
            51,
            512,
            2,
            128,
        ),
        (
            TpuGeneration::V5e,
            DeepseaIsaFamily::Viperfish,
            "vfc",
            64,
            64,
            3,
            128,
        ),
        (
            TpuGeneration::V5p,
            DeepseaIsaFamily::Viperfish,
            "vfc",
            64,
            64,
            3,
            128,
        ),
        (
            TpuGeneration::V6e,
            DeepseaIsaFamily::Ghostlite,
            "glc",
            64,
            64,
            3,
            256,
        ),
        (
            TpuGeneration::V7x,
            DeepseaIsaFamily::Ghostfish,
            "gfc",
            64,
            64,
            3,
            256,
        ),
    ];

    for (generation, expected_fam, code, b_width, chunk_w, delay, mxu_dim) in all_gens {
        let fam = DeepseaIsaFamily::from_generation(generation);
        assert_eq!(fam, expected_fam);
        assert_eq!(fam.code(), code);
        assert_eq!(fam.bundle_byte_width(), b_width);
        assert_eq!(fam.hbm_chunk_byte_width(), chunk_w);
        assert_eq!(fam.branch_delay_slots(), delay);
        assert_eq!(fam.systolic_mxu_dim(), mxu_dim);
        let _rep = fam.representative_generation();

        let sweep = build_exhaustive_bundle_sweep(generation);
        let env = lower_bundles_for_generation(generation, &sweep);
        assert_eq!(env.family(), fam);
        assert_eq!(env.bundle_count(), sweep.len());

        let imem = encode_deepsea_program_to_imem(&env)?;
        assert_eq!(imem.len() % chunk_w, 0);

        // Decode hardware IMEM -> Proto -> re-encode -> verify bit-exact stability (`0` bit diffs!)
        let decoded_env = decode_imem_to_deepsea_program(fam, &imem)?;
        assert_eq!(decoded_env.family(), fam);
        assert!(decoded_env.bundle_count() >= sweep.len());
        let reencoded = encode_deepsea_program_to_imem(&decoded_env)?;
        assert_eq!(imem, reencoded);

        // Disassemble from both Proto and raw IMEM
        let asm_from_proto = disassemble_deepsea_program(&decoded_env);
        let asm_from_imem = disassemble_deepsea_imem(fam, &imem)?;
        assert_eq!(asm_from_proto, asm_from_imem);
        assert!(asm_from_imem.contains(code));

        // Recover LloBundles via `decode_hardware_or_legacy_imem_for_generation`
        let recovered = decode_hardware_or_legacy_imem_for_generation(generation, &imem)?;
        assert_ne!(recovered.len(), 0);
        assert_eq!(recovered.first().map(|b| b.generation), Some(generation));

        // Also verify legacy `GenerationIsaCodec` path inside `decode_hardware_or_legacy_imem_for_generation`
        let default_bundle = LloBundle::default();
        let legacy_bytes =
            encode_bundle_for_generation(generation, sweep.first().unwrap_or(&default_bundle));
        let legacy_recovered =
            decode_hardware_or_legacy_imem_for_generation(generation, &legacy_bytes)?;
        assert_eq!(legacy_recovered.len(), 1);
    }

    // Verify `GenerationIsaCodec::to_isa_program_proto` delegations
    let sample = build_exhaustive_bundle_sweep(TpuGeneration::V4);
    assert_eq!(
        JellyfishIsaCodec::to_isa_program_proto(&sample)
            .bundles
            .len(),
        sample.len()
    );
    assert_eq!(
        DragonfishIsaCodec::to_isa_program_proto(&sample)
            .bundles
            .len(),
        sample.len()
    );
    assert_eq!(
        PufferfishIsaCodec::to_isa_program_proto(&sample)
            .bundles
            .len(),
        sample.len()
    );
    assert_eq!(
        ViperfishIsaCodec::to_isa_program_proto(&sample)
            .bundles
            .len(),
        sample.len()
    );
    assert_eq!(
        GhostfishIsaCodec::to_isa_program_proto(&sample)
            .bundles
            .len(),
        sample.len()
    );
    assert_eq!(
        IronwoodIsaCodec::to_isa_program_proto(&sample)
            .bundles
            .len(),
        sample.len()
    );

    Ok(())
}

/// Verifies `encode(decode(official_imem_bytes)) == official_imem_bytes` (`0` bit diffs) across all 21 real captured `TPU v5e`, `TPU v5p`,
///
/// and `TPU v6e` Trillium silicon `*.imem.bin` kernels (`35,527` real hardware bundles = `2.27 MiB`) plus `jfc`, `dfc`, `pfc`, `glc`, and `gfc` saturated bitstreams.
#[test]
fn test_phase5_official_silicon_imem_zero_bit_diff_roundtrip() -> LibTpuResult<()> {
    let traces_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("docs")
        .join("reverse_engineering")
        .join("golden_mmio_traces");
    let mut total_bundles = 0_usize;
    let mut kernel_files = 0_usize;
    for (gen_slug, family, expected_isa_tag) in [
        ("v4", DeepseaIsaFamily::Pufferfish, "isa=pfc"),
        ("v5e", DeepseaIsaFamily::Viperfish, "isa=vfc"),
        ("v5p", DeepseaIsaFamily::Viperfish, "isa=vfc"),
        ("v6e", DeepseaIsaFamily::Ghostlite, "isa=glc"),
    ] {
        let gen_dir = traces_root.join(gen_slug);
        for entry in std::fs::read_dir(&gen_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path
                .file_name()
                .and_then(std::ffi::OsStr::to_str)
                .is_some_and(|n| n.ends_with(".imem.bin"))
            {
                let official_imem = std::fs::read(&path)?;
                let decoded = decode_imem_to_deepsea_program(family, &official_imem)?;
                let reencoded = encode_deepsea_program_to_imem(&decoded)?;
                assert_eq!(
                    official_imem,
                    reencoded,
                    "Non-zero bit diff on official {gen_slug} IMEM kernel {}",
                    path.display()
                );
                let asm = disassemble_deepsea_program(&decoded);
                assert!(asm.contains(expected_isa_tag));
                total_bundles += decoded.bundle_count();
                kernel_files += 1;
            }
        }
    }
    assert_eq!(kernel_files, 28);
    assert_eq!(total_bundles, 47_058);

    // Also test arbitrary high-entropy / all-0xFF bit patterns on `jfc`, `dfc`, `pfc`, `vfc`, `glc`, `gfc`
    let mut jf_raw = [0xA5_u8; 128];
    jf_raw[42] = 0x55;
    jf_raw[85] = 0x55;
    for fam in [DeepseaIsaFamily::Jellyfish, DeepseaIsaFamily::Dragonfish] {
        let dec = decode_imem_to_deepsea_program(fam, &jf_raw)?;
        let enc = encode_deepsea_program_to_imem(&dec)?;
        assert_eq!(enc.as_slice(), jf_raw.as_slice());
        let _rec = recover_llo_bundles_from_deepsea_program(&dec);
    }

    let pf_bundles = [PufferfishBundleBytes([0xFF_u8; 51]); 10];
    let pf_raw = encode_pufferfish_hbm_chunk(&pf_bundles);
    let pf_dec = decode_imem_to_deepsea_program(DeepseaIsaFamily::Pufferfish, &pf_raw)?;
    let pf_enc = encode_deepsea_program_to_imem(&pf_dec)?;
    assert_eq!(pf_enc.as_slice(), pf_raw.as_slice());
    let _pf_rec = recover_llo_bundles_from_deepsea_program(&pf_dec);

    for (fam, tag_byte) in [
        (DeepseaIsaFamily::Viperfish, 0x55_u8),
        (DeepseaIsaFamily::Ghostlite, 0x53_u8),
        (DeepseaIsaFamily::Ghostfish, 0x50_u8),
    ] {
        for fill in [0x00_u8, 0xFF_u8, 0x3C_u8] {
            let mut raw64 = [fill; 64];
            raw64[63] = tag_byte;
            let dec = decode_imem_to_deepsea_program(fam, &raw64)?;
            let enc = encode_deepsea_program_to_imem(&dec)?;
            assert_eq!(enc.as_slice(), raw64.as_slice());
            let _rec = recover_llo_bundles_from_deepsea_program(&dec);
        }
    }

    Ok(())
}

/// Verifies `LloIr -> DeepseaProgramEnvelope` (`lower_llo_ir_to_deepsea_program`), all four §8.2 functional-unit lowering pipelines,
///
/// and execution on `ArchitecturalBitStreamEngine`.
#[test]
#[allow(clippy::too_many_lines)]
fn test_phase5_functional_unit_pipelines_and_emulator_execution() -> LibTpuResult<()> {
    for generation in [
        TpuGeneration::V2,
        TpuGeneration::V3,
        TpuGeneration::V4,
        TpuGeneration::V4Lite,
        TpuGeneration::V5e,
        TpuGeneration::V5p,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        // 1. Direct `LloIr` -> RegAlloc -> VLIW Packer -> DeepSea Proto -> Hardware IMEM
        let mut ir = LloIr::new("phase5_kernel", generation);
        ir.next_vreg_id = 4;
        ir.blocks.push(LloBasicBlock {
            label: String::from("entry"),
            is_loop_body: false,
            trip_count: None,
            ops: vec![
                LloMicroOp {
                    id: 0,
                    llo_opcode: LloOpcodeProto::OpcodeNone,
                    tpu_opcode: TpuOpCode::AddF32,
                    unit: LloFunctionalUnit::Vector0,
                    element_type: ElementType::F32,
                    predicate: None,
                    negate_predicate: false,
                    defs: vec![LloRegOperand::Virtual {
                        id: 2,
                        class: LloRegClass::Vreg,
                    }],
                    uses: vec![
                        LloRegOperand::Virtual {
                            id: 0,
                            class: LloRegClass::Vreg,
                        },
                        LloRegOperand::Virtual {
                            id: 1,
                            class: LloRegClass::Vreg,
                        },
                    ],
                    imm_value: 0,
                    latency_cycles: 2,
                    memory_space: 1,
                    hlo_source_name: String::from("add.0"),
                },
                LloMicroOp {
                    id: 1,
                    llo_opcode: LloOpcodeProto::OpcodeNone,
                    tpu_opcode: TpuOpCode::DotGeneralF32,
                    unit: LloFunctionalUnit::MatrixMxu0,
                    element_type: ElementType::Bf16,
                    predicate: None,
                    negate_predicate: false,
                    defs: vec![LloRegOperand::Virtual {
                        id: 3,
                        class: LloRegClass::Vreg,
                    }],
                    uses: vec![
                        LloRegOperand::Virtual {
                            id: 2,
                            class: LloRegClass::Vreg,
                        },
                        LloRegOperand::Virtual {
                            id: 1,
                            class: LloRegClass::Vreg,
                        },
                    ],
                    imm_value: 1,
                    latency_cycles: 8,
                    memory_space: 1,
                    hlo_source_name: String::from("dot.1"),
                },
            ],
        });
        let env = lower_llo_ir_to_deepsea_program(&ir)?;
        assert!(env.bundle_count() >= 1);
        let hw_imem = encode_deepsea_program_to_imem(&env)?;

        // Execute the authentic DeepSea hardware IMEM inside `ArchitecturalBitStreamEngine`!
        let hbm = Arc::new(Mutex::new(SparseHbmStore::new()));
        let in0_iova = 0x0020_0000_u64;
        let in1_iova = 0x0020_1000_u64;
        let out_iova = 0x0020_2000_u64;
        let imem_slot_iova = HBM_IMEM_TENSORCORE_BASE;
        {
            let mut g = hbm.lock();
            g.write_bytes(imem_slot_iova, &hw_imem);
            g.write_bytes(in0_iova, &[0x40_u8; 64]);
            g.write_bytes(in1_iova, &[0x40_u8; 64]);
        }
        ArchitecturalBitStreamEngine::clear_program_cache();
        let mut trace_cursor = 0_u32;
        let (summary, _) = ArchitecturalBitStreamEngine::execute_from_hbm_with_cached_outputs(
            generation,
            DeviceId(0),
            &hbm,
            None,
            imem_slot_iova,
            hw_imem.len(),
            0,
            0,
            &[(in0_iova, 64), (in1_iova, 64)],
            &[(out_iova, 64)],
            100,
            &mut trace_cursor,
            0,
        )?;
        assert!(summary.tc_bundles_retired >= 1);

        // 2. §8.2 Scalar loop + branch delay slots + HostTrap + Halt
        for trap in [false, true] {
            let loop_seq =
                lower_scalar_loop_and_branch_sequence(generation, 4, SyncFlagId(2), trap);
            let expected_len = 5
                + usize::from(DeepseaIsaFamily::from_generation(generation).branch_delay_slots())
                + usize::from(trap);
            assert_eq!(loop_seq.len(), expected_len);
            let loop_env = lower_bundles_for_generation(generation, &loop_seq);
            let loop_imem = encode_deepsea_program_to_imem(&loop_env)?;
            let loop_dec = decode_imem_to_deepsea_program(loop_env.family(), &loop_imem)?;
            assert_eq!(loop_imem, encode_deepsea_program_to_imem(&loop_dec)?);
        }

        // 3. §8.2 Double- and triple-buffered async DMA + SyncFlag VWAIT
        for (depth, use_cmem) in [(2_u8, false), (3_u8, true)] {
            let dma_seq =
                lower_pipelined_dma_sync_sequence(generation, 4, depth, SyncFlagId(1), use_cmem);
            assert_eq!(dma_seq.len(), 12);
            let dma_env = lower_bundles_for_generation(generation, &dma_seq);
            let dma_imem = encode_deepsea_program_to_imem(&dma_env)?;
            let dma_dec = decode_imem_to_deepsea_program(dma_env.family(), &dma_imem)?;
            assert_eq!(dma_imem, encode_deepsea_program_to_imem(&dma_dec)?);
        }

        // 4. §8.2 VMEM VectorLoad/Store + VPU pack + EUP + XLU transpose/reduction
        let vpu_seq =
            lower_vmem_vpu_eup_xlu_sequence(generation, ElementType::Bf16, TpuOpCode::Rsqrt);
        assert_eq!(vpu_seq.len(), 4);
        let vpu_env = lower_bundles_for_generation(generation, &vpu_seq);
        let vpu_imem = encode_deepsea_program_to_imem(&vpu_env)?;
        assert_ne!(disassemble_deepsea_imem(vpu_env.family(), &vpu_imem)?, "");

        // 5. §8.2 Systolic MXU + Megacore barriers across all 7 precision modes
        for prec in [
            DeepseaMxuPrecision::Bf16Native,
            DeepseaMxuPrecision::Fp32ThreePassBf16,
            DeepseaMxuPrecision::Fp32RoundedNative,
            DeepseaMxuPrecision::Int8Signed,
            DeepseaMxuPrecision::Fp8E4M3Fn,
            DeepseaMxuPrecision::Fp8E5M2,
            DeepseaMxuPrecision::IronwoodMxfp4,
        ] {
            for mc in [false, true] {
                let mxu_seq = lower_systolic_mxu_and_megacore_pipeline(generation, prec, 2, mc);
                let (_, passes) = prec.mode_and_passes();
                let is_mc_chip = matches!(
                    generation,
                    TpuGeneration::V4 | TpuGeneration::V5p | TpuGeneration::V7x
                );
                let expected = 2 * usize::from(passes) * 2 + usize::from(mc && is_mc_chip);
                assert_eq!(mxu_seq.len(), expected);
                let mxu_env = lower_bundles_for_generation(generation, &mxu_seq);
                let mxu_imem = encode_deepsea_program_to_imem(&mxu_env)?;
                assert_eq!(
                    mxu_imem,
                    encode_deepsea_program_to_imem(&decode_imem_to_deepsea_program(
                        mxu_env.family(),
                        &mxu_imem
                    )?)?
                );
            }
        }
    }
    Ok(())
}

/// Verifies all error branches, malformed framing bytes, empty inputs, and edge-case
/// protobuf branches across `deepsea_lowering` and `core_engine` IMEM length checks.
#[test]
#[allow(clippy::too_many_lines)]
fn test_phase5_error_and_edge_branches() -> LibTpuResult<()> {
    // 1. Empty LloIr & zero-capacity RegisterAllocator errors
    let empty_ir = LloIr::new("empty", TpuGeneration::V6e);
    assert!(lower_llo_ir_to_deepsea_program(&empty_ir).is_err());

    let mut non_empty_ir = LloIr::new("non_empty", TpuGeneration::V6e);
    non_empty_ir.blocks.push(LloBasicBlock {
        label: String::from("b0"),
        is_loop_body: false,
        trip_count: None,
        ops: Vec::new(),
    });
    let zero_alloc = LloRegisterAllocator::with_capacities(
        TpuGeneration::V6e,
        LloBankCapacities {
            sregs: 0,
            vregs: 32,
            mregs: 4,
            pregs: 16,
            sync_flags: 64,
        },
    );
    assert!(lower_llo_ir_to_deepsea_program_with_allocator(&non_empty_ir, &zero_alloc).is_err());

    // 2. Empty program encoding errors across all 6 families
    assert!(
        encode_deepsea_program_to_imem(&DeepseaProgramEnvelope::Jellyfish(
            JellyfishIsaProgramProto::default()
        ))
        .is_err()
    );
    assert!(
        encode_deepsea_program_to_imem(&DeepseaProgramEnvelope::Dragonfish(
            JellyfishIsaProgramProto::default()
        ))
        .is_err()
    );
    assert!(
        encode_deepsea_program_to_imem(&DeepseaProgramEnvelope::Pufferfish(
            PufferfishTensorCoreProgramProto::default()
        ))
        .is_err()
    );
    assert!(
        encode_deepsea_program_to_imem(&DeepseaProgramEnvelope::Viperfish(
            ViperfishTensorCoreProgramProto::default()
        ))
        .is_err()
    );
    assert!(
        encode_deepsea_program_to_imem(&DeepseaProgramEnvelope::Ghostlite(
            GhostliteTensorCoreProgramProto::default()
        ))
        .is_err()
    );
    assert!(
        encode_deepsea_program_to_imem(&DeepseaProgramEnvelope::Ghostfish(
            IronwoodTensorCoreProgramProto::default()
        ))
        .is_err()
    );

    // 3. Empty, misaligned, and corrupt-framing IMEM decode/disassemble errors
    for fam in [
        DeepseaIsaFamily::Jellyfish,
        DeepseaIsaFamily::Dragonfish,
        DeepseaIsaFamily::Pufferfish,
        DeepseaIsaFamily::Viperfish,
        DeepseaIsaFamily::Ghostlite,
        DeepseaIsaFamily::Ghostfish,
    ] {
        assert!(decode_imem_to_deepsea_program(fam, &[]).is_err());
        assert!(decode_imem_to_deepsea_program(fam, &[0x55_u8; 17]).is_err());
        assert!(disassemble_deepsea_imem(fam, &[]).is_err());
    }
    // Corrupt framing bytes at exact chunk size (`128`, `512`, `64`)
    assert!(decode_imem_to_deepsea_program(DeepseaIsaFamily::Jellyfish, &[0_u8; 128]).is_err());
    assert!(decode_imem_to_deepsea_program(DeepseaIsaFamily::Dragonfish, &[0_u8; 128]).is_err());
    assert!(decode_imem_to_deepsea_program(DeepseaIsaFamily::Pufferfish, &[0_u8; 512]).is_err());
    assert!(decode_imem_to_deepsea_program(DeepseaIsaFamily::Viperfish, &[0_u8; 64]).is_err());
    assert!(decode_imem_to_deepsea_program(DeepseaIsaFamily::Ghostlite, &[0_u8; 64]).is_err());
    assert!(decode_imem_to_deepsea_program(DeepseaIsaFamily::Ghostfish, &[0_u8; 64]).is_err());

    // 4. `decode_hardware_or_legacy_imem_for_generation` empty, non-magic legacy width, and corrupt-tag legacy width
    assert!(decode_hardware_or_legacy_imem_for_generation(TpuGeneration::V5p, &[]).is_err());
    assert!(
        decode_hardware_or_legacy_imem_for_generation(TpuGeneration::V5p, &[0_u8; 52]).is_err()
    );
    let mut corrupt_legacy = [0_u8; 52];
    corrupt_legacy[0] = 0x55;
    corrupt_legacy[7] = 0xFF;
    assert!(
        decode_hardware_or_legacy_imem_for_generation(TpuGeneration::V5p, &corrupt_legacy).is_err()
    );

    // 5. Edge-case minimal Proto structures (e.g., `annotations` with `bundle_index: None` / `power.len() != 11`,
    //    `immediates: None`, `predicates: None`, `vector_scalar: None`, `Dma { inst: None }`, `ScalarAlu { scalar_alu_0: None }`)
    let jf_edge = JellyfishIsaProgramProto {
        bundles: vec![JellyfishIsaBundleProto::default()],
        annotations: Some(jf_pb::Annotations {
            branch_targets: vec![
                jf_pb::BranchTargetAnnotation {
                    bundle_index: None,
                    power: vec![0; 11],
                },
                jf_pb::BranchTargetAnnotation {
                    bundle_index: Some(0),
                    power: vec![1, 2],
                },
            ],
            branches: Vec::new(),
            overlays: Vec::new(),
        }),
    };
    assert_eq!(
        encode_jellyfish_program_to_imem(&jf_edge, false)?.len(),
        128
    );

    let vf_edge = ViperfishTensorCoreProgramProto {
        bundles: vec![
            ViperfishTensorCoreBundleProto {
                scalar_instruction: Some(vxc_pb::tensor_core_bundle::ScalarInstruction::Dma(
                    vxc_pb::TensorCoreDma {
                        inst: None,
                        ..vxc_pb::TensorCoreDma::default()
                    },
                )),
                immediates: None,
                vector_scalar: None,
                ..ViperfishTensorCoreBundleProto::default()
            },
            ViperfishTensorCoreBundleProto {
                scalar_instruction: Some(vxc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(
                    vxc_pb::ScalarSubBundle {
                        scalar_alu_0: None,
                        scalar_alu_1: None,
                    },
                )),
                ..ViperfishTensorCoreBundleProto::default()
            },
        ],
    };
    let vf_edge_imem = encode_viperfish_program_to_imem(&vf_edge)?;
    assert_eq!(vf_edge_imem.len(), 128);
    let _ = recover_llo_bundles_from_deepsea_program(&DeepseaProgramEnvelope::Viperfish(vf_edge));

    let ghostlite_edge = GhostliteTensorCoreProgramProto {
        bundles: vec![GhostliteTensorCoreBundleProto {
            scalar_instruction: Some(glc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(
                glc_pb::ScalarSubBundle {
                    scalar_alu_0: None,
                    scalar_alu_1: None,
                },
            )),
            immediates: None,
            ..GhostliteTensorCoreBundleProto::default()
        }],
    };
    assert_eq!(encode_ghostlite_program_to_imem(&ghostlite_edge)?.len(), 64);
    let _ = recover_llo_bundles_from_deepsea_program(&DeepseaProgramEnvelope::Ghostlite(
        ghostlite_edge,
    ));

    let ironwood_edge = IronwoodTensorCoreProgramProto {
        bundles: vec![
            IronwoodTensorCoreBundleProto {
                scalar_instruction: Some(gfc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(
                    gfc_pb::ScalarSubBundle {
                        scalar_alu_0: None,
                        scalar_alu_1: None,
                    },
                )),
                predicates: None,
                immediates: None,
                ..IronwoodTensorCoreBundleProto::default()
            },
            IronwoodTensorCoreBundleProto {
                predicates: Some(gfc_pb::TensorCorePredicates {
                    pred_0: None,
                    ..gfc_pb::TensorCorePredicates::default()
                }),
                ..IronwoodTensorCoreBundleProto::default()
            },
        ],
    };
    assert_eq!(encode_ironwood_program_to_imem(&ironwood_edge)?.len(), 128);
    let _ =
        recover_llo_bundles_from_deepsea_program(&DeepseaProgramEnvelope::Ghostfish(ironwood_edge));

    // 6. Verify `decode_imem_to_viperfish_program` when `vres_kind == 3` (`PopEupResult`) and `dma_bits & 1 != 0 && s0_tag != 0`
    let mut raw_vfc = [0_u8; 64];
    write_bundle_bitfield(&mut raw_vfc, 20, 3, 3)?;
    write_bundle_bitfield(&mut raw_vfc, 293, 6, 1)?;
    write_bundle_bitfield(&mut raw_vfc, 477, 6, 7)?;
    raw_vfc[63] = 0x55;
    let dec_vfc = decode_imem_to_viperfish_program(&raw_vfc)?;
    assert_eq!(dec_vfc.bundles.len(), 1);
    let mut raw_vfc_8 = [0_u8; 64];
    write_bundle_bitfield(&mut raw_vfc_8, 477, 6, 8)?;
    raw_vfc_8[63] = 0x55;
    assert_eq!(
        decode_imem_to_viperfish_program(&raw_vfc_8)?.bundles.len(),
        1
    );

    // 7. Verify `ArchitecturalBitStreamEngine::execute_from_hbm_with_cached_outputs` rejects misaligned IMEM and corrupt DeepSea IMEM
    let hbm = Arc::new(Mutex::new(SparseHbmStore::new()));
    ArchitecturalBitStreamEngine::clear_program_cache();
    let mut tc = 0_u32;
    assert!(
        ArchitecturalBitStreamEngine::execute_from_hbm_with_cached_outputs(
            TpuGeneration::V2,
            DeviceId(0),
            &hbm,
            None,
            HBM_IMEM_TENSORCORE_BASE,
            13,
            0,
            0,
            &[],
            &[],
            0,
            &mut tc,
            0,
        )
        .is_err()
    );
    assert!(
        ArchitecturalBitStreamEngine::execute_from_hbm_with_cached_outputs(
            TpuGeneration::V2,
            DeviceId(0),
            &hbm,
            None,
            HBM_IMEM_TENSORCORE_BASE,
            128,
            0,
            0,
            &[],
            &[],
            0,
            &mut tc,
            0,
        )
        .is_err()
    );

    // Exercise Jellyfish Halt and Pufferfish VectorFloatMul reconstruction in recover_llo_bundles_from_deepsea_program
    let mut jf_halt = LloBundle::from_bytes(&[0_u8; 64]);
    jf_halt.generation = TpuGeneration::V2;
    jf_halt.scalar_slots[0].opcode = DeepseaScalarOp::Halt as u8;
    jf_halt.bundle_flags = 0x0001;
    let jf_halt_env = lower_bundles_for_generation(TpuGeneration::V2, &[jf_halt]);
    let jf_halt_recovered = recover_llo_bundles_from_deepsea_program(&jf_halt_env);
    assert_eq!(
        jf_halt_recovered.first().map(|b| b.scalar_slots[0].opcode),
        Some(DeepseaScalarOp::Halt as u8)
    );

    let mut pfc_mul = LloBundle::from_bytes(&[0_u8; 64]);
    pfc_mul.generation = TpuGeneration::V4;
    pfc_mul.vector_slots[0].opcode = u16::from(TpuOpCode::MulF32 as u8);
    pfc_mul.vector_slots[0].dst_vreg = 3;
    pfc_mul.bundle_flags = 0x0002;
    let pfc_mul_env = lower_bundles_for_generation(TpuGeneration::V4, &[pfc_mul]);
    let pfc_mul_recovered = recover_llo_bundles_from_deepsea_program(&pfc_mul_env);
    assert_eq!(
        pfc_mul_recovered.first().map(|b| b.vector_slots[0].opcode),
        Some(u16::from(TpuOpCode::MulF32 as u8))
    );

    Ok(())
}

/// Live Cloud TPU silicon verification for Phase 5 (§8.1 & §8.2).
///
/// Enumerates physical Cloud TPU `PCIe` `0x1ae0` chips, verifies `encode(decode(official_imem)) == official_imem`
/// (`0` bit diffs) across freshly compiled live `libtpu==0.0.54` `*.imem.bin` kernels in
/// `LIBTPU_LIVE_IMEM_DIR`, and verifies authentic `DeepSea` codegen across scalar loops, async DMA,
/// `VMEM`/`VPU`/`EUP`/`XLU`, and systolic `MXU` pipelines for the live silicon generation.
#[test]
#[ignore = "Requires live Cloud TPU VM + LIBTPU_LIVE_IMEM_DIR captured official IMEM segments"]
fn test_live_cloud_tpu_phase5_official_imem_decode_reencode_and_deepsea_codegen() -> LibTpuResult<()>
{
    use crate::hal::pcie::SysfsPcieEnumerator;

    let sysfs_pci = std::path::Path::new("/sys/bus/pci/devices");
    let dev_root = std::path::Path::new("/dev");
    let functions = SysfsPcieEnumerator::enumerate_devices(sysfs_pci, dev_root)?;
    assert_ne!(
        functions.len(),
        0,
        "Expected >= 1 physical Cloud TPU 0x1ae0 PCIe device"
    );
    let generation = functions
        .first()
        .map_or(TpuGeneration::V6e, |f| f.generation);
    let family = DeepseaIsaFamily::from_generation(generation);

    let live_dir = std::env::var("LIBTPU_LIVE_IMEM_DIR")
        .unwrap_or_else(|_| String::from("/dev/shm/libtpu-exp/live_imem"));
    let mut verified_files = 0_usize;
    let mut verified_bundles = 0_usize;
    for entry in std::fs::read_dir(&live_dir)? {
        let entry = entry?;
        let path = entry.path();
        if path
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .is_some_and(|n| n.ends_with(".imem.bin"))
        {
            let official_imem = std::fs::read(&path)?;
            let decoded = decode_imem_to_deepsea_program(family, &official_imem)?;
            let reencoded = encode_deepsea_program_to_imem(&decoded)?;
            assert_eq!(
                official_imem,
                reencoded,
                "Non-zero bit diff on live Cloud TPU {} IMEM {}",
                family.code(),
                path.display()
            );
            let asm = disassemble_deepsea_program(&decoded);
            assert!(asm.contains(family.code()));
            verified_bundles = verified_bundles.saturating_add(decoded.bundle_count());
            verified_files = verified_files.saturating_add(1);
        }
    }
    assert!(
        verified_files >= 4,
        "Expected >= 4 live official Cloud TPU IMEM kernels in {live_dir}, got {verified_files}"
    );
    assert!(verified_bundles >= 64);

    // Also lower & round-trip all four §8.2 functional-unit pipelines for the live chip generation
    let mut combined = lower_scalar_loop_and_branch_sequence(generation, 8, SyncFlagId(1), true);
    combined.extend(lower_pipelined_dma_sync_sequence(
        generation,
        4,
        3,
        SyncFlagId(2),
        matches!(generation, TpuGeneration::V4),
    ));
    combined.extend(lower_vmem_vpu_eup_xlu_sequence(
        generation,
        ElementType::Bf16,
        TpuOpCode::Rsqrt,
    ));
    combined.extend(lower_systolic_mxu_and_megacore_pipeline(
        generation,
        DeepseaMxuPrecision::Bf16Native,
        4,
        true,
    ));
    let lowered_env = lower_bundles_for_generation(generation, &combined);
    let lowered_imem = encode_deepsea_program_to_imem(&lowered_env)?;
    let redecoded = decode_imem_to_deepsea_program(family, &lowered_imem)?;
    assert_eq!(lowered_imem, encode_deepsea_program_to_imem(&redecoded)?);

    println!(
        "LIVE_PHASE5_PASS generation={generation:?} family={} files={verified_files} official_bundles={verified_bundles} lowered_bytes={}",
        family.code(),
        lowered_imem.len()
    );
    Ok(())
}

#[test]
fn test_phase5_validate_ironwood_gfc_mx_and_sc_v3_vliw_all_branches() -> LibTpuResult<()> {
    use crate::proto::generated_prost_schemas::asic_sw::deepsea::gxc::gfc::isa as gfc_sc;
    use crate::proto::{
        IronwoodSparseCoreScsProgramProto, IronwoodSparseCoreTecBundleProto,
        IronwoodSparseCoreTecProgramProto,
    };
    use crate::types::{
        IronwoodSparseCoreV3SortDedupDescriptor, IronwoodStochasticRoundingMode, MxScalingBlockSize,
    };

    let sr_seed = 0xCAFE_BABE_u32;
    let mut b0 = LloBundle::default();
    b0.vector_slots[0] = VectorAluSlot {
        opcode: TpuOpCode::Convert as u16,
        element_type: ElementType::F4E2M1Fn as u8,
        lane_mask: 0xFF,
        dst_vreg: 2,
        src0_vreg: 0,
        src1_vreg: 1,
        src2_vreg: 0,
    };
    b0.matrix_slots[0] = MatrixMxuSlot {
        opcode: TpuOpCode::DotGeneralF32 as u8,
        precision_mode: 5,
        flags: 0,
        acc_vreg: 4,
        lhs_vreg: 2,
        rhs_vreg: 3,
        k_tiles: 1,
    };
    b0.immediates[4] = sr_seed;
    let tc_prog = lower_bundles_to_ironwood_program(&[b0]);
    let sc_scs = IronwoodSparseCoreScsProgramProto {
        bundles: vec![gfc_sc::SparseCoreScsBundle::default()],
    };
    let sc_tec = IronwoodSparseCoreTecProgramProto {
        bundles: vec![IronwoodSparseCoreTecBundleProto::default()],
    };
    let desc = IronwoodSparseCoreV3SortDedupDescriptor {
        device_id: 0,
        pcie_device_id: 0x0076,
        active_subcores: 4,
        v3_bundle_bytes: 24,
        vocabulary_rows: 1_000_000,
        coo_input_ids: 2_048,
        gfc_iwc_status_csr: 0x0001,
    };

    // Valid RNE + SR (imm_4 and imm_0) + Block32 + Block64 across F4E2M1Fn / F8E4M3Fn / F8E5M2
    let audit_rne = validate_ironwood_gfc_mx_and_sc_v3_vliw(
        &tc_prog,
        &sc_scs,
        &sc_tec,
        ElementType::F4E2M1Fn,
        MxScalingBlockSize::Block32OcpMxV1,
        IronwoodStochasticRoundingMode::RoundNearestEven,
        &desc,
    )?;
    assert_eq!(audit_rne.gfc_bundle_count, 1);
    assert_eq!(audit_rne.mx_pack_slot_count, 1);
    assert_eq!(audit_rne.mx_contraction_slot_count, 1);
    assert_eq!(audit_rne.sc_v3_bundle_count, 2);

    let audit_sr = validate_ironwood_gfc_mx_and_sc_v3_vliw(
        &tc_prog,
        &sc_scs,
        &sc_tec,
        ElementType::F8E4M3Fn,
        MxScalingBlockSize::Block64IronwoodWide,
        IronwoodStochasticRoundingMode::StochasticThreeFry32 { seed: sr_seed },
        &desc,
    )?;
    assert_eq!(audit_sr.block_size, MxScalingBlockSize::Block64IronwoodWide);

    let mut b_imm0 = b0;
    b_imm0.immediates[4] = 0;
    b_imm0.immediates[0] = sr_seed;
    b_imm0.vector_slots[0].element_type = ElementType::F8E5M2 as u8;
    b_imm0.matrix_slots[0].precision_mode = 4;
    let tc_prog_e5m2 = lower_bundles_to_ironwood_program(&[b_imm0]);
    assert!(
        validate_ironwood_gfc_mx_and_sc_v3_vliw(
            &tc_prog_e5m2,
            &sc_scs,
            &sc_tec,
            ElementType::F8E5M2,
            MxScalingBlockSize::Block32OcpMxV1,
            IronwoodStochasticRoundingMode::StochasticThreeFry32 { seed: sr_seed },
            &desc,
        )
        .is_ok()
    );

    // Error branches: unsupported dtype, CSR trap, invalid SC V3 desc, empty bundles, missing slots/SR, empty SCS/TEC
    assert!(matches!(
        validate_ironwood_gfc_mx_and_sc_v3_vliw(
            &tc_prog,
            &sc_scs,
            &sc_tec,
            ElementType::F32,
            MxScalingBlockSize::Block32OcpMxV1,
            IronwoodStochasticRoundingMode::RoundNearestEven,
            &desc,
        ),
        Err(LibTpuError::IronwoodPhysicalSiliconBringUpError(_))
    ));
    assert!(matches!(
        validate_ironwood_gfc_mx_and_sc_v3_vliw(
            &tc_prog,
            &sc_scs,
            &sc_tec,
            ElementType::F4E2M1Fn,
            MxScalingBlockSize::Block32OcpMxV1,
            IronwoodStochasticRoundingMode::RoundNearestEven,
            &IronwoodSparseCoreV3SortDedupDescriptor {
                gfc_iwc_status_csr: 0xDEAD_0001,
                ..desc
            },
        ),
        Err(LibTpuError::IronwoodPhysicalSiliconBringUpError(_))
    ));
    assert!(matches!(
        validate_ironwood_gfc_mx_and_sc_v3_vliw(
            &tc_prog,
            &sc_scs,
            &sc_tec,
            ElementType::F4E2M1Fn,
            MxScalingBlockSize::Block32OcpMxV1,
            IronwoodStochasticRoundingMode::RoundNearestEven,
            &IronwoodSparseCoreV3SortDedupDescriptor {
                v3_bundle_bytes: 16,
                ..desc
            },
        ),
        Err(LibTpuError::IronwoodPhysicalSiliconBringUpError(_))
    ));
    assert!(matches!(
        validate_ironwood_gfc_mx_and_sc_v3_vliw(
            &IronwoodTensorCoreProgramProto::default(),
            &sc_scs,
            &sc_tec,
            ElementType::F4E2M1Fn,
            MxScalingBlockSize::Block32OcpMxV1,
            IronwoodStochasticRoundingMode::RoundNearestEven,
            &desc,
        ),
        Err(LibTpuError::IronwoodPhysicalSiliconBringUpError(_))
    ));
    assert!(matches!(
        validate_ironwood_gfc_mx_and_sc_v3_vliw(
            &lower_bundles_to_ironwood_program(&[LloBundle::default()]),
            &sc_scs,
            &sc_tec,
            ElementType::F4E2M1Fn,
            MxScalingBlockSize::Block32OcpMxV1,
            IronwoodStochasticRoundingMode::RoundNearestEven,
            &desc,
        ),
        Err(LibTpuError::IronwoodPhysicalSiliconBringUpError(_))
    ));
    assert!(matches!(
        validate_ironwood_gfc_mx_and_sc_v3_vliw(
            &tc_prog,
            &sc_scs,
            &sc_tec,
            ElementType::F4E2M1Fn,
            MxScalingBlockSize::Block32OcpMxV1,
            IronwoodStochasticRoundingMode::StochasticThreeFry32 { seed: 0x9999 },
            &desc,
        ),
        Err(LibTpuError::IronwoodPhysicalSiliconBringUpError(_))
    ));
    let mut no_mxu = b0;
    no_mxu.matrix_slots[0].opcode = 0;
    assert!(matches!(
        validate_ironwood_gfc_mx_and_sc_v3_vliw(
            &lower_bundles_to_ironwood_program(&[no_mxu]),
            &sc_scs,
            &sc_tec,
            ElementType::F4E2M1Fn,
            MxScalingBlockSize::Block32OcpMxV1,
            IronwoodStochasticRoundingMode::RoundNearestEven,
            &desc,
        ),
        Err(LibTpuError::IronwoodPhysicalSiliconBringUpError(_))
    ));
    let mut no_imm = tc_prog.clone();
    if let Some(first_b) = no_imm.bundles.first_mut() {
        first_b.immediates = None;
    }
    assert!(matches!(
        validate_ironwood_gfc_mx_and_sc_v3_vliw(
            &no_imm,
            &sc_scs,
            &sc_tec,
            ElementType::F4E2M1Fn,
            MxScalingBlockSize::Block32OcpMxV1,
            IronwoodStochasticRoundingMode::StochasticThreeFry32 { seed: sr_seed },
            &desc,
        ),
        Err(LibTpuError::IronwoodPhysicalSiliconBringUpError(_))
    ));
    assert!(matches!(
        validate_ironwood_gfc_mx_and_sc_v3_vliw(
            &tc_prog,
            &IronwoodSparseCoreScsProgramProto::default(),
            &sc_tec,
            ElementType::F4E2M1Fn,
            MxScalingBlockSize::Block32OcpMxV1,
            IronwoodStochasticRoundingMode::RoundNearestEven,
            &desc,
        ),
        Err(LibTpuError::IronwoodPhysicalSiliconBringUpError(_))
    ));
    assert!(matches!(
        validate_ironwood_gfc_mx_and_sc_v3_vliw(
            &tc_prog,
            &sc_scs,
            &IronwoodSparseCoreTecProgramProto::default(),
            ElementType::F4E2M1Fn,
            MxScalingBlockSize::Block32OcpMxV1,
            IronwoodStochasticRoundingMode::RoundNearestEven,
            &desc,
        ),
        Err(LibTpuError::IronwoodPhysicalSiliconBringUpError(_))
    ));
    Ok(())
}
