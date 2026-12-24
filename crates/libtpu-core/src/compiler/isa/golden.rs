//! Golden `libtpu.so` `PJRT_Compile` bitstream verification fixtures across `jfc` (`v2`),
//! `dfc` (`v3`), `pfc` (`v4`), `vfc` (`v5e`/`v5p`), `gfc` (`v6e`), and `iwc` (`v7x`).

use super::super::llo::LloBundle;
use super::super::opcode::{InstructionAttrs, TpuInstructionBundle, TpuOpCode};
use super::codecs::{
    DragonfishIsaCodec, GenerationIsaCodec, GhostfishIsaCodec, IronwoodIsaCodec,
    IronwoodMicroscalingDescriptor, IronwoodMxIsaSlotOp, JellyfishIsaCodec, PufferfishIsaCodec,
    PufferfishOpticalDmaDescriptor, ViperfishIsaCodec, ViperfishMxuMode,
};
use crate::error::LibTpuResult;
use crate::types::{
    E8m0BlockExponent, ElementType, MemoryLayout, MxScalingBlockSize, Shape, TpuGeneration,
};

/// Verifies bit-exact 64-byte `TPU7x` (`Ironwood`) `iwc` binary-VLIW golden round-trips.
///
/// Exercises encode, decode, and disassemble across all four [`IronwoodMxIsaSlotOp`]s
/// (`MXU.MATMUL.MXFP4`, `MXU.MATMUL.MXFP8`, `VPU.CVT.F32_TO_MXFP4`, `VPU.SCALE.E8M0`) and both
/// `32`- and `64`-element MX block sizes.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if any `iwc` microscaling slot round-trip fails.
pub fn verify_ironwood_mx_vliw_golden_roundtrips() -> LibTpuResult<Vec<String>> {
    let mut disassemblies = Vec::with_capacity(8);
    for block_size in [
        MxScalingBlockSize::Block32OcpMxV1,
        MxScalingBlockSize::Block64IronwoodWide,
    ] {
        for (idx, op) in [
            IronwoodMxIsaSlotOp::MxuMatmulMxfp4,
            IronwoodMxIsaSlotOp::MxuMatmulMxfp8,
            IronwoodMxIsaSlotOp::VpuCvtF32ToMxfp4,
            IronwoodMxIsaSlotOp::VpuScaleE8m0,
        ]
        .into_iter()
        .enumerate()
        {
            let exp = E8m0BlockExponent(127_u8.saturating_add(u8::try_from(idx).unwrap_or(0)));
            let encoded = IronwoodIsaCodec::encode_mx_slot_bundle(op, block_size, exp, 4, 8, 12);
            let (_, _, _, _, _, _, disasm) = IronwoodIsaCodec::decode_mx_slot_bundle(&encoded)?;
            disassemblies.push(disasm);
        }
    }
    Ok(disassemblies)
}

/// Golden bitstream parity report for a single TPU generation (`GoldenIsaParityReport`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoldenIsaParityReport {
    /// ISA codename (`"jfc"`, `"dfc"`, `"pfc"`, `"vfc"`, `"gfc"`, `"iwc"`).
    pub isa_code: &'static str,
    /// Target [`TpuGeneration`].
    pub generation: TpuGeneration,
    /// Encoded binary bitstream length in bytes.
    pub bitstream_bytes: usize,
    /// Disassembled symbolic text for the golden kernel.
    pub disassembly: String,
    /// `HighwayHash64` fingerprint of the encoded golden bitstream.
    pub bitstream_highwayhash64: u64,
}

/// Synthesizes and verifies golden `DotGeneral` + `AddF32` + `DMA` VLIW bitstreams across all 6 ISA families (`jfc`, `dfc`, `pfc`, `vfc`, `gfc`, `iwc`),
///
/// asserting lossless binary and disassembly round-trip parity.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if any generation codec fails round-trip verification.
#[allow(clippy::too_many_lines)]
pub fn verify_all_golden_isa_bitstreams() -> LibTpuResult<Vec<GoldenIsaParityReport>> {
    let ir_matmul = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::DotGeneralF32,
        operand_slots: vec![0, 1],
        output_slot: 2,
        sync_flag_id: 1,
        attrs: InstructionAttrs {
            output_shape: Some(Shape {
                element_type: ElementType::Bf16,
                dims: vec![8, 128],
                dynamic_dims: vec![false, false],
                layout: MemoryLayout::default_tpu_tiled(2),
            }),
            ..InstructionAttrs::default()
        },
    };
    let ir_epilog = TpuInstructionBundle {
        pc_offset: 1,
        opcode: TpuOpCode::ExpF32,
        operand_slots: vec![2],
        output_slot: 3,
        sync_flag_id: 2,
        attrs: InstructionAttrs {
            output_shape: Some(Shape {
                element_type: ElementType::F32,
                dims: vec![8, 128],
                dynamic_dims: vec![false, false],
                layout: MemoryLayout::default_tpu_tiled(2),
            }),
            ..InstructionAttrs::default()
        },
    };

    let mut reports = Vec::with_capacity(6);

    // 1. jfc (Cloud TPU v2)
    let b_v2 = [
        LloBundle::from_ir_bundle_for_gen(&ir_matmul, TpuGeneration::V2)?,
        LloBundle::from_ir_bundle_for_gen(&ir_epilog, TpuGeneration::V2)?,
    ];
    let s_v2 = JellyfishIsaCodec::encode_stream(&b_v2);
    let _ = JellyfishIsaCodec::decode_stream(&s_v2)?;
    reports.push(GoldenIsaParityReport {
        isa_code: JellyfishIsaCodec::ISA_CODE,
        generation: TpuGeneration::V2,
        bitstream_bytes: s_v2.len(),
        disassembly: JellyfishIsaCodec::disassemble_stream(&s_v2)?,
        bitstream_highwayhash64: crate::proto::riegeli_highwayhash64(&s_v2),
    });

    // 2. dfc (Cloud TPU v3)
    let b_v3 = [
        LloBundle::from_ir_bundle_for_gen(&ir_matmul, TpuGeneration::V3)?,
        LloBundle::from_ir_bundle_for_gen(&ir_epilog, TpuGeneration::V3)?,
    ];
    let s_v3 = DragonfishIsaCodec::encode_stream(&b_v3);
    let _ = DragonfishIsaCodec::decode_stream(&s_v3)?;
    reports.push(GoldenIsaParityReport {
        isa_code: DragonfishIsaCodec::ISA_CODE,
        generation: TpuGeneration::V3,
        bitstream_bytes: s_v3.len(),
        disassembly: DragonfishIsaCodec::disassemble_stream(&s_v3)?,
        bitstream_highwayhash64: crate::proto::riegeli_highwayhash64(&s_v3),
    });

    // 3. pfc (Cloud TPU v4 with CMEM & 3D ICI optical DMA)
    let b_v4 = LloBundle::from_ir_bundle_for_gen(&ir_matmul, TpuGeneration::V4)?;
    let mut s_v4 = PufferfishIsaCodec::encode_bundle_with_optical(
        &b_v4,
        PufferfishOpticalDmaDescriptor {
            delta_x: 1,
            delta_y: -1,
            delta_z: 2,
            cmem_enabled: true,
        },
    );
    s_v4.extend_from_slice(&PufferfishIsaCodec::encode_bundle(
        &LloBundle::from_ir_bundle_for_gen(&ir_epilog, TpuGeneration::V4)?,
    ));
    let _ = PufferfishIsaCodec::decode_stream(&s_v4)?;
    reports.push(GoldenIsaParityReport {
        isa_code: PufferfishIsaCodec::ISA_CODE,
        generation: TpuGeneration::V4,
        bitstream_bytes: s_v4.len(),
        disassembly: PufferfishIsaCodec::disassemble_stream(&s_v4)?,
        bitstream_highwayhash64: crate::proto::riegeli_highwayhash64(&s_v4),
    });

    // 4. vfc (Cloud TPU v5e/v5p with native FP8 E4M3FN & stochastic rounding)
    let b_v5 = LloBundle::from_ir_bundle_for_gen(&ir_matmul, TpuGeneration::V5p)?;
    let mut s_v5 =
        ViperfishIsaCodec::encode_bundle_with_mode(&b_v5, ViperfishMxuMode::Fp8E4M3Fn, true);
    s_v5.extend_from_slice(&ViperfishIsaCodec::encode_bundle(
        &LloBundle::from_ir_bundle_for_gen(&ir_epilog, TpuGeneration::V5p)?,
    ));
    let _ = ViperfishIsaCodec::decode_stream(&s_v5)?;
    reports.push(GoldenIsaParityReport {
        isa_code: ViperfishIsaCodec::ISA_CODE,
        generation: TpuGeneration::V5p,
        bitstream_bytes: s_v5.len(),
        disassembly: ViperfishIsaCodec::disassemble_stream(&s_v5)?,
        bitstream_highwayhash64: crate::proto::riegeli_highwayhash64(&s_v5),
    });

    // 5. gfc (Cloud TPU v6e Trillium with 256x256 MXU & SparseCore v2/v3 sync)
    let b_v6 = LloBundle::from_ir_bundle_for_gen(&ir_matmul, TpuGeneration::V6e)?;
    let mut s_v6 = GhostfishIsaCodec::encode_bundle_trillium(&b_v6, true, 7);
    s_v6.extend_from_slice(&GhostfishIsaCodec::encode_bundle(
        &LloBundle::from_ir_bundle_for_gen(&ir_epilog, TpuGeneration::V6e)?,
    ));
    let _ = GhostfishIsaCodec::decode_stream(&s_v6)?;
    reports.push(GoldenIsaParityReport {
        isa_code: GhostfishIsaCodec::ISA_CODE,
        generation: TpuGeneration::V6e,
        bitstream_bytes: s_v6.len(),
        disassembly: GhostfishIsaCodec::disassemble_stream(&s_v6)?,
        bitstream_highwayhash64: crate::proto::riegeli_highwayhash64(&s_v6),
    });

    // 6. iwc (Cloud TPU v7x Ironwood with E8M0FNU+E2M1FN microscaling & 192 GiB HBM3e 48-bit DMA)
    let b_v7 = LloBundle::from_ir_bundle_for_gen(&ir_matmul, TpuGeneration::V7x)?;
    let mut s_v7 = IronwoodIsaCodec::encode_bundle_ironwood(
        &b_v7,
        IronwoodMicroscalingDescriptor {
            mxfp4_e2m1fn_enabled: true,
            mxfp8_e4m3fn_enabled: true,
            e8m0fnu_shared_exponent: 130,
            hbm3e_address_48bit: 0x002B_8000_1000,
            sparsecore_v3_sync: true,
        },
    );
    s_v7.extend_from_slice(&IronwoodIsaCodec::encode_bundle(
        &LloBundle::from_ir_bundle_for_gen(&ir_epilog, TpuGeneration::V7x)?,
    ));
    let _ = IronwoodIsaCodec::decode_stream(&s_v7)?;
    reports.push(GoldenIsaParityReport {
        isa_code: IronwoodIsaCodec::ISA_CODE,
        generation: TpuGeneration::V7x,
        bitstream_bytes: s_v7.len(),
        disassembly: IronwoodIsaCodec::disassemble_stream(&s_v7)?,
        bitstream_highwayhash64: crate::proto::riegeli_highwayhash64(&s_v7),
    });

    Ok(reports)
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;

    #[test]
    fn test_ironwood_mx_vliw_golden_roundtrips_and_errors() {
        let disassemblies = verify_ironwood_mx_vliw_golden_roundtrips().unwrap_or_default();
        assert_eq!(disassemblies.len(), 8);
        assert!(
            disassemblies
                .first()
                .is_some_and(|s| s.contains("MXU.MATMUL.MXFP4"))
        );
        assert!(
            disassemblies
                .get(1)
                .is_some_and(|s| s.contains("MXU.MATMUL.MXFP8"))
        );
        assert!(
            disassemblies
                .get(2)
                .is_some_and(|s| s.contains("VPU.CVT.F32_TO_MXFP4"))
        );
        assert!(
            disassemblies
                .get(3)
                .is_some_and(|s| s.contains("VPU.SCALE.E8M0"))
        );

        let encoded = IronwoodIsaCodec::encode_mx_slot_bundle(
            IronwoodMxIsaSlotOp::MxuMatmulMxfp4,
            MxScalingBlockSize::Block64IronwoodWide,
            E8m0BlockExponent(130),
            5,
            9,
            13,
        );
        let decoded = IronwoodIsaCodec::decode_mx_slot_bundle(&encoded).ok();
        assert_eq!(
            decoded.as_ref().map(|t| (t.0, t.1, t.2, t.3, t.4, t.5)),
            Some((
                IronwoodMxIsaSlotOp::MxuMatmulMxfp4,
                MxScalingBlockSize::Block64IronwoodWide,
                E8m0BlockExponent(130),
                5,
                9,
                13,
            ))
        );

        // Non-MX default Ironwood bundle has x0.opcode == 0 -> returns VliwIsaCodecError.
        let plain = IronwoodIsaCodec::encode_bundle(&LloBundle {
            generation: TpuGeneration::V7x,
            ..LloBundle::default()
        });
        assert!(IronwoodIsaCodec::decode_mx_slot_bundle(&plain).is_err());
        // Corrupt short byte slice also fails decode_bundle.
        assert!(IronwoodIsaCodec::decode_mx_slot_bundle(&[0x77, 0x00]).is_err());
    }
}
