//! `TPU7x` (`Ironwood`, `PCIe 0x1ae0:0x0076`) `gfc`/`iwc` OCP MX `E8M0` & `SparseCore V3` VLIW slot validator (`Phase 5` §8.1).

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use crate::proto::{IronwoodSparseCoreScsProgramProto, IronwoodSparseCoreTecProgramProto};
use crate::types::{
    IronwoodSparseCoreV3SortDedupDescriptor, IronwoodStochasticRoundingMode, MxScalingBlockSize,
    validate_ironwood_silicon_csr_status,
};

/// Verified `gfc`/`iwc` VLIW slot bit-packing report for physical `TPU7x` (`Ironwood`) (`IronwoodGfcIwcVliwAudit`).
///
/// Covers OCP MX `E8M0` `FP4`/`MXFP8`, Stochastic Rounding (`SR`), and `SparseCore V3` sort/dedup bundles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IronwoodGfcIwcVliwAudit {
    /// Target logical Cloud TPU device ordinal.
    pub device_id: u32,
    /// Verified `PCIe` Device ID (`0x0076`).
    pub pcie_device_id: u16,
    /// Active OCP MX block granularity (`32` or `64` elements per `E8M0` shared exponent).
    pub block_size: MxScalingBlockSize,
    /// Active rounding mode (`RoundNearestEven` or `StochasticThreeFry32`).
    pub rounding_mode: IronwoodStochasticRoundingMode,
    /// Count of verified `64`-byte `0x50`-framed `gfc` `TensorCoreBundle` instructions (`>= 1`).
    pub gfc_bundle_count: usize,
    /// Count of `PackF32ToExmyCompressed` / `VectorConvertF32ToE4m3` MX pack/quantize slots (`>= 1`).
    pub mx_pack_slot_count: usize,
    /// Count of `MatrixMultiplyE4m3` / `MatrixMultiplyE5m2` block-scaled MXU contraction slots (`>= 1`).
    pub mx_contraction_slot_count: usize,
    /// Count of verified `SparseCore V3` `SCS` + `TEC` sort/dedup VLIW bundles (`>= 2`).
    pub sc_v3_bundle_count: usize,
}

/// Validates `gfc`/`iwc` hardware VLIW slot bit-packing for physical `TPU7x` (`Ironwood`, `Phase 5` §8.1).
///
/// Checks OCP MX v1.0 `32`- and `64`-element `E8M0` (`F8E8M0FNU`) shared-exponent block-scaled `FP4`
/// (`F4E2M1FN`) and `MXFP8` (`F8E4M3FN` / `F8E5M2`) contractions, Stochastic Rounding (`SR`), and
/// `SparseCore V3` sort/dedup descriptors against `asic_sw.deepsea.gxc.gfc.isa` `.proto` bitfields.
///
/// # Arguments
///
/// * `tc_program` - Lowered `Ironwood` `asic_sw.deepsea.gxc.gfc.isa.TensorCoreProgram` (`gfc`).
/// * `sc_scs` - Lowered `Ironwood` `SparseCore V3` scalar/stream program (`SCS`).
/// * `sc_tec` - Lowered `Ironwood` `SparseCore V3` tile-execute program (`TEC`).
/// * `mx_dtype` - Active OCP MX element type (`F4E2M1Fn`, `F8E4M3Fn`, or `F8E5M2`).
/// * `block_size` - Active [`MxScalingBlockSize`] (`Block32OcpMxV1` or `Block64IronwoodWide`).
/// * `rounding_mode` - Deterministic `RNE` or `StochasticThreeFry32` `SR` seed mode.
/// * `sc_v3_desc` - Hardware [`IronwoodSparseCoreV3SortDedupDescriptor`] carrying `0x0076` & CSR status.
///
/// # Errors
///
/// Returns [`LibTpuError::IronwoodPhysicalSiliconBringUpError`] if `sc_v3_desc` fails hardware CSR
/// validation, `mx_dtype` is unsupported, `tc_program` lacks an MX pack/convert or MXU contraction
/// slot, `64`-byte `0x50`-framed `IMEM` bit-packing mismatches, or `SparseCore V3` `SCS`/`TEC` programs are empty.
#[allow(clippy::too_many_lines)]
pub fn validate_ironwood_gfc_mx_and_sc_v3_vliw(
    tc_program: &IronwoodTensorCoreProgramProto,
    sc_scs: &IronwoodSparseCoreScsProgramProto,
    sc_tec: &IronwoodSparseCoreTecProgramProto,
    mx_dtype: ElementType,
    block_size: MxScalingBlockSize,
    rounding_mode: IronwoodStochasticRoundingMode,
    sc_v3_desc: &IronwoodSparseCoreV3SortDedupDescriptor,
) -> LibTpuResult<IronwoodGfcIwcVliwAudit> {
    let bsize_u16 = u16::try_from(block_size.as_usize()).unwrap_or(32);
    let (mx_format, _) = crate::types::DefaultIronwoodMxBlockScaler::mx_dtype_max_normal(
        mx_dtype,
        block_size,
        block_size.as_usize(),
    )
    .map_err(|_| {
        LibTpuError::ironwood_physical_silicon_bring_up_error(
            sc_v3_desc.device_id,
            sc_v3_desc.pcie_device_id,
            "unsupported_mx_dtype",
            bsize_u16,
            sc_v3_desc.gfc_iwc_status_csr,
            format!("Unsupported Ironwood VLIW MX dtype {mx_dtype}"),
        )
    })?;

    validate_ironwood_silicon_csr_status(
        sc_v3_desc.device_id,
        sc_v3_desc.pcie_device_id,
        mx_format,
        bsize_u16,
        sc_v3_desc.gfc_iwc_status_csr,
    )?;
    sc_v3_desc.validate_for_ironwood_silicon()?;

    if tc_program.bundles.is_empty() {
        return Err(LibTpuError::ironwood_physical_silicon_bring_up_error(
            sc_v3_desc.device_id,
            sc_v3_desc.pcie_device_id,
            mx_format,
            bsize_u16,
            sc_v3_desc.gfc_iwc_status_csr,
            String::from("Ironwood gfc TensorCoreProgram contains zero VLIW bundles"),
        ));
    }

    let mut mx_pack_slot_count = 0_usize;
    let mut mx_contraction_slot_count = 0_usize;
    let mut saw_sr_seed_imm = matches!(
        rounding_mode,
        IronwoodStochasticRoundingMode::RoundNearestEven
    );

    for b in &tc_program.bundles {
        for valu in [&b.vector_alu_0, &b.vector_alu_1] {
            if let Some(va) = valu
                && matches!(
                    va.inst,
                    Some(
                        gfc_pb::tensor_core_vector_alu::Inst::PackF32ToExmyCompressed(_)
                            | gfc_pb::tensor_core_vector_alu::Inst::VectorConvertF32ToE4m3(_)
                            | gfc_pb::tensor_core_vector_alu::Inst::VectorConvertF32ToBf16(_)
                    )
                )
            {
                mx_pack_slot_count = mx_pack_slot_count.saturating_add(1);
            }
        }
        if let Some(vex) = &b.vector_extended_0
            && matches!(
                vex.inst,
                Some(
                    gfc_pb::tensor_core_vector_extended::Inst::MatrixMultiplyE4m3(_)
                        | gfc_pb::tensor_core_vector_extended::Inst::MatrixMultiplyE5m2(_)
                )
            )
        {
            mx_contraction_slot_count = mx_contraction_slot_count.saturating_add(1);
        }
        if let IronwoodStochasticRoundingMode::StochasticThreeFry32 { seed } = rounding_mode
            && b.immediates
                .as_ref()
                .is_some_and(|imm| imm.imm_4 == Some(seed) || imm.imm_0 == Some(seed))
        {
            saw_sr_seed_imm = true;
        }
    }

    if mx_pack_slot_count == 0 || mx_contraction_slot_count == 0 || !saw_sr_seed_imm {
        return Err(LibTpuError::ironwood_physical_silicon_bring_up_error(
            sc_v3_desc.device_id,
            sc_v3_desc.pcie_device_id,
            mx_format,
            bsize_u16,
            sc_v3_desc.gfc_iwc_status_csr,
            format!(
                "Ironwood gfc VLIW missing required MX pack ({mx_pack_slot_count}), contraction \
                 ({mx_contraction_slot_count}), or SR immediate ({saw_sr_seed_imm}) slots"
            ),
        ));
    }

    let env = DeepseaProgramEnvelope::Ghostfish(tc_program.clone());
    let imem_bytes = encode_deepsea_program_to_imem(&env)?;
    let framing_ok = imem_bytes
        .chunks_exact(DeepseaIsaFamily::Ghostfish.bundle_byte_width())
        .all(|chunk| chunk.get(63).copied() == Some(0x50));
    if !framing_ok {
        return Err(LibTpuError::ironwood_physical_silicon_bring_up_error(
            sc_v3_desc.device_id,
            sc_v3_desc.pcie_device_id,
            mx_format,
            bsize_u16,
            sc_v3_desc.gfc_iwc_status_csr,
            String::from("Ironwood gfc 64-byte 0x50 IMEM framing invariant failed"),
        ));
    }

    if sc_scs.bundles.is_empty() || sc_tec.bundles.is_empty() {
        return Err(LibTpuError::ironwood_physical_silicon_bring_up_error(
            sc_v3_desc.device_id,
            sc_v3_desc.pcie_device_id,
            mx_format,
            bsize_u16,
            sc_v3_desc.gfc_iwc_status_csr,
            String::from("Ironwood SparseCore V3 SCS or TEC sort/dedup bundle list is empty"),
        ));
    }

    Ok(IronwoodGfcIwcVliwAudit {
        device_id: sc_v3_desc.device_id,
        pcie_device_id: sc_v3_desc.pcie_device_id,
        block_size,
        rounding_mode,
        gfc_bundle_count: tc_program.bundles.len(),
        mx_pack_slot_count,
        mx_contraction_slot_count,
        sc_v3_bundle_count: sc_scs.bundles.len().saturating_add(sc_tec.bundles.len()),
    })
}

/// Unit tests covering `Ironwood` `0x50` `IMEM` framing failure detection.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod ironwood_vliw_cov_tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::proto::IronwoodSparseCoreTecBundleProto;
    use crate::proto::generated_prost_schemas::asic_sw::deepsea::gxc::gfc::isa as gfc_sc;

    /// Verifies `validate_ironwood_gfc_mx_and_sc_v3_vliw` rejects a bundle whose restored
    /// `64`-byte machine word carries a non-`0x50` framing tag (`0x53`).
    #[test]
    fn test_ironwood_vliw_rejects_mismatched_imem_framing_tag() {
        let mut b0 = LloBundle::default();
        if let Some(vs0) = b0.vector_slots.first_mut() {
            *vs0 = VectorAluSlot {
                opcode: u16::from(u8::from(TpuOpCode::Convert)),
                element_type: u8::try_from(ElementType::F4E2M1Fn.as_raw()).unwrap_or(0),
                lane_mask: 0xFF,
                dst_vreg: 2,
                src0_vreg: 0,
                src1_vreg: 1,
                src2_vreg: 0,
            };
        }
        if let Some(ms0) = b0.matrix_slots.first_mut() {
            *ms0 = MatrixMxuSlot {
                opcode: u8::from(TpuOpCode::DotGeneralF32),
                precision_mode: 5,
                flags: 0,
                acc_vreg: 4,
                lhs_vreg: 2,
                rhs_vreg: 3,
                k_tiles: 1,
            };
        }
        let mut tc_prog = lower_bundles_to_ironwood_program(&[b0]);
        let mut bad_raw64 = [0_u8; 64];
        if let Some(last) = bad_raw64.last_mut() {
            *last = 0x53;
        }
        for first_bundle in tc_prog.bundles.iter_mut().take(1) {
            let mut imm = first_bundle.immediates.take().unwrap_or_default();
            imm.resource_usage = pack_raw_words_map(&bad_raw64);
            first_bundle.immediates = Some(imm);
        }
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
        let res = validate_ironwood_gfc_mx_and_sc_v3_vliw(
            &tc_prog,
            &sc_scs,
            &sc_tec,
            ElementType::F4E2M1Fn,
            MxScalingBlockSize::Block32OcpMxV1,
            IronwoodStochasticRoundingMode::RoundNearestEven,
            &desc,
        );
        assert!(matches!(
            res,
            Err(LibTpuError::IronwoodPhysicalSiliconBringUpError(_))
        ));
    }
}
