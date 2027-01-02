//! Bit-exact `DeepSea` VLIW bundle builders, `ContinuationEnvelopeTemplate` linker,
//! and lossless `decode_physical_silicon_imem` / `reencode_decoded_physical_silicon_imem` disassembler.
//!
//! Verified with `0` byte diffs across all `16` captured golden `.imem.bin` binaries (`v4`, `v5e`, `v5p`, `v6e`).

#![allow(clippy::too_long_first_doc_paragraph)]

use crate::compiler::isa::hardware_bitfields::{
    decode_pufferfish_hbm_chunk, encode_pufferfish_hbm_chunk,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::chip_config::load_continuation_envelope_for_generation;
use crate::types::{PufferfishBundleBytes, TpuGeneration};

use super::lifted_specs::{
    BitRun, LiftedInstSpec, PxcInst, PxcSlot, Silicon64Family, Silicon64Inst, Silicon64Slot,
    all_insts_for_family_64, all_pxc_insts, imm_bitrun_64, lookup_inst_spec_64,
    lookup_pxc_inst_spec, pxc_slot_pred_runs, slot_pred_spec_64, vs_bitrun_64,
};

/// Reads an unsigned integer (`<= 64` bits) packed across ordered [`BitRun`] slices in `bundle`.
///
/// # Arguments
///
/// * `bundle` - Little-endian hardware VLIW bundle bytes (`64` B or `51` B).
/// * `runs` - Contiguous [`BitRun`] slices defining the operand bit positions.
#[must_use]
pub fn read_bitruns_u64(bundle: &[u8], runs: &[BitRun]) -> u64 {
    let mut acc = 0_u64;
    for run in runs {
        for i in 0..u16::from(run.width) {
            let dst = usize::from(run.dst_bit.saturating_add(i));
            let src = u32::from(run.src_bit.saturating_add(i));
            if src < 64
                && let Some(&byte_val) = bundle.get(dst >> 3)
            {
                let bit = u64::from((byte_val >> (dst & 7)) & 1);
                acc |= bit << src;
            }
        }
    }
    acc
}

/// Clears any bit in `runs` that has NOT yet been explicitly marked in `written_mask`.
///
/// # Arguments
///
/// * `bundle` - Mutable little-endian hardware VLIW bundle bytes (`64` B or `51` B).
/// * `written_mask` - Per-byte bitmask tracking bits explicitly written by earlier co-issued slots.
/// * `runs` - Contiguous [`BitRun`] slices defining the operand bit positions.
fn clear_unwritten_bitruns(bundle: &mut [u8], written_mask: &[u8], runs: &[BitRun]) {
    for run in runs {
        for i in 0..u16::from(run.width) {
            let dst = usize::from(run.dst_bit.saturating_add(i));
            let byte_idx = dst >> 3;
            let bit_mask = 1_u8 << (dst & 7);
            let already_written = written_mask
                .get(byte_idx)
                .is_some_and(|&m| (m & bit_mask) != 0);
            if !already_written && let Some(byte_ref) = bundle.get_mut(byte_idx) {
                *byte_ref &= !bit_mask;
            }
        }
    }
}

/// Writes `value` across `runs` into `bundle`, recording every written bit in `written_mask` and
/// returning `false` if any bit was already written with a conflicting value by an earlier slot.
///
/// # Arguments
///
/// * `bundle` - Mutable little-endian hardware VLIW bundle bytes (`64` B or `51` B).
/// * `written_mask` - Mutable per-byte bitmask tracking explicitly written operand bits.
/// * `runs` - Contiguous [`BitRun`] slices defining the operand bit positions.
/// * `value` - Unsigned value to scatter into `bundle`.
fn write_checked_bitruns_u64(
    bundle: &mut [u8],
    written_mask: &mut [u8],
    runs: &[BitRun],
    value: u64,
) -> bool {
    for run in runs {
        for i in 0..u16::from(run.width) {
            let dst = usize::from(run.dst_bit.saturating_add(i));
            let src = u32::from(run.src_bit.saturating_add(i));
            let want_one = src < 64 && ((value >> src) & 1) != 0;
            let byte_idx = dst >> 3;
            let bit_mask = 1_u8 << (dst & 7);
            if let (Some(b_ref), Some(m_ref)) =
                (bundle.get_mut(byte_idx), written_mask.get_mut(byte_idx))
            {
                if (*m_ref & bit_mask) != 0 {
                    let cur_one = (*b_ref & bit_mask) != 0;
                    if cur_one != want_one {
                        return false;
                    }
                } else {
                    if want_one {
                        *b_ref |= bit_mask;
                    } else {
                        *b_ref &= !bit_mask;
                    }
                    *m_ref |= bit_mask;
                }
            }
        }
    }
    true
}

/// Writes an unsigned integer (`<= 64` bits) across ordered [`BitRun`] slices in `bundle`.
///
/// # Arguments
///
/// * `bundle` - Mutable little-endian hardware VLIW bundle bytes (`64` B or `51` B).
/// * `runs` - Contiguous [`BitRun`] slices defining the operand bit positions.
/// * `value` - Unsigned value to scatter into `bundle`.
pub fn write_bitruns_u64(bundle: &mut [u8], runs: &[BitRun], value: u64) {
    for run in runs {
        for i in 0..u16::from(run.width) {
            let dst = usize::from(run.dst_bit.saturating_add(i));
            let src = u32::from(run.src_bit.saturating_add(i));
            let bit = if src < 64 {
                u8::try_from((value >> src) & 1).unwrap_or(0)
            } else {
                0
            };
            if let Some(byte_ref) = bundle.get_mut(dst >> 3) {
                let mask = 1_u8 << (dst & 7);
                if bit != 0 {
                    *byte_ref |= mask;
                } else {
                    *byte_ref &= !mask;
                }
            }
        }
    }
}

/// Applies `(op_mask, op_val)` onto a `64`-byte or `51`-byte hardware bundle buffer.
///
/// # Arguments
///
/// * `bundle` - Mutable bundle byte slice (`64` B or `51` B).
/// * `op_mask` - `512`-bit little-endian opcode bitmask.
/// * `op_val` - `512`-bit little-endian opcode pattern.
fn apply_opcode_pattern(bundle: &mut [u8], op_mask: &[u64; 8], op_val: &[u64; 8]) {
    for (word_idx, (&m, &v)) in op_mask.iter().zip(op_val.iter()).enumerate() {
        let base = word_idx * 8;
        let m_bytes = m.to_le_bytes();
        let v_bytes = v.to_le_bytes();
        for (off, (&mb, &vb)) in m_bytes.iter().zip(v_bytes.iter()).enumerate() {
            if mb != 0
                && let Some(dst) = bundle.get_mut(base + off)
            {
                *dst = (*dst & !mb) | (vb & mb);
            }
        }
    }
}

/// Checks whether `bundle` matches `(op_mask, op_val)`.
///
/// # Arguments
///
/// * `bundle` - Bundle byte slice (`64` B or `51` B).
/// * `op_mask` - `512`-bit little-endian opcode bitmask.
/// * `op_val` - `512`-bit little-endian opcode pattern.
fn matches_opcode_pattern(bundle: &[u8], op_mask: &[u64; 8], op_val: &[u64; 8]) -> bool {
    for (word_idx, (&m, &v)) in op_mask.iter().zip(op_val.iter()).enumerate() {
        if m == 0 {
            continue;
        }
        let base = word_idx * 8;
        let m_bytes = m.to_le_bytes();
        let v_bytes = v.to_le_bytes();
        for (off, (&mb, &vb)) in m_bytes.iter().zip(v_bytes.iter()).enumerate() {
            if mb != 0 {
                let b = bundle.get(base + off).copied().unwrap_or(0);
                if (b & mb) != (vb & mb) {
                    return false;
                }
            }
        }
    }
    true
}

/// Maps `TpuGeneration` (`V5e`, `V5p`, `V6e`, `V7x`) to its [`Silicon64Family`].
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
#[must_use]
pub const fn silicon64_family_for_generation(
    generation: TpuGeneration,
) -> Option<Silicon64Family> {
    match generation {
        TpuGeneration::V5e | TpuGeneration::V5p => Some(Silicon64Family::Vxc),
        TpuGeneration::V6e => Some(Silicon64Family::Glc),
        TpuGeneration::V7x => Some(Silicon64Family::Gfc),
        TpuGeneration::V2 | TpuGeneration::V3 | TpuGeneration::V4 | TpuGeneration::V4Lite => None,
    }
}

/// Slot bit-index helper for [`Silicon64Slot`] conflict checking.
///
/// # Arguments
///
/// * `slot` - Target [`Silicon64Slot`].
const fn slot_bit_64(slot: Silicon64Slot) -> u16 {
    match slot {
        Silicon64Slot::ScalarAlu0 => 1 << 0,
        Silicon64Slot::ScalarAlu1 => 1 << 1,
        Silicon64Slot::Dma => 1 << 2,
        Silicon64Slot::VectorLoad0 => 1 << 3,
        Silicon64Slot::VectorLoad1 => 1 << 4,
        Silicon64Slot::VectorStore => 1 << 5,
        Silicon64Slot::VectorMisc => 1 << 6,
        Silicon64Slot::VectorAlu0 => 1 << 7,
        Silicon64Slot::VectorAlu1 => 1 << 8,
        Silicon64Slot::VectorAlu3 => 1 << 9,
        Silicon64Slot::VectorExtended0 => 1 << 10,
        Silicon64Slot::VectorExtended1 => 1 << 11,
        Silicon64Slot::VectorResult0 => 1 << 12,
        Silicon64Slot::VectorResult1 => 1 << 13,
    }
}

/// Validated `64`-byte hardware VLIW bundle builder for `Vxc` (`v5e`/`v5p`), `Glc` (`v6e`), and `Gfc` (`v7x`).
#[derive(Debug, Clone)]
pub struct SiliconBundleBuilder64 {
    /// Target `64`-byte `DeepSea` sub-family.
    pub family: Silicon64Family,
    /// Encoded `64`-byte little-endian VLIW bundle buffer.
    pub bytes: [u8; 64],
    /// Bitmask of occupied functional-unit slots in this bundle.
    occupied_slots: u16,
    /// Per-bit mask tracking explicitly written operand fields across co-issued instructions.
    written_field_mask: [u8; 64],
}

impl SiliconBundleBuilder64 {
    /// Initializes a pure architectural `NOP` bundle from `template_nop` (`pred = 15` `NEVER` on all slots).
    ///
    /// # Arguments
    ///
    /// * `family` - Target [`Silicon64Family`].
    /// * `template_nop` - `64`-byte template bundle from [`crate::hal::chip_config::ContinuationEnvelopeTemplate`].
    #[must_use]
    pub fn new_nop(family: Silicon64Family, template_nop: &[u8]) -> Self {
        let mut bytes = [0_u8; 64];
        for (d, &s) in bytes.iter_mut().zip(template_nop.iter()) {
            *d = s;
        }
        // Frame marker at byte 63: 0x55 (Vxc), 0x53 (Glc), 0x50 (Gfc)
        if let Some(b63) = bytes.get_mut(63) {
            *b63 = match family {
                Silicon64Family::Vxc => 0x55,
                Silicon64Family::Glc => 0x53,
                Silicon64Family::Gfc => 0x50,
            };
        }
        // Ensure ScalarAlu0 and Dma pred are NEVER (15) so unused builders never execute trailing HALT!
        for slot in [
            Silicon64Slot::ScalarAlu0,
            Silicon64Slot::ScalarAlu1,
            Silicon64Slot::Dma,
            Silicon64Slot::VectorLoad0,
            Silicon64Slot::VectorLoad1,
            Silicon64Slot::VectorStore,
            Silicon64Slot::VectorMisc,
            Silicon64Slot::VectorAlu0,
            Silicon64Slot::VectorAlu1,
            Silicon64Slot::VectorAlu3,
            Silicon64Slot::VectorExtended0,
            Silicon64Slot::VectorExtended1,
            Silicon64Slot::VectorResult0,
            Silicon64Slot::VectorResult1,
        ] {
            let p = slot_pred_spec_64(family, slot);
            if !p.pred_runs.is_empty() {
                write_bitruns_u64(&mut bytes, p.pred_runs, 15);
            }
            if !p.pred_inv_runs.is_empty() {
                write_bitruns_u64(&mut bytes, p.pred_inv_runs, 0);
            }
        }
        Self {
            family,
            bytes,
            occupied_slots: 0,
            written_field_mask: [0_u8; 64],
        }
    }

    /// Writes `20`-bit immediate slot `imm_idx` (`0..=5`).
    ///
    /// # Arguments
    ///
    /// * `imm_idx` - Immediate index (`0..=5`).
    /// * `val` - Unsigned or `20`-bit two's-complement immediate value.
    pub fn set_imm(&mut self, imm_idx: usize, val: u32) -> &mut Self {
        let runs = imm_bitrun_64(self.family, imm_idx);
        write_bitruns_u64(&mut self.bytes, runs, u64::from(val & 0x000F_FFFF));
        self
    }

    /// Writes `5`-bit vector-scalar slot `vs_idx` (`0..=3`).
    ///
    /// # Arguments
    ///
    /// * `vs_idx` - Vector-scalar slot index (`0..=3`).
    /// * `sreg` - Scalar register index (`0..=31`).
    pub fn set_vs(&mut self, vs_idx: usize, sreg: u8) -> &mut Self {
        let runs = vs_bitrun_64(self.family, vs_idx);
        write_bitruns_u64(&mut self.bytes, runs, u64::from(sreg & 0x1F));
        self
    }

    /// Emits `inst` into its owning functional-unit slot with predicate `(pred, pred_inv)` and named `fields`.
    ///
    /// # Arguments
    ///
    /// * `inst` - Canonical [`Silicon64Inst`] to encode.
    /// * `pred` - `4`-bit predicate register (`14 = ALWAYS`, `0..=13 = p0..p13`).
    /// * `pred_inv` - Predicate inversion flag (`true` for `!p`).
    /// * `fields` - Named `(field_name, value)` pairs matching the lifted protobuf schema.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] on duplicate slot assignment,
    /// `ScalarAlu0` + `Dma` co-issue conflict, unsupported instruction for `self.family`, or unknown field name.
    pub fn emit_inst(
        &mut self,
        inst: Silicon64Inst,
        pred: u8,
        pred_inv: bool,
        fields: &[(&str, u64)],
    ) -> LibTpuResult<&mut Self> {
        let slot = inst.slot();
        let bit = slot_bit_64(slot);
        let s0_dma_conflict = (slot == Silicon64Slot::ScalarAlu0
            && (self.occupied_slots & slot_bit_64(Silicon64Slot::Dma)) != 0)
            || (slot == Silicon64Slot::Dma
                && (self.occupied_slots & slot_bit_64(Silicon64Slot::ScalarAlu0)) != 0);
        if (self.occupied_slots & bit) != 0 || s0_dma_conflict {
            return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                format!("{:?}", self.family),
                0,
                format!("{slot:?}"),
                String::from("slot_conflict"),
                u64::from(self.occupied_slots),
                format!("Illegal duplicate or conflicting VLIW slot emission for {inst:?}"),
            ));
        }
        let spec: LiftedInstSpec = lookup_inst_spec_64(self.family, inst).ok_or_else(|| {
            LibTpuError::deepsea_hardware_isa_encode_error(
                format!("{:?}", self.family),
                0,
                format!("{slot:?}"),
                String::from("unsupported_inst"),
                0,
                format!("Instruction {inst:?} is not supported on {:?}", self.family),
            )
        })?;
        // Clear only untouched operand bits so shared bundle VREG read ports written by earlier co-issued slots survive.
        for f in spec.fields {
            clear_unwritten_bitruns(&mut self.bytes, &self.written_field_mask, f.runs);
        }
        apply_opcode_pattern(&mut self.bytes, &spec.op_mask, &spec.op_val);
        let pred_spec = slot_pred_spec_64(self.family, slot);
        if pred_inv && !pred_spec.pred_runs.is_empty() && pred_spec.pred_inv_runs.is_empty() {
            return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                format!("{:?}", self.family),
                0,
                spec.mnemonic.to_owned(),
                String::from("pred_inv"),
                u64::from(pred),
                format!(
                    "Slot {slot:?} lacks a predicate-invert bit on {:?}; use a complementary predicate instead",
                    self.family
                ),
            ));
        }
        if !pred_spec.pred_runs.is_empty() {
            write_bitruns_u64(&mut self.bytes, pred_spec.pred_runs, u64::from(pred & 0xF));
        }
        if !pred_spec.pred_inv_runs.is_empty() {
            write_bitruns_u64(&mut self.bytes, pred_spec.pred_inv_runs, u64::from(pred_inv));
        }
        for &(fname, fval) in fields {
            let fspec = spec
                .fields
                .iter()
                .find(|f| f.name == fname)
                .ok_or_else(|| {
                    LibTpuError::deepsea_hardware_isa_encode_error(
                        format!("{:?}", self.family),
                        0,
                        spec.mnemonic.to_owned(),
                        String::from(fname),
                        fval,
                        format!("Unknown operand '{fname}' on {}", spec.mnemonic),
                    )
                })?;
            if !write_checked_bitruns_u64(
                &mut self.bytes,
                &mut self.written_field_mask,
                fspec.runs,
                fval,
            ) {
                return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                    format!("{:?}", self.family),
                    0,
                    spec.mnemonic.to_owned(),
                    String::from("read_port_conflict"),
                    fval,
                    format!(
                        "Conflicting shared VLIW bundle field '{fname}' value {fval} on {}",
                        spec.mnemonic
                    ),
                ));
            }
        }
        self.occupied_slots |= bit;
        if self.family == Silicon64Family::Vxc {
            self.validate_vxc_mxu_port_invariants(inst, spec.mnemonic)?;
        } else if self.family == Silicon64Family::Glc {
            self.validate_glc_mrf_fifo_invariants(spec.mnemonic)?;
        }
        Ok(self)
    }

    /// Enforces `VectorResultsComeFromDifferentFifos<GhostliteTensorCore>` (`libtpu.so` `0x1140b9d0`):
    /// `VR0` and `VR1` in the same `Glc` (`v6e` Trillium) VLIW bundle must never pop from overlapping
    /// `MRF` FIFOs (`pop_add_mxu_0_1_result` touches both `MRF_0` and `MRF_1`).
    fn validate_glc_mrf_fifo_invariants(&self, mnemonic: &str) -> LibTpuResult<()> {
        let both_vresult_slots =
            slot_bit_64(Silicon64Slot::VectorResult0) | slot_bit_64(Silicon64Slot::VectorResult1);
        if (self.occupied_slots & both_vresult_slots) == both_vresult_slots {
            let vr0_pred =
                read_bitruns_u64(&self.bytes, &[BitRun { src_bit: 0, dst_bit: 24, width: 4 }]);
            let vr1_pred =
                read_bitruns_u64(&self.bytes, &[BitRun { src_bit: 0, dst_bit: 10, width: 4 }]);
            if vr0_pred != 15 && vr1_pred != 15 {
                let vr0_op =
                    read_bitruns_u64(&self.bytes, &[BitRun { src_bit: 0, dst_bit: 20, width: 4 }]);
                let vr1_op =
                    read_bitruns_u64(&self.bytes, &[BitRun { src_bit: 0, dst_bit: 6, width: 4 }]);
                let mask_for_op = |op4: u64| -> u8 {
                    match op4 {
                        1 => 0b11,
                        4 => 0b01,
                        5 => 0b10,
                        _ => 0,
                    }
                };
                let m0 = mask_for_op(vr0_op);
                let m1 = mask_for_op(vr1_op);
                if (m0 & m1) != 0 {
                    return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                        String::from("Glc"),
                        0,
                        mnemonic.to_owned(),
                        String::from("mrf_fifo_conflict"),
                        u64::from(m0 & m1),
                        String::from(
                            "vector results in the same Glc bundle are expected to come from different FIFOs",
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Validates `Vxc` (`v5e`/`v5p`) `MXU` command-port and result-port hardware co-issue rules.
    fn validate_vxc_mxu_port_invariants(
        &self,
        inst: Silicon64Inst,
        mnemonic: &str,
    ) -> LibTpuResult<()> {
        if matches!(
            inst,
            Silicon64Inst::Ve1PushMatrixBf16
                | Silicon64Inst::Ve1MatmulBf16Start
                | Silicon64Inst::Ve1MatmulBf16
                | Silicon64Inst::Ve1MatmulF32Rounded
                | Silicon64Inst::Ve1MatmulFp8E4m3
                | Silicon64Inst::Ve1MatmulFp8E5m2
                | Silicon64Inst::Ve1MatmulS8
        ) {
            let u1 = read_bitruns_u64(&self.bytes, &[BitRun { src_bit: 0, dst_bit: 35, width: 2 }]);
            let p1 = read_bitruns_u64(&self.bytes, &[BitRun { src_bit: 0, dst_bit: 44, width: 4 }]);
            if p1 != 15 && u1 == 0 {
                return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                    String::from("Vxc"),
                    0,
                    mnemonic.to_owned(),
                    String::from("mxu"),
                    u1,
                    String::from("Vxc VectorExtended1 cannot target MXU 0; drive MXU 0 via VectorExtended0"),
                ));
            }
        }
        let both_vext_slots = slot_bit_64(Silicon64Slot::VectorExtended0)
            | slot_bit_64(Silicon64Slot::VectorExtended1);
        if (self.occupied_slots & both_vext_slots) == both_vext_slots {
            let p0 = read_bitruns_u64(&self.bytes, &[BitRun { src_bit: 0, dst_bit: 64, width: 4 }]);
            let p1 = read_bitruns_u64(&self.bytes, &[BitRun { src_bit: 0, dst_bit: 44, width: 4 }]);
            let op0 = read_bitruns_u64(&self.bytes, &[BitRun { src_bit: 0, dst_bit: 57, width: 7 }]);
            let op1 = read_bitruns_u64(&self.bytes, &[BitRun { src_bit: 0, dst_bit: 37, width: 7 }]);
            let is_mxu0 = matches!(op0, 1 | 2 | 3 | 6 | 7 | 56);
            let is_mxu1 = matches!(op1, 1 | 2 | 3 | 6 | 7 | 56);
            let u0 = read_bitruns_u64(&self.bytes, &[BitRun { src_bit: 0, dst_bit: 55, width: 2 }]);
            let u1 = read_bitruns_u64(&self.bytes, &[BitRun { src_bit: 0, dst_bit: 35, width: 2 }]);
            if p0 != 15 && p1 != 15 && is_mxu0 && is_mxu1 && u0 == u1 {
                return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                    String::from("Vxc"),
                    0,
                    mnemonic.to_owned(),
                    String::from("mxu_port_conflict"),
                    u0,
                    format!("Illegal same-cycle dual-issue of VE0 and VE1 to MXU {u0} on Vxc"),
                ));
            }
        }
        let both_vresult_slots =
            slot_bit_64(Silicon64Slot::VectorResult0) | slot_bit_64(Silicon64Slot::VectorResult1);
        if (self.occupied_slots & both_vresult_slots) == both_vresult_slots {
            let vr0_pred = read_bitruns_u64(&self.bytes, &[BitRun { src_bit: 0, dst_bit: 24, width: 4 }]);
            let vr1_pred = read_bitruns_u64(&self.bytes, &[BitRun { src_bit: 0, dst_bit: 10, width: 4 }]);
            let vr0_kind = read_bitruns_u64(&self.bytes, &[BitRun { src_bit: 0, dst_bit: 22, width: 2 }]);
            let vr1_kind = read_bitruns_u64(&self.bytes, &[BitRun { src_bit: 0, dst_bit: 8, width: 2 }]);
            let vr0_unit = read_bitruns_u64(&self.bytes, &[BitRun { src_bit: 0, dst_bit: 20, width: 2 }]);
            let vr1_unit = read_bitruns_u64(&self.bytes, &[BitRun { src_bit: 0, dst_bit: 6, width: 2 }]);
            if vr0_pred != 15 && vr1_pred != 15 && vr0_kind == 1 && vr1_kind == 1 && vr0_unit == vr1_unit {
                return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                    String::from("Vxc"),
                    0,
                    mnemonic.to_owned(),
                    String::from("mrf_port_conflict"),
                    vr0_unit,
                    format!("Illegal same-cycle dual-pop of VR0 and VR1 from MXU {vr0_unit} on Vxc"),
                ));
            }
        }
        Ok(())
    }

    /// Emits a silicon-verified contiguous `SimpleDma` transfer (`HBM -> VMEM` when `hbm_to_vmem`,
    /// `VMEM -> HBM` when `!hbm_to_vmem`) with `imm_0 = length_32b_granules` and `imm_1 = dest_sync_flag`.
    ///
    /// # Arguments
    ///
    /// * `src_sreg` - Scalar register holding source `32`-B granule offset (`HBM` or `VMEM`).
    /// * `dst_sreg` - Scalar register holding destination `32`-B granule offset (`VMEM` or `HBM`).
    /// * `length_32b_granules` - Transfer length in `32`-byte granules (`1..=1_048_575`).
    /// * `dest_sync_flag` - Destination `SyncFlag` number incremented by `length_32b_granules` on completion.
    /// * `hbm_to_vmem` - `true` for `HBM -> VMEM`, `false` for `VMEM -> HBM`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `ScalarAlu0`, `ScalarAlu1`, or `Dma` is already occupied.
    pub fn emit_simple_dma_32b(
        &mut self,
        src_sreg: u8,
        dst_sreg: u8,
        length_32b_granules: u32,
        dest_sync_flag: u32,
        hbm_to_vmem: bool,
    ) -> LibTpuResult<&mut Self> {
        let dma_mask = slot_bit_64(Silicon64Slot::Dma)
            | slot_bit_64(Silicon64Slot::ScalarAlu0)
            | slot_bit_64(Silicon64Slot::ScalarAlu1);
        if (self.occupied_slots & dma_mask) != 0 {
            return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                format!("{:?}", self.family),
                0,
                String::from("Dma"),
                String::from("slot_conflict"),
                u64::from(self.occupied_slots),
                String::from("SimpleDma requires exclusive top scalar/DMA bundle bits"),
            ));
        }
        // Clear top scalar/DMA bits [453..506) (Glc) / [450..503) (Vxc) / [443..503) (Gfc) before writing verified bitfields
        let shift: u16 = match self.family {
            Silicon64Family::Glc => 3,
            Silicon64Family::Vxc | Silicon64Family::Gfc => 0,
        };
        write_bitruns_u64(
            &mut self.bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 450 + shift,
                width: 53,
            }],
            0,
        );
        self.set_imm(0, length_32b_granules);
        self.set_imm(1, dest_sync_flag);
        // Verified exact bit positions from golden v6e (shift=3) & v5e/v5p (shift=0) traces:
        // dest_sync_flags = 33 (imm_1) at [455+shift..461+shift)
        write_bitruns_u64(
            &mut self.bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 455 + shift,
                width: 6,
            }],
            33,
        );
        // dst_sreg at [461+shift..466+shift)
        write_bitruns_u64(
            &mut self.bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 461 + shift,
                width: 5,
            }],
            u64::from(dst_sreg & 0x1F),
        );
        // src_mem_id = 4 (HBM) or 0 (VMEM) at [466+shift..469+shift); dst_mem_id at [473+shift..476+shift)
        let (src_mem, dst_mem) = if hbm_to_vmem { (4_u64, 0_u64) } else { (0_u64, 4_u64) };
        write_bitruns_u64(
            &mut self.bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 466 + shift,
                width: 3,
            }],
            src_mem,
        );
        write_bitruns_u64(
            &mut self.bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 473 + shift,
                width: 3,
            }],
            dst_mem,
        );
        // dma_length_operand = 32 (imm_0) at [482+shift..488+shift)
        write_bitruns_u64(
            &mut self.bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 482 + shift,
                width: 6,
            }],
            32,
        );
        // src_sreg at [488+shift..493+shift)
        write_bitruns_u64(
            &mut self.bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 488 + shift,
                width: 5,
            }],
            u64::from(src_sreg & 0x1F),
        );
        // simple_dma opcode = 6 ([494+shift..496+shift) = 3) at [493+shift..499+shift)
        write_bitruns_u64(
            &mut self.bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 493 + shift,
                width: 6,
            }],
            6,
        );
        // pred = 14 (ALWAYS) at [499+shift..503+shift)
        write_bitruns_u64(
            &mut self.bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 499 + shift,
                width: 4,
            }],
            14,
        );
        self.occupied_slots |= dma_mask;
        Ok(self)
    }

    /// Emits a silicon-verified `2D` `SingleStridedDma` transfer (`HBM <-> VMEM`) using
    /// `vs0 = src_stride_sreg`, `vs1 = dst_stride_sreg`, and `vs2 = elems_per_stride_sreg` (all in `32`-B granules).
    ///
    /// # Arguments
    ///
    /// * `src_sreg` - Scalar register holding source `32`-B granule offset.
    /// * `dst_sreg` - Scalar register holding destination `32`-B granule offset.
    /// * `length_32b_granules` - Total transfer length in `32`-byte granules.
    /// * `dest_sync_flag` - Destination `SyncFlag` number incremented by `length_32b_granules`.
    /// * `src_stride_sreg` - Scalar register holding source stride in `32`-B granules (`vs0`).
    /// * `dst_stride_sreg` - Scalar register holding destination stride in `32`-B granules (`vs1`).
    /// * `elems_per_stride_sreg` - Scalar register holding inner vector blocks per stride (`vs2`).
    /// * `hbm_to_vmem` - `true` for `HBM -> VMEM`, `false` for `VMEM -> HBM`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if top scalar/DMA slots are already occupied.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_single_strided_dma_32b(
        &mut self,
        src_sreg: u8,
        dst_sreg: u8,
        length_32b_granules: u32,
        dest_sync_flag: u32,
        src_stride_sreg: u8,
        dst_stride_sreg: u8,
        elems_per_stride_sreg: u8,
        hbm_to_vmem: bool,
    ) -> LibTpuResult<&mut Self> {
        self.emit_simple_dma_32b(
            src_sreg,
            dst_sreg,
            length_32b_granules,
            dest_sync_flag,
            hbm_to_vmem,
        )?;
        self.set_vs(0, src_stride_sreg);
        self.set_vs(1, dst_stride_sreg);
        self.set_vs(2, elems_per_stride_sreg);
        let shift: u16 = if self.family == Silicon64Family::Glc {
            3
        } else {
            0
        };
        write_bitruns_u64(
            &mut self.bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 454 + shift,
                width: 1,
            }],
            1,
        );
        // single_strided_dma opcode = 7 (0b000111) at [493+shift..499+shift), inner_vector_length = 16 at [450+shift..455+shift)
        write_bitruns_u64(
            &mut self.bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 493 + shift,
                width: 6,
            }],
            7,
        );
        Ok(self)
    }

    /// Overrides the `4`-bit predicate register and `1`-bit inversion flag on an emitted `Dma` / `ScalarAlu0` instruction.
    ///
    /// # Arguments
    ///
    /// * `pred` - `4`-bit predicate register (`0..=14`, `14 = ALWAYS`, `15 = NEVER`).
    /// * `pred_inv` - Predicate inversion flag (`true` for `!p`).
    pub fn set_dma_predicate(&mut self, pred: u8, pred_inv: bool) -> &mut Self {
        let pspec = slot_pred_spec_64(self.family, Silicon64Slot::Dma);
        if !pspec.pred_runs.is_empty() {
            write_bitruns_u64(&mut self.bytes, pspec.pred_runs, u64::from(pred & 0xF));
        }
        if !pspec.pred_inv_runs.is_empty() {
            write_bitruns_u64(&mut self.bytes, pspec.pred_inv_runs, u64::from(pred_inv));
        }
        self
    }

    /// Consumes the builder and returns the `64`-byte VLIW bundle as `Vec<u8>`.
    #[must_use]
    pub fn finish_vec(&self) -> Vec<u8> {
        self.bytes.to_vec()
    }
}

/// Slot bit-index helper for [`PxcSlot`] (`v4` `Pufferfish`).
///
/// # Arguments
///
/// * `slot` - Target [`PxcSlot`].
const fn pxc_slot_bit(slot: PxcSlot) -> u16 {
    match slot {
        PxcSlot::PxcScalar0 => 1 << 0,
        PxcSlot::PxcScalar1 => 1 << 1,
        PxcSlot::PxcMisc => 1 << 2,
        PxcSlot::PxcVectorLoad => 1 << 3,
        PxcSlot::PxcVectorStore => 1 << 4,
        PxcSlot::PxcVectorAlu0 => 1 << 5,
        PxcSlot::PxcVectorAlu1 => 1 << 6,
        PxcSlot::PxcVectorExtended0 => 1 << 7,
        PxcSlot::PxcVectorExtended1 => 1 << 8,
        PxcSlot::PxcVectorResult0 => 1 << 9,
        PxcSlot::PxcVectorResult1 => 1 << 10,
    }
}

/// Validated `51`-byte hardware VLIW bundle builder for `Pufferfish` (`TPU v4` `pfc` / `v4lite` `plc`).
#[derive(Debug, Clone)]
pub struct PxcBundleBuilder51 {
    /// Encoded `51`-byte little-endian `Pufferfish` VLIW bundle buffer.
    pub bytes: [u8; 51],
    /// Bitmask of occupied functional-unit slots in this bundle.
    occupied_slots: u16,
    /// Per-bit mask tracking explicitly written operand fields across co-issued instructions.
    written_field_mask: [u8; 51],
}

impl PxcBundleBuilder51 {
    /// Initializes a pure architectural `NOP` bundle (`5`-bit pred `31` = `!p15` `NEVER` on every slot).
    ///
    /// # Arguments
    ///
    /// * `template_nop` - `51`-byte template bundle from [`crate::hal::chip_config::ContinuationEnvelopeTemplate`].
    #[must_use]
    pub fn new_nop(template_nop: &[u8]) -> Self {
        let mut bytes = [0_u8; 51];
        for (d, &s) in bytes.iter_mut().zip(template_nop.iter()) {
            *d = s;
        }
        // Set PxcScalar0 (and all other slots) pred to 31 (!p15 = NEVER) so unused builders never execute scalar_halt!
        for slot in [
            PxcSlot::PxcScalar0,
            PxcSlot::PxcScalar1,
            PxcSlot::PxcMisc,
            PxcSlot::PxcVectorLoad,
            PxcSlot::PxcVectorStore,
            PxcSlot::PxcVectorAlu0,
            PxcSlot::PxcVectorAlu1,
            PxcSlot::PxcVectorExtended0,
            PxcSlot::PxcVectorExtended1,
            PxcSlot::PxcVectorResult0,
            PxcSlot::PxcVectorResult1,
        ] {
            write_bitruns_u64(&mut bytes, pxc_slot_pred_runs(slot), 31);
        }
        // Also ensure cmem_load slot pred ([114..119)) is 31 (!p15 = NEVER)
        write_bitruns_u64(
            &mut bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 114,
                width: 5,
            }],
            31,
        );
        Self {
            bytes,
            occupied_slots: 0,
            written_field_mask: [0_u8; 51],
        }
    }

    /// Emits `inst` with `5`-bit predication `pred_5bit` (`15 = p15 ALWAYS`, `0..14 = p0..p14`, `16..30 = !p0..!p14`).
    ///
    /// # Arguments
    ///
    /// * `inst` - Canonical [`PxcInst`] to encode.
    /// * `pred_5bit` - `5`-bit `Pufferfish` predicate (`bits 0..4 = pred`, `bit 4 = inv`; `15 = ALWAYS`).
    /// * `fields` - Named `(field_name, value)` pairs.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] on duplicate slot emission or unknown field name.
    pub fn emit_inst(
        &mut self,
        inst: PxcInst,
        pred_5bit: u8,
        fields: &[(&str, u64)],
    ) -> LibTpuResult<&mut Self> {
        let slot = inst.slot();
        let bit = pxc_slot_bit(slot);
        if (self.occupied_slots & bit) != 0 {
            return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                String::from("pfc"),
                0,
                format!("{slot:?}"),
                String::from("slot_conflict"),
                u64::from(self.occupied_slots),
                format!("Illegal duplicate Pufferfish slot emission for {inst:?}"),
            ));
        }
        let spec = lookup_pxc_inst_spec(inst);
        for f in spec.fields {
            clear_unwritten_bitruns(&mut self.bytes, &self.written_field_mask, f.runs);
        }
        apply_opcode_pattern(&mut self.bytes, &spec.op_mask, &spec.op_val);
        write_bitruns_u64(
            &mut self.bytes,
            pxc_slot_pred_runs(slot),
            u64::from(pred_5bit & 0x1F),
        );
        for &(fname, fval) in fields {
            let fspec = spec
                .fields
                .iter()
                .find(|f| f.name == fname)
                .ok_or_else(|| {
                    LibTpuError::deepsea_hardware_isa_encode_error(
                        String::from("pfc"),
                        0,
                        spec.mnemonic.to_owned(),
                        String::from(fname),
                        fval,
                        format!("Unknown Pufferfish operand '{fname}' on {}", spec.mnemonic),
                    )
                })?;
            if !write_checked_bitruns_u64(
                &mut self.bytes,
                &mut self.written_field_mask,
                fspec.runs,
                fval,
            ) {
                return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                    String::from("pfc"),
                    0,
                    spec.mnemonic.to_owned(),
                    String::from("read_port_conflict"),
                    fval,
                    format!(
                        "Conflicting shared Pufferfish field '{fname}' value {fval} on {}",
                        spec.mnemonic
                    ),
                ));
            }
        }
        self.occupied_slots |= bit;
        Ok(self)
    }

    /// Emits a silicon-verified `Pufferfish` (`v4`) `scalar_dma_simple` transfer (`512`-byte sublane units)
    /// with `imm0 = dest_sync_flag` and `imm1 = length_512b_units` (`dma_length_operand = 33 = imm1`).
    ///
    /// # Arguments
    ///
    /// * `src_sreg` - Scalar register holding source `512`-B unit offset (`HBM` or `VMEM`).
    /// * `dst_sreg` - Scalar register holding destination `512`-B unit offset (`VMEM` or `HBM`).
    /// * `length_512b_units` - Transfer length in `512`-byte units (`1..=65_535`).
    /// * `dest_sync_flag` - Destination `SyncFlag` incremented by `length_512b_units`.
    /// * `hbm_to_vmem` - `true` for `HBM -> VMEM`, `false` for `VMEM -> HBM`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `PxcScalar0` or `PxcScalar1` is occupied.
    pub fn emit_simple_dma_512b(
        &mut self,
        src_sreg: u8,
        dst_sreg: u8,
        length_512b_units: u16,
        dest_sync_flag: u16,
        hbm_to_vmem: bool,
    ) -> LibTpuResult<&mut Self> {
        let mask = pxc_slot_bit(PxcSlot::PxcScalar0) | pxc_slot_bit(PxcSlot::PxcScalar1);
        if (self.occupied_slots & mask) != 0 {
            return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                String::from("pfc"),
                0,
                String::from("PxcScalar0"),
                String::from("slot_conflict"),
                u64::from(self.occupied_slots),
                String::from("Pufferfish scalar_dma_simple requires PxcScalar0 + PxcScalar1"),
            ));
        }
        write_bitruns_u64(
            &mut self.bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 320,
                width: 88,
            }],
            0,
        );
        // imm1 [320..336) = length_512b_units, imm0 [338..354) = dest_sync_flag
        write_bitruns_u64(
            &mut self.bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 320,
                width: 16,
            }],
            u64::from(length_512b_units),
        );
        write_bitruns_u64(
            &mut self.bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 338,
                width: 16,
            }],
            u64::from(dest_sync_flag),
        );
        // PxcScalar1 pred [354..359) = 31 (!p15 = NEVER)
        write_bitruns_u64(&mut self.bytes, pxc_slot_pred_runs(PxcSlot::PxcScalar1), 31);
        // dest_sync_flag operand [359..365) = 32 (imm0)
        write_bitruns_u64(
            &mut self.bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 359,
                width: 6,
            }],
            32,
        );
        // dst_sreg [365..370)
        write_bitruns_u64(
            &mut self.bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 365,
                width: 5,
            }],
            u64::from(dst_sreg & 0x1F),
        );
        // src_mem [370..373) & dst_mem [378..381): 4 = HBM, 0 = VMEM
        let (src_mem, dst_mem) = if hbm_to_vmem { (4_u64, 0_u64) } else { (0_u64, 4_u64) };
        write_bitruns_u64(
            &mut self.bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 370,
                width: 3,
            }],
            src_mem,
        );
        write_bitruns_u64(
            &mut self.bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 378,
                width: 3,
            }],
            dst_mem,
        );
        // dma_length_operand [386..392) = 33 (imm1)
        write_bitruns_u64(
            &mut self.bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 386,
                width: 6,
            }],
            33,
        );
        // src_sreg [392..397)
        write_bitruns_u64(
            &mut self.bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 392,
                width: 5,
            }],
            u64::from(src_sreg & 0x1F),
        );
        // scalar_dma_simple opcode [397..403) = 0b010010 (18)
        write_bitruns_u64(
            &mut self.bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 397,
                width: 6,
            }],
            18,
        );
        // PxcScalar0 pred [403..408) = 15 (p15 = ALWAYS)
        write_bitruns_u64(&mut self.bytes, pxc_slot_pred_runs(PxcSlot::PxcScalar0), 15);
        self.occupied_slots |= mask;
        Ok(self)
    }

    /// Emits a silicon-verified `Pufferfish` (`v4`) `2D` `scalar_dma_single_strided` (`opcode = 19`)
    /// transfer in `512`-byte sublane units using `(src_stride_sreg, dst_stride_sreg, elems_per_stride_sreg)`.
    ///
    /// # Arguments
    ///
    /// * `src_sreg` - Scalar register holding source `512`-B unit offset (`HBM` or `VMEM`).
    /// * `dst_sreg` - Scalar register holding destination `512`-B unit offset (`VMEM` or `HBM`).
    /// * `length_512b_units` - Total transfer length in `512`-byte units (`1..=65_535`).
    /// * `dest_sync_flag` - Destination `SyncFlag` incremented by `length_512b_units`.
    /// * `src_stride_sreg` - Scalar register holding source stride in `512`-B units (`[251..256)`).
    /// * `dst_stride_sreg` - Scalar register holding destination stride in `512`-B units (`[246..251)`).
    /// * `elems_per_stride_sreg` - Scalar register holding `512`-B units per stride (`[241..246)`).
    /// * `hbm_to_vmem` - `true` for `HBM -> VMEM`, `false` for `VMEM -> HBM`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `PxcScalar0` or `PxcScalar1` is occupied.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_strided_dma_512b(
        &mut self,
        src_sreg: u8,
        dst_sreg: u8,
        length_512b_units: u16,
        dest_sync_flag: u16,
        src_stride_sreg: u8,
        dst_stride_sreg: u8,
        elems_per_stride_sreg: u8,
        hbm_to_vmem: bool,
    ) -> LibTpuResult<&mut Self> {
        self.emit_simple_dma_512b(
            src_sreg,
            dst_sreg,
            length_512b_units,
            dest_sync_flag,
            hbm_to_vmem,
        )?;
        write_bitruns_u64(
            &mut self.bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 251,
                width: 5,
            }],
            u64::from(src_stride_sreg & 0x1F),
        );
        write_bitruns_u64(
            &mut self.bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 246,
                width: 5,
            }],
            u64::from(dst_stride_sreg & 0x1F),
        );
        write_bitruns_u64(
            &mut self.bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 241,
                width: 5,
            }],
            u64::from(elems_per_stride_sreg & 0x1F),
        );
        // scalar_dma_single_strided opcode [397..403) = 0b010011 (19)
        write_bitruns_u64(
            &mut self.bytes,
            &[BitRun {
                src_bit: 0,
                dst_bit: 397,
                width: 6,
            }],
            19,
        );
        Ok(self)
    }

    /// Returns the `51`-byte bundle as `Vec<u8>`.
    #[must_use]
    pub fn finish_vec(&self) -> Vec<u8> {
        self.bytes.to_vec()
    }
}

/// Links `kernel_bundles` into the embedded `ContinuationEnvelopeTemplate` for `generation`,
/// patching the 4 hardware overlay/sync/epilogue-branch prologue fields and padding to `512` B.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`] (`V4`, `V4Lite`, `V5e`, `V5p`, `V6e`, `V7x`).
/// * `kernel_bundles` - Ordered kernel body VLIW bundles (`64` B each on `V5e`–`V7x`, `51` B on `V4`/`V4Lite`).
/// * `base_sync_flag` - Base prologue sync flag (`51` for scalar/vector, `52` for `MXU`).
///
/// # Errors
///
/// Returns [`LibTpuError`] if `generation` lacks a `DeepSea` continuation envelope (`V2`/`V3`)
/// or any bundle in `kernel_bundles` has an invalid byte length.
#[allow(clippy::too_many_lines)]
pub fn link_kernel_into_continuation_envelope(
    generation: TpuGeneration,
    kernel_bundles: &[Vec<u8>],
    base_sync_flag: u32,
) -> LibTpuResult<Vec<u8>> {
    let env_gen = if generation == TpuGeneration::V7x {
        TpuGeneration::V6e
    } else {
        generation
    };
    let tpl = load_continuation_envelope_for_generation(env_gen)?;
    let bsz = tpl.bundle_bytes;
    for (idx, b) in kernel_bundles.iter().enumerate() {
        if b.len() != bsz {
            return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                generation.short_name().to_owned(),
                idx as u64,
                String::from("kernel_bundle"),
                String::from("bundle_len"),
                b.len() as u64,
                format!("Expected {bsz}-byte bundle for {generation}, got {}", b.len()),
            ));
        }
    }

    let mut pro_bundles: Vec<Vec<u8>> = tpl
        .prologue_bytes
        .chunks_exact(bsz)
        .map(<[u8]>::to_vec)
        .collect();

    let ep_start = tpl.prologue_bundle_count.saturating_add(kernel_bundles.len());
    let total_active = ep_start.saturating_add(tpl.epilogue_bundle_count);
    let per_chunk = if bsz == 64 { 8_usize } else { 10_usize };
    let total_chunks = total_active.div_ceil(per_chunk);

    let patch_bits = |bundles: &mut [Vec<u8>], pc: usize, dst_bit: u16, width: u8, val: u64| {
        if let Some(b) = bundles.get_mut(pc) {
            write_bitruns_u64(
                b,
                &[BitRun {
                    src_bit: 0,
                    dst_bit,
                    width,
                }],
                val,
            );
        }
    };

    match generation {
        TpuGeneration::V6e | TpuGeneration::V7x => {
            patch_bits(
                &mut pro_bundles,
                309,
                413,
                20,
                total_chunks.saturating_sub(40) as u64,
            );
            patch_bits(&mut pro_bundles, 445, 433, 20, u64::from(base_sync_flag));
            patch_bits(&mut pro_bundles, 446, 413, 20, u64::from(base_sync_flag));
            patch_bits(
                &mut pro_bundles,
                463,
                433,
                20,
                ep_start.saturating_sub(466) as u64,
            );
        }
        TpuGeneration::V5p => {
            patch_bits(
                &mut pro_bundles,
                300,
                410,
                20,
                total_chunks.saturating_sub(38) as u64,
            );
            patch_bits(&mut pro_bundles, 431, 430, 20, u64::from(base_sync_flag));
            patch_bits(&mut pro_bundles, 432, 410, 20, u64::from(base_sync_flag));
            patch_bits(
                &mut pro_bundles,
                458,
                430,
                20,
                ep_start.saturating_sub(461) as u64,
            );
        }
        TpuGeneration::V5e => {
            patch_bits(
                &mut pro_bundles,
                248,
                430,
                20,
                total_chunks.saturating_sub(32) as u64,
            );
            patch_bits(&mut pro_bundles, 381, 430, 20, u64::from(base_sync_flag));
            patch_bits(&mut pro_bundles, 382, 410, 20, u64::from(base_sync_flag));
            patch_bits(
                &mut pro_bundles,
                396,
                430,
                20,
                ep_start.saturating_sub(399) as u64,
            );
        }
        TpuGeneration::V4 | TpuGeneration::V4Lite => {
            patch_bits(
                &mut pro_bundles,
                131,
                320,
                16,
                total_chunks.saturating_sub(14) as u64,
            );
            patch_bits(&mut pro_bundles, 466, 304, 16, u64::from(base_sync_flag));
            patch_bits(&mut pro_bundles, 467, 320, 16, u64::from(base_sync_flag));
            patch_bits(
                &mut pro_bundles,
                490,
                338,
                16,
                ep_start.saturating_sub(493) as u64,
            );
        }
        TpuGeneration::V2 | TpuGeneration::V3 => {
            return Err(LibTpuError::InvalidArgument {
                parameter: "generation",
                reason: format!("DeepSea ContinuationEnvelope is not supported on {generation}"),
            });
        }
    }

    let padded_count = total_chunks * per_chunk;
    let mut all_bundles: Vec<Vec<u8>> = Vec::with_capacity(padded_count);
    all_bundles.extend(pro_bundles);
    all_bundles.extend(kernel_bundles.iter().cloned());
    all_bundles.extend(tpl.epilogue_bytes.chunks_exact(bsz).map(<[u8]>::to_vec));
    while all_bundles.len() < padded_count {
        all_bundles.push(tpl.nop_bundle.to_vec());
    }

    if bsz == 64 {
        let mut out = Vec::with_capacity(all_bundles.len() * 64);
        for mut b in all_bundles {
            if generation == TpuGeneration::V7x
                && let Some(last) = b.get_mut(63)
            {
                *last = (*last & 0x07) | 0x50;
            }
            out.extend_from_slice(&b);
        }
        Ok(out)
    } else {
        let mut out = Vec::with_capacity(total_chunks * 512);
        for chunk10 in all_bundles.chunks_exact(10) {
            let mut arr = [PufferfishBundleBytes([0_u8; 51]); 10];
            for (dst, src) in arr.iter_mut().zip(chunk10.iter()) {
                for (d, &s) in dst.0.iter_mut().zip(src.iter()) {
                    *d = s;
                }
            }
            out.extend_from_slice(&encode_pufferfish_hbm_chunk(&arr));
        }
        Ok(out)
    }
}

/// Decoded active slot mnemonic and raw bundle bytes for lossless `IMEM` round-trip verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedSiliconBundle {
    /// Zero-based bundle `PC`.
    pub pc: usize,
    /// Raw hardware bundle bytes (`64` B or `51` B).
    pub raw_bytes: Vec<u8>,
    /// Decoded active `(slot_name, mnemonic)` pairs in this bundle.
    pub active_instructions: Vec<(&'static str, &'static str)>,
}

/// Losslessly decoded physical `DeepSea` `IMEM` program stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedSiliconProgram {
    /// Target [`TpuGeneration`].
    pub generation: TpuGeneration,
    /// Ordered decoded VLIW bundles (including prologue, kernel body, epilogue, and HBM chunk padding).
    pub bundles: Vec<DecodedSiliconBundle>,
}

/// Decodes a physical `DeepSea` `.imem.bin` binary stream into [`DecodedSiliconProgram`],
/// validating `512`-B HBM framing, check bytes, and per-slot opcode / predication bitfields.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `imem_bytes` - Raw `512`-byte aligned `IMEM` binary stream.
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `imem_bytes` is empty, unaligned to `512` B,
/// or fails HBM framing byte checks (`0x55` / `0x53` / `0x50`).
pub fn decode_physical_silicon_imem(
    generation: TpuGeneration,
    imem_bytes: &[u8],
) -> LibTpuResult<DecodedSiliconProgram> {
    if imem_bytes.is_empty() || imem_bytes.len() % 512 != 0 {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            generation.short_name().to_owned(),
            0,
            String::from("imem_stream"),
            String::from("byte_len"),
            imem_bytes.len() as u64,
            format!(
                "Physical DeepSea IMEM stream must be non-empty and 512-byte aligned, got {} B",
                imem_bytes.len()
            ),
        ));
    }
    if matches!(generation, TpuGeneration::V4 | TpuGeneration::V4Lite) {
        let mut bundles = Vec::with_capacity((imem_bytes.len() / 512) * 10);
        for (ci, chunk) in imem_bytes.chunks_exact(512).enumerate() {
            let ten = decode_pufferfish_hbm_chunk(chunk, ci as u64)?;
            for b51 in ten {
                let pc = bundles.len();
                let mut active = Vec::new();
                for &inst in all_pxc_insts() {
                    let slot = inst.slot();
                    let pr = read_bitruns_u64(&b51.0, pxc_slot_pred_runs(slot));
                    if pr == 31 {
                        continue;
                    }
                    let spec = lookup_pxc_inst_spec(inst);
                    if matches_opcode_pattern(&b51.0, &spec.op_mask, &spec.op_val)
                        && !active.iter().any(|&(sn, _)| sn == format_pxc_slot(slot))
                    {
                        active.push((format_pxc_slot(slot), spec.mnemonic));
                    }
                }
                bundles.push(DecodedSiliconBundle {
                    pc,
                    raw_bytes: b51.0.to_vec(),
                    active_instructions: active,
                });
            }
        }
        return Ok(DecodedSiliconProgram {
            generation,
            bundles,
        });
    }

    let fam = silicon64_family_for_generation(generation).ok_or_else(|| {
        LibTpuError::InvalidArgument {
            parameter: "generation",
            reason: format!("Unsupported generation {generation} for DeepSea 64-byte decoder"),
        }
    })?;
    let mut bundles = Vec::with_capacity(imem_bytes.len() / 64);
    for (pc, b64) in imem_bytes.chunks_exact(64).enumerate() {
        let obs_frame = b64.get(63).copied().unwrap_or(0);
        let frame_ok = match fam {
            Silicon64Family::Vxc => obs_frame == 0x55,
            Silicon64Family::Glc | Silicon64Family::Gfc => (obs_frame & 0xF8) == 0x50,
        };
        if !frame_ok {
            return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                generation.short_name().to_owned(),
                pc as u64,
                String::from("bundle_frame"),
                String::from("byte_63"),
                u64::from(obs_frame),
                format!(
                    "Invalid DeepSea {fam:?} frame byte at bundle {pc} byte 63: {obs_frame:#04x}"
                ),
            ));
        }
        let mut active = Vec::new();
        for &inst in all_insts_for_family_64(fam) {
            let slot = inst.slot();
            let pspec = slot_pred_spec_64(fam, slot);
            if !pspec.pred_runs.is_empty() && read_bitruns_u64(b64, pspec.pred_runs) == 15 {
                continue;
            }
            if let Some(spec) = lookup_inst_spec_64(fam, inst)
                && matches_opcode_pattern(b64, &spec.op_mask, &spec.op_val)
                && !active.iter().any(|&(sn, _)| sn == format_64_slot(slot))
            {
                active.push((format_64_slot(slot), spec.mnemonic));
            }
        }
        bundles.push(DecodedSiliconBundle {
            pc,
            raw_bytes: b64.to_vec(),
            active_instructions: active,
        });
    }
    Ok(DecodedSiliconProgram {
        generation,
        bundles,
    })
}

/// Re-encodes a [`DecodedSiliconProgram`] back into its exact `512`-byte aligned `IMEM` binary stream.
///
/// # Arguments
///
/// * `decoded` - Decoded [`DecodedSiliconProgram`] from [`decode_physical_silicon_imem`].
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if bundle counts or widths are malformed.
pub fn reencode_decoded_physical_silicon_imem(
    decoded: &DecodedSiliconProgram,
) -> LibTpuResult<Vec<u8>> {
    if matches!(decoded.generation, TpuGeneration::V4 | TpuGeneration::V4Lite) {
        if decoded.bundles.is_empty() || decoded.bundles.len() % 10 != 0 {
            return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                decoded.generation.short_name().to_owned(),
                0,
                String::from("reencode"),
                String::from("bundle_count"),
                decoded.bundles.len() as u64,
                String::from("Pufferfish decoded program must have a non-zero multiple of 10 bundles"),
            ));
        }
        let mut out = Vec::with_capacity((decoded.bundles.len() / 10) * 512);
        for chunk10 in decoded.bundles.chunks_exact(10) {
            let mut arr = [PufferfishBundleBytes([0_u8; 51]); 10];
            for (dst, src) in arr.iter_mut().zip(chunk10.iter()) {
                if src.raw_bytes.len() != 51 {
                    return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                        String::from("pfc"),
                        src.pc as u64,
                        String::from("reencode"),
                        String::from("bundle_len"),
                        src.raw_bytes.len() as u64,
                        String::from("Expected 51-byte Pufferfish bundle"),
                    ));
                }
                for (d, &s) in dst.0.iter_mut().zip(src.raw_bytes.iter()) {
                    *d = s;
                }
            }
            out.extend_from_slice(&encode_pufferfish_hbm_chunk(&arr));
        }
        return Ok(out);
    }

    if decoded.bundles.is_empty() || decoded.bundles.len() % 8 != 0 {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            decoded.generation.short_name().to_owned(),
            0,
            String::from("reencode"),
            String::from("bundle_count"),
            decoded.bundles.len() as u64,
            String::from("64-byte DeepSea decoded program must have a non-zero multiple of 8 bundles"),
        ));
    }
    let mut out = Vec::with_capacity(decoded.bundles.len() * 64);
    for b in &decoded.bundles {
        if b.raw_bytes.len() != 64 {
            return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                decoded.generation.short_name().to_owned(),
                b.pc as u64,
                String::from("reencode"),
                String::from("bundle_len"),
                b.raw_bytes.len() as u64,
                String::from("Expected 64-byte DeepSea bundle"),
            ));
        }
        out.extend_from_slice(&b.raw_bytes);
    }
    Ok(out)
}

/// Returns the canonical slot name string for a `64`-byte [`Silicon64Slot`].
///
/// # Arguments
///
/// * `slot` - Target [`Silicon64Slot`].
const fn format_64_slot(slot: Silicon64Slot) -> &'static str {
    match slot {
        Silicon64Slot::ScalarAlu0 => "scalar_alu_0",
        Silicon64Slot::ScalarAlu1 => "scalar_alu_1",
        Silicon64Slot::Dma => "dma",
        Silicon64Slot::VectorLoad0 => "vector_load_0",
        Silicon64Slot::VectorLoad1 => "vector_load_1",
        Silicon64Slot::VectorStore => "vector_store",
        Silicon64Slot::VectorMisc => "vector_misc",
        Silicon64Slot::VectorAlu0 => "vector_alu_0",
        Silicon64Slot::VectorAlu1 => "vector_alu_1",
        Silicon64Slot::VectorAlu3 => "vector_alu_3",
        Silicon64Slot::VectorExtended0 => "vector_extended_0",
        Silicon64Slot::VectorExtended1 => "vector_extended_1",
        Silicon64Slot::VectorResult0 => "vector_result_0",
        Silicon64Slot::VectorResult1 => "vector_result_1",
    }
}

/// Returns the canonical slot name string for a `51`-byte `Pufferfish` [`PxcSlot`].
///
/// # Arguments
///
/// * `slot` - Target [`PxcSlot`].
const fn format_pxc_slot(slot: PxcSlot) -> &'static str {
    match slot {
        PxcSlot::PxcScalar0 => "scalar_0",
        PxcSlot::PxcScalar1 => "scalar_1",
        PxcSlot::PxcMisc => "misc",
        PxcSlot::PxcVectorLoad => "vector_load",
        PxcSlot::PxcVectorStore => "vector_store",
        PxcSlot::PxcVectorAlu0 => "vector_alu_0",
        PxcSlot::PxcVectorAlu1 => "vector_alu_1",
        PxcSlot::PxcVectorExtended0 => "vector_extended_0",
        PxcSlot::PxcVectorExtended1 => "vector_extended_1",
        PxcSlot::PxcVectorResult0 => "vector_result_0",
        PxcSlot::PxcVectorResult1 => "vector_result_1",
    }
}
