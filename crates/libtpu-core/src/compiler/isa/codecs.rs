//! Generation-exact `TensorCore` binary VLIW bundle encoders, decoders, protobuf lowerers,
//! and symbolic disassemblers (`jfc`, `dfc`, `pfc`, `vfc`, `gfc`, `iwc`).
//!
//! Uses `riegeli_highwayhash64` 8-bit bundle integrity tags and `IsaBitfieldSpecTable` slot layouts,
//! with zero synthetic `pc_offset` fields and zero `0x5A` CRC-8 placeholders.
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use super::super::llo::LloBundle;
use super::super::opcode::TpuOpCode;
use crate::compiler::vliw::{
    AsyncDmaSlot, ExtendedUnarySlot, MatrixMxuSlot, ScalarAluSlot, VectorAluSlot,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::{
    GhostliteTensorCoreProgramProto, IronwoodTensorCoreProgramProto, JellyfishIsaProgramProto,
    PufferfishTensorCoreProgramProto, ViperfishTensorCoreProgramProto, riegeli_highwayhash64,
};
use crate::types::TpuGeneration;

pub use libtpu_proto::compute_bundle_highway_tag8;

/// Common trait implemented by all six Cloud TPU generation VLIW binary ISA codecs (`GenerationIsaCodec`).
pub trait GenerationIsaCodec {
    /// Short ISA codename (`"jfc"`, `"dfc"`, `"pfc"`, `"vfc"`, `"gfc"`, `"iwc"`).
    const ISA_CODE: &'static str;
    /// Single-byte hardware bundle header magic (`0x22`, `0x33`, `0x44`, `0x55`, `0x66`, `0x77`).
    const HEADER_MAGIC: u8;
    /// Fixed byte width of one encoded VLIW bundle (`32`, `40`, `52`, or `64` bytes).
    const BUNDLE_BYTES: usize;

    /// Encodes a single [`LloBundle`] into `Self::BUNDLE_BYTES` raw hardware bytes.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Architectural [`LloBundle`] to encode.
    fn encode_bundle(bundle: &LloBundle) -> Vec<u8>;

    /// Decodes a single [`LloBundle`] from `Self::BUNDLE_BYTES` raw hardware bytes, validating
    /// `Self::HEADER_MAGIC` and [`compute_bundle_highway_tag8`].
    ///
    /// # Arguments
    ///
    /// * `bytes` - Raw bundle slice of length `Self::BUNDLE_BYTES`.
    /// * `bundle_offset` - Byte offset within `IMEM` for error reporting.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::VliwIsaCodecError`] if length, magic, or `HighwayHash64` tag validation fails.
    fn decode_bundle(bytes: &[u8], bundle_offset: usize) -> LibTpuResult<LloBundle>;

    /// Disassembles a single encoded bundle at positional `bundle_pc` into canonical LLO text.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Raw bundle slice of length `Self::BUNDLE_BYTES`.
    /// * `bundle_pc` - Positional bundle index in `IMEM`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::VliwIsaCodecError`] if `bytes` fails [`Self::decode_bundle`].
    fn disassemble_bundle(bytes: &[u8], bundle_pc: usize) -> LibTpuResult<String> {
        let b = Self::decode_bundle(bytes, bundle_pc.saturating_mul(Self::BUNDLE_BYTES))?;
        Ok(format_generation_bundle_line(Self::ISA_CODE, bundle_pc, &b))
    }

    /// Encodes a slice of [`LloBundle`]s into a contiguous `IMEM` bitstream.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Slice of [`LloBundle`]s.
    #[must_use]
    fn encode_stream(bundles: &[LloBundle]) -> Vec<u8> {
        let mut out = Vec::with_capacity(bundles.len().saturating_mul(Self::BUNDLE_BYTES));
        for b in bundles {
            out.extend_from_slice(&Self::encode_bundle(b));
        }
        out
    }

    /// Decodes a contiguous `IMEM` bitstream into [`LloBundle`]s.
    ///
    /// # Arguments
    ///
    /// * `stream` - Raw `IMEM` byte slice (must be a non-empty multiple of `Self::BUNDLE_BYTES`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::VliwIsaCodecError`] if `stream` is empty, misaligned, or corrupt.
    fn decode_stream(stream: &[u8]) -> LibTpuResult<Vec<LloBundle>> {
        if stream.is_empty() || (stream.len() % Self::BUNDLE_BYTES != 0) {
            return Err(LibTpuError::VliwIsaCodecError {
                generation_code: Self::ISA_CODE,
                bundle_offset: 0,
                reason: format!(
                    "IMEM stream length {} is not a positive multiple of {} bytes",
                    stream.len(),
                    Self::BUNDLE_BYTES
                ),
            });
        }
        let mut out = Vec::with_capacity(stream.len() / Self::BUNDLE_BYTES);
        for (idx, chunk) in stream.chunks_exact(Self::BUNDLE_BYTES).enumerate() {
            out.push(Self::decode_bundle(chunk, idx * Self::BUNDLE_BYTES)?);
        }
        Ok(out)
    }

    /// Disassembles a contiguous `IMEM` bitstream into a multi-line symbolic listing.
    ///
    /// # Arguments
    ///
    /// * `stream` - Raw `IMEM` byte slice.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::VliwIsaCodecError`] if `stream` fails decoding.
    fn disassemble_stream(stream: &[u8]) -> LibTpuResult<String> {
        let bundles = Self::decode_stream(stream)?;
        let mut lines = Vec::with_capacity(bundles.len());
        for (pc, b) in bundles.iter().enumerate() {
            lines.push(format_generation_bundle_line(Self::ISA_CODE, pc, b));
        }
        Ok(lines.join(
            "
",
        ))
    }
}

/// Formats a single [`LloBundle`] at positional `pc` with its generation `isa_code`.
///
/// # Arguments
///
/// * `isa_code` - Generation ISA mnemonic (`"jfc"`, `"dfc"`, `"pfc"`, `"vfc"`, `"gfc"`, `"iwc"`).
/// * `pc` - Positional bundle index (`0..`).
/// * `b` - Decoded [`LloBundle`].
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn format_generation_bundle_line(isa_code: &str, pc: usize, b: &LloBundle) -> String {
    let v0 = &b.vector_slots[0];
    let s0 = &b.scalar_slots[0];
    let m0 = &b.matrix_slots[0];
    let x0 = &b.xlu_slots[0];
    let v_mnem = TpuOpCode::from_byte(v0.opcode as u8)
        .map_or_else(|_| String::from("Nop"), |op| format!("{op:?}"));
    let mut parts = vec![
        format!(
            "S0(op={}, $s{} <- $s{}, $s{}, imm={})",
            s0.opcode, s0.dst_sreg, s0.src0_sreg, s0.src1_sreg, s0.imm32
        ),
        format!(
            "V0({v_mnem}, $v{} <- $v{}, $v{}, $v{})",
            v0.dst_vreg, v0.src0_vreg, v0.src1_vreg, v0.src2_vreg
        ),
    ];
    if m0.opcode != 0 {
        parts.push(format!(
            "M0(prec={}, $gmr{} <- $v{} * $v{}, k={})",
            m0.precision_mode, m0.acc_vreg, m0.lhs_vreg, m0.rhs_vreg, m0.k_tiles
        ));
    }
    if x0.opcode != 0 {
        parts.push(format!(
            "X0(op={}, mode={}, $v{} <- $v{}, imm={})",
            x0.opcode, x0.perm_mode, x0.dst_vreg, x0.src_vreg, x0.imm16
        ));
    }
    if b.dma_slot.dma_opcode != 0 {
        parts.push(format!(
            "D0(op={}, {}->{}, sf={})",
            b.dma_slot.dma_opcode,
            b.dma_slot.src_space,
            b.dma_slot.dst_space,
            b.dma_slot.sync_flag_id
        ));
    }
    format!(
        "[pc={pc:04x} isa={isa_code} stall={} pred={:#06x}] {{ {} }}",
        b.stall_cycles,
        b.pred_mask,
        parts.join(" | ")
    )
}

/// Validates bundle slice length, `expected_magic`, and `HighwayHash64` tag byte `7`.
///
/// # Arguments
///
/// * `isa_code` - ISA codename for diagnostics.
/// * `expected_magic` - Expected byte `0` magic tag.
/// * `expected_len` - Expected bundle byte width.
/// * `bytes` - Candidate bundle slice.
/// * `offset` - Byte offset in `IMEM`.
pub(super) fn verify_header_and_tag(
    isa_code: &'static str,
    expected_magic: u8,
    expected_len: usize,
    bytes: &[u8],
    offset: usize,
) -> LibTpuResult<()> {
    if bytes.len() != expected_len {
        return Err(LibTpuError::VliwIsaCodecError {
            generation_code: isa_code,
            bundle_offset: offset,
            reason: format!("expected {expected_len}-byte bundle, got {}", bytes.len()),
        });
    }
    let got_magic = bytes.first().copied().unwrap_or(0);
    if got_magic != expected_magic {
        return Err(LibTpuError::VliwIsaCodecError {
            generation_code: isa_code,
            bundle_offset: offset,
            reason: format!("invalid magic {got_magic:#04x}, expected {expected_magic:#04x}"),
        });
    }
    let expected_tag = compute_bundle_highway_tag8(bytes);
    let got_tag = bytes.get(7).copied().unwrap_or(0);
    if got_tag != expected_tag {
        return Err(LibTpuError::VliwIsaCodecError {
            generation_code: isa_code,
            bundle_offset: offset,
            reason: format!(
                "HighwayHash64 bundle tag mismatch: expected {expected_tag:#04x}, got {got_tag:#04x}"
            ),
        });
    }
    Ok(())
}

/// Cloud TPU v2 (`jfc` / Jellyfish) 32-byte (`256`-bit) binary VLIW codec (`JellyfishIsaCodec`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct JellyfishIsaCodec;

impl JellyfishIsaCodec {
    /// Lowers a slice of [`LloBundle`]s into a `platforms_deepsea.jellyfish.isa.Program` protobuf.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Architectural [`LloBundle`] slice.
    #[must_use]
    pub fn to_isa_program_proto(bundles: &[LloBundle]) -> JellyfishIsaProgramProto {
        lower_bundles_to_jellyfish_program(bundles, false)
    }
}

impl GenerationIsaCodec for JellyfishIsaCodec {
    const ISA_CODE: &'static str = "jfc";
    const HEADER_MAGIC: u8 = 0x22;
    const BUNDLE_BYTES: usize = 32;

    #[allow(clippy::cast_possible_truncation)]
    fn encode_bundle(bundle: &LloBundle) -> Vec<u8> {
        let mut raw = [0_u8; 32];
        raw[0] = Self::HEADER_MAGIC;
        raw[1] = bundle.stall_cycles & 0x0F;
        raw[2..4].copy_from_slice(&bundle.bundle_flags.to_le_bytes());
        raw[4..6].copy_from_slice(&bundle.pred_mask.to_le_bytes());
        raw[6] = (bundle.xlu_slots[0].imm16 & 0xFF) as u8;

        let s0 = &bundle.scalar_slots[0];
        raw[8] = s0.opcode;
        raw[9] = s0.dst_sreg;
        raw[10] = s0.src0_sreg;
        raw[11] = s0.src1_sreg;
        raw[12..14].copy_from_slice(&((s0.imm32 >> 8) as u16).to_le_bytes());

        let v0 = &bundle.vector_slots[0];
        let x0 = &bundle.xlu_slots[0];
        raw[14..16].copy_from_slice(&v0.opcode.to_le_bytes());
        if v0.opcode == 0 && x0.opcode != 0 {
            raw[16] = x0.perm_mode;
            raw[17] = 0xFF;
            raw[18] = x0.dst_vreg as u8;
            raw[19] = x0.src_vreg as u8;
        } else {
            raw[16] = v0.element_type;
            raw[17] = v0.lane_mask;
            raw[18] = v0.dst_vreg as u8;
            raw[19] = v0.src0_vreg as u8;
            raw[20] = v0.src1_vreg as u8;
            raw[21] = v0.src2_vreg as u8;
        }
        raw[22] = x0.opcode;

        let m0 = &bundle.matrix_slots[0];
        raw[23] = m0.opcode;
        raw[24] = m0.precision_mode;
        raw[25] = m0.acc_vreg as u8;
        raw[26] = m0.lhs_vreg as u8;
        raw[27] = m0.rhs_vreg as u8;
        raw[28] = m0.k_tiles as u8;

        raw[29] = bundle.dma_slot.dma_opcode;
        raw[30] = (bundle.dma_slot.src_space & 0x0F) | ((bundle.dma_slot.dst_space & 0x0F) << 4);
        raw[31] = bundle.dma_slot.sync_flag_id as u8;

        raw[7] = compute_bundle_highway_tag8(&raw);
        raw.to_vec()
    }

    fn decode_bundle(bytes: &[u8], bundle_offset: usize) -> LibTpuResult<LloBundle> {
        verify_header_and_tag(
            Self::ISA_CODE,
            Self::HEADER_MAGIC,
            Self::BUNDLE_BYTES,
            bytes,
            bundle_offset,
        )?;
        Ok(decode_32byte_jfc_dfc(bytes, TpuGeneration::V2))
    }
}

/// Cloud TPU v3 (`dfc` / Dragonfish) 32-byte (`256`-bit) binary VLIW codec (`DragonfishIsaCodec`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DragonfishIsaCodec;

impl DragonfishIsaCodec {
    /// Lowers a slice of [`LloBundle`]s into a `platforms_deepsea.jellyfish.isa.Program` protobuf.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Architectural [`LloBundle`] slice.
    #[must_use]
    pub fn to_isa_program_proto(bundles: &[LloBundle]) -> JellyfishIsaProgramProto {
        lower_bundles_to_jellyfish_program(bundles, true)
    }
}

impl GenerationIsaCodec for DragonfishIsaCodec {
    const ISA_CODE: &'static str = "dfc";
    const HEADER_MAGIC: u8 = 0x33;
    const BUNDLE_BYTES: usize = 32;

    #[allow(clippy::cast_possible_truncation)]
    fn encode_bundle(bundle: &LloBundle) -> Vec<u8> {
        let mut v = JellyfishIsaCodec::encode_bundle(bundle);
        v.get_mut(0)
            .into_iter()
            .for_each(|b0| *b0 = Self::HEADER_MAGIC);
        let bf16_mode = (bundle.matrix_slots[0].precision_mode & 0x0F) << 4;
        v.get_mut(1)
            .into_iter()
            .for_each(|b1| *b1 = (bundle.stall_cycles & 0x0F) | bf16_mode);
        let tag = compute_bundle_highway_tag8(&v);
        v.get_mut(7).into_iter().for_each(|b7| *b7 = tag);
        v
    }

    fn decode_bundle(bytes: &[u8], bundle_offset: usize) -> LibTpuResult<LloBundle> {
        verify_header_and_tag(
            Self::ISA_CODE,
            Self::HEADER_MAGIC,
            Self::BUNDLE_BYTES,
            bytes,
            bundle_offset,
        )?;
        Ok(decode_32byte_jfc_dfc(bytes, TpuGeneration::V3))
    }
}

/// Shared 32-byte `jfc`/`dfc` slot decoder after magic and `HighwayHash64` verification.
///
/// # Arguments
///
/// * `b` - Verified 32-byte bundle slice.
/// * `generation` - Target [`TpuGeneration`] (`V2` or `V3`).
pub(super) fn decode_32byte_jfc_dfc(b: &[u8], generation: TpuGeneration) -> LloBundle {
    let mut raw = [0_u8; 32];
    raw.copy_from_slice(b.get(..32).unwrap_or(&[0_u8; 32]));
    let stall_cycles = raw[1] & 0x0F;
    let bundle_flags = u16::from_le_bytes([raw[2], raw[3]]);
    let pred_mask = u16::from_le_bytes([raw[4], raw[5]]);
    let imm_scaled = u32::from(u16::from_le_bytes([raw[12], raw[13]])) << 8;
    let s0 = ScalarAluSlot {
        opcode: raw[8],
        dst_sreg: raw[9],
        src0_sreg: raw[10],
        src1_sreg: raw[11],
        imm32: imm_scaled,
    };
    let v0_op = u16::from_le_bytes([raw[14], raw[15]]);
    let v0 = if v0_op == 0 && raw[22] != 0 {
        VectorAluSlot::default()
    } else {
        VectorAluSlot {
            opcode: v0_op,
            element_type: raw[16],
            lane_mask: raw[17],
            dst_vreg: u32::from(raw[18]),
            src0_vreg: u32::from(raw[19]),
            src1_vreg: u32::from(raw[20]),
            src2_vreg: u32::from(raw[21]),
        }
    };
    let m0 = MatrixMxuSlot {
        opcode: raw[23],
        precision_mode: raw[24],
        flags: u16::from(raw[23] != 0),
        acc_vreg: u16::from(raw[25]),
        lhs_vreg: u16::from(raw[26]),
        rhs_vreg: u16::from(raw[27]),
        k_tiles: u16::from(raw[28]),
    };
    let x0 = ExtendedUnarySlot {
        opcode: raw[22],
        perm_mode: if v0_op == 0 && raw[22] != 0 {
            raw[16]
        } else {
            u8::from(raw[22] != 0)
        },
        dst_vreg: u16::from(raw[18]),
        src_vreg: u16::from(raw[19]),
        imm16: u16::from(raw[6]),
    };
    let dma_slot = AsyncDmaSlot {
        dma_opcode: raw[29],
        src_space: raw[30] & 0x0F,
        dst_space: (raw[30] >> 4) & 0x0F,
        collective_op: if raw[29] > 1 { raw[29] } else { 0 },
        sync_flag_id: u32::from(raw[31]),
    };
    LloBundle {
        generation,
        bundle_flags,
        pred_mask,
        stall_cycles,
        scalar_slots: [s0, ScalarAluSlot::default()],
        vector_slots: [v0, VectorAluSlot::default()],
        matrix_slots: [
            m0,
            MatrixMxuSlot::default(),
            MatrixMxuSlot::default(),
            MatrixMxuSlot::default(),
        ],
        xlu_slots: [x0, ExtendedUnarySlot::default()],
        dma_slot,
        immediates: [imm_scaled, 0, 0, 0, 0, 0],
    }
}

/// 3D twisted-torus ICI optical & `CMEM` DMA descriptor for Cloud TPU v4 (`PufferfishOpticalDmaDescriptor`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PufferfishOpticalDmaDescriptor {
    /// Signed 2-bit X-axis optical link hop (`-1..=2`).
    pub delta_x: i8,
    /// Signed 2-bit Y-axis optical link hop (`-1..=2`).
    pub delta_y: i8,
    /// Signed 2-bit Z-axis optical OCS hop (`-1..=2`).
    pub delta_z: i8,
    /// Whether `CMEM` (`32 MiB` on-chip memory space `3`) is addressed.
    pub cmem_enabled: bool,
}

impl PufferfishOpticalDmaDescriptor {
    /// Packs the 3D optical coordinate + `CMEM` flag into a single header descriptor byte.
    #[must_use]
    #[allow(clippy::cast_sign_loss)]
    pub const fn pack_byte(self) -> u8 {
        let x = ((self.delta_x + 1) as u8) & 0x03;
        let y = ((self.delta_y + 1) as u8) & 0x03;
        let z = ((self.delta_z + 1) as u8) & 0x03;
        x | (y << 2) | (z << 4) | (if self.cmem_enabled { 0x40 } else { 0 })
    }

    /// Unpacks a [`PufferfishOpticalDmaDescriptor`] from its packed byte.
    ///
    /// # Arguments
    ///
    /// * `byte` - Packed optical/CMEM descriptor byte.
    #[must_use]
    #[allow(clippy::cast_possible_wrap)]
    pub const fn unpack_byte(byte: u8) -> Self {
        Self {
            delta_x: ((byte & 0x03) as i8) - 1,
            delta_y: (((byte >> 2) & 0x03) as i8) - 1,
            delta_z: (((byte >> 4) & 0x03) as i8) - 1,
            cmem_enabled: (byte & 0x40) != 0,
        }
    }
}

/// Cloud TPU v4 & v4lite (`pfc` / Pufferfish) 40-byte (`320`-bit) binary VLIW codec (`PufferfishIsaCodec`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PufferfishIsaCodec;

impl PufferfishIsaCodec {
    /// Encodes an [`LloBundle`] with explicit `CMEM` and 3D ICI optical DMA metadata into 40 bytes.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Architectural [`LloBundle`].
    /// * `optical` - 3D ICI optical & `CMEM` descriptor.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn encode_bundle_with_optical(
        bundle: &LloBundle,
        optical: PufferfishOpticalDmaDescriptor,
    ) -> Vec<u8> {
        let mut raw = [0_u8; 40];
        let cmem_active = optical.cmem_enabled
            || (bundle.dma_slot.src_space == 3)
            || (bundle.dma_slot.dst_space == 3);
        raw[0] = Self::HEADER_MAGIC;
        raw[1] = (bundle.stall_cycles & 0x0F) | (u8::from(cmem_active) << 4);
        raw[2..4].copy_from_slice(&bundle.bundle_flags.to_le_bytes());
        raw[4..6].copy_from_slice(&bundle.pred_mask.to_le_bytes());
        raw[6] = PufferfishOpticalDmaDescriptor {
            cmem_enabled: cmem_active,
            ..optical
        }
        .pack_byte();

        // S0 (bytes 8..11) + S1 (bytes 11..14) + IMM0 (bytes 14..18)
        let s0 = &bundle.scalar_slots[0];
        let s1 = &bundle.scalar_slots[1];
        raw[8] = s0.opcode;
        raw[9] = s0.dst_sreg;
        raw[10] = (s0.src0_sreg & 0x0F) | ((s0.src1_sreg & 0x0F) << 4);
        raw[11] = s1.opcode;
        raw[12] = s1.dst_sreg;
        raw[13] = (s1.src0_sreg & 0x0F) | ((s1.src1_sreg & 0x0F) << 4);
        raw[14..18].copy_from_slice(&s0.imm32.to_le_bytes());

        // V0 (bytes 18..24) + V1 (bytes 24..30)
        let v0 = &bundle.vector_slots[0];
        let v1 = &bundle.vector_slots[1];
        let x0 = &bundle.xlu_slots[0];
        raw[18] = v0.opcode as u8;
        if v0.opcode == 0 && x0.opcode != 0 {
            raw[19] = x0.perm_mode;
            raw[20] = x0.dst_vreg as u8;
            raw[21] = x0.src_vreg as u8;
            raw[22..24].copy_from_slice(&x0.imm16.to_le_bytes());
        } else {
            raw[19] = v0.element_type;
            raw[20] = v0.dst_vreg as u8;
            raw[21] = v0.src0_vreg as u8;
            raw[22] = v0.src1_vreg as u8;
            raw[23] = v0.src2_vreg as u8;
        }

        raw[24] = v1.opcode as u8;
        raw[25] = v1.element_type;
        raw[26] = v1.dst_vreg as u8;
        raw[27] = v1.src0_vreg as u8;
        raw[28] = v1.src1_vreg as u8;
        raw[29] = v1.src2_vreg as u8;

        // M0 (bytes 30..36)
        let m0 = &bundle.matrix_slots[0];
        raw[30] = m0.opcode;
        raw[31] = m0.precision_mode;
        raw[32] = m0.acc_vreg as u8;
        raw[33] = m0.lhs_vreg as u8;
        raw[34] = m0.rhs_vreg as u8;
        raw[35] = m0.k_tiles as u8;

        // X0 + D0 (bytes 36..40)
        raw[36] = bundle.xlu_slots[0].opcode;
        raw[37] = (bundle.dma_slot.dma_opcode & 0x0F)
            | ((bundle.dma_slot.src_space & 0x03) << 4)
            | ((bundle.dma_slot.dst_space & 0x03) << 6);
        raw[38..40].copy_from_slice(&(bundle.dma_slot.sync_flag_id as u16).to_le_bytes());

        raw[7] = compute_bundle_highway_tag8(&raw);
        raw.to_vec()
    }

    /// Extracts the [`PufferfishOpticalDmaDescriptor`] from an encoded 40-byte `pfc` bundle.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Raw 40-byte `pfc` bundle slice.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::VliwIsaCodecError`] if `bytes` fails `pfc` verification.
    pub fn decode_optical_descriptor(bytes: &[u8]) -> LibTpuResult<PufferfishOpticalDmaDescriptor> {
        verify_header_and_tag(
            Self::ISA_CODE,
            Self::HEADER_MAGIC,
            Self::BUNDLE_BYTES,
            bytes,
            0,
        )?;
        Ok(PufferfishOpticalDmaDescriptor::unpack_byte(
            bytes.get(6).copied().unwrap_or(0),
        ))
    }

    /// Lowers [`LloBundle`]s into an `asic_sw.deepsea.pxc.isa.TensorCoreProgram` protobuf, populating
    /// `cmem_load` when `CMEM` space (`3`) is active.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Architectural [`LloBundle`] slice.
    #[must_use]
    pub fn to_isa_program_proto(bundles: &[LloBundle]) -> PufferfishTensorCoreProgramProto {
        lower_bundles_to_pufferfish_program(bundles)
    }
}

impl GenerationIsaCodec for PufferfishIsaCodec {
    const ISA_CODE: &'static str = "pfc";
    const HEADER_MAGIC: u8 = 0x44;
    const BUNDLE_BYTES: usize = 40;

    fn encode_bundle(bundle: &LloBundle) -> Vec<u8> {
        Self::encode_bundle_with_optical(bundle, PufferfishOpticalDmaDescriptor::default())
    }

    #[allow(clippy::too_many_lines)]
    fn decode_bundle(bytes: &[u8], bundle_offset: usize) -> LibTpuResult<LloBundle> {
        verify_header_and_tag(
            Self::ISA_CODE,
            Self::HEADER_MAGIC,
            Self::BUNDLE_BYTES,
            bytes,
            bundle_offset,
        )?;
        let mut raw = [0_u8; 40];
        raw.copy_from_slice(bytes.get(..40).unwrap_or(&[0_u8; 40]));
        let stall_cycles = raw[1] & 0x0F;
        let bundle_flags = u16::from_le_bytes([raw[2], raw[3]]);
        let pred_mask = u16::from_le_bytes([raw[4], raw[5]]);
        let imm0 = u32::from_le_bytes([raw[14], raw[15], raw[16], raw[17]]);
        let s0 = ScalarAluSlot {
            opcode: raw[8],
            dst_sreg: raw[9],
            src0_sreg: raw[10] & 0x0F,
            src1_sreg: (raw[10] >> 4) & 0x0F,
            imm32: imm0,
        };
        let s1 = ScalarAluSlot {
            opcode: raw[11],
            dst_sreg: raw[12],
            src0_sreg: raw[13] & 0x0F,
            src1_sreg: (raw[13] >> 4) & 0x0F,
            imm32: 0,
        };
        let v0 = if raw[18] == 0 && raw[36] != 0 {
            VectorAluSlot::default()
        } else {
            VectorAluSlot {
                opcode: u16::from(raw[18]),
                element_type: raw[19],
                lane_mask: 0xFF,
                dst_vreg: u32::from(raw[20]),
                src0_vreg: u32::from(raw[21]),
                src1_vreg: u32::from(raw[22]),
                src2_vreg: u32::from(raw[23]),
            }
        };
        let v1 = VectorAluSlot {
            opcode: u16::from(raw[24]),
            element_type: raw[25],
            lane_mask: 0xFF,
            dst_vreg: u32::from(raw[26]),
            src0_vreg: u32::from(raw[27]),
            src1_vreg: u32::from(raw[28]),
            src2_vreg: u32::from(raw[29]),
        };
        let m0 = MatrixMxuSlot {
            opcode: raw[30],
            precision_mode: raw[31],
            flags: u16::from(raw[30] != 0),
            acc_vreg: u16::from(raw[32]),
            lhs_vreg: u16::from(raw[33]),
            rhs_vreg: u16::from(raw[34]),
            k_tiles: u16::from(raw[35]),
        };
        let x0 = ExtendedUnarySlot {
            opcode: raw[36],
            perm_mode: if raw[18] == 0 && raw[36] != 0 {
                raw[19]
            } else {
                u8::from(raw[36] != 0)
            },
            dst_vreg: u16::from(raw[20]),
            src_vreg: u16::from(raw[21]),
            imm16: if raw[18] == 0 && raw[36] != 0 {
                u16::from_le_bytes([raw[22], raw[23]])
            } else {
                0
            },
        };
        let d_op = raw[37] & 0x0F;
        let dma_slot = AsyncDmaSlot {
            dma_opcode: d_op,
            src_space: (raw[37] >> 4) & 0x03,
            dst_space: (raw[37] >> 6) & 0x03,
            collective_op: if d_op > 1 { d_op } else { 0 },
            sync_flag_id: u32::from(u16::from_le_bytes([raw[38], raw[39]])),
        };
        Ok(LloBundle {
            generation: TpuGeneration::V4,
            bundle_flags,
            pred_mask,
            stall_cycles,
            scalar_slots: [s0, s1],
            vector_slots: [v0, v1],
            matrix_slots: [
                m0,
                MatrixMxuSlot::default(),
                MatrixMxuSlot::default(),
                MatrixMxuSlot::default(),
            ],
            xlu_slots: [x0, ExtendedUnarySlot::default()],
            dma_slot,
            immediates: [imm0, 0, 0, 0, 0, 0],
        })
    }
}

/// `Viperfish` (`v5e`/`v5p` 52B) and `Ghostfish`/`Ironwood` (`v6e`/`v7x` 64B) VLIW ISA codecs.
///
mod viperfish_ghost_ironwood;
pub use self::viperfish_ghost_ironwood::*;
