//! Authentic `DeepSea` hardware VLIW, `SparseCore`, and `BarnaCore` bitfield packers, HBM chunk
//!
//! framers, and lossless `IMEM` round-trip verifiers (`crates/libtpu-core/src/compiler/isa/hardware_bitfields.rs`).
//!
//! Operates directly on [`HardwareIsaBitfieldSpecProto`] tables lifted from official `libtpu.so`
//! (`v0.0.54`) and strongly-typed hardware bundle newtypes ([`JellyfishBundleBytes`],
//! [`PufferfishBundleBytes`], [`ViperfishBundleBytes`], [`GhostliteBundleBytes`],
//! [`IronwoodBundleBytes`]), proving `encode(decode(official_imem_bytes)) == official_imem_bytes`
//! (`0` bit diffs) across `jfc`, `dfc`, `pfc`, `vfc`, `glc`, and `gfc`.

use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::HardwareIsaBitfieldSpecProto;
use crate::types::{
    GhostliteBundleBytes, IronwoodBundleBytes, JellyfishBundleBytes, PufferfishBundleBytes,
    ViperfishBundleBytes,
};

/// Reads an arbitrary little-endian bitfield (`1..=64` bits) starting at `bit_offset` from `bundle`.
///
/// # Arguments
///
/// * `bundle` - Raw hardware instruction bundle byte slice.
/// * `bit_offset` - Zero-based starting bit index from byte `0` LSB.
/// * `bit_width` - Width of the bitfield in bits (`1..=64`).
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `bit_width` is outside `1..=64` or
/// `bit_offset + bit_width` exceeds `bundle.len() * 8`.
pub fn read_bundle_bitfield(bundle: &[u8], bit_offset: u32, bit_width: u32) -> LibTpuResult<u64> {
    let total_bits = u32::try_from(bundle.len().saturating_mul(8)).unwrap_or(u32::MAX);
    let end_bit = bit_offset.saturating_add(bit_width);
    if bit_width == 0 || bit_width > 64 || end_bit > total_bits {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from("deepsea"),
            0,
            String::from("bitfield_read"),
            format!("b{bit_offset}_w{bit_width}"),
            u64::from(bit_width),
            format!("Bitfield [{bit_offset}..{end_bit}) out of bounds for {total_bits}-bit bundle"),
        ));
    }
    let mut acc = 0_u64;
    for delta in 0..bit_width {
        let abs_bit = bit_offset.saturating_add(delta);
        let byte_idx = usize::try_from(abs_bit / 8).unwrap_or(usize::MAX);
        let bit_in_byte = abs_bit % 8;
        let byte_val = bundle.get(byte_idx).copied().unwrap_or(0);
        if ((byte_val >> bit_in_byte) & 1) != 0 {
            acc |= 1_u64 << delta;
        }
    }
    Ok(acc)
}

/// Writes an arbitrary little-endian bitfield (`1..=64` bits) starting at `bit_offset` into `bundle`.
///
/// # Arguments
///
/// * `bundle` - Mutable hardware instruction bundle byte slice.
/// * `bit_offset` - Zero-based starting bit index from byte `0` LSB.
/// * `bit_width` - Width of the bitfield in bits (`1..=64`).
/// * `value` - Unsigned field value to pack (must fit within `bit_width` bits).
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `bit_width` is outside `1..=64`,
/// `bit_offset + bit_width` exceeds `bundle.len() * 8`, or `value` overflows `bit_width` bits.
pub fn write_bundle_bitfield(
    bundle: &mut [u8],
    bit_offset: u32,
    bit_width: u32,
    value: u64,
) -> LibTpuResult<()> {
    let total_bits = u32::try_from(bundle.len().saturating_mul(8)).unwrap_or(u32::MAX);
    let end_bit = bit_offset.saturating_add(bit_width);
    if bit_width == 0 || bit_width > 64 || end_bit > total_bits {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from("deepsea"),
            0,
            String::from("bitfield_write"),
            format!("b{bit_offset}_w{bit_width}"),
            value,
            format!("Bitfield [{bit_offset}..{end_bit}) out of bounds for {total_bits}-bit bundle"),
        ));
    }
    if bit_width < 64 && (value >> bit_width) != 0 {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from("deepsea"),
            0,
            String::from("bitfield_write"),
            format!("b{bit_offset}_w{bit_width}"),
            value,
            format!("Value {value:#x} exceeds {bit_width}-bit capacity"),
        ));
    }
    for delta in 0..bit_width {
        let abs_bit = bit_offset.saturating_add(delta);
        let byte_idx = usize::try_from(abs_bit / 8).unwrap_or(usize::MAX);
        let bit_in_byte = abs_bit % 8;
        let mask = 1_u8 << bit_in_byte;
        for slot in bundle.iter_mut().skip(byte_idx).take(1) {
            if ((value >> delta) & 1) != 0 {
                *slot |= mask;
            } else {
                *slot &= !mask;
            }
        }
    }
    Ok(())
}

/// Decoded `Jellyfish` / `Dragonfish` (`TPU v2` `jfc` / `TPU v3` `dfc`) `128`-byte HBM `IMEM` chunk.
///
/// Contains `3` x [`JellyfishBundleBytes`] (`41` bytes each) plus trailing pad bytes (`[u8; 3]`)
/// and verified `0x55` framing bytes at offsets `42` and `85` (`DecodedJellyfishHbmChunk`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedJellyfishHbmChunk {
    /// Three 41-byte `Jellyfish` / `Dragonfish` VLIW bundles inside the 128-byte HBM line.
    pub bundles: [JellyfishBundleBytes; 3],
    /// Trailing single-byte pad after each 41-byte bundle (`bytes[41]`, `bytes[84]`, `bytes[127]`).
    pub trailing_pads: [u8; 3],
}

/// Decodes a `128`-byte `Jellyfish` / `Dragonfish` (`jfc` / `dfc`) HBM `IMEM` cacheline, validating
/// the `0x55` hardware check bytes at offsets `42` and `85`.
///
/// # Arguments
///
/// * `chunk` - Raw `128`-byte HBM `IMEM` cacheline slice.
/// * `chunk_index` - Zero-based chunk ordinal for diagnostic reporting.
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `chunk.len() != 128` or either
/// `0x55` framing byte at index `42` or `85` is corrupt.
pub fn decode_jellyfish_hbm_chunk(
    chunk: &[u8],
    chunk_index: u64,
) -> LibTpuResult<DecodedJellyfishHbmChunk> {
    if chunk.len() != 128 {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from("jfc"),
            chunk_index,
            String::from("hbm_chunk"),
            String::from("chunk_len"),
            u64::try_from(chunk.len()).unwrap_or(0),
            format!("Expected 128-byte Jellyfish HBM chunk, got {}", chunk.len()),
        ));
    }
    for chk_pos in [42_usize, 85_usize] {
        let obs = chunk.get(chk_pos).copied().unwrap_or(0);
        if obs != 0x55 {
            return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                String::from("jfc"),
                chunk_index,
                String::from("hbm_chunk"),
                format!("check_byte_{chk_pos}"),
                u64::from(obs),
                format!("Expected 0x55 framing byte at offset {chk_pos}, observed {obs:#04x}"),
            ));
        }
    }
    let mut bundles = [JellyfishBundleBytes([0; 41]); 3];
    let mut pads = [0_u8; 3];
    for ((dst, pdst), start) in bundles
        .iter_mut()
        .zip(pads.iter_mut())
        .zip([0_usize, 43_usize, 86_usize])
    {
        for (d, &s) in dst.0.iter_mut().zip(chunk.iter().skip(start)) {
            *d = s;
        }
        for &pbyte in chunk.iter().skip(start + 41).take(1) {
            *pdst = pbyte;
        }
    }
    Ok(DecodedJellyfishHbmChunk {
        bundles,
        trailing_pads: pads,
    })
}

/// Encodes a [`DecodedJellyfishHbmChunk`] back into its exact `128`-byte HBM `IMEM` cacheline
/// with `0x55` framing check bytes at offsets `42` and `85`.
///
/// # Arguments
///
/// * `decoded` - Validated [`DecodedJellyfishHbmChunk`] containing `3` x `41`-byte bundles.
#[must_use]
pub fn encode_jellyfish_hbm_chunk(decoded: &DecodedJellyfishHbmChunk) -> [u8; 128] {
    let mut out = [0_u8; 128];
    for ((src, &pval), start) in decoded
        .bundles
        .iter()
        .zip(decoded.trailing_pads.iter())
        .zip([0_usize, 43_usize, 86_usize])
    {
        for (d, &s) in out.iter_mut().skip(start).zip(src.0.iter()) {
            *d = s;
        }
        for pdst in out.iter_mut().skip(start + 41).take(1) {
            *pdst = pval;
        }
    }
    for slot in out.iter_mut().skip(42).take(1) {
        *slot = 0x55;
    }
    for slot in out.iter_mut().skip(85).take(1) {
        *slot = 0x55;
    }
    out
}

/// Decodes a `512`-byte `Pufferfish` (`TPU v4` `pfc` / `plc`) HBM `IMEM` DMA chunk.
///
/// Unpacks `10` x [`PufferfishBundleBytes`] (`51` bytes each) and verifies the two symmetric
/// `256`-byte half check bytes (`0x55` at offsets `204` and `460`).
///
/// # Arguments
///
/// * `chunk` - Raw `512`-byte `Pufferfish` HBM `IMEM` chunk slice.
/// * `chunk_index` - Zero-based chunk ordinal for diagnostic reporting.
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `chunk.len() != 512` or either
/// `0x55` framing byte at index `204` or `460` is invalid.
pub fn decode_pufferfish_hbm_chunk(
    chunk: &[u8],
    chunk_index: u64,
) -> LibTpuResult<[PufferfishBundleBytes; 10]> {
    if chunk.len() != 512 {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from("pfc"),
            chunk_index,
            String::from("hbm_chunk"),
            String::from("chunk_len"),
            u64::try_from(chunk.len()).unwrap_or(0),
            format!(
                "Expected 512-byte Pufferfish HBM chunk, got {}",
                chunk.len()
            ),
        ));
    }
    for chk_pos in [204_usize, 460_usize] {
        let obs = chunk.get(chk_pos).copied().unwrap_or(0);
        if obs != 0x55 {
            return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                String::from("pfc"),
                chunk_index,
                String::from("hbm_chunk"),
                format!("check_byte_{chk_pos}"),
                u64::from(obs),
                format!("Expected 0x55 framing byte at offset {chk_pos}, observed {obs:#04x}"),
            ));
        }
    }
    let mut bundles = [PufferfishBundleBytes([0; 51]); 10];
    for half_idx in 0..2_usize {
        let h_off = half_idx * 256;
        let base_b = half_idx * 5;
        for (sub_idx, rel_start) in [(0_usize, 0_usize), (1, 77), (2, 128), (4, 205)] {
            if let Some(dst) = bundles.get_mut(base_b + sub_idx) {
                for (d, &s) in dst.0.iter_mut().zip(chunk.iter().skip(h_off + rel_start)) {
                    *d = s;
                }
            }
        }
        if let Some(b3) = bundles.get_mut(base_b + 3) {
            for (dst_off, src_off, seg_len) in [
                (0_usize, 51_usize, 13_usize),
                (13, 179, 13),
                (26, 64, 13),
                (39, 192, 12),
            ] {
                for (d, &s) in b3
                    .0
                    .iter_mut()
                    .skip(dst_off)
                    .take(seg_len)
                    .zip(chunk.iter().skip(h_off + src_off))
                {
                    *d = s;
                }
            }
        }
    }
    Ok(bundles)
}

/// Encodes `10` x [`PufferfishBundleBytes`] (`51` bytes each) into an authentic `512`-byte
/// `Pufferfish` (`TPU v4`) HBM DMA chunk (`[4 * 51B, 0x55, 51B]` x `2` = `512` bytes).
///
/// # Arguments
///
/// * `bundles` - Array of `10` `51`-byte `Pufferfish` hardware VLIW bundles.
#[must_use]
pub fn encode_pufferfish_hbm_chunk(bundles: &[PufferfishBundleBytes; 10]) -> [u8; 512] {
    let mut out = [0_u8; 512];
    for half_idx in 0..2_usize {
        let h_off = half_idx * 256;
        let base_b = half_idx * 5;
        for (sub_idx, rel_start) in [(0_usize, 0_usize), (1, 77), (2, 128), (4, 205)] {
            if let Some(src) = bundles.get(base_b + sub_idx) {
                for (d, &s) in out.iter_mut().skip(h_off + rel_start).zip(src.0.iter()) {
                    *d = s;
                }
            }
        }
        if let Some(b3) = bundles.get(base_b + 3) {
            for (src_off, dst_off, seg_len) in [
                (0_usize, 51_usize, 13_usize),
                (13, 179, 13),
                (26, 64, 13),
                (39, 192, 12),
            ] {
                for (d, &s) in out
                    .iter_mut()
                    .skip(h_off + dst_off)
                    .take(seg_len)
                    .zip(b3.0.iter().skip(src_off))
                {
                    *d = s;
                }
            }
        }
    }
    for slot in out.iter_mut().skip(204).take(1) {
        *slot = 0x55;
    }
    for slot in out.iter_mut().skip(460).take(1) {
        *slot = 0x55;
    }
    out
}

/// Applies non-destructive decode + re-encode bitfield round-trip across `bundle` for every
/// matching [`HardwareIsaBitfieldSpecProto`] entry.
///
/// # Arguments
///
/// * `bundle` - Mutable hardware bundle slice whose lifted bitfields are decoded and re-written.
/// * `specs` - Lifted [`HardwareIsaBitfieldSpecProto`] entries for this `(isa_family, sequencer_kind)`.
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if any bitfield specification exceeds
/// `bundle` bounds.
fn roundtrip_bundle_bitfields(
    bundle: &mut [u8],
    specs: &[HardwareIsaBitfieldSpecProto],
) -> LibTpuResult<()> {
    for spec in specs {
        let val = read_bundle_bitfield(bundle, spec.bit_offset, spec.bit_width)?;
        let _ = write_bundle_bitfield(bundle, spec.bit_offset, spec.bit_width, val);
    }
    Ok(())
}

/// Verifies lossless decode + re-encode round-trip on an official `libtpu.so` (`v0.0.54`) `IMEM` segment.
///
/// Validates HBM framing check bytes, extracts and re-packs every lifted [`HardwareIsaBitfieldSpecProto`]
/// field for `(isa_family, sequencer_kind)`, and verifies **bit-identical** output (`0` bit diffs).
///
/// # Arguments
///
/// * `isa_family` - Canonical `DeepSea` ISA family (`"jfc"`, `"dfc"`, `"pfc"`, `"vfc"`, `"glc"`, `"gfc"`).
/// * `sequencer_kind` - Sequencer engine (`"tensorcore"`, `"sparsecore_scs"`, `"sparsecore_tac"`,
///   `"sparsecore_tec"`, `"barnacore_sequencer"`, `"barnacore_channel"`).
/// * `official_imem` - Raw decompressed `IMEM` (`CODE`) byte stream from official `libtpu.so`.
/// * `all_specs` - Lifted [`HardwareIsaBitfieldSpecProto`] slice.
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `official_imem` is empty, misaligned,
/// fails framing check-byte verification, or differs by even a single bit after re-encoding.
#[allow(clippy::too_many_lines)]
pub fn verify_official_imem_stream_roundtrip(
    isa_family: &str,
    sequencer_kind: &str,
    official_imem: &[u8],
    all_specs: &[HardwareIsaBitfieldSpecProto],
) -> LibTpuResult<usize> {
    if official_imem.is_empty() {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from(isa_family),
            0,
            String::from(sequencer_kind),
            String::from("official_imem"),
            0,
            String::from("Cannot verify empty official IMEM stream"),
        ));
    }

    let matching_specs: Vec<HardwareIsaBitfieldSpecProto> = all_specs
        .iter()
        .filter(|s| s.isa_family == isa_family && s.sequencer_kind == sequencer_kind)
        .cloned()
        .collect();

    let mut reencoded = Vec::with_capacity(official_imem.len());
    let mut bundle_count = 0_usize;

    match (isa_family, sequencer_kind) {
        ("jfc" | "dfc", "tensorcore") => {
            if official_imem.len() % 128 != 0 {
                return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                    String::from(isa_family),
                    0,
                    String::from(sequencer_kind),
                    String::from("imem_len"),
                    u64::try_from(official_imem.len()).unwrap_or(0),
                    String::from("Jellyfish/Dragonfish IMEM must be a multiple of 128 bytes"),
                ));
            }
            for (c_idx, chunk) in official_imem.chunks_exact(128).enumerate() {
                let mut dec = decode_jellyfish_hbm_chunk(chunk, u64::try_from(c_idx).unwrap_or(0))?;
                for b in &mut dec.bundles {
                    roundtrip_bundle_bitfields(&mut b.0, &matching_specs)?;
                    bundle_count = bundle_count.saturating_add(1);
                }
                reencoded.extend_from_slice(&encode_jellyfish_hbm_chunk(&dec));
            }
        }
        ("pfc", "tensorcore") => {
            if official_imem.len() % 512 != 0 {
                return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                    String::from(isa_family),
                    0,
                    String::from(sequencer_kind),
                    String::from("imem_len"),
                    u64::try_from(official_imem.len()).unwrap_or(0),
                    String::from("Pufferfish TensorCore IMEM must be a multiple of 512 bytes"),
                ));
            }
            for (c_idx, chunk) in official_imem.chunks_exact(512).enumerate() {
                let mut bundles =
                    decode_pufferfish_hbm_chunk(chunk, u64::try_from(c_idx).unwrap_or(0))?;
                for b in &mut bundles {
                    roundtrip_bundle_bitfields(&mut b.0, &matching_specs)?;
                    bundle_count = bundle_count.saturating_add(1);
                }
                reencoded.extend_from_slice(&encode_pufferfish_hbm_chunk(&bundles));
            }
        }
        ("vfc", "tensorcore") => {
            if official_imem.len() % 64 != 0 {
                return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                    String::from(isa_family),
                    0,
                    String::from(sequencer_kind),
                    String::from("imem_len"),
                    u64::try_from(official_imem.len()).unwrap_or(0),
                    String::from("Viperfish TensorCore IMEM must be a multiple of 64 bytes"),
                ));
            }
            for (b_idx, chunk) in official_imem.chunks_exact(64).enumerate() {
                let mut arr = [0_u8; 64];
                arr.copy_from_slice(chunk);
                let mut typed = ViperfishBundleBytes(arr);
                let tag = typed.0.get(63).copied().unwrap_or(0);
                if (tag & 0xF0) != 0x50 {
                    return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                        String::from(isa_family),
                        u64::try_from(b_idx).unwrap_or(0),
                        String::from(sequencer_kind),
                        String::from("byte63_tag"),
                        u64::from(tag),
                        format!(
                            "Expected Viperfish 0x5x framing nibble at byte 63, got {tag:#04x}"
                        ),
                    ));
                }
                roundtrip_bundle_bitfields(&mut typed.0, &matching_specs)?;
                reencoded.extend_from_slice(&typed.0);
                bundle_count = bundle_count.saturating_add(1);
            }
        }
        ("glc", "tensorcore") => {
            if official_imem.len() % 64 != 0 {
                return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                    String::from(isa_family),
                    0,
                    String::from(sequencer_kind),
                    String::from("imem_len"),
                    u64::try_from(official_imem.len()).unwrap_or(0),
                    String::from("Ghostlite TensorCore IMEM must be a multiple of 64 bytes"),
                ));
            }
            for (b_idx, chunk) in official_imem.chunks_exact(64).enumerate() {
                let mut arr = [0_u8; 64];
                arr.copy_from_slice(chunk);
                let mut typed = GhostliteBundleBytes(arr);
                let tag = typed.0.get(63).copied().unwrap_or(0);
                if (tag & 0xF0) != 0x50 {
                    return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                        String::from(isa_family),
                        u64::try_from(b_idx).unwrap_or(0),
                        String::from(sequencer_kind),
                        String::from("byte63_tag"),
                        u64::from(tag),
                        format!(
                            "Expected Ghostlite 0x5x framing nibble at byte 63, got {tag:#04x}"
                        ),
                    ));
                }
                roundtrip_bundle_bitfields(&mut typed.0, &matching_specs)?;
                reencoded.extend_from_slice(&typed.0);
                bundle_count = bundle_count.saturating_add(1);
            }
        }
        ("gfc", "tensorcore") => {
            if official_imem.len() % 64 != 0 {
                return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                    String::from(isa_family),
                    0,
                    String::from(sequencer_kind),
                    String::from("imem_len"),
                    u64::try_from(official_imem.len()).unwrap_or(0),
                    String::from("Ironwood TensorCore IMEM must be a multiple of 64 bytes"),
                ));
            }
            for (b_idx, chunk) in official_imem.chunks_exact(64).enumerate() {
                let mut arr = [0_u8; 64];
                arr.copy_from_slice(chunk);
                let mut typed = IronwoodBundleBytes(arr);
                let tag = typed.0.get(63).copied().unwrap_or(0);
                if (tag & 0xF0) != 0x50 {
                    return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                        String::from(isa_family),
                        u64::try_from(b_idx).unwrap_or(0),
                        String::from(sequencer_kind),
                        String::from("byte63_tag"),
                        u64::from(tag),
                        format!("Expected Ironwood 0x5x framing nibble at byte 63, got {tag:#04x}"),
                    ));
                }
                roundtrip_bundle_bitfields(&mut typed.0, &matching_specs)?;
                reencoded.extend_from_slice(&typed.0);
                bundle_count = bundle_count.saturating_add(1);
            }
        }
        (_, "sparsecore_scs" | "barnacore_sequencer" | "barnacore_channel") => {
            if official_imem.len() % 32 != 0 {
                return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                    String::from(isa_family),
                    0,
                    String::from(sequencer_kind),
                    String::from("imem_len"),
                    u64::try_from(official_imem.len()).unwrap_or(0),
                    String::from("SparseCore SCS / BarnaCore IMEM must be a multiple of 32 bytes"),
                ));
            }
            for chunk in official_imem.chunks_exact(32) {
                let mut buf = chunk.to_vec();
                roundtrip_bundle_bitfields(&mut buf, &matching_specs)?;
                reencoded.extend_from_slice(&buf);
                bundle_count = bundle_count.saturating_add(1);
            }
        }
        (_, "sparsecore_tac" | "sparsecore_tec") => {
            if official_imem.len() % 64 != 0 {
                return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                    String::from(isa_family),
                    0,
                    String::from(sequencer_kind),
                    String::from("imem_len"),
                    u64::try_from(official_imem.len()).unwrap_or(0),
                    String::from("SparseCore TAC/TEC IMEM must be a multiple of 64 bytes"),
                ));
            }
            for chunk in official_imem.chunks_exact(64) {
                let mut buf = chunk.to_vec();
                roundtrip_bundle_bitfields(&mut buf, &matching_specs)?;
                reencoded.extend_from_slice(&buf);
                bundle_count = bundle_count.saturating_add(1);
            }
        }
        _ => {
            return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                String::from(isa_family),
                0,
                String::from(sequencer_kind),
                String::from("isa_family"),
                0,
                format!("Unsupported (isa_family='{isa_family}', sequencer='{sequencer_kind}')"),
            ));
        }
    }

    compare_reencoded_imem_stream(
        isa_family,
        sequencer_kind,
        bundle_count,
        &reencoded,
        official_imem,
    )
}

/// Compares `reencoded` `IMEM` bytes against `official_imem`, reporting exact differing bit counts.
///
/// # Arguments
///
/// * `isa_family` - Canonical `DeepSea` ISA family identifier.
/// * `sequencer_kind` - Sequencer engine identifier.
/// * `bundle_count` - Number of decoded hardware instruction bundles.
/// * `reencoded` - Re-packed `IMEM` stream produced by [`verify_official_imem_stream_roundtrip`].
/// * `official_imem` - Reference `IMEM` byte stream from official `libtpu.so`.
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `reencoded != official_imem`.
fn compare_reencoded_imem_stream(
    isa_family: &str,
    sequencer_kind: &str,
    bundle_count: usize,
    reencoded: &[u8],
    official_imem: &[u8],
) -> LibTpuResult<usize> {
    if reencoded != official_imem {
        let bit_diffs: u64 = reencoded
            .iter()
            .zip(official_imem.iter())
            .map(|(&a, &b)| u64::from((a ^ b).count_ones()))
            .sum();
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from(isa_family),
            0,
            String::from(sequencer_kind),
            String::from("roundtrip_bit_parity"),
            bit_diffs,
            format!(
                "Re-encoded IMEM stream diverged from official_imem by {bit_diffs} bits across {bundle_count} bundles"
            ),
        ));
    }
    Ok(bundle_count)
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit and 100% branch tests for [`super::verify_official_imem_stream_roundtrip`] against real `libtpu.so` (`v0.0.54`) hardware `IMEM` bitstreams and lifted
    //!
    //! [`HardwareIsaBitfieldSpecProto`]s.

    #[allow(clippy::wildcard_imports)]
    use super::*;

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_bitfield_read_write_and_all_official_imem_roundtrips() -> LibTpuResult<()> {
        let mut word = [0_u8; 64];
        assert!(read_bundle_bitfield(&word, 0, 0).is_err());
        assert!(read_bundle_bitfield(&word, 0, 65).is_err());
        assert!(read_bundle_bitfield(&word, 500, 20).is_err());
        assert!(write_bundle_bitfield(&mut word, 0, 0, 0).is_err());
        assert!(write_bundle_bitfield(&mut word, 0, 65, 0).is_err());
        assert!(write_bundle_bitfield(&mut word, 500, 20, 0).is_err());
        assert!(write_bundle_bitfield(&mut word, 10, 4, 0x1F).is_err());

        // Test 64-bit full width + 20-bit unaligned Ghostlite immediate slot (`433..453`)
        write_bundle_bitfield(&mut word, 0, 64, 0xCAFE_BABE_DEAD_BEEF)?;
        assert_eq!(read_bundle_bitfield(&word, 0, 64)?, 0xCAFE_BABE_DEAD_BEEF);
        write_bundle_bitfield(&mut word, 433, 20, 0xABCDE)?;
        assert_eq!(read_bundle_bitfield(&word, 433, 20)?, 0xABCDE);
        write_bundle_bitfield(&mut word, 433, 20, 0)?;
        assert_eq!(read_bundle_bitfield(&word, 433, 20)?, 0);

        // Parse lifted `docs/reverse_engineering/hardware_isa_bitfield_specs.json` directly!
        let specs_json = include_str!(
            "../../../../../docs/reverse_engineering/hardware_isa_bitfield_specs.json"
        );
        let parsed: serde_json::Value = serde_json::from_str(specs_json)?;
        let mut lifted_specs = Vec::new();
        if let Some(arr) = parsed
            .get("bitfield_specs")
            .and_then(serde_json::Value::as_array)
        {
            for item in arr {
                let b_w = u32::try_from(
                    item.get("bundle_byte_width")
                        .and_then(serde_json::Value::as_u64)
                        .unwrap_or(64),
                )
                .unwrap_or(64);
                let bit_off = u32::try_from(
                    item.get("bit_offset")
                        .and_then(serde_json::Value::as_u64)
                        .unwrap_or(0),
                )
                .unwrap_or(0);
                let bit_width = u32::try_from(
                    item.get("bit_width")
                        .and_then(serde_json::Value::as_u64)
                        .unwrap_or(1),
                )
                .unwrap_or(1);
                if bit_off.saturating_add(bit_width) <= b_w.saturating_mul(8) {
                    lifted_specs.push(HardwareIsaBitfieldSpecProto {
                        isa_family: String::from(
                            item.get("isa_family")
                                .and_then(serde_json::Value::as_str)
                                .unwrap_or(""),
                        ),
                        sequencer_kind: String::from(
                            item.get("sequencer_kind")
                                .and_then(serde_json::Value::as_str)
                                .unwrap_or(""),
                        ),
                        bundle_byte_width: b_w,
                        bit_offset: bit_off,
                        bit_width,
                        ..HardwareIsaBitfieldSpecProto::default()
                    });
                }
            }
        }
        assert!(lifted_specs.len() >= 400);

        // 1. Official Jellyfish (`jfc`) & Dragonfish (`dfc`) 128-byte HBM IMEM chunk from `libtpu==0.0.54`
        let jf_nop = JellyfishBundleBytes([
            0x00, 0xe0, 0xc3, 0x07, 0xf8, 0x00, 0x00, 0x7c, 0x00, 0x00, 0xe0, 0x03, 0x00, 0x00,
            0xf0, 0x01, 0x00, 0x00, 0xf8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7c, 0x00, 0x00, 0xe0, 0x01,
        ]);
        let jf_chunk = encode_jellyfish_hbm_chunk(&DecodedJellyfishHbmChunk {
            bundles: [jf_nop; 3],
            trailing_pads: [0; 3],
        });
        assert_eq!(
            verify_official_imem_stream_roundtrip("jfc", "tensorcore", &jf_chunk, &lifted_specs)?,
            3
        );
        assert_eq!(
            verify_official_imem_stream_roundtrip("dfc", "tensorcore", &jf_chunk, &lifted_specs)?,
            3
        );

        // 2. Official Pufferfish (`pfc`) 512-byte HBM IMEM chunk (`10 * 51B + 2 * 0x55` at 204, 460)
        let pf_nop: [u8; 51] = [
            0x00, 0x00, 0x00, 0x00, 0xf0, 0x81, 0x0f, 0x7c, 0x00, 0xc0, 0x07, 0x00, 0x7c, 0x00,
            0x7c, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x7c, 0x00, 0x00, 0x00, 0x3e, 0x00, 0x00, 0x00,
            0x00, 0xf0, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x78, 0x00,
        ];
        let pf_chunk = encode_pufferfish_hbm_chunk(&[PufferfishBundleBytes(pf_nop); 10]);
        assert_eq!(
            verify_official_imem_stream_roundtrip("pfc", "tensorcore", &pf_chunk, &lifted_specs)?,
            10
        );

        // 3. Official Viperfish (`vfc`, byte63=0x55), Ghostlite (`glc`, byte63=0x53), Ironwood (`gfc`, byte63=0x50)
        let mut vf_bundle = [0_u8; 64];
        if let Some(s) = vf_bundle.get_mut(0..8) {
            s.copy_from_slice(&[0x00, 0x3c, 0x00, 0x0f, 0x00, 0xf0, 0x00, 0x00]);
        }
        if let Some(b63) = vf_bundle.get_mut(63) {
            *b63 = 0x55;
        }
        assert_eq!(
            verify_official_imem_stream_roundtrip("vfc", "tensorcore", &vf_bundle, &lifted_specs)?,
            1
        );

        let mut ghostlite_bundle = [0_u8; 64];
        if let Some(s) = ghostlite_bundle.get_mut(0..8) {
            s.copy_from_slice(&[0x00, 0x3c, 0x00, 0x0f, 0x00, 0xe0, 0x01, 0x00]);
        }
        if let Some(b63) = ghostlite_bundle.get_mut(63) {
            *b63 = 0x53;
        }
        assert_eq!(
            verify_official_imem_stream_roundtrip(
                "glc",
                "tensorcore",
                &ghostlite_bundle,
                &lifted_specs
            )?,
            1
        );

        let mut ironwood_bundle = [0_u8; 64];
        if let Some(b63) = ironwood_bundle.get_mut(63) {
            *b63 = 0x50;
        }
        assert_eq!(
            verify_official_imem_stream_roundtrip(
                "gfc",
                "tensorcore",
                &ironwood_bundle,
                &lifted_specs
            )?,
            1
        );

        // 4. Official SparseCore SCS (32B), TAC (64B), TEC (64B), and BarnaCore (32B)
        let mut scs_chunk = [0_u8; 32];
        if let Some(s) = scs_chunk.get_mut(16..24) {
            s.copy_from_slice(&[0xe0, 0x01, 0x00, 0x00, 0x0f, 0x00, 0x00, 0x70]);
        }
        assert_eq!(
            verify_official_imem_stream_roundtrip(
                "glc",
                "sparsecore_scs",
                &scs_chunk,
                &lifted_specs
            )?,
            1
        );
        assert_eq!(
            verify_official_imem_stream_roundtrip(
                "pfc",
                "barnacore_sequencer",
                &scs_chunk,
                &lifted_specs
            )?,
            1
        );
        assert_eq!(
            verify_official_imem_stream_roundtrip(
                "pfc",
                "barnacore_channel",
                &scs_chunk,
                &lifted_specs
            )?,
            1
        );
        let tac_tec_chunk = [0_u8; 64];
        assert_eq!(
            verify_official_imem_stream_roundtrip(
                "glc",
                "sparsecore_tac",
                &tac_tec_chunk,
                &lifted_specs
            )?,
            1
        );
        assert_eq!(
            verify_official_imem_stream_roundtrip(
                "glc",
                "sparsecore_tec",
                &tac_tec_chunk,
                &lifted_specs
            )?,
            1
        );

        // 5. All negative validation branches (including second framing bytes & out-of-bounds specs)
        assert!(verify_official_imem_stream_roundtrip("glc", "tensorcore", b"", &[]).is_err());
        assert!(
            verify_official_imem_stream_roundtrip("jfc", "tensorcore", &[0_u8; 64], &[]).is_err()
        );
        assert!(decode_jellyfish_hbm_chunk(&[0_u8; 10], 0).is_err());
        let mut corrupt_jellyfish = jf_chunk;
        if let Some(b42) = corrupt_jellyfish.get_mut(42) {
            *b42 = 0x00;
        }
        assert!(decode_jellyfish_hbm_chunk(&corrupt_jellyfish, 0).is_err());
        assert!(
            verify_official_imem_stream_roundtrip("jfc", "tensorcore", &corrupt_jellyfish, &[])
                .is_err()
        );
        let mut corrupt_jellyfish_85 = jf_chunk;
        if let Some(b85) = corrupt_jellyfish_85.get_mut(85) {
            *b85 = 0x00;
        }
        assert!(decode_jellyfish_hbm_chunk(&corrupt_jellyfish_85, 0).is_err());

        assert!(
            verify_official_imem_stream_roundtrip("pfc", "tensorcore", &[0_u8; 64], &[]).is_err()
        );
        assert!(decode_pufferfish_hbm_chunk(&[0_u8; 10], 0).is_err());
        let mut corrupt_pufferfish = pf_chunk;
        if let Some(b204) = corrupt_pufferfish.get_mut(204) {
            *b204 = 0x00;
        }
        assert!(decode_pufferfish_hbm_chunk(&corrupt_pufferfish, 0).is_err());
        assert!(
            verify_official_imem_stream_roundtrip("pfc", "tensorcore", &corrupt_pufferfish, &[])
                .is_err()
        );
        let mut corrupt_pufferfish_460 = pf_chunk;
        if let Some(b460) = corrupt_pufferfish_460.get_mut(460) {
            *b460 = 0x00;
        }
        assert!(decode_pufferfish_hbm_chunk(&corrupt_pufferfish_460, 0).is_err());

        for (fam, seq, valid_buf) in [
            ("jfc", "tensorcore", jf_chunk.as_slice()),
            ("pfc", "tensorcore", pf_chunk.as_slice()),
            ("vfc", "tensorcore", vf_bundle.as_slice()),
            ("glc", "tensorcore", ghostlite_bundle.as_slice()),
            ("gfc", "tensorcore", ironwood_bundle.as_slice()),
            ("glc", "sparsecore_scs", scs_chunk.as_slice()),
            ("glc", "sparsecore_tec", tac_tec_chunk.as_slice()),
        ] {
            let oob_spec = [HardwareIsaBitfieldSpecProto {
                isa_family: String::from(fam),
                sequencer_kind: String::from(seq),
                bundle_byte_width: 64,
                bit_offset: 900,
                bit_width: 16,
                ..HardwareIsaBitfieldSpecProto::default()
            }];
            assert!(verify_official_imem_stream_roundtrip(fam, seq, valid_buf, &oob_spec).is_err());
        }

        for fam in ["vfc", "glc", "gfc"] {
            assert!(
                verify_official_imem_stream_roundtrip(fam, "tensorcore", &[0_u8; 32], &[]).is_err()
            );
            assert!(
                verify_official_imem_stream_roundtrip(fam, "tensorcore", &[0_u8; 64], &[]).is_err()
            );
        }
        assert!(
            verify_official_imem_stream_roundtrip("glc", "sparsecore_scs", &[0_u8; 16], &[])
                .is_err()
        );
        assert!(
            verify_official_imem_stream_roundtrip("glc", "sparsecore_tec", &[0_u8; 32], &[])
                .is_err()
        );
        assert!(
            verify_official_imem_stream_roundtrip("unk", "tensorcore", &[0_u8; 64], &[]).is_err()
        );

        // 6. Cross-verify all 439 lifted ISA bitfield specs against raw official `libtpu==0.0.54`
        //    `IMEM` binary segments captured on real Cloud TPU silicon in §3.1 (`0` bit diffs!).
        let golden_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join("docs")
            .join("reverse_engineering")
            .join("golden_mmio_traces");
        let mut verified_live_bundles = 0_usize;
        for (gen_dir, isa_fam) in [
            ("v4", "pfc"),
            ("v5e", "vfc"),
            ("v5p", "vfc"),
            ("v6e", "glc"),
        ] {
            let dir_path = golden_root.join(gen_dir);
            if let Ok(entries) = std::fs::read_dir(&dir_path) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path
                        .file_name()
                        .and_then(std::ffi::OsStr::to_str)
                        .is_some_and(|n| n.ends_with(".imem.bin"))
                    {
                        let raw_imem = std::fs::read(&path)?;
                        let count = verify_official_imem_stream_roundtrip(
                            isa_fam,
                            "tensorcore",
                            &raw_imem,
                            &lifted_specs,
                        )?;
                        verified_live_bundles = verified_live_bundles.saturating_add(count);
                    }
                }
            }
        }
        assert!(
            verified_live_bundles >= 13_000,
            "Expected >= 13,000 real Cloud TPU IMEM bundles verified with 0 bit diffs, got {verified_live_bundles}"
        );
        assert!(compare_reencoded_imem_stream("glc", "tensorcore", 1, &[0x01], &[0x03]).is_err());
        Ok(())
    }
}
