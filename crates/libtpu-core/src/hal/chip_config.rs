//! Authentic `TpuChipConfigProto` and 8-generation `DeepSea` GCSR layout loader.
//!
//! Decodes all `30` `*_chip_configs_*.binarypb` descriptors, all `8` `*_chip_parts.binarypb`
//! descriptors, and `current_tpu_runtime_abi.binarypb` (`base_abi_version == 168`) carved from
//! official `libtpu.so` (`v0.0.55`) `filewrapper_toc` directly into generated `prost` structs
//! (`1:1` `.proto` sync), and maps every physical BAR0/BAR2 GCSR base address across `jxc`
//! (`v2`/`v3`), `pxc` (`v4`/`v4lite`), `vxc` (`v5e`/`v5p`), `glc` (`v6e`), and `gfc` (`v7x`) into
//! strongly-typed [`GenerationGcsrLayout`] tables.
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::iommu::BuddySlabHbmAllocator;
use crate::proto::{
    DeepseaHbmHashProto, ProtoSchemaMessage, TpuChipConfigProto, TpuChipPartsProto,
    TpuCoreProgramProto, TpuMemoryReservationTypeProto, TpuRuntimeAbiProto,
};
use crate::types::{
    Bar0MmioOffset, Bar2MmioOffset, ByteSize, CompletionSyncFlagWordOffset, GcsrPhysicalAddr,
    PhysicalHbmAddr, ReservedHbmWordOffset, TpuGeneration,
};

/// Canonical runtime ABI version enforced by `libtpu==0.0.55` (`current_tpu_runtime_abi.binarypb`).
pub const OFFICIAL_TPU_RUNTIME_BASE_ABI_VERSION: i64 = 168;

/// Brotli-compressed archive containing `current_tpu_runtime_abi.binarypb`, all `30`
/// `*_chip_configs_*.binarypb` descriptors, and all `8` `*_chip_parts.binarypb` descriptors.
const EMBEDDED_CHIP_CONFIGS_PACK_BROTLI: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/chip_configs_pack.bin.br"));

/// Decoded static `(archive_name, raw_binarypb_bytes)` entry.
pub type ChipArchiveEntry = (&'static str, &'static [u8]);

/// Lazily unpacked `chip_configs_pack.bin.br` contents.
struct UnpackedChipArchives {
    /// Raw `current_tpu_runtime_abi.binarypb` wire bytes.
    runtime_abi_pb: &'static [u8],
    /// Ordered `30` `*_chip_configs_*.binarypb` entries.
    chip_configs: Vec<ChipArchiveEntry>,
    /// Ordered `8` `*_chip_parts.binarypb` entries.
    chip_parts: Vec<ChipArchiveEntry>,
    /// Ordered `15` canonical `continuation_bootloader_program_*.binarypb` entries.
    continuation_bootloaders: Vec<ChipArchiveEntry>,
    /// Ordered `4` `continuation_envelope_{pfc,vlc,vfc,glc}.bin` entries.
    continuation_envelopes: Vec<ChipArchiveEntry>,
}

/// Decompresses and unpacks [`EMBEDDED_CHIP_CONFIGS_PACK_BROTLI`] once on first access.
fn unpacked_chip_archives() -> &'static UnpackedChipArchives {
    static UNPACKED: std::sync::OnceLock<UnpackedChipArchives> = std::sync::OnceLock::new();
    UNPACKED.get_or_init(|| {
        let mut raw = Vec::new();
        let mut dec = brotli::Decompressor::new(EMBEDDED_CHIP_CONFIGS_PACK_BROTLI, 4096);
        let _ = std::io::Read::read_to_end(&mut dec, &mut raw);
        let leaked_raw: &'static [u8] = Box::leak(raw.into_boxed_slice());
        let read_u32 = |cur: &mut usize| -> usize {
            let v = leaked_raw
                .get(*cur..*cur + 4)
                .and_then(|s| <[u8; 4]>::try_from(s).ok())
                .map_or(0, u32::from_le_bytes) as usize;
            *cur += 4;
            v
        };
        let read_u16 = |cur: &mut usize| -> usize {
            let v = leaked_raw
                .get(*cur..*cur + 2)
                .and_then(|s| <[u8; 2]>::try_from(s).ok())
                .map_or(0, u16::from_le_bytes) as usize;
            *cur += 2;
            v
        };
        let read_section = |cur: &mut usize| -> Vec<ChipArchiveEntry> {
            let count = read_u32(cur);
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                let nlen = read_u16(cur);
                let nbytes = leaked_raw.get(*cur..*cur + nlen).unwrap_or(&[]);
                *cur += nlen;
                let plen = read_u32(cur);
                let pbytes = leaked_raw.get(*cur..*cur + plen).unwrap_or(&[]);
                *cur += plen;
                let name_str: &'static str = Box::leak(
                    String::from_utf8_lossy(nbytes)
                        .into_owned()
                        .into_boxed_str(),
                );
                out.push((name_str, pbytes));
            }
            out
        };
        let mut cur = 0_usize;
        let abi_len = read_u32(&mut cur);
        let runtime_abi_pb = leaked_raw.get(cur..cur + abi_len).unwrap_or(&[]);
        cur += abi_len;
        let chip_configs = read_section(&mut cur);
        let chip_parts = read_section(&mut cur);
        let continuation_bootloaders = if cur < leaked_raw.len() {
            read_section(&mut cur)
        } else {
            Vec::new()
        };
        let continuation_envelopes = if cur < leaked_raw.len() {
            read_section(&mut cur)
        } else {
            Vec::new()
        };
        UnpackedChipArchives {
            runtime_abi_pb,
            chip_configs,
            chip_parts,
            continuation_bootloaders,
            continuation_envelopes,
        }
    })
}

/// Returns the `(archive_name, raw_binarypb_bytes)` slice for all `30` `*_chip_configs_*.binarypb`
/// descriptors embedded in `libtpu.so` (`v0.0.54`) `filewrapper_toc`.
#[must_use]
pub fn embedded_chip_config_archives() -> &'static [ChipArchiveEntry] {
    &unpacked_chip_archives().chip_configs
}

/// Returns the `(archive_name, raw_binarypb_bytes)` slice for all `8` `*_chip_parts.binarypb`
/// descriptors embedded in `libtpu.so` (`v0.0.54`) `filewrapper_toc`.
#[must_use]
pub fn embedded_chip_parts_archives() -> &'static [ChipArchiveEntry] {
    &unpacked_chip_archives().chip_parts
}

/// Returns the `(archive_name, raw_binarypb_bytes)` slice for all `15` canonical
/// `continuation_bootloader_program_*.binarypb` descriptors packed in `chip_configs_pack.bin.br`.
#[must_use]
pub fn embedded_continuation_bootloader_archives() -> &'static [ChipArchiveEntry] {
    &unpacked_chip_archives().continuation_bootloaders
}

/// Returns the `(archive_name, raw_cenv_bytes)` slice for all `4` embedded
/// `continuation_envelope_{pfc,vlc,vfc,glc}.bin` templates packed in `chip_configs_pack.bin.br`.
#[must_use]
pub fn embedded_continuation_envelope_archives() -> &'static [ChipArchiveEntry] {
    &unpacked_chip_archives().continuation_envelopes
}

/// Unpacked hardware continuation prologue, epilogue, and NOP bundle template (`CENV`) for one `DeepSea` target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContinuationEnvelopeTemplate {
    /// Byte width of one hardware bundle (`51` on `pfc`, `64` on `vlc`/`vfc`/`glc`/`gfc`).
    pub bundle_bytes: usize,
    /// Number of bundles in `prologue_bytes`.
    pub prologue_bundle_count: usize,
    /// Number of bundles in `epilogue_bytes`.
    pub epilogue_bundle_count: usize,
    /// Authentic hardware NOP bundle (`PREDICATION_NEVER` on all functional-unit slots).
    pub nop_bundle: &'static [u8],
    /// Contiguous prologue bundle bytes (`prologue_bundle_count * bundle_bytes`).
    pub prologue_bytes: &'static [u8],
    /// Contiguous epilogue bundle bytes (`epilogue_bundle_count * bundle_bytes`).
    pub epilogue_bytes: &'static [u8],
}

/// Loads and validates the embedded [`ContinuationEnvelopeTemplate`] for `generation`.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if no envelope exists for `generation` or the header is malformed.
pub fn load_continuation_envelope_for_generation(
    generation: TpuGeneration,
) -> LibTpuResult<ContinuationEnvelopeTemplate> {
    let archive_name = match generation {
        TpuGeneration::V4 | TpuGeneration::V4Lite => "continuation_envelope_pfc.bin",
        TpuGeneration::V5e => "continuation_envelope_vlc.bin",
        TpuGeneration::V5p => "continuation_envelope_vfc.bin",
        TpuGeneration::V6e | TpuGeneration::V7x => "continuation_envelope_glc.bin",
        TpuGeneration::V2 | TpuGeneration::V3 => {
            return Err(LibTpuError::InvalidArgument {
                parameter: "generation",
                reason: format!("No physical ContinuationQueue envelope for legacy {generation}"),
            });
        }
    };
    let &(_, raw) = embedded_continuation_envelope_archives()
        .iter()
        .find(|&&(n, _)| n == archive_name)
        .ok_or_else(|| LibTpuError::InvalidArgument {
            parameter: "generation",
            reason: format!("Missing embedded continuation envelope '{archive_name}'"),
        })?;
    let read_u32 = |off: usize| -> u32 {
        raw.get(off..off + 4)
            .and_then(|s| <[u8; 4]>::try_from(s).ok())
            .map_or(0, u32::from_le_bytes)
    };
    let magic = read_u32(0);
    let bsz = raw
        .get(4..6)
        .and_then(|s| <[u8; 2]>::try_from(s).ok())
        .map_or(0, u16::from_le_bytes) as usize;
    let pro_cnt = read_u32(8) as usize;
    let ep_cnt = read_u32(12) as usize;
    let expected_len = 16_usize
        .saturating_add(bsz)
        .saturating_add(pro_cnt.saturating_mul(bsz))
        .saturating_add(ep_cnt.saturating_mul(bsz));
    if magic != 0x564E_4543 || bsz == 0 || raw.len() != expected_len {
        return Err(LibTpuError::InvalidArgument {
            parameter: "continuation_envelope",
            reason: format!(
                "Corrupt CENV header in '{archive_name}' (magic={magic:#010x}, bsz={bsz}, len={}/{expected_len})",
                raw.len()
            ),
        });
    }
    let nop_end = 16 + bsz;
    let pro_end = nop_end + pro_cnt * bsz;
    let nop_bundle = raw.get(16..nop_end).unwrap_or(&[]);
    let prologue_bytes = raw.get(nop_end..pro_end).unwrap_or(&[]);
    let epilogue_bytes = raw.get(pro_end..expected_len).unwrap_or(&[]);
    Ok(ContinuationEnvelopeTemplate {
        bundle_bytes: bsz,
        prologue_bundle_count: pro_cnt,
        epilogue_bundle_count: ep_cnt,
        nop_bundle,
        prologue_bytes,
        epilogue_bytes,
    })
}

/// Decodes a raw `tpu.TpuCoreProgramProto` continuation bootloader payload.
///
/// # Arguments
///
/// * `raw_bytes` - Serialized `tpu.TpuCoreProgramProto` wire bytes.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `raw_bytes` is empty or
/// [`LibTpuError::ProtobufDecodeError`] if `raw_bytes` is malformed.
pub fn decode_continuation_bootloader_bytes(
    raw_bytes: &[u8],
) -> LibTpuResult<TpuCoreProgramProto> {
    if raw_bytes.is_empty() {
        return Err(LibTpuError::InvalidArgument {
            parameter: "raw_bytes",
            reason: String::from("TpuCoreProgramProto binarypb payload cannot be empty"),
        });
    }
    TpuCoreProgramProto::decode_proto(raw_bytes)
}

/// Returns the canonical `continuation_bootloader_program_*.binarypb` archive filename for
/// `(generation, is_sparsecore, megacore)`.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `is_sparsecore` - `true` for `SparseCore` (`V5p`/`V6e`/`V7x`), `false` for `TensorCore`.
/// * `megacore` - Whether Megacore / Megachip mode is active.
#[must_use]
pub const fn canonical_continuation_bootloader_archive_name(
    generation: TpuGeneration,
    is_sparsecore: bool,
    megacore: bool,
) -> Option<&'static str> {
    if is_sparsecore {
        return match generation {
            TpuGeneration::V5p => {
                Some("continuation_bootloader_program_sparsecore_viperfish_default.binarypb")
            }
            TpuGeneration::V6e => {
                Some("continuation_bootloader_program_sparsecore_ghostlite_default.binarypb")
            }
            TpuGeneration::V7x => {
                Some("continuation_bootloader_program_sparsecore_6acc60406_default.binarypb")
            }
            TpuGeneration::V2
            | TpuGeneration::V3
            | TpuGeneration::V4
            | TpuGeneration::V4Lite
            | TpuGeneration::V5e => None,
        };
    }
    Some(match (generation, megacore) {
        (TpuGeneration::V2, _) => {
            "continuation_bootloader_program_tensorcore_jellyfish_default.binarypb"
        }
        (TpuGeneration::V3, _) => {
            "continuation_bootloader_program_tensorcore_dragonfish_default.binarypb"
        }
        (TpuGeneration::V4, _) => {
            "continuation_bootloader_program_tensorcore_pufferfish_default.binarypb"
        }
        (TpuGeneration::V4Lite, _) => {
            "continuation_bootloader_program_tensorcore_pufferfish_lite_default.binarypb"
        }
        (TpuGeneration::V5e, _) => {
            "continuation_bootloader_program_tensorcore_viperfish_lite_default.binarypb"
        }
        (TpuGeneration::V5p, true) => {
            "continuation_bootloader_program_tensorcore_viperfish_default.binarypb"
        }
        (TpuGeneration::V5p, false) => {
            "continuation_bootloader_program_tensorcore_viperfish_legacy.binarypb"
        }
        (TpuGeneration::V6e, _) => {
            "continuation_bootloader_program_tensorcore_ghostlite_default.binarypb"
        }
        (TpuGeneration::V7x, _) => {
            "continuation_bootloader_program_tensorcore_6acc60406_default.binarypb"
        }
    })
}

/// Loads and decodes a named `continuation_bootloader_program_*.binarypb` from `chip_configs_pack.bin.br`.
///
/// # Arguments
///
/// * `archive_name` - Exact `filewrapper_toc` `.binarypb` filename.
///
/// # Errors
///
/// Returns [`LibTpuError`] if `archive_name` is unknown or protobuf decoding fails.
pub fn load_continuation_bootloader_by_archive_name(
    archive_name: &str,
) -> LibTpuResult<TpuCoreProgramProto> {
    let &(_, raw) = embedded_continuation_bootloader_archives()
        .iter()
        .find(|&&(name, _)| name == archive_name)
        .ok_or_else(|| LibTpuError::InvalidArgument {
            parameter: "archive_name",
            reason: format!(
                "Unknown embedded continuation_bootloader archive '{archive_name}'"
            ),
        })?;
    decode_continuation_bootloader_bytes(raw)
}

/// Loads and decodes the canonical `(archive_name, TpuCoreProgramProto)` continuation bootloader
/// for `(generation, is_sparsecore, megacore)`.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `is_sparsecore` - `true` for `SparseCore`, `false` for `TensorCore`.
/// * `megacore` - Whether Megacore / Megachip mode is active.
///
/// # Errors
///
/// Returns [`LibTpuError`] if no matching bootloader exists or protobuf decoding fails.
pub fn load_continuation_bootloader_for_generation(
    generation: TpuGeneration,
    is_sparsecore: bool,
    megacore: bool,
) -> LibTpuResult<(&'static str, TpuCoreProgramProto)> {
    let name = canonical_continuation_bootloader_archive_name(generation, is_sparsecore, megacore)
        .ok_or_else(|| LibTpuError::InvalidArgument {
            parameter: "is_sparsecore",
            reason: format!("No embedded SparseCore continuation_bootloader for {generation}"),
        })?;
    let proto = load_continuation_bootloader_by_archive_name(name)?;
    Ok((name, proto))
}

/// Decodes a raw `tpu.TpuRuntimeAbiProto` binary payload and validates non-empty wire input.
///
/// # Arguments
///
/// * `raw_bytes` - Serialized `tpu.TpuRuntimeAbiProto` wire bytes.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `raw_bytes` is empty or
/// [`LibTpuError::ProtobufDecodeError`] if `raw_bytes` is malformed.
pub fn decode_runtime_abi_bytes(raw_bytes: &[u8]) -> LibTpuResult<TpuRuntimeAbiProto> {
    if raw_bytes.is_empty() {
        return Err(LibTpuError::InvalidArgument {
            parameter: "raw_bytes",
            reason: String::from("TpuRuntimeAbiProto binarypb payload cannot be empty"),
        });
    }
    TpuRuntimeAbiProto::decode_proto(raw_bytes)
}

/// Decodes the embedded official `current_tpu_runtime_abi.binarypb` (`base_abi_version == 168`).
///
/// # Errors
///
/// Returns [`LibTpuError`] if decoding the embedded `TpuRuntimeAbiProto` fails.
pub fn load_embedded_tpu_runtime_abi() -> LibTpuResult<TpuRuntimeAbiProto> {
    decode_runtime_abi_bytes(unpacked_chip_archives().runtime_abi_pb)
}

/// Decodes a raw `tpu.TpuChipConfigProto` binary payload and validates non-empty wire input.
///
/// # Arguments
///
/// * `raw_bytes` - Serialized `tpu.TpuChipConfigProto` wire bytes.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `raw_bytes` is empty or
/// [`LibTpuError::ProtobufDecodeError`] if `raw_bytes` is malformed.
pub fn decode_chip_config_bytes(raw_bytes: &[u8]) -> LibTpuResult<TpuChipConfigProto> {
    if raw_bytes.is_empty() {
        return Err(LibTpuError::InvalidArgument {
            parameter: "raw_bytes",
            reason: String::from("TpuChipConfigProto binarypb payload cannot be empty"),
        });
    }
    TpuChipConfigProto::decode_proto(raw_bytes)
}

/// Decodes a raw `tpu.TpuChipPartsProto` binary payload and validates non-empty wire input.
///
/// # Arguments
///
/// * `raw_bytes` - Serialized `tpu.TpuChipPartsProto` wire bytes.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `raw_bytes` is empty or
/// [`LibTpuError::ProtobufDecodeError`] if `raw_bytes` is malformed.
pub fn decode_chip_parts_bytes(raw_bytes: &[u8]) -> LibTpuResult<TpuChipPartsProto> {
    if raw_bytes.is_empty() {
        return Err(LibTpuError::InvalidArgument {
            parameter: "raw_bytes",
            reason: String::from("TpuChipPartsProto binarypb payload cannot be empty"),
        });
    }
    TpuChipPartsProto::decode_proto(raw_bytes)
}

/// Loads and decodes a named `*_chip_configs_*.binarypb` descriptor from `filewrapper_toc`.
///
/// Supports `"6acc60406_chip_configs_torch.binarypb"` compatibility aliasing to
/// `"6acc60406_chip_configs_megachip.binarypb"`.
///
/// # Arguments
///
/// * `archive_name` - Exact `filewrapper_toc` `.binarypb` filename.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `archive_name` is not a known `TpuChipConfigProto`
/// archive, or [`LibTpuError::ProtobufDecodeError`] if decoding fails.
pub fn load_chip_config_by_archive_name(archive_name: &str) -> LibTpuResult<TpuChipConfigProto> {
    let canonical = if archive_name == "6acc60406_chip_configs_torch.binarypb" {
        "6acc60406_chip_configs_megachip.binarypb"
    } else {
        archive_name
    };
    let &(_, raw) = embedded_chip_config_archives()
        .iter()
        .find(|&&(name, _)| name == canonical)
        .ok_or_else(|| LibTpuError::InvalidArgument {
            parameter: "archive_name",
            reason: format!("Unknown embedded TpuChipConfigProto archive '{archive_name}'"),
        })?;
    decode_chip_config_bytes(raw)
}

/// Returns the default `filewrapper_toc` `*_chip_configs_*.binarypb` filename for `(generation, megacore)`.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `megacore` - Whether Megacore / Megachip unified mode is active (`true` by default on `v4`, `v5p`, `v6e`, `v7x`).
#[must_use]
pub const fn canonical_chip_config_archive_name(
    generation: TpuGeneration,
    megacore: bool,
) -> &'static str {
    match (generation, megacore) {
        (TpuGeneration::V2, _) => "jellyfish_chip_configs_default.binarypb",
        (TpuGeneration::V3, _) => "dragonfish_chip_configs_default.binarypb",
        (TpuGeneration::V4, true) => "pufferfish_chip_configs_megacore_dense.binarypb",
        (TpuGeneration::V4, false) => "pufferfish_chip_configs_legacy.binarypb",
        (TpuGeneration::V4Lite, _) => "pufferfish_lite_chip_configs_default.binarypb",
        (TpuGeneration::V5e, _) => "viperfish_lite_chip_configs_default.binarypb",
        (TpuGeneration::V5p, true) => "viperfish_chip_configs_megacore.binarypb",
        (TpuGeneration::V5p, false) => "viperfish_chip_configs_legacy.binarypb",
        (TpuGeneration::V6e, true) => "ghostlite_chip_configs_megachip.binarypb",
        (TpuGeneration::V6e, false) => "ghostlite_chip_configs_legacy.binarypb",
        (TpuGeneration::V7x, true) => "6acc60406_chip_configs_megachip.binarypb",
        (TpuGeneration::V7x, false) => "6acc60406_chip_configs_legacy.binarypb",
    }
}

/// Returns the `filewrapper_toc` `*_chip_parts.binarypb` filename for `generation`.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
#[must_use]
pub const fn canonical_chip_parts_archive_name(generation: TpuGeneration) -> &'static str {
    match generation {
        TpuGeneration::V2 => "jellyfish_chip_parts.binarypb",
        TpuGeneration::V3 => "dragonfish_chip_parts.binarypb",
        TpuGeneration::V4 => "pufferfish_chip_parts.binarypb",
        TpuGeneration::V4Lite => "pufferfish_lite_chip_parts.binarypb",
        TpuGeneration::V5e => "viperfish_lite_chip_parts.binarypb",
        TpuGeneration::V5p => "viperfish_chip_parts.binarypb",
        TpuGeneration::V6e => "ghostlite_chip_parts.binarypb",
        TpuGeneration::V7x => "6acc60406_chip_parts.binarypb",
    }
}

/// Loads and decodes the canonical [`TpuChipConfigProto`] for `(generation, megacore)`.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `megacore` - Whether Megacore / Megachip unified mode is active.
///
/// # Errors
///
/// Returns [`LibTpuError`] if decoding fails.
pub fn load_chip_config_for_generation(
    generation: TpuGeneration,
    megacore: bool,
) -> LibTpuResult<TpuChipConfigProto> {
    load_chip_config_by_archive_name(canonical_chip_config_archive_name(generation, megacore))
}

/// Loads and decodes a named `*_chip_parts.binarypb` descriptor from `filewrapper_toc`.
///
/// # Arguments
///
/// * `archive_name` - Exact `filewrapper_toc` `*_chip_parts.binarypb` filename.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `archive_name` is unknown or
/// [`LibTpuError::ProtobufDecodeError`] if decoding fails.
pub fn load_chip_parts_by_archive_name(archive_name: &str) -> LibTpuResult<TpuChipPartsProto> {
    let &(_, raw) = embedded_chip_parts_archives()
        .iter()
        .find(|&&(name, _)| name == archive_name)
        .ok_or_else(|| LibTpuError::InvalidArgument {
            parameter: "archive_name",
            reason: format!("Unknown embedded TpuChipPartsProto archive '{archive_name}'"),
        })?;
    decode_chip_parts_bytes(raw)
}

/// Loads and decodes the canonical [`TpuChipPartsProto`] for `generation`.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
///
/// # Errors
///
/// Returns [`LibTpuError`] if decoding fails.
pub fn load_chip_parts_for_generation(
    generation: TpuGeneration,
) -> LibTpuResult<TpuChipPartsProto> {
    load_chip_parts_by_archive_name(canonical_chip_parts_archive_name(generation))
}

/// Returns the hardware `(hbm_bytes_per_word, dma_granule_bytes)` pair defined by
/// `TpuChipPartsProto` (`shared_memories[HBM].parts.bytes_per_word` and
/// `dma_requirements.granule_bytes`) for `generation`.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
#[must_use]
pub const fn hbm_word_and_dma_granule_bytes(generation: TpuGeneration) -> (u64, usize) {
    match generation {
        TpuGeneration::V2 | TpuGeneration::V3 => (1024, 1024),
        TpuGeneration::V4 | TpuGeneration::V4Lite | TpuGeneration::V5e => (512, 512),
        TpuGeneration::V5p | TpuGeneration::V6e | TpuGeneration::V7x => (32, 32),
    }
}

/// Strongly-typed physical BAR2 GCSR register bank for a single `TensorCore` (`TC0` or `TC1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorCoreGcsrWindow {
    /// Zero-based `TensorCore` ordinal on the chip (`0` or `1`).
    pub core_ordinal: u8,
    /// `tcs_core_state.CORE_RESET` write-only reset trigger offset (`RUN_STATUS - 0x18`).
    pub core_reset: Bar2MmioOffset,
    /// `tcs_core_state.RUN_STATUS` read-only sequencer state & `W1C` `fatal_error` offset.
    pub run_status: Bar2MmioOffset,
    /// `tcs_core_state.BREAKPOINT` debug breakpoint CSR offset (`RUN_STATUS + 0x08`).
    pub breakpoint: Bar2MmioOffset,
    /// `tcs_core_state.HALT_MODE` sequencer halt-mode CSR offset (`RUN_STATUS + 0x20`).
    pub halt_mode: Bar2MmioOffset,
    /// `tcs_core_state.PC` hardware bundle program counter offset (`RUN_STATUS + 0x40`).
    pub pc: Bar2MmioOffset,
    /// `tcs_core_state.PROGRAM_LOCATION` tracemark/tag/PC offset (`RUN_STATUS + 0x88`).
    pub program_location: Bar2MmioOffset,
    /// `tc_main_status.VWAIT_STATE` vector wait status offset.
    pub vwait_state: Bar2MmioOffset,
    /// `tc_main_status.VWAIT_SYNC_FLAG_STATE` sync-flag wait status offset.
    pub vwait_sync_flag_state: Bar2MmioOffset,
    /// Global chip GCSR physical address corresponding to `run_status`.
    pub gcsr_physical_base: GcsrPhysicalAddr,
}

impl TensorCoreGcsrWindow {
    /// Constructs a [`TensorCoreGcsrWindow`] from `run_status_addr` and `vwait_state_addr`.
    ///
    /// # Arguments
    ///
    /// * `core_ordinal` - `TensorCore` ordinal (`0` or `1`).
    /// * `run_status_addr` - BAR2 byte offset of `tcs_core_state.RUN_STATUS`.
    /// * `vwait_state_addr` - BAR2 byte offset of `tc_main_status.VWAIT_STATE`.
    #[must_use]
    pub const fn new(core_ordinal: u8, run_status_addr: u64, vwait_state_addr: u64) -> Self {
        Self {
            core_ordinal,
            core_reset: Bar2MmioOffset(run_status_addr - 0x18),
            run_status: Bar2MmioOffset(run_status_addr),
            breakpoint: Bar2MmioOffset(run_status_addr + 0x08),
            halt_mode: Bar2MmioOffset(run_status_addr + 0x20),
            pc: Bar2MmioOffset(run_status_addr + 0x40),
            program_location: Bar2MmioOffset(run_status_addr + 0x88),
            vwait_state: Bar2MmioOffset(vwait_state_addr),
            vwait_sync_flag_state: Bar2MmioOffset(vwait_state_addr + 0x08),
            gcsr_physical_base: GcsrPhysicalAddr(run_status_addr & !0xFFF_u64),
        }
    }
}

/// Strongly-typed physical BAR2 GCSR register bank for a single `SparseCore` (`SC0..SC3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseCoreGcsrWindow {
    /// Zero-based `SparseCore` ordinal on the chip (`0..=3`).
    pub sparse_core_ordinal: u8,
    /// `scs_core_state.CORE_RESET` write-only reset trigger offset (`RUN_STATUS - 0x18`, or `0xA7F1_F100` on `gfc`).
    pub core_reset: Bar2MmioOffset,
    /// `scs_core_state.RUN_STATUS` read-only `SparseCore` sequencer status offset.
    pub run_status: Bar2MmioOffset,
    /// `scs_core_state.PROGRAM_LOCATION` `SparseCore` tracemark/PC offset (`RUN_STATUS + 0x88`).
    pub program_location: Bar2MmioOffset,
    /// Global chip GCSR physical address corresponding to this `SparseCore` tile.
    pub gcsr_physical_base: GcsrPhysicalAddr,
}

impl SparseCoreGcsrWindow {
    /// Constructs a [`SparseCoreGcsrWindow`] from `core_reset_addr` and `run_status_addr`.
    ///
    /// # Arguments
    ///
    /// * `sparse_core_ordinal` - `SparseCore` ordinal (`0..=3`).
    /// * `core_reset_addr` - BAR2 byte offset of `scs_core_state.CORE_RESET`.
    /// * `run_status_addr` - BAR2 byte offset of `scs_core_state.RUN_STATUS`.
    #[must_use]
    pub const fn new(sparse_core_ordinal: u8, core_reset_addr: u64, run_status_addr: u64) -> Self {
        Self {
            sparse_core_ordinal,
            core_reset: Bar2MmioOffset(core_reset_addr),
            run_status: Bar2MmioOffset(run_status_addr),
            program_location: Bar2MmioOffset(run_status_addr + 0x88),
            gcsr_physical_base: GcsrPhysicalAddr(run_status_addr & !0xFFF_u64),
        }
    }
}

/// Complete generation-exact BAR0 HIB/OCI and BAR2 `DeepSea` GCSR physical address layout
/// (`GenerationGcsrLayout`, mapped from `docs/reverse_engineering/csr_register_map.json`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationGcsrLayout {
    /// Target Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Silicon ASIC family identifier (`"jxc"`, `"pxc"`, `"vlc"`, `"vfc"`, `"glc"`, `"gfc"`).
    pub asic_family: &'static str,
    /// Canonical `filewrapper_toc` chip variant name (`"jellyfish"` .. `"6acc60406"`).
    pub chip_variant: &'static str,
    /// Always-on BAR0 Host Interface Block (`HIB`) revision CSR (`0x0001_0000`).
    pub bar0_hib_revision: Bar0MmioOffset,
    /// Always-on BAR0 HIB error-mask / ATU / MSI-X coalescing init control CSR (`0x0001_0008`).
    pub bar0_hib_init_control: Bar0MmioOffset,
    /// Always-on BAR0 HIB DMA / host-command descriptor ring base IOVA CSR (`0x0001_0010`).
    pub bar0_hib_dma_ring_base: Bar0MmioOffset,
    /// Always-on BAR0 HIB DMA / host-command descriptor ring capacity CSR (`0x0001_0018`).
    pub bar0_hib_dma_ring_size: Bar0MmioOffset,
    /// Always-on BAR0 / OCI `GLOBAL_CHIP_ID` CSR (`0xA106_7000`).
    pub bar0_global_chip_id: Bar0MmioOffset,
    /// BAR0 PLL frequency target CSR in kHz (`0x0001_0100`).
    pub bar0_pll_target_khz: Bar0MmioOffset,
    /// BAR0 PLL lock status poll CSR (`0x0001_0108`).
    pub bar0_pll_lock_status: Bar0MmioOffset,
    /// BAR0 power/clock-island un-gate control CSR (`0x0001_0110`).
    pub bar0_clock_island_control: Bar0MmioOffset,
    /// BAR0 power/clock-island ready status poll CSR (`0x0001_0118`).
    pub bar0_clock_island_status: Bar0MmioOffset,
    /// BAR0 sticky `error_collector` clear / HBM ECC scrub CSR (`0x0001_0120`).
    pub bar0_error_collector_clear: Bar0MmioOffset,
    /// BAR0 hardware `SyncFlag` register file base (`0x0000_9018`).
    pub bar0_sync_flag_base: Bar0MmioOffset,
    /// Required PLL lock bitmask for this generation (`0x1F` single-TC, `0x3F` dual-TC).
    pub required_pll_lock_mask: u64,
    /// Required power/clock-island un-gate bitmask (`0x1D` single-TC, `0x3F` dual-TC).
    pub required_clock_island_mask: u64,
    /// Bring-up PLL frequency target in kHz (`1_050_000` kHz baseline / generation nominal).
    pub bringup_pll_khz: u64,
    /// Primary `TensorCore 0` BAR2 GCSR register bank.
    pub tc0: TensorCoreGcsrWindow,
    /// Optional `TensorCore 1` BAR2 GCSR register bank (present on dual-core `v2`, `v3`, `v4`, `v5p`, `v7x`).
    pub tc1: Option<TensorCoreGcsrWindow>,
    /// Per-`SparseCore` (`SC0..SC3`) BAR2 GCSR register banks from `csr_register_map.json`.
    pub sparse_cores: Vec<SparseCoreGcsrWindow>,
    /// Runtime ABI `completion_state_sync_flag_word_offset` for this generation.
    pub completion_sync_flag_word_offset: CompletionSyncFlagWordOffset,
    /// Runtime ABI `hbm_reserved_word_offset` carving the firmware/runtime high-HBM window.
    pub hbm_reserved_word_offset: ReservedHbmWordOffset,
}

impl GenerationGcsrLayout {
    /// Returns the authentic physical [`GenerationGcsrLayout`] for `generation` mapped from
    /// `docs/reverse_engineering/csr_register_map.json`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn for_generation(generation: TpuGeneration) -> Self {
        let (
            asic_family,
            chip_variant,
            pll_mask,
            island_mask,
            tc0,
            tc1,
            sparse_cores,
            comp_sync_off,
            hbm_res_words,
        ) = match generation {
            TpuGeneration::V2 => (
                "jxc",
                "jellyfish",
                0x3F_u64,
                0x3F_u64,
                TensorCoreGcsrWindow::new(0, 0x0042_2018, 0x0042_30F8),
                Some(TensorCoreGcsrWindow::new(1, 0x0142_2018, 0x0142_30F8)),
                Vec::new(),
                CompletionSyncFlagWordOffset(507),
                ReservedHbmWordOffset(536_608_768),
            ),
            TpuGeneration::V3 => (
                "jxc",
                "dragonfish",
                0x3F_u64,
                0x3F_u64,
                TensorCoreGcsrWindow::new(0, 0x0042_2018, 0x0042_30F8),
                Some(TensorCoreGcsrWindow::new(1, 0x0142_2018, 0x0142_30F8)),
                Vec::new(),
                CompletionSyncFlagWordOffset(507),
                ReservedHbmWordOffset(1_073_479_680),
            ),
            TpuGeneration::V4 => (
                "pxc",
                "pufferfish",
                0x3F_u64,
                0x3F_u64,
                TensorCoreGcsrWindow::new(0, 0x0403_A018, 0x0403_B0F8),
                Some(TensorCoreGcsrWindow::new(1, 0x0413_A018, 0x0413_B0F8)),
                Vec::new(),
                CompletionSyncFlagWordOffset(507),
                ReservedHbmWordOffset(2_147_221_504),
            ),
            TpuGeneration::V4Lite => (
                "pxc",
                "pufferfish_lite",
                0x1F_u64,
                0x1D_u64,
                TensorCoreGcsrWindow::new(0, 0x0403_A018, 0x0403_B0F8),
                None,
                Vec::new(),
                CompletionSyncFlagWordOffset(507),
                ReservedHbmWordOffset(1_073_479_680),
            ),
            TpuGeneration::V5e => (
                "vlc",
                "viperfish_lite",
                0x1F_u64,
                0x1D_u64,
                TensorCoreGcsrWindow::new(0, 0xA842_2018, 0xA842_30F8),
                None,
                vec![SparseCoreGcsrWindow::new(0, 0xD184_1000, 0xD184_1018)],
                CompletionSyncFlagWordOffset(2041),
                ReservedHbmWordOffset(1_073_479_680),
            ),
            TpuGeneration::V5p => (
                "vfc",
                "viperfish",
                0x3F_u64,
                0x3F_u64,
                TensorCoreGcsrWindow::new(0, 0xC403_A018, 0xC403_B1B8),
                Some(TensorCoreGcsrWindow::new(1, 0xCC03_A018, 0xCC03_B1B8)),
                vec![
                    SparseCoreGcsrWindow::new(0, 0xD184_1000, 0xD184_1018),
                    SparseCoreGcsrWindow::new(1, 0xD384_1000, 0xD384_1018),
                    SparseCoreGcsrWindow::new(2, 0xD584_1000, 0xD584_1018),
                    SparseCoreGcsrWindow::new(3, 0xD784_1000, 0xD784_1018),
                ],
                CompletionSyncFlagWordOffset(4089),
                ReservedHbmWordOffset(3_187_408_896),
            ),
            TpuGeneration::V6e => (
                "glc",
                "ghostlite",
                0x1F_u64,
                0x1D_u64,
                TensorCoreGcsrWindow::new(0, 0xC220_2018, 0xC220_3048),
                None,
                vec![
                    SparseCoreGcsrWindow::new(0, 0xD284_1000, 0xD284_1018),
                    SparseCoreGcsrWindow::new(1, 0xD524_1000, 0xD524_1018),
                ],
                CompletionSyncFlagWordOffset(4089),
                ReservedHbmWordOffset(2_147_221_504),
            ),
            TpuGeneration::V7x => (
                "gfc",
                "6acc60406",
                0x3F_u64,
                0x3F_u64,
                TensorCoreGcsrWindow::new(0, 0xA668_0618, 0xA668_0248),
                Some(TensorCoreGcsrWindow::new(1, 0xC668_0618, 0xC668_0248)),
                vec![
                    SparseCoreGcsrWindow::new(0, 0xA7F2_0100, 0xA7F2_0118),
                    SparseCoreGcsrWindow::new(1, 0xA992_0100, 0xA992_0118),
                    SparseCoreGcsrWindow::new(2, 0xC7F2_0100, 0xC7F2_0118),
                    SparseCoreGcsrWindow::new(3, 0xC992_0100, 0xC992_0118),
                ],
                CompletionSyncFlagWordOffset(8185),
                ReservedHbmWordOffset(3_187_408_896),
            ),
        };
        Self {
            generation,
            asic_family,
            chip_variant,
            bar0_hib_revision: Bar0MmioOffset(0x0001_0000),
            bar0_hib_init_control: Bar0MmioOffset(0x0001_0008),
            bar0_hib_dma_ring_base: Bar0MmioOffset(0x0001_0010),
            bar0_hib_dma_ring_size: Bar0MmioOffset(0x0001_0018),
            bar0_global_chip_id: Bar0MmioOffset(0xA106_7000),
            bar0_pll_target_khz: Bar0MmioOffset(0x0001_0100),
            bar0_pll_lock_status: Bar0MmioOffset(0x0001_0108),
            bar0_clock_island_control: Bar0MmioOffset(0x0001_0110),
            bar0_clock_island_status: Bar0MmioOffset(0x0001_0118),
            bar0_error_collector_clear: Bar0MmioOffset(0x0001_0120),
            bar0_sync_flag_base: Bar0MmioOffset(0x0000_9018),
            required_pll_lock_mask: pll_mask,
            required_clock_island_mask: island_mask,
            bringup_pll_khz: 1_050_000,
            tc0,
            tc1,
            sparse_cores,
            completion_sync_flag_word_offset: comp_sync_off,
            hbm_reserved_word_offset: hbm_res_words,
        }
    }
}

/// Physical HBM channel interleaving, reservation decoding, and core partition maps.
///
mod physical_hbm_partition;
pub use self::physical_hbm_partition::*;

/// Unit tests for embedded `ChipConfigs` `.binarypb` decoding and HBM partition maps.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
