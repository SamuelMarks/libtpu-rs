//! Build script packing all `39` embedded `chip_configs/*.binarypb` descriptors into `chip_configs_pack.bin.br`.
//!
//! Eliminates static `.rodata` duplicates and dynamic pointer relocations across chip configuration tables.

use std::io::Write as _;
use std::path::{Path, PathBuf};

/// Ordered `30` `*_chip_configs_*.binarypb` descriptor filenames in `filewrapper_toc`.
const CHIP_CONFIG_FILENAMES: &[&str] = &[
    "jellyfish_chip_configs_default.binarypb",
    "jellyfish_chip_configs_inference.binarypb",
    "dragonfish_chip_configs_default.binarypb",
    "dragonfish_chip_configs_inference.binarypb",
    "pufferfish_chip_configs_inference.binarypb",
    "pufferfish_chip_configs_legacy.binarypb",
    "pufferfish_chip_configs_legacy_dense.binarypb",
    "pufferfish_chip_configs_legacy_inference.binarypb",
    "pufferfish_chip_configs_megacore.binarypb",
    "pufferfish_chip_configs_megacore_dense.binarypb",
    "pufferfish_chip_configs_megacore_inference.binarypb",
    "pufferfish_lite_chip_configs_default.binarypb",
    "pufferfish_lite_chip_configs_inference.binarypb",
    "viperfish_lite_chip_configs_default.binarypb",
    "viperfish_lite_chip_configs_inference.binarypb",
    "viperfish_chip_configs_inference.binarypb",
    "viperfish_chip_configs_legacy.binarypb",
    "viperfish_chip_configs_legacy_sparse_core.binarypb",
    "viperfish_chip_configs_megacore.binarypb",
    "viperfish_chip_configs_mpmd.binarypb",
    "ghostlite_chip_configs_inference.binarypb",
    "ghostlite_chip_configs_legacy.binarypb",
    "ghostlite_chip_configs_legacy_sparse_core.binarypb",
    "ghostlite_chip_configs_megachip.binarypb",
    "ghostlite_chip_configs_mpmd.binarypb",
    "6acc60406_chip_configs_inference.binarypb",
    "6acc60406_chip_configs_legacy.binarypb",
    "6acc60406_chip_configs_legacy_sparse_core.binarypb",
    "6acc60406_chip_configs_megachip.binarypb",
    "6acc60406_chip_configs_mpmd.binarypb",
];

/// Ordered `8` `*_chip_parts.binarypb` descriptor filenames in `filewrapper_toc`.
const CHIP_PARTS_FILENAMES: &[&str] = &[
    "jellyfish_chip_parts.binarypb",
    "dragonfish_chip_parts.binarypb",
    "pufferfish_chip_parts.binarypb",
    "pufferfish_lite_chip_parts.binarypb",
    "viperfish_lite_chip_parts.binarypb",
    "viperfish_chip_parts.binarypb",
    "ghostlite_chip_parts.binarypb",
    "6acc60406_chip_parts.binarypb",
];

/// Ordered `15` canonical `continuation_bootloader_program_*.binarypb` descriptors (with
/// uncompressed `TpuMemorySegmentSetProto` `CODE` segments packed together by outer Brotli `q=11`).
const CONTINUATION_BOOTLOADER_FILENAMES: &[&str] = &[
    "continuation_bootloader_program_tensorcore_jellyfish_default.binarypb",
    "continuation_bootloader_program_tensorcore_dragonfish_default.binarypb",
    "continuation_bootloader_program_tensorcore_pufferfish_default.binarypb",
    "continuation_bootloader_program_tensorcore_pufferfish_lite_default.binarypb",
    "continuation_bootloader_program_tensorcore_viperfish_lite_default.binarypb",
    "continuation_bootloader_program_tensorcore_viperfish_default.binarypb",
    "continuation_bootloader_program_tensorcore_viperfish_legacy.binarypb",
    "continuation_bootloader_program_tensorcore_viperfish_megachip_tccontrol.binarypb",
    "continuation_bootloader_program_tensorcore_ghostlite_default.binarypb",
    "continuation_bootloader_program_tensorcore_ghostlite_megachip_tccontrol.binarypb",
    "continuation_bootloader_program_tensorcore_6acc60406_default.binarypb",
    "continuation_bootloader_program_tensorcore_6acc60406_megachip_tccontrol.binarypb",
    "continuation_bootloader_program_sparsecore_viperfish_default.binarypb",
    "continuation_bootloader_program_sparsecore_ghostlite_default.binarypb",
    "continuation_bootloader_program_sparsecore_6acc60406_default.binarypb",
];

/// Ordered `4` hardware-verified continuation prologue/epilogue/NOP envelope templates (`CENV`).
const CONTINUATION_ENVELOPE_FILENAMES: &[&str] = &[
    "continuation_envelope_pfc.bin",
    "continuation_envelope_vlc.bin",
    "continuation_envelope_vfc.bin",
    "continuation_envelope_glc.bin",
];

/// Appends `[u16 name_len][name_utf8][u32 payload_len][payload]` records for `filenames` in `dir` to `out`.
///
/// # Arguments
///
/// * `dir` - Directory containing `.binarypb` descriptor files.
/// * `filenames` - Ordered list of `.binarypb` filenames to pack.
/// * `out` - Destination uncompressed archive buffer.
///
/// # Errors
///
/// Returns [`std::io::Error`] if reading any `.binarypb` file fails.
#[allow(clippy::cast_possible_truncation)]
fn append_named_archives(dir: &Path, filenames: &[&str], out: &mut Vec<u8>) -> std::io::Result<()> {
    out.extend_from_slice(&(filenames.len() as u32).to_le_bytes());
    for &fname in filenames {
        let fpath = dir.join(fname);
        println!("cargo:rerun-if-changed={}", fpath.display());
        let raw = std::fs::read(&fpath)?;
        let nb = fname.as_bytes();
        out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        out.extend_from_slice(nb);
        out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        out.extend_from_slice(&raw);
    }
    Ok(())
}

/// Entrypoint packing `chip_configs_pack.bin.br` into `OUT_DIR`.
///
/// # Errors
///
/// Returns [`std::io::Error`] if reading `.binarypb` inputs or writing `chip_configs_pack.bin.br` fails.
#[allow(clippy::cast_possible_truncation)]
fn main() -> std::io::Result<()> {
    println!("cargo:rerun-if-changed=build.rs");
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap_or_default());
    let cfg_dir = manifest_dir.join("../../docs/reverse_engineering/chip_configs");

    let mut raw_pack = Vec::with_capacity(48 * 1024);
    let abi_path = cfg_dir.join("current_tpu_runtime_abi.binarypb");
    println!("cargo:rerun-if-changed={}", abi_path.display());
    let abi_bytes = std::fs::read(&abi_path)?;
    raw_pack.extend_from_slice(&(abi_bytes.len() as u32).to_le_bytes());
    raw_pack.extend_from_slice(&abi_bytes);

    append_named_archives(&cfg_dir, CHIP_CONFIG_FILENAMES, &mut raw_pack)?;
    append_named_archives(&cfg_dir, CHIP_PARTS_FILENAMES, &mut raw_pack)?;
    append_named_archives(&cfg_dir, CONTINUATION_BOOTLOADER_FILENAMES, &mut raw_pack)?;
    append_named_archives(&cfg_dir, CONTINUATION_ENVELOPE_FILENAMES, &mut raw_pack)?;

    let mut compressed = Vec::new();
    {
        let mut writer = brotli::CompressorWriter::new(&mut compressed, 4096, 11, 22);
        writer.write_all(&raw_pack)?;
    }
    std::fs::write(out_dir.join("chip_configs_pack.bin.br"), compressed)
}
