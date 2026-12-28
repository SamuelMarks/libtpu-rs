//! `filewrapper_toc` continuation bootloader & Brotli GCSR-defaults staging (§7.3).
//!
//! Parses and stages the authentic `filewrapper_toc` firmware catalog carved from official
//! `libtpu.so` (`v0.0.54`):
//! - `29` `continuation_bootloader_tensorcore` `TpuCoreProgramProto` entries (`12 KiB`..`66 KiB`
//!   decompressed `IMEM`),
//! - `18` `continuation_bootloader_sparsecore` `TpuCoreProgramProto` entries (`SCS`, `TAC`, `TEC`),
//! - `4` `gcsr_defaults_brotli` (`*_gcsr_defaults.br`) cold-reset GCSR initialization tables,
//! mapping every [`TpuGeneration`] (`V2..=V7x`) to its exact cold-boot `TensorCore` / `SparseCore`
//! continuation bootloader and `BAR0` (`4 GiB` `VFIO`) / `BAR2` (`2 GiB` `Gasket`) GCSR registers.

use super::chip_config::{GenerationGcsrLayout, PhysicalHbmPartitionMap, PhysicalHbmRegionKind};
use super::syscall::SiliconMmioTransport;
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{MmioOffset, PhysicalHbmAddr, TpuGeneration};

/// Embedded `docs/reverse_engineering/filetoc_firmware_catalog.json` manifest (`230` entries).
const EMBEDDED_FILETOC_FIRMWARE_CATALOG_JSON: &str =
    include_str!("../../../../docs/reverse_engineering/filetoc_firmware_catalog.json");

/// Category classification for a `filewrapper_toc` cold-boot firmware payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ContinuationBootloaderKind {
    /// `continuation_bootloader_program_tensorcore_*.binarypb` (`29` entries in `libtpu.so`).
    TensorCore,
    /// `continuation_bootloader_program_sparsecore_*.binarypb` (`18` entries in `libtpu.so`).
    SparseCore,
    /// `*_gcsr_defaults.br` Brotli-compressed GCSR register initialization table (`4` entries).
    GcsrDefaultsBrotli,
}

/// Verified catalog record for one `filewrapper_toc` continuation bootloader or GCSR-defaults blob.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContinuationBootloaderEntry {
    /// Zero-based `filewrapper_toc` archive index (`0..230`).
    pub toc_index: u32,
    /// Exact `filewrapper_toc` filename (e.g. `"continuation_bootloader_program_tensorcore_ghostlite_default.binarypb"`).
    pub name: String,
    /// Firmware payload classification (`TensorCore`, `SparseCore`, or `GcsrDefaultsBrotli`).
    pub kind: ContinuationBootloaderKind,
    /// Compressed `.binarypb` / `.br` payload size in bytes inside `libtpu.so`.
    pub compressed_size_bytes: u64,
    /// Lowercase SHA-256 hex digest of the compressed `filewrapper_toc` entry.
    pub sha256_hex: String,
    /// Decompressed `IMEM` byte length (`> 0` for `TensorCore`/`SparseCore` bootloaders, `0` for `.br` tables).
    pub decompressed_imem_bytes: u64,
    /// Lowercase SHA-256 hex digest of the decompressed `IMEM` stream (empty for `.br` tables).
    pub decompressed_imem_sha256: String,
    /// Observed framing check byte at byte `63` of the first `IMEM` chunk (`0x55` on `vfc`/`glc`, `0x50` on `gfc`).
    pub first_chunk_byte63: u8,
}

/// Generation-resolved cold-boot continuation bootloader & GCSR-defaults staging plan (§7.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagedContinuationBootloaderPlan {
    /// Target Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Selected `TensorCore` continuation bootloader (`continuation_bootloader_tensorcore`).
    pub tensorcore_bootloader: ContinuationBootloaderEntry,
    /// Optional `SparseCore` continuation bootloader (`None` on `V2`/`V3`/`V4`/`V4Lite` without `SparseCore` bootloader).
    pub sparsecore_bootloader: Option<ContinuationBootloaderEntry>,
    /// Optional Brotli GCSR defaults archive (`*_gcsr_defaults.br` on `V5e`, `V5p`, `V6e`, `V7x`).
    pub gcsr_defaults: Option<ContinuationBootloaderEntry>,
    /// Target physical HBM address where `tensorcore_bootloader` `IMEM` is staged.
    pub tc_bootloader_hbm_addr: PhysicalHbmAddr,
    /// Optional physical HBM address where `sparsecore_bootloader` `IMEM` is staged.
    pub sc_bootloader_hbm_addr: Option<PhysicalHbmAddr>,
}

/// Parses a `"0x55"` hexadecimal byte string into `u8` (`0` on empty/non-hex input).
///
/// # Arguments
///
/// * `raw` - Hexadecimal byte literal string (e.g. `"0x55"`).
fn parse_hex_byte(raw: &str) -> u8 {
    let trimmed = raw.trim().trim_start_matches("0x").trim_start_matches("0X");
    u8::from_str_radix(trimmed, 16).unwrap_or(0)
}

/// Loads all `51` cold-boot firmware entries (`29` `TensorCore` continuation bootloaders, `18`
/// `SparseCore` continuation bootloaders, and `4` `gcsr_defaults_brotli` tables) from
/// `filetoc_firmware_catalog.json`.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if the catalog JSON is malformed or does not contain
/// the exact `(29, 18, 4)` `filewrapper_toc` category counts.
pub fn load_embedded_filetoc_bootloader_catalog() -> LibTpuResult<Vec<ContinuationBootloaderEntry>>
{
    parse_filetoc_bootloader_catalog_json(EMBEDDED_FILETOC_FIRMWARE_CATALOG_JSON)
}

/// Parses a `filetoc_firmware_catalog.json` document and validates the `(29, 18, 4)` cold-boot counts.
///
/// # Arguments
///
/// * `catalog_json` - Raw JSON text of `filetoc_firmware_catalog.json`.
///
/// # Errors
///
/// Returns [`LibTpuError`] if JSON decoding fails or expected category counts are missing.
pub fn parse_filetoc_bootloader_catalog_json(
    catalog_json: &str,
) -> LibTpuResult<Vec<ContinuationBootloaderEntry>> {
    let root: serde_json::Value = serde_json::from_str(catalog_json)?;
    let entries_arr = root
        .get("entries")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| LibTpuError::InvalidArgument {
            parameter: "catalog_json",
            reason: String::from("Missing 'entries' array in filetoc_firmware_catalog.json"),
        })?;

    let mut out = Vec::with_capacity(51);
    let mut tc_count = 0_usize;
    let mut sc_count = 0_usize;
    let mut gcsr_count = 0_usize;

    for item in entries_arr {
        let cat = item
            .get("category")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let kind = match cat {
            "continuation_bootloader_tensorcore" => {
                tc_count += 1;
                ContinuationBootloaderKind::TensorCore
            }
            "continuation_bootloader_sparsecore" => {
                sc_count += 1;
                ContinuationBootloaderKind::SparseCore
            }
            "gcsr_defaults_brotli" => {
                gcsr_count += 1;
                ContinuationBootloaderKind::GcsrDefaultsBrotli
            }
            _ => continue,
        };
        let toc_index = u32::try_from(
            item.get("index")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
        )
        .unwrap_or(0);
        let name = String::from(
            item.get("name")
                .and_then(serde_json::Value::as_str)
                .unwrap_or(""),
        );
        let compressed_size_bytes = item
            .get("size_bytes")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let sha256_hex = String::from(
            item.get("sha256")
                .and_then(serde_json::Value::as_str)
                .unwrap_or(""),
        );
        let decompressed_imem_bytes = item
            .get("decompressed_imem_bytes")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let decompressed_imem_sha256 = String::from(
            item.get("decompressed_imem_sha256")
                .and_then(serde_json::Value::as_str)
                .unwrap_or(""),
        );
        let first_chunk_byte63 = parse_hex_byte(
            item.get("first_chunk_byte63_hex")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("0x00"),
        );
        out.push(ContinuationBootloaderEntry {
            toc_index,
            name,
            kind,
            compressed_size_bytes,
            sha256_hex,
            decompressed_imem_bytes,
            decompressed_imem_sha256,
            first_chunk_byte63,
        });
    }

    if (tc_count, sc_count, gcsr_count) != (29, 18, 4) {
        return Err(LibTpuError::InvalidArgument {
            parameter: "catalog_json",
            reason: format!(
                "Expected (29 TensorCore, 18 SparseCore, 4 GcsrDefaults) filewrapper_toc entries, got ({tc_count}, {sc_count}, {gcsr_count})"
            ),
        });
    }
    Ok(out)
}

/// Resolves the canonical `(tensorcore_prefix, sparsecore_token, gcsr_token)` family patterns for `(generation, megacore_enabled)`.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `megacore_enabled` - Whether Megacore / Megachip mode is active.
const fn bootloader_lookup_tokens(
    generation: TpuGeneration,
    megacore_enabled: bool,
) -> (&'static str, Option<&'static str>, Option<&'static str>) {
    match generation {
        TpuGeneration::V2 => (
            "continuation_bootloader_program_tensorcore_jellyfish_default.binarypb",
            None,
            None,
        ),
        TpuGeneration::V3 => (
            "continuation_bootloader_program_tensorcore_dragonfish_default.binarypb",
            None,
            None,
        ),
        TpuGeneration::V4 => (
            "continuation_bootloader_program_tensorcore_pufferfish_default.binarypb",
            None,
            None,
        ),
        TpuGeneration::V4Lite => (
            "continuation_bootloader_program_tensorcore_pufferfish_lite_default.binarypb",
            None,
            None,
        ),
        TpuGeneration::V5e => (
            "continuation_bootloader_program_tensorcore_viperfish_lite_default.binarypb",
            None,
            Some("vlc_pf_csrs.br"),
        ),
        TpuGeneration::V5p => (
            if megacore_enabled {
                "continuation_bootloader_program_tensorcore_viperfish_megachip.binarypb"
            } else {
                "continuation_bootloader_program_tensorcore_viperfish_legacy.binarypb"
            },
            Some("viperfish_default"),
            Some("vfc_pf_csrs.br"),
        ),
        TpuGeneration::V6e => (
            if megacore_enabled {
                "continuation_bootloader_program_tensorcore_ghostlite_megachip_tccontrol.binarypb"
            } else {
                "continuation_bootloader_program_tensorcore_ghostlite_legacy.binarypb"
            },
            Some("ghostlite"),
            Some("glc_pf_csrs.br"),
        ),
        TpuGeneration::V7x => (
            if megacore_enabled {
                "continuation_bootloader_program_tensorcore_6acc60406_megachip_tccontrol.binarypb"
            } else {
                "continuation_bootloader_program_tensorcore_6acc60406_legacy.binarypb"
            },
            Some("6acc60406"),
            Some("gfc_pf_csrs.br"),
        ),
    }
}

/// Builds the [`StagedContinuationBootloaderPlan`] for `(generation, megacore_enabled)`.
///
/// # Arguments
///
/// * `generation` - Target Cloud TPU generation (`V2..=V7x`).
/// * `megacore_enabled` - Whether unified Megacore / Megachip mode is enabled.
///
/// # Errors
///
/// Returns [`LibTpuError`] if the embedded catalog cannot be parsed or no matching `TensorCore`
/// continuation bootloader entry exists for `generation`.
pub fn plan_continuation_bootloader_staging(
    generation: TpuGeneration,
    megacore_enabled: bool,
) -> LibTpuResult<StagedContinuationBootloaderPlan> {
    let catalog = load_embedded_filetoc_bootloader_catalog()?;
    plan_continuation_bootloader_from_entries(&catalog, generation, megacore_enabled)
}

/// Selects a [`StagedContinuationBootloaderPlan`] from a pre-parsed `catalog` slice.
///
/// # Arguments
///
/// * `catalog` - Parsed [`ContinuationBootloaderEntry`] slice.
/// * `generation` - Target Cloud TPU generation.
/// * `megacore_enabled` - Whether Megacore / Megachip mode is enabled.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if no `TensorCore` continuation bootloader matches.
pub fn plan_continuation_bootloader_from_entries(
    catalog: &[ContinuationBootloaderEntry],
    generation: TpuGeneration,
    megacore_enabled: bool,
) -> LibTpuResult<StagedContinuationBootloaderPlan> {
    let (tc_tok, sc_tok_opt, gcsr_tok_opt) = bootloader_lookup_tokens(generation, megacore_enabled);
    let tc_entry = catalog
        .iter()
        .find(|e| {
            e.kind == ContinuationBootloaderKind::TensorCore
                && (e.name == tc_tok || e.name.contains(tc_tok))
        })
        .cloned()
        .ok_or_else(|| LibTpuError::InvalidArgument {
            parameter: "generation",
            reason: format!(
                "No TensorCore continuation_bootloader entry matched '{tc_tok}' for {generation}"
            ),
        })?;

    let sc_entry = sc_tok_opt.and_then(|sc_tok| {
        catalog
            .iter()
            .find(|e| e.kind == ContinuationBootloaderKind::SparseCore && e.name.contains(sc_tok))
            .cloned()
    });
    let gcsr_entry = gcsr_tok_opt.and_then(|g_tok| {
        catalog
            .iter()
            .find(|e| {
                e.kind == ContinuationBootloaderKind::GcsrDefaultsBrotli
                    && (e.name == g_tok || e.name.ends_with(g_tok))
            })
            .cloned()
    });

    let cfg = crate::config::TpuInitConfig {
        generation,
        ..crate::config::TpuInitConfig::default()
    };
    let pmap = PhysicalHbmPartitionMap::from_init_config(&cfg)?;
    let part0 = pmap.partition_for_core(0)?;
    let imem_start = part0.region(PhysicalHbmRegionKind::RelocatedImemCode).start;
    let tc_bootloader_hbm_addr = imem_start;
    let sc_bootloader_hbm_addr = sc_entry
        .as_ref()
        .map(|_| PhysicalHbmAddr(imem_start.0.saturating_add(0x0020_0000)));

    Ok(StagedContinuationBootloaderPlan {
        generation,
        tensorcore_bootloader: tc_entry,
        sparsecore_bootloader: sc_entry,
        gcsr_defaults: gcsr_entry,
        tc_bootloader_hbm_addr,
        sc_bootloader_hbm_addr,
    })
}

/// Stages continuation bootloader `PROGRAM_LOCATION` and `PC = 0` GCSRs over `transport`.
///
/// Writes `plan`'s `TensorCore` and `SparseCore` continuation bootloader registers (`BAR2` on
/// `Gasket` `v4`, `4 GiB` `BAR0` on `VFIO` `v5e`/`v5p`/`v6e`) and returns the total staged
/// decompressed `IMEM` byte count.
///
/// # Arguments
///
/// * `plan` - Resolved [`StagedContinuationBootloaderPlan`].
/// * `transport` - Physical or golden-replay [`SiliconMmioTransport`].
///
/// # Errors
///
/// Returns [`LibTpuError`] if any BAR GCSR write faults.
pub fn stage_continuation_bootloader_over_mmio(
    plan: &StagedContinuationBootloaderPlan,
    transport: &dyn SiliconMmioTransport,
) -> LibTpuResult<u64> {
    let layout = GenerationGcsrLayout::for_generation(plan.generation);
    let gcsr_bar: u8 = if transport.bar_aperture_size(2).is_some() {
        2
    } else {
        0
    };
    transport.write_gcsr_u64(
        gcsr_bar,
        MmioOffset(layout.tc0.program_location.0),
        plan.tc_bootloader_hbm_addr.0,
    )?;
    transport.write_gcsr_u64(gcsr_bar, MmioOffset(layout.tc0.pc.0), 0)?;
    let mut total_imem = plan.tensorcore_bootloader.decompressed_imem_bytes;

    if let (Some(sc_boot), Some(sc_addr), Some(sc0)) = (
        plan.sparsecore_bootloader.as_ref(),
        plan.sc_bootloader_hbm_addr,
        layout.sparse_cores.first(),
    ) {
        transport.write_gcsr_u64(gcsr_bar, MmioOffset(sc0.program_location.0), sc_addr.0)?;
        total_imem = total_imem.saturating_add(sc_boot.decompressed_imem_bytes);
    }
    Ok(total_imem)
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! 100% line and branch unit tests for [`super`] continuation bootloader staging.

    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::hal::syscall::PhysicalMmioTransport;
    use crate::hal::{PosixKernelDriverBackend, SyscallProvider as _};
    use crate::types::{ByteSize, FileDescriptor};

    #[test]
    fn test_filetoc_bootloader_catalog_and_all_generations_mmio_staging() -> LibTpuResult<()> {
        let catalog = load_embedded_filetoc_bootloader_catalog()?;
        assert_eq!(catalog.len(), 51);

        // Error branches: malformed JSON, missing `entries`, wrong category counts, missing match
        assert!(parse_filetoc_bootloader_catalog_json("{broken").is_err());
        assert!(parse_filetoc_bootloader_catalog_json("{}").is_err());
        assert!(parse_filetoc_bootloader_catalog_json("{\"entries\":[]}").is_err());
        assert!(plan_continuation_bootloader_from_entries(&[], TpuGeneration::V6e, true).is_err());

        let posix = PosixKernelDriverBackend::new();
        for tpu_gen in [
            TpuGeneration::V2,
            TpuGeneration::V3,
            TpuGeneration::V4,
            TpuGeneration::V4Lite,
            TpuGeneration::V5e,
            TpuGeneration::V5p,
            TpuGeneration::V6e,
            TpuGeneration::V7x,
        ] {
            for megacore in [false, true] {
                let plan = plan_continuation_bootloader_staging(tpu_gen, megacore)?;
                assert!(plan.tensorcore_bootloader.decompressed_imem_bytes >= 4096);
                if matches!(
                    tpu_gen,
                    TpuGeneration::V5e
                        | TpuGeneration::V5p
                        | TpuGeneration::V6e
                        | TpuGeneration::V7x
                ) {
                    assert!(plan.gcsr_defaults.is_some());
                } else {
                    assert!(plan.gcsr_defaults.is_none());
                }
                if matches!(
                    tpu_gen,
                    TpuGeneration::V5p | TpuGeneration::V6e | TpuGeneration::V7x
                ) {
                    assert!(plan.sparsecore_bootloader.is_some());
                } else {
                    assert!(plan.sparsecore_bootloader.is_none());
                }
            }
        }

        // Stage over Gasket BAR2 (`V4`, `0x0403_*` fits in 80 MiB anonymous mmap)
        let v4_plan = plan_continuation_bootloader_staging(TpuGeneration::V4, true)?;
        let ap_v4_bar2 = posix.mmap_bar_aperture(FileDescriptor(-1), ByteSize(80 * 1024 * 1024))?;
        let transport_gasket = PhysicalMmioTransport::new(None, Some(ap_v4_bar2), None);
        let staged_v4 = stage_continuation_bootloader_over_mmio(&v4_plan, &transport_gasket)?;
        assert_eq!(staged_v4, 13_824);
        let _ = posix.munmap_device_region(ap_v4_bar2);

        // Stage over unified VFIO BAR0 (`V6e`, `4 GiB` anonymous virtual mapping — zero RSS until touched!)
        let v6e_plan = plan_continuation_bootloader_staging(TpuGeneration::V6e, true)?;
        let ap_v6e_bar0 =
            posix.mmap_bar_aperture(FileDescriptor(-1), ByteSize(4 * 1024 * 1024 * 1024))?;
        let transport_vfio = PhysicalMmioTransport::new(Some(ap_v6e_bar0), None, None);
        let staged_v6e = stage_continuation_bootloader_over_mmio(&v6e_plan, &transport_vfio)?;
        assert!(staged_v6e > v6e_plan.tensorcore_bootloader.decompressed_imem_bytes);
        let _ = posix.munmap_device_region(ap_v6e_bar0);

        Ok(())
    }
}
