//! Single-source-of-truth Protocol Buffers (`prost-build` + `protox` + `prost-reflect`) schemas,
//!
//! `protodesc_cold` catalog, `Riegeli`/`HighwayHash64` codecs, and Brotli CSR catalog for `libtpu-rs`.

#![cfg_attr(all(test, coverage_nightly), feature(coverage_attribute))]

use std::collections::BTreeSet;
use std::sync::OnceLock;

pub(crate) use libtpu_types::{error, types};

pub mod deepsea;
pub mod descriptor;
pub mod hlo;
pub mod megascale;
pub mod pjrt;
pub mod status_proto;
pub mod tpu;
pub mod xla_data;
pub mod xplane;

pub use deepsea::*;
pub use descriptor::*;
pub use hlo::*;
pub use megascale::*;
pub use pjrt::*;
pub use prost_types::Any as ProtobufAny;
pub use status_proto::*;
pub use tpu::*;
pub use xla_data::*;
pub use xplane::*;

include!(concat!(env!("OUT_DIR"), "/generated_csr_catalog.rs"));

/// Brotli-compressed representation of `docs/reverse_engineering/csr_register_map.json` (`~35 KiB` vs.
///
/// `2.6 MiB` raw JSON) containing the full 8-generation `DeepSea` hardware CSR catalog.
pub const EMBEDDED_CSR_REGISTER_MAP_BROTLI: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/csr_register_map.json.br"));

/// Lazily decompressed JSON text of [`EMBEDDED_CSR_REGISTER_MAP_BROTLI`].
static DECOMPRESSED_CSR_REGISTER_MAP_JSON: OnceLock<String> = OnceLock::new();

/// Decompresses and returns the full `csr_register_map.json` document from [`EMBEDDED_CSR_REGISTER_MAP_BROTLI`].
#[must_use]
pub fn embedded_csr_register_map_json() -> &'static str {
    DECOMPRESSED_CSR_REGISTER_MAP_JSON.get_or_init(|| {
        let mut out = Vec::new();
        let mut dec = brotli::Decompressor::new(EMBEDDED_CSR_REGISTER_MAP_BROTLI, 4096);
        let _ = std::io::Read::read_to_end(&mut dec, &mut out);
        String::from_utf8(out).unwrap_or_default()
    })
}

/// Canonical mapping from a `protodesc_cold` `.proto` path to a clean-room `.proto` filename.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalProtoPathMapping {
    /// Original embedded path in `protodesc_cold` (e.g., `"platforms/asic_sw/proto/core_dump.proto"`).
    pub embedded_path: String,
    /// Canonical `.proto` filename in `docs/reverse_engineering/protos/` (e.g., `"coredump.proto"`).
    pub canonical_filename: String,
    /// Whether the canonical target exists in [`global_descriptor_pool`].
    pub present_in_pool: bool,
}

/// Deterministic catalog entry for a `protodesc_cold` descriptor in `libtpu.so` or `sdk.abi3.so` (`ProtodescColdCatalogEntry`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProtodescColdCatalogEntry {
    /// Original embedded repository path in `protodesc_cold`.
    pub embedded_path: &'static str,
    /// Canonical `.proto` filename in `docs/reverse_engineering/protos/`.
    pub canonical_filename: &'static str,
    /// Protobuf package namespace (`package`).
    pub package: &'static str,
    /// Protobuf syntax version (`"proto2"` or `"proto3"`).
    pub syntax: &'static str,
}

include!(concat!(env!("OUT_DIR"), "/generated_protodesc_catalog.rs"));

/// Returns the deterministic catalog of all 738 embedded `protodesc_cold` descriptor schemas.
///
/// Decodes entries lazily from [`descriptor::embedded_file_descriptor_set_bytes`] with zero
/// duplicate `.rodata` strings or dynamic pointer relocations.
#[must_use]
pub fn protodesc_cold_293_catalog() -> &'static [ProtodescColdCatalogEntry] {
    static CATALOG: OnceLock<Vec<ProtodescColdCatalogEntry>> = OnceLock::new();
    CATALOG.get_or_init(|| {
        use prost::Message as _;
        let fds = prost_types::FileDescriptorSet::decode(embedded_file_descriptor_set_bytes())
            .unwrap_or_default();
        fds.file
            .into_iter()
            .map(|file| {
                let leaked_name: &'static str =
                    Box::leak(file.name.unwrap_or_default().into_boxed_str());
                let leaked_pkg: &'static str =
                    Box::leak(file.package.unwrap_or_default().into_boxed_str());
                let syntax = if file.syntax.as_deref() == Some("proto3") {
                    "proto3"
                } else {
                    "proto2"
                };
                ProtodescColdCatalogEntry {
                    embedded_path: leaked_name,
                    canonical_filename: leaked_name,
                    package: leaked_pkg,
                    syntax,
                }
            })
            .collect()
    })
}

/// Resolves an internal Google `.proto` path or unique basename to its canonical `.proto` path
/// in `docs/reverse_engineering/protos/`.
///
/// # Arguments
///
/// * `embedded_path` - Internal Google repository path or basename from `FileDescriptorProto.name`.
#[must_use]
pub fn resolve_embedded_proto_canonical_target(embedded_path: &str) -> String {
    let catalog = protodesc_cold_293_catalog();
    if catalog
        .iter()
        .any(|entry| entry.embedded_path == embedded_path)
    {
        return String::from(embedded_path);
    }
    let suffix = format!("/{embedded_path}");
    if let Some(entry) = catalog
        .iter()
        .find(|entry| entry.embedded_path.ends_with(&suffix))
    {
        return String::from(entry.canonical_filename);
    }
    String::from(embedded_path)
}

/// Cross-verifies a list of embedded Google `.proto` paths from `libtpu.so`'s `protodesc_cold`
/// section against the consolidated `.proto` files in [`global_descriptor_pool`].
///
/// # Arguments
///
/// * `embedded_paths` - Slice of embedded `.proto` path strings carved from `libtpu.so`.
#[must_use]
pub fn verify_protodesc_cold_293_closure(
    embedded_paths: &[&str],
) -> Vec<CanonicalProtoPathMapping> {
    let pool = global_descriptor_pool();
    let known_files: BTreeSet<String> = pool.files().map(|f| String::from(f.name())).collect();
    embedded_paths
        .iter()
        .map(|&path| {
            let canonical = resolve_embedded_proto_canonical_target(path);
            let present_in_pool = known_files.contains(&canonical);
            CanonicalProtoPathMapping {
                embedded_path: String::from(path),
                canonical_filename: canonical,
                present_in_pool,
            }
        })
        .collect()
}

/// Verifies that every entry in `catalog` (such as [`protodesc_cold_293_catalog`]) has both its `embedded_path` and its `canonical_filename` registered in
///
/// [`global_descriptor_pool`].
///
/// # Arguments
///
/// * `catalog` - Slice of [`ProtodescColdCatalogEntry`] records to verify.
///
/// # Errors
///
/// Returns [`error::LibTpuError::ProtoSchemaDriftError`] if any entry is missing from [`global_descriptor_pool`].
pub fn verify_protodesc_cold_293_catalog_closure(
    catalog: &[ProtodescColdCatalogEntry],
) -> error::LibTpuResult<usize> {
    let pool = global_descriptor_pool();
    let mut verified_count = 0_usize;
    for entry in catalog {
        if pool
            .get_file_by_name(entry.canonical_filename)
            .and_then(|_| pool.get_file_by_name(entry.embedded_path))
            .is_some()
        {
            verified_count += 1;
        } else {
            return Err(error::LibTpuError::ProtoSchemaDriftError {
                message_type: entry.embedded_path,
                field_name: String::from(entry.canonical_filename),
                reason: format!(
                    "canonical file '{}' or embedded path '{}' not found in global_descriptor_pool()",
                    entry.canonical_filename, entry.embedded_path
                ),
            });
        }
    }
    Ok(verified_count)
}

/// Schema roundtrip, bijection, Riegeli, HighwayHash64, and `proptest` verification suite.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[allow(clippy::too_many_lines)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
