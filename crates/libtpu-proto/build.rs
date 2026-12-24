//! Build script compiling the 738-file `protodesc_cold` catalog, SHA-256 cached Brotli
//!
//! `FileDescriptorSet` and CSR catalog artifacts, unified `generated_prost_schemas` re-exports
//! over `libtpu-proto-s0`..`s5`, and `generated_proto_sync_manifest.json`.

use prost::Message as _;
use prost_types::FileDescriptorSet;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Shared topological Protobuf shard planner, descriptor cache, and `prost-build` driver.
///
#[path = "../proto_codegen_shared.rs"]
pub mod proto_codegen;

/// Cache format version for interned CSR catalog and Brotli register map artifacts.
const CSR_CACHE_VERSION: u32 = 2;

/// Appends `ProtoSchemaId` implementations for `libtpu.ext.*` messages compiled inside `libtpu-core`.
///
/// # Arguments
///
/// * `fds` - Combined `FileDescriptorSet` covering all 744 `.proto` files.
/// * `code` - Output Rust source buffer.
fn append_local_proto_id_impls(fds: &FileDescriptorSet, code: &mut String) {
    let mut local_entries: BTreeMap<String, String> = BTreeMap::new();
    for file in &fds.file {
        let pkg = file.package.as_deref().unwrap_or("");
        if !proto_codegen::is_core_local_package(pkg) {
            continue;
        }
        let rust_pkg_mod = proto_codegen::package_to_rust_mod_path(pkg);
        for msg in &file.message_type {
            proto_codegen::collect_message_bijection_entries(
                pkg,
                &rust_pkg_mod,
                "generated_prost_schemas",
                msg,
                &mut local_entries,
            );
        }
    }
    for (full_name, rust_ty) in &local_entries {
        let _ = writeln!(
            code,
            "impl ::libtpu_proto_s0::ProtoSchemaId for {rust_ty} {{"
        );
        let _ = writeln!(
            code,
            "    const PROTO_FULL_NAME: &'static str = {full_name:?};"
        );
        let _ = writeln!(code, "    #[inline(never)]");
        let _ = writeln!(code, "    fn encode_vec_opt_z(&self) -> Vec<u8> {{");
        let _ = writeln!(
            code,
            "        <Self as ::prost::Message>::encode_to_vec(self)"
        );
        let _ = writeln!(code, "    }}");
        let _ = writeln!(code, "    #[inline(never)]");
        let _ = writeln!(
            code,
            "    fn decode_slice_opt_z(bytes: &[u8]) -> Result<Self, ::prost::DecodeError> {{"
        );
        let _ = writeln!(code, "        <Self as ::prost::Message>::decode(bytes)");
        let _ = writeln!(code, "    }}");
        let _ = writeln!(code, "}}");
    }
}

/// Generates `OUT_DIR/generated_proto_traits.rs` for `ProtoSchemaMessage` and schema catalogs,
/// returning the canonical `full_proto_name -> rust_type_path` bijection map.
///
/// # Arguments
///
/// * `fds` - Combined `FileDescriptorSet` covering all 744 `.proto` files.
/// * `out_dir` - Cargo `OUT_DIR` directory to write `generated_proto_traits.rs` into.
///
/// # Errors
///
/// Returns [`std::io::Error`] if writing `generated_proto_traits.rs` fails.
#[allow(clippy::too_many_lines)]
fn generate_proto_schema_traits(
    fds: &FileDescriptorSet,
    out_dir: &Path,
) -> std::io::Result<BTreeMap<String, String>> {
    let mut entries: BTreeMap<String, String> = BTreeMap::new();
    let mut pkg_reps: BTreeMap<String, (String, String)> = BTreeMap::new();

    for file in &fds.file {
        let pkg = file.package.as_deref().unwrap_or("");
        if pkg == "google.protobuf" {
            continue;
        }
        let rust_pkg_mod = proto_codegen::package_to_rust_mod_path(pkg);
        for msg in &file.message_type {
            proto_codegen::collect_message_bijection_entries(
                pkg,
                &rust_pkg_mod,
                "generated_prost_schemas",
                msg,
                &mut entries,
            );
            if !pkg_reps.contains_key(pkg)
                && !msg
                    .options
                    .as_ref()
                    .and_then(|o| o.map_entry)
                    .unwrap_or(false)
            {
                let msg_name = msg.name.as_deref().unwrap_or("");
                let full_name = if pkg.is_empty() {
                    String::from(msg_name)
                } else {
                    format!("{pkg}.{msg_name}")
                };
                if let Some(rust_ty) = entries.get(&full_name) {
                    pkg_reps.insert(String::from(pkg), (full_name, rust_ty.clone()));
                }
            }
        }
    }

    let mut code = String::with_capacity(entries.len() * 96 + 4096);
    append_local_proto_id_impls(fds, &mut code);
    let _ = writeln!(
        code,
        "impl<T: ::libtpu_proto_s0::ProtoSchemaId> ProtoSchemaMessage for T {{"
    );
    let _ = writeln!(
        code,
        "    const PROTO_FULL_NAME: &'static str = <T as ::libtpu_proto_s0::ProtoSchemaId>::PROTO_FULL_NAME;"
    );
    let _ = writeln!(code, "    fn encode_proto(&self) -> Vec<u8> {{");
    let _ = writeln!(
        code,
        "        <T as ::libtpu_proto_s0::ProtoSchemaId>::encode_vec_opt_z(self)"
    );
    let _ = writeln!(code, "    }}");
    let _ = writeln!(
        code,
        "    fn decode_proto(bytes: &[u8]) -> LibTpuResult<Self> {{"
    );
    let _ = writeln!(
        code,
        "        <T as ::libtpu_proto_s0::ProtoSchemaId>::decode_slice_opt_z(bytes)"
    );
    let _ = writeln!(
        code,
        "            .map_err(|err| map_proto_decode_error(<T as ::libtpu_proto_s0::ProtoSchemaId>::PROTO_FULL_NAME, &err))"
    );
    let _ = writeln!(code, "    }}");
    let _ = writeln!(code, "}}");

    let _ = writeln!(
        code,
        "/// Sorted slice of all generated Protobuf message full names across `protodesc_cold`."
    );
    let _ = writeln!(
        code,
        "pub const ALL_GENERATED_PROTO_MESSAGE_NAMES: &[&str] = &["
    );
    for full_name in entries.keys() {
        let _ = writeln!(code, "    {full_name:?},");
    }
    let _ = writeln!(code, "];");

    let _ = writeln!(
        code,
        "/// Sorted `(full_proto_name, rust_type_path)` bijection across all generated messages."
    );
    let _ = writeln!(
        code,
        "pub const ALL_GENERATED_PROTO_BIJECTION: &[(&str, &str)] = &["
    );
    for (full_name, rust_ty) in &entries {
        let _ = writeln!(code, "    ({full_name:?}, {rust_ty:?}),");
    }
    let _ = writeln!(code, "];");

    let _ = writeln!(
        code,
        "/// Tuple type for a generated `.proto` package test representative."
    );
    let _ = writeln!(code, "#[cfg(test)]");
    let _ = writeln!(
        code,
        "pub type GeneratedPackageRepresentative = (&'static str, &'static str, fn() -> LibTpuResult<()>, fn(&[u8]) -> LibTpuResult<Vec<u8>>);"
    );
    let _ = writeln!(
        code,
        "/// Representative `(package, full_message_name, verify_equiv_fn, typed_wire_roundtrip_fn)` for every generated `.proto` package."
    );
    let _ = writeln!(code, "#[cfg(test)]");
    let _ = writeln!(
        code,
        "pub const GENERATED_PACKAGE_REPRESENTATIVES: &[GeneratedPackageRepresentative] = &["
    );
    for (pkg, (full_name, rust_ty)) in &pkg_reps {
        let _ = writeln!(
            code,
            "    ({pkg:?}, {full_name:?}, verify_bidirectional_proto_struct_equivalence::<{rust_ty}>, roundtrip_proto_wire_bytes::<{rust_ty}>),"
        );
    }
    let _ = writeln!(code, "];");

    std::fs::write(out_dir.join("generated_proto_traits.rs"), code)?;
    Ok(entries)
}

/// Emits `generated_protodesc_catalog.rs` listing all 738 embedded `protodesc_cold` files.
///
/// # Arguments
///
/// * `fds` - Compiled `FileDescriptorSet` covering all 738 `.proto` files.
/// * `out_dir` - Cargo `OUT_DIR` directory to write `generated_protodesc_catalog.rs` into.
///
/// # Errors
///
/// Returns [`std::io::Error`] if writing `generated_protodesc_catalog.rs` fails.
fn write_protodesc_catalog(fds: &FileDescriptorSet, out_dir: &Path) -> std::io::Result<()> {
    let mut cat = String::with_capacity(fds.file.len() * 220);
    let _ = writeln!(
        cat,
        "/// Deterministic catalog of all 738 embedded `protodesc_cold` descriptor schemas in `libtpu.so`."
    );
    let _ = writeln!(
        cat,
        "pub const PROTODESC_COLD_293_CATALOG: &[ProtodescColdCatalogEntry] = &["
    );
    for file in &fds.file {
        let name = file.name.as_deref().unwrap_or("");
        let pkg = file.package.as_deref().unwrap_or("");
        let syn = match file.syntax.as_deref().unwrap_or("") {
            "proto3" => "proto3",
            _ => "proto2",
        };
        let _ = writeln!(cat, "    ProtodescColdCatalogEntry {{");
        let _ = writeln!(cat, "        embedded_path: {name:?},");
        let _ = writeln!(cat, "        canonical_filename: {name:?},");
        let _ = writeln!(cat, "        package: {pkg:?},");
        let _ = writeln!(cat, "        syntax: {syn:?},");
        let _ = writeln!(cat, "    }},");
    }
    let _ = writeln!(cat, "];");
    std::fs::write(out_dir.join("generated_protodesc_catalog.rs"), cat)
}

/// Formats a `u64` value as an underscore-grouped hex literal (`0x0000_0000_0042_2000`) satisfying
/// `-D clippy::unreadable-literal`.
///
/// # Arguments
///
/// * `val` - 64-bit unsigned integer to format.
#[must_use]
fn fmt_hex_u64(val: u64) -> String {
    format!(
        "0x{:04x}_{:04x}_{:04x}_{:04x}",
        (val >> 48) & 0xFFFF,
        (val >> 32) & 0xFFFF,
        (val >> 16) & 0xFFFF,
        val & 0xFFFF
    )
}

/// Brotli-compresses `payload` at quality `11` (`lgwin = 22`), returning cached bytes from
/// `<cache_dir>/<prefix>_<sha256>.br` whenever the input SHA-256 matches.
///
/// # Arguments
///
/// * `cache_dir` - Shared `<target_dir>/proto-fds-cache` directory.
/// * `prefix` - Artifact prefix distinguishing cache namespaces (`"fds"` or `"csr"`).
/// * `payload` - Uncompressed payload bytes.
///
/// # Errors
///
/// Returns [`std::io::Error`] if Brotli compression or cache file persistence fails.
fn brotli_compress_cached(
    cache_dir: &Path,
    prefix: &str,
    payload: &[u8],
) -> std::io::Result<Vec<u8>> {
    let digest = proto_codegen::sha256_hex(payload);
    let cached_br = cache_dir.join(format!("{prefix}_{digest}.br"));
    if let Ok(existing) = std::fs::read(&cached_br) {
        return Ok(existing);
    }
    let mut compressed = Vec::new();
    {
        let mut writer = brotli::CompressorWriter::new(&mut compressed, 4096, 11, 22);
        std::io::Write::write_all(&mut writer, payload)?;
    }
    proto_codegen::atomic_write_cache_file(&cached_br, &compressed)?;
    Ok(compressed)
}

/// Formats `generated_csr_catalog.rs` from interned CSR register paths and parsed rows.
///
/// # Arguments
///
/// * `interned_names` - Deduplicated register path string pool.
/// * `rows` - Parsed `(gen_lit, name_idx, bar, offset, width_bits, reset_val, access_lit)` tuples.
#[must_use]
fn render_generated_csr_catalog_rs(
    interned_names: &[String],
    rows: &[(&'static str, usize, u8, u64, u32, u64, &'static str)],
) -> String {
    let mut out = String::with_capacity(rows.len() * 145 + interned_names.len() * 125 + 512);
    let _ = writeln!(
        out,
        "/// Expands the pre-compiled static 8-generation `GENERATED_CSR_CATALOG` slice in the caller module."
    );
    let _ = writeln!(out, "#[macro_export]");
    let _ = writeln!(out, "macro_rules! define_generated_csr_catalog {{");
    let _ = writeln!(out, "    () => {{");
    for (idx, name) in interned_names.iter().enumerate() {
        let _ = writeln!(out, "        /// Interned CSR register path #{idx}.");
        let _ = writeln!(
            out,
            "        const CSR_INTERNED_PATH_{idx}: &str = {name:?};"
        );
    }
    let _ = writeln!(
        out,
        "        /// Pre-compiled static CSR register catalog across all 8 Cloud TPU generations (`V2..=V7x`)."
    );
    let _ = writeln!(
        out,
        "        const GENERATED_CSR_CATALOG: &[CsrCatalogEntry] = &["
    );
    for &(gen_lit, name_idx, bar, off, width, rst, acc_lit) in rows {
        let off_hex = fmt_hex_u64(off);
        let rst_hex = fmt_hex_u64(rst);
        let _ = writeln!(
            out,
            "            CsrCatalogEntry {{ generation: {gen_lit}, full_path: CSR_INTERNED_PATH_{name_idx}, bar_index: {bar}, byte_offset: {off_hex}, width_bits: {width}, reset_value: {rst_hex}, access: {acc_lit} }},"
        );
    }
    let _ = writeln!(out, "        ];");
    let _ = writeln!(out, "    }};");
    let _ = writeln!(out, "}}");
    out
}

/// Generates `OUT_DIR/generated_csr_catalog.rs` and `OUT_DIR/csr_register_map.json.br`.
///
/// Uses content-addressed SHA-256 caching so Brotli quality-`11` dictionary compression and JSON
/// interning only run when `csr_register_map.json` changes.
///
/// # Arguments
///
/// * `ws_root` - Workspace root directory.
/// * `cache_dir` - Shared `<target_dir>/proto-fds-cache` directory.
/// * `out_dir` - Cargo `OUT_DIR` directory receiving generated CSR artifacts.
///
/// # Errors
///
/// Returns [`std::io::Error`] if reading `csr_register_map.json` or writing generated files fails.
#[allow(clippy::too_many_lines)]
fn generate_interned_csr_catalog(
    ws_root: &Path,
    cache_dir: &Path,
    out_dir: &Path,
) -> std::io::Result<()> {
    let json_path = ws_root.join("docs/reverse_engineering/csr_register_map.json");
    println!("cargo:rerun-if-changed={}", json_path.display());
    let raw_json = std::fs::read_to_string(&json_path)?;

    let compressed = brotli_compress_cached(cache_dir, "csr_map", raw_json.as_bytes())?;
    std::fs::write(out_dir.join("csr_register_map.json.br"), compressed)?;

    let csr_digest = proto_codegen::sha256_hex(raw_json.as_bytes());
    let catalog_cache = cache_dir.join(format!("csr_catalog_v{CSR_CACHE_VERSION}_{csr_digest}.rs"));
    if let Ok(cached_rs) = std::fs::read(&catalog_cache) {
        return std::fs::write(out_dir.join("generated_csr_catalog.rs"), cached_rs);
    }

    let mut interned_names: Vec<String> = Vec::with_capacity(2600);
    let mut name_to_idx: BTreeMap<String, usize> = BTreeMap::new();
    let mut rows: Vec<(&'static str, usize, u8, u64, u32, u64, &'static str)> =
        Vec::with_capacity(2800);

    let mut current_gen = "TpuGeneration::V4";
    let mut pending_name = String::new();
    let mut pending_bar: u8 = 2;
    let mut pending_offset: u64 = 0;
    let mut pending_width: u32 = 64;
    let mut pending_reset: u64 = 0;

    for raw_line in raw_json.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("\"V2\":") {
            current_gen = "TpuGeneration::V2";
        } else if trimmed.starts_with("\"V3\":") {
            current_gen = "TpuGeneration::V3";
        } else if trimmed.starts_with("\"V4\":") {
            current_gen = "TpuGeneration::V4";
        } else if trimmed.starts_with("\"V4Lite\":") {
            current_gen = "TpuGeneration::V4Lite";
        } else if trimmed.starts_with("\"V5e\":") {
            current_gen = "TpuGeneration::V5e";
        } else if trimmed.starts_with("\"V5p\":") {
            current_gen = "TpuGeneration::V5p";
        } else if trimmed.starts_with("\"V6e\":") {
            current_gen = "TpuGeneration::V6e";
        } else if trimmed.starts_with("\"V7x\":") {
            current_gen = "TpuGeneration::V7x";
        } else if let Some(rest) = trimmed.strip_prefix("\"name\": \"") {
            pending_name = String::from(rest.trim_end_matches("\","));
        } else if let Some(rest) = trimmed.strip_prefix("\"bar\": ") {
            pending_bar = rest.trim_end_matches(',').parse::<u8>().unwrap_or(2);
        } else if let Some(rest) = trimmed.strip_prefix("\"offset\": \"") {
            let val = rest.trim_end_matches("\",");
            let hex = val.strip_prefix("0x").unwrap_or(val);
            pending_offset = u64::from_str_radix(hex, 16).unwrap_or(0);
        } else if let Some(rest) = trimmed.strip_prefix("\"width_bits\": ") {
            pending_width = rest.trim_end_matches(',').parse::<u32>().unwrap_or(64);
        } else if let Some(rest) = trimmed.strip_prefix("\"reset_value\": \"") {
            let val = rest.trim_end_matches("\",");
            let hex = val.strip_prefix("0x").unwrap_or(val);
            pending_reset = u64::from_str_radix(hex, 16).unwrap_or(0);
        } else if let Some(rest) = trimmed.strip_prefix("\"access\": \"") {
            let val = rest.trim_end_matches(',').trim_end_matches('"');
            let access_lit = match val {
                "RO" => "CsrAccessPermission::ReadOnly",
                "WO" => "CsrAccessPermission::WriteOnly",
                "W1C" | "RW1C" => "CsrAccessPermission::WriteOneToClear",
                _ => "CsrAccessPermission::ReadWrite",
            };
            let name_idx = if let Some(&idx) = name_to_idx.get(&pending_name) {
                idx
            } else {
                let idx = interned_names.len();
                interned_names.push(pending_name.clone());
                name_to_idx.insert(pending_name.clone(), idx);
                idx
            };
            rows.push((
                current_gen,
                name_idx,
                pending_bar,
                pending_offset,
                pending_width,
                pending_reset,
                access_lit,
            ));
        }
    }

    let rendered = render_generated_csr_catalog_rs(&interned_names, &rows);
    proto_codegen::atomic_write_cache_file(&catalog_cache, rendered.as_bytes())?;
    std::fs::write(out_dir.join("generated_csr_catalog.rs"), rendered)
}

/// Entrypoint for `libtpu-core` `cargo` build script execution.
///
/// # Errors
///
/// Returns [`std::io::Error`] if `protox` or `prost-build` fails to compile the `.proto` schemas.
fn main() -> std::io::Result<()> {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap_or_default());
    proto_codegen::clean_stale_generated_rs(&out_dir)?;

    let ws_root = proto_codegen::resolve_workspace_root(&manifest_dir);
    let cache_dir = proto_codegen::resolve_proto_cache_dir(&out_dir)?;
    let (golden_fds, combined_fds, fds_sha256) =
        proto_codegen::load_golden_and_combined_fds_cached(&manifest_dir, &out_dir)?;

    let golden_bytes = golden_fds.encode_to_vec();
    let golden_prefix_len = golden_bytes.len();
    let golden_names: BTreeSet<&str> = golden_fds
        .file
        .iter()
        .filter_map(|f| f.name.as_deref())
        .collect();
    let ext_only_fds = FileDescriptorSet {
        file: combined_fds
            .file
            .iter()
            .filter(|f| f.name.as_deref().is_none_or(|n| !golden_names.contains(n)))
            .cloned()
            .collect(),
    };
    let mut combined_wire_bytes = golden_bytes;
    combined_wire_bytes.extend_from_slice(&ext_only_fds.encode_to_vec());
    write_protodesc_catalog(&golden_fds, &out_dir)?;

    let compressed_fds = brotli_compress_cached(&cache_dir, "combined_fds", &combined_wire_bytes)?;
    std::fs::write(
        out_dir.join("libtpu_combined_file_descriptor_set.bin.br"),
        &compressed_fds,
    )?;
    let prefix_hex = fmt_hex_u64(u64::try_from(golden_prefix_len).unwrap_or(0));
    std::fs::write(
        out_dir.join("generated_fds_prefix_len.rs"),
        format!(
            "/// Byte length of the base 738-file `protodesc_cold` prefix inside [`embedded_combined_file_descriptor_set_bytes`].\npub const EMBEDDED_GOLDEN_FDS_PREFIX_LEN: usize = {prefix_hex};\n"
        ),
    )?;
    generate_interned_csr_catalog(&ws_root, &cache_dir, &out_dir)?;

    let pkg_to_shard = proto_codegen::compute_package_shards(&combined_fds);
    let shard_manifests = proto_codegen::load_all_shard_manifests(
        &combined_fds,
        &pkg_to_shard,
        &fds_sha256,
        &cache_dir,
    )?;
    let core_manifest = proto_codegen::compile_core_local_packages(
        &combined_fds,
        &pkg_to_shard,
        &fds_sha256,
        &out_dir,
    )?;
    proto_codegen::write_core_reexport_include_from_manifests(
        &combined_fds,
        &pkg_to_shard,
        &shard_manifests,
        &out_dir,
    )?;
    let bijection = generate_proto_schema_traits(&combined_fds, &out_dir)?;
    proto_codegen::write_proto_sync_manifest(
        &fds_sha256,
        &bijection,
        &shard_manifests,
        &core_manifest,
        &out_dir,
        &cache_dir,
    )?;
    Ok(())
}
