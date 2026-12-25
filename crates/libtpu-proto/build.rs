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
const CSR_CACHE_VERSION: u32 = 3;

/// Computes the canonical Protobuf `lowerCamelCase` JSON field name for `field_name`.
///
/// # Arguments
///
/// * `field_name` - Protobuf `snake_case` field identifier.
#[must_use]
fn default_proto_json_name(field_name: &str) -> String {
    let mut out = String::with_capacity(field_name.len());
    let mut cap_next = false;
    for ch in field_name.chars() {
        if ch == '_' {
            cap_next = true;
        } else if cap_next {
            out.push(ch.to_ascii_uppercase());
            cap_next = false;
        } else {
            out.push(ch);
        }
    }
    out
}

/// Clears redundant default `json_name` strings across `msg` and its nested message types.
///
/// `prost-reflect` automatically synthesizes the identical `lowerCamelCase` `json_name` whenever
/// `FieldDescriptorProto::json_name` is `None`, while custom `[json_name = "..."]` overrides are preserved.
///
/// # Arguments
///
/// * `msg` - Mutable `DescriptorProto` message tree to compact in-place.
fn strip_default_json_names_in_msg(msg: &mut prost_types::DescriptorProto) {
    for field in &mut msg.field {
        if let (Some(fname), Some(jname)) = (field.name.as_deref(), field.json_name.as_deref())
            && default_proto_json_name(fname) == jname
        {
            field.json_name = None;
        }
    }
    for ext in &mut msg.extension {
        if let (Some(fname), Some(jname)) = (ext.name.as_deref(), ext.json_name.as_deref())
            && default_proto_json_name(fname) == jname
        {
            ext.json_name = None;
        }
    }
    for nested in &mut msg.nested_type {
        strip_default_json_names_in_msg(nested);
    }
}

/// Strips `source_code_info` and redundant default `json_name` fields from `file`.
///
/// # Arguments
///
/// * `file` - Mutable `FileDescriptorProto` to compact in-place.
fn strip_compile_only_file_descriptor_metadata(file: &mut prost_types::FileDescriptorProto) {
    file.source_code_info = None;
    for msg in &mut file.message_type {
        strip_default_json_names_in_msg(msg);
    }
    for ext in &mut file.extension {
        if let (Some(fname), Some(jname)) = (ext.name.as_deref(), ext.json_name.as_deref())
            && default_proto_json_name(fname) == jname
        {
            ext.json_name = None;
        }
    }
}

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

/// Generates `OUT_DIR/generated_proto_traits.rs` and Brotli-compressed message-name catalog for
/// `ProtoSchemaMessage`, returning the canonical `full_proto_name -> rust_type_path` bijection map.
///
/// # Arguments
///
/// * `fds` - Combined `FileDescriptorSet` covering all 744 `.proto` files.
/// * `cache_dir` - Shared `<target_dir>/proto-fds-cache` directory.
/// * `out_dir` - Cargo `OUT_DIR` directory to write `generated_proto_traits.rs` into.
///
/// # Errors
///
/// Returns [`std::io::Error`] if writing generated catalog files fails.
#[allow(clippy::too_many_lines)]
fn generate_proto_schema_traits(
    fds: &FileDescriptorSet,
    cache_dir: &Path,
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

    let names_joined = entries.keys().cloned().collect::<Vec<_>>().join("\n");
    let compressed_names =
        brotli_compress_cached(cache_dir, "proto_msg_names", names_joined.as_bytes())?;
    std::fs::write(
        out_dir.join("generated_proto_message_names.txt.br"),
        compressed_names,
    )?;
    let msg_count_hex = fmt_hex_u64(u64::try_from(entries.len()).unwrap_or(0));
    let _ = writeln!(
        code,
        "/// Total number of generated Protobuf messages across `protodesc_cold` and `libtpu_ext`."
    );
    let _ = writeln!(
        code,
        "pub const GENERATED_PROTO_MESSAGE_COUNT: usize = {msg_count_hex};"
    );
    let _ = writeln!(
        code,
        "/// Brotli-compressed newline-delimited list of all generated Protobuf message full names."
    );
    let _ = writeln!(
        code,
        "pub const EMBEDDED_GENERATED_PROTO_MESSAGE_NAMES_BROTLI: &[u8] = include_bytes!(concat!(env!(\"OUT_DIR\"), \"/generated_proto_message_names.txt.br\"));"
    );

    let _ = writeln!(
        code,
        "/// Sorted `(full_proto_name, rust_type_path)` bijection across all generated messages."
    );
    let _ = writeln!(code, "#[cfg(test)]");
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

/// Emits `generated_protodesc_catalog.rs` defining `PROTODESC_COLD_293_CATALOG_COUNT`.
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
    let count_hex = fmt_hex_u64(u64::try_from(fds.file.len()).unwrap_or(0));
    let cat = format!(
        "/// Total number of embedded `protodesc_cold` descriptor schemas in `libtpu.so`.\npub const PROTODESC_COLD_293_CATALOG_COUNT: usize = {count_hex};\n"
    );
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
        let mut writer = brotli::CompressorWriter::new(&mut compressed, 4096, 11, 24);
        std::io::Write::write_all(&mut writer, payload)?;
    }
    proto_codegen::atomic_write_cache_file(&cached_br, &compressed)?;
    Ok(compressed)
}

/// Encodes interned CSR register paths and parsed rows into a compact binary table for Brotli compression.
///
/// # Arguments
///
/// * `interned_names` - Deduplicated register path string pool.
/// * `rows` - Parsed `(gen_code, name_idx, bar, offset, width_bits, reset_val, access_code)` tuples.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
fn encode_compact_csr_catalog_binary(
    interned_names: &[String],
    rows: &[(u8, usize, u8, u64, u32, u64, u8)],
) -> Vec<u8> {
    let mut buf = Vec::with_capacity(interned_names.len() * 44 + rows.len() * 28 + 16);
    buf.extend_from_slice(&(interned_names.len() as u32).to_le_bytes());
    for name in interned_names {
        let bytes = name.as_bytes();
        buf.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
        buf.extend_from_slice(bytes);
    }
    buf.extend_from_slice(&(rows.len() as u32).to_le_bytes());
    for &(gen_code, name_idx, bar, off, width, rst, acc_code) in rows {
        buf.push(gen_code);
        buf.push(bar);
        buf.push(acc_code);
        buf.push(0);
        buf.extend_from_slice(&width.to_le_bytes());
        buf.extend_from_slice(&(name_idx as u32).to_le_bytes());
        buf.extend_from_slice(&off.to_le_bytes());
        buf.extend_from_slice(&rst.to_le_bytes());
    }
    buf
}

/// Renders `generated_csr_catalog.rs` embedding `csr_catalog_table.bin.br` with zero dynamic pointer relocations.
#[must_use]
fn render_generated_csr_catalog_rs() -> String {
    String::from(
        r#"/// Brotli-compressed binary CSR catalog table (`~9 KiB`, `0` dynamic relocations).
pub const EMBEDDED_CSR_CATALOG_TABLE_BROTLI: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/csr_catalog_table.bin.br"));

/// Decompresses [`EMBEDDED_CSR_CATALOG_TABLE_BROTLI`] into raw binary table bytes.
#[must_use]
pub fn decompress_embedded_csr_catalog_table() -> Vec<u8> {
    let mut raw = Vec::new();
    let mut dec = brotli::Decompressor::new(EMBEDDED_CSR_CATALOG_TABLE_BROTLI, 4096);
    let _ = std::io::Read::read_to_end(&mut dec, &mut raw);
    raw
}

/// Expands the lazily-decoded 8-generation `generated_csr_catalog_slice()` loader in the caller module.
#[macro_export]
macro_rules! define_generated_csr_catalog {
    () => {
        /// Decodes [`libtpu_proto::EMBEDDED_CSR_CATALOG_TABLE_BROTLI`] once into a static slice of [`CsrCatalogEntry`] records.
        fn generated_csr_catalog_slice() -> &'static [CsrCatalogEntry] {
            static DECODED: std::sync::OnceLock<Vec<CsrCatalogEntry>> = std::sync::OnceLock::new();
            DECODED.get_or_init(|| {
                let raw = libtpu_proto::decompress_embedded_csr_catalog_table();"#,
    ) + r#"
                let name_cnt = raw
                    .get(0..4)
                    .and_then(|s| <[u8; 4]>::try_from(s).ok())
                    .map_or(0, u32::from_le_bytes) as usize;
                let mut cur = 4_usize;
                let mut names: Vec<&'static str> = Vec::with_capacity(name_cnt);
                for _ in 0..name_cnt {
                    let slen = raw
                        .get(cur..cur + 2)
                        .and_then(|s| <[u8; 2]>::try_from(s).ok())
                        .map_or(0, u16::from_le_bytes) as usize;
                    cur += 2;
                    let s_bytes = raw.get(cur..cur + slen).unwrap_or(&[]);
                    cur += slen;
                    let owned = String::from_utf8_lossy(s_bytes).into_owned();
                    names.push(Box::leak(owned.into_boxed_str()));
                }
                let row_cnt = raw
                    .get(cur..cur + 4)
                    .and_then(|s| <[u8; 4]>::try_from(s).ok())
                    .map_or(0, u32::from_le_bytes) as usize;
                cur += 4;
                let mut entries = Vec::with_capacity(row_cnt);
                for _ in 0..row_cnt {
                    let rec = raw.get(cur..cur + 28).unwrap_or(&[0_u8; 28]);
                    cur += 28;
                    let generation = match rec[0] {
                        0 => TpuGeneration::V2,
                        1 => TpuGeneration::V3,
                        2 => TpuGeneration::V4,
                        3 => TpuGeneration::V4Lite,
                        4 => TpuGeneration::V5e,
                        5 => TpuGeneration::V5p,
                        6 => TpuGeneration::V6e,
                        _ => TpuGeneration::V7x,
                    };
                    let bar_index = rec[1];
                    let access = match rec[2] {
                        0 => CsrAccessPermission::ReadOnly,
                        1 => CsrAccessPermission::WriteOnly,
                        2 => CsrAccessPermission::WriteOneToClear,
                        _ => CsrAccessPermission::ReadWrite,
                    };
                    let width_bits = u32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]);
                    let name_idx = u32::from_le_bytes([rec[8], rec[9], rec[10], rec[11]]) as usize;
                    let byte_offset = u64::from_le_bytes([
                        rec[12], rec[13], rec[14], rec[15], rec[16], rec[17], rec[18], rec[19],
                    ]);
                    let reset_value = u64::from_le_bytes([
                        rec[20], rec[21], rec[22], rec[23], rec[24], rec[25], rec[26], rec[27],
                    ]);
                    entries.push(CsrCatalogEntry {
                        generation,
                        full_path: names.get(name_idx).copied().unwrap_or(""),
                        bar_index,
                        byte_offset,
                        width_bits,
                        reset_value,
                        access,
                    });
                }
                entries
            })
        }
    };
}
"#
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
    let tbl_cache = cache_dir.join(format!("csr_tbl_v{CSR_CACHE_VERSION}_{csr_digest}.bin.br"));
    let rendered = render_generated_csr_catalog_rs();
    std::fs::write(out_dir.join("generated_csr_catalog.rs"), &rendered)?;
    if let Ok(cached_tbl) = std::fs::read(&tbl_cache) {
        return std::fs::write(out_dir.join("csr_catalog_table.bin.br"), cached_tbl);
    }

    let mut interned_names: Vec<String> = Vec::with_capacity(2600);
    let mut name_to_idx: BTreeMap<String, usize> = BTreeMap::new();
    let mut rows: Vec<(u8, usize, u8, u64, u32, u64, u8)> = Vec::with_capacity(2800);

    let mut current_gen: u8 = 2;
    let mut pending_name = String::new();
    let mut pending_bar: u8 = 2;
    let mut pending_offset: u64 = 0;
    let mut pending_width: u32 = 64;
    let mut pending_reset: u64 = 0;

    for raw_line in raw_json.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("\"V2\":") {
            current_gen = 0;
        } else if trimmed.starts_with("\"V3\":") {
            current_gen = 1;
        } else if trimmed.starts_with("\"V4\":") {
            current_gen = 2;
        } else if trimmed.starts_with("\"V4Lite\":") {
            current_gen = 3;
        } else if trimmed.starts_with("\"V5e\":") {
            current_gen = 4;
        } else if trimmed.starts_with("\"V5p\":") {
            current_gen = 5;
        } else if trimmed.starts_with("\"V6e\":") {
            current_gen = 6;
        } else if trimmed.starts_with("\"V7x\":") {
            current_gen = 7;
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
            let access_code: u8 = match val {
                "RO" => 0,
                "WO" => 1,
                "W1C" | "RW1C" => 2,
                _ => 3,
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
                access_code,
            ));
        }
    }

    let raw_tbl = encode_compact_csr_catalog_binary(&interned_names, &rows);
    let compressed_tbl = brotli_compress_cached(cache_dir, "csr_tbl_bin", &raw_tbl)?;
    proto_codegen::atomic_write_cache_file(&tbl_cache, &compressed_tbl)?;
    std::fs::write(out_dir.join("csr_catalog_table.bin.br"), compressed_tbl)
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

    let mut stripped_golden_fds = golden_fds.clone();
    for file in &mut stripped_golden_fds.file {
        strip_compile_only_file_descriptor_metadata(file);
    }
    let golden_bytes = stripped_golden_fds.encode_to_vec();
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
            .map(|f| {
                let mut stripped = f.clone();
                strip_compile_only_file_descriptor_metadata(&mut stripped);
                stripped
            })
            .collect(),
    };
    let mut combined_wire_bytes = golden_bytes;
    combined_wire_bytes.extend_from_slice(&ext_only_fds.encode_to_vec());
    write_protodesc_catalog(&golden_fds, &out_dir)?;

    let compressed_fds =
        brotli_compress_cached(&cache_dir, "combined_fds_nojson_w24", &combined_wire_bytes)?;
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
    let bijection = generate_proto_schema_traits(&combined_fds, &cache_dir, &out_dir)?;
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
