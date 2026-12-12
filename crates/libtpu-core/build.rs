//! Build script compiling the 738-file `protodesc_cold` catalog, embedded binary
//! `FileDescriptorSet` artifacts, 1:1 `OUT_DIR` `.rs` verification files, and unified
//! `generated_prost_schemas` re-exports over `libtpu-proto-s0`..`s5`.

use prost::Message as _;
use prost_types::FileDescriptorSet;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Shared topological Protobuf shard planner and `prost-build` driver.
#[path = "../proto_codegen_shared.rs"]
pub mod proto_codegen;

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
        let _ = writeln!(code, "}}");
    }
}

/// Generates `OUT_DIR/generated_proto_traits.rs` for `ProtoSchemaMessage` and schema catalogs.
///
/// # Arguments
///
/// * `fds` - Combined `FileDescriptorSet` covering all 744 `.proto` files.
/// * `out_dir` - Cargo `OUT_DIR` directory to write `generated_proto_traits.rs` into.
///
/// # Errors
///
/// Returns [`std::io::Error`] if writing `generated_proto_traits.rs` fails.
fn generate_proto_schema_traits(fds: &FileDescriptorSet, out_dir: &Path) -> std::io::Result<()> {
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

    std::fs::write(out_dir.join("generated_proto_traits.rs"), code)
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
fn fmt_hex_u64(val: u64) -> String {
    format!(
        "0x{:04x}_{:04x}_{:04x}_{:04x}",
        (val >> 48) & 0xFFFF,
        (val >> 32) & 0xFFFF,
        (val >> 16) & 0xFFFF,
        val & 0xFFFF
    )
}

/// Emits `OUT_DIR/generated_csr_catalog.rs` from interned CSR register paths and parsed rows.
///
/// # Arguments
///
/// * `interned_names` - Deduplicated register path string pool.
/// * `rows` - Parsed `(gen_lit, name_idx, bar, offset, width_bits, reset_val, access_lit)` tuples.
/// * `out_dir` - Cargo `OUT_DIR` directory.
///
/// # Errors
///
/// Returns [`std::io::Error`] if writing `generated_csr_catalog.rs` fails.
fn write_generated_csr_catalog_rs(
    interned_names: &[String],
    rows: &[(&'static str, usize, u8, u64, u32, u64, &'static str)],
    out_dir: &Path,
) -> std::io::Result<()> {
    let mut out = String::with_capacity(rows.len() * 140 + interned_names.len() * 120);
    for (idx, name) in interned_names.iter().enumerate() {
        let _ = writeln!(out, "/// Interned CSR register path #{idx}.");
        let _ = writeln!(out, "const CSR_INTERNED_PATH_{idx}: &str = {name:?};");
    }
    let _ = writeln!(
        out,
        "/// Pre-compiled static CSR register catalog across all 8 Cloud TPU generations (`V2..=V7x`)."
    );
    let _ = writeln!(out, "const GENERATED_CSR_CATALOG: &[CsrCatalogEntry] = &[");
    for &(gen_lit, name_idx, bar, off, width, rst, acc_lit) in rows {
        let off_hex = fmt_hex_u64(off);
        let rst_hex = fmt_hex_u64(rst);
        let _ = writeln!(
            out,
            "    CsrCatalogEntry {{ generation: {gen_lit}, full_path: CSR_INTERNED_PATH_{name_idx}, bar_index: {bar}, byte_offset: {off_hex}, width_bits: {width}, reset_value: {rst_hex}, access: {acc_lit} }},"
        );
    }
    let _ = writeln!(out, "];");
    std::fs::write(out_dir.join("generated_csr_catalog.rs"), out)
}

/// Generates `OUT_DIR/generated_csr_catalog.rs` and `OUT_DIR/csr_register_map.json.br` by
/// interning shared CSR register path strings across all 8 generations and Brotli-compressing
/// `docs/reverse_engineering/csr_register_map.json`.
///
/// # Arguments
///
/// * `manifest_dir` - `CARGO_MANIFEST_DIR` of `libtpu-core`.
/// * `out_dir` - Cargo `OUT_DIR` directory receiving generated CSR artifacts.
///
/// # Errors
///
/// Returns [`std::io::Error`] if reading `csr_register_map.json` or writing generated files fails.
fn generate_interned_csr_catalog(manifest_dir: &Path, out_dir: &Path) -> std::io::Result<()> {
    let json_path = manifest_dir.join("../../docs/reverse_engineering/csr_register_map.json");
    println!("cargo:rerun-if-changed={}", json_path.display());
    let raw_json = std::fs::read_to_string(&json_path)?;

    let mut compressed = Vec::new();
    {
        let mut writer = brotli::CompressorWriter::new(&mut compressed, 4096, 11, 22);
        std::io::Write::write_all(&mut writer, raw_json.as_bytes())?;
    }
    std::fs::write(out_dir.join("csr_register_map.json.br"), compressed)?;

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

    write_generated_csr_catalog_rs(&interned_names, &rows, out_dir)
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

    let (golden_fds, combined_fds) = proto_codegen::load_golden_and_combined_fds(&manifest_dir)?;
    let golden_bytes = golden_fds.encode_to_vec();
    let golden_prefix_len = golden_bytes.len();
    let golden_names: std::collections::BTreeSet<&str> = golden_fds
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

    let mut compressed_fds = Vec::new();
    {
        let mut writer = brotli::CompressorWriter::new(&mut compressed_fds, 4096, 11, 22);
        std::io::Write::write_all(&mut writer, &combined_wire_bytes)?;
    }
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
    generate_interned_csr_catalog(&manifest_dir, &out_dir)?;

    // Emit canonical `<pkg>.rs` files into `libtpu-core` OUT_DIR for 1:1 `proto-sync` auditing,
    // then overwrite `generated_proto_include.rs` with zero-cost re-exports from `libtpu-proto-s0..s5`.
    let mut config = prost_build::Config::new();
    config.btree_map(["."]);
    for eq_ty in proto_codegen::EXTRA_EQ_TYPES {
        config.type_attribute(eq_ty, "#[derive(Eq)]");
    }
    config.include_file("generated_proto_include.rs");
    config.compile_fds(combined_fds.clone())?;
    proto_codegen::ensure_doc_comments_in_generated_rs(&out_dir, "generated_proto_include.rs")?;

    let pkg_to_shard = proto_codegen::compute_package_shards(&combined_fds);
    proto_codegen::write_core_reexport_include(&combined_fds, &pkg_to_shard, &out_dir)?;
    generate_proto_schema_traits(&combined_fds, &out_dir)?;
    Ok(())
}
