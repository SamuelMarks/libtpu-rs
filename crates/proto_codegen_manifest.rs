//! Generated `prost` `.rs` manifest parser, shard builder, and re-export tree emitter.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Extracts quoted substring immediately following `key = "` inside `attr_line`.
///
/// # Arguments
///
/// * `attr_line` - Trimmed `#[prost(...)]` attribute line.
/// * `key` - Attribute key (`"tag"` or `"tags"`).
#[must_use]
pub(super) fn extract_prost_quoted_attr<'a>(attr_line: &'a str, key: &str) -> Option<&'a str> {
    let mut remain = attr_line;
    while let Some(pos) = remain.find(key) {
        let before_ok = pos == 0
            || !remain[..pos]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        let after = &remain[pos + key.len()..];
        let trimmed_after = after.trim_start();
        if before_ok
            && let Some(eq_rest) = trimmed_after.strip_prefix('=')
            && let Some(q_rest) = eq_rest.trim_start().strip_prefix('"')
            && let Some(end_q) = q_rest.find('"')
        {
            return Some(&q_rest[..end_q]);
        }
        remain = after;
    }
    None
}

/// Parses `pub mod <ident> {` or `pub struct <ident> {` header identifier from a trimmed line.
///
/// # Arguments
///
/// * `trimmed` - Trimmed Rust source line containing `{`.
/// * `prefix` - Exact keyword prefix (`"pub mod "` or `"pub struct "`).
#[must_use]
#[allow(clippy::too_many_lines)]
pub(super) fn extract_block_header_ident<'a>(trimmed: &'a str, prefix: &str) -> Option<&'a str> {
    let rest = trimmed.strip_prefix(prefix)?;
    let ident_len = rest
        .chars()
        .take_while(|&c| c.is_ascii_alphanumeric() || c == '_' || c == '#')
        .map(char::len_utf8)
        .sum();
    if ident_len == 0 {
        return None;
    }
    let ident = &rest[..ident_len];
    if rest[ident_len..].trim_start().starts_with('{') {
        Some(ident)
    } else {
        None
    }
}

/// Parses `prost::Message` structs, field tags, and `prost::Enumeration` counts from one `<pkg>.rs`.
///
/// # Arguments
///
/// * `pkg_stem` - Generated `.rs` file stem (`"_"` for empty package or `"xla.service"`).
/// * `rs_text` - Full generated Rust source of `<pkg>.rs`.
/// * `struct_tags` - Output map accumulating `generated_prost_schemas::... -> {tag: field_name}`.
#[must_use]
pub fn parse_generated_prost_package_rs(
    pkg_stem: &str,
    rs_text: &str,
    struct_tags: &mut BTreeMap<String, BTreeMap<i32, String>>,
) -> usize {
    let pkg_mods: Vec<String> = if pkg_stem == "_" {
        Vec::new()
    } else {
        pkg_stem
            .split('.')
            .map(|seg| {
                if RUST_RAW_KEYWORDS.contains(&seg) {
                    format!("r#{seg}")
                } else {
                    String::from(seg)
                }
            })
            .collect()
    };

    let mut enum_count = 0_usize;
    let mut scope: Vec<(&'static str, String)> = Vec::new();
    let mut pending_msg = false;
    let mut pending_tags: Vec<i32> = Vec::new();

    for raw_line in rs_text.lines() {
        let s = raw_line.trim();
        if s.starts_with("#[derive(") {
            if s.contains("Message") {
                pending_msg = true;
            } else if s.contains("Enumeration") {
                enum_count += 1;
            }
        } else if s.starts_with("#[prost(") {
            if let Some(tag_str) = extract_prost_quoted_attr(s, "tag")
                && let Ok(tag_num) = tag_str.parse::<i32>()
            {
                pending_tags.push(tag_num);
            }
            if let Some(tags_str) = extract_prost_quoted_attr(s, "tags") {
                for tok in tags_str.split(',') {
                    let clean = tok.trim();
                    if !clean.is_empty()
                        && clean.chars().all(|c| c.is_ascii_digit())
                        && let Ok(tag_num) = clean.parse::<i32>()
                    {
                        pending_tags.push(tag_num);
                    }
                }
            }
        }

        let opens = s.chars().filter(|&c| c == '{').count();
        let closes = s.chars().filter(|&c| c == '}').count();
        if opens > 0 {
            if let Some(mod_ident) = extract_block_header_ident(s, "pub mod ") {
                scope.push(("mod", String::from(mod_ident)));
            } else if pending_msg
                && let Some(st_ident) = extract_block_header_ident(s, "pub struct ")
            {
                let mut parts = Vec::with_capacity(2 + pkg_mods.len() + scope.len());
                parts.push(String::from("generated_prost_schemas"));
                parts.extend(pkg_mods.iter().cloned());
                for (kind, name) in &scope {
                    if *kind == "mod" {
                        parts.push(name.clone());
                    }
                }
                parts.push(String::from(st_ident));
                let rpath = parts.join("::");
                struct_tags.entry(rpath.clone()).or_default();
                scope.push(("struct", rpath));
            } else {
                scope.push(("other", String::new()));
            }
            pending_msg = false;
            pending_tags.clear();
        } else if scope.last().is_some_and(|(k, _)| *k == "struct")
            && let Some(after_pub) = s.strip_prefix("pub ")
            && let Some((raw_field, _)) = after_pub.split_once(':')
        {
            let fname = raw_field.trim().trim_start_matches("r#");
            if let Some((_, rpath)) = scope.last()
                && let Some(entry) = struct_tags.get_mut(rpath)
            {
                for &tag_num in &pending_tags {
                    entry.insert(tag_num, String::from(fname));
                }
            }
            pending_tags.clear();
        } else if !s.starts_with("#[") && !s.starts_with("///") {
            pending_tags.clear();
        }

        if closes > 0 {
            let new_len = scope.len().saturating_sub(closes);
            scope.truncate(new_len);
        }
    }
    enum_count
}

/// Extracts column-0 `pub struct`, `pub enum`, and `pub mod` identifiers from a `prost-build`
/// package `.rs` source string.
///
/// # Arguments
///
/// * `content` - Generated `<pkg>.rs` file contents.
#[must_use]
pub(super) fn extract_top_level_prost_idents_from_str(content: &str) -> Vec<String> {
    let mut idents: BTreeSet<String> = BTreeSet::new();
    for line in content.lines() {
        for prefix in ["pub struct ", "pub enum ", "pub mod "] {
            if let Some(rest) = line.strip_prefix(prefix) {
                let ident: String = rest
                    .chars()
                    .take_while(|&c| c.is_ascii_alphanumeric() || c == '_' || c == '#')
                    .collect();
                if !ident.is_empty() {
                    idents.insert(ident);
                }
            }
        }
    }
    idents.into_iter().collect()
}

/// Builds a [`ShardCodegenManifest`] from the owned packages' generated `<pkg>.rs` files in `out_dir`.
///
/// # Arguments
///
/// * `shard_index` - Zero-based shard index (`0..NUM_PROTO_SHARDS`) or `NUM_PROTO_SHARDS` for core local.
/// * `fds_sha256` - SHA-256 hex digest of `.proto` inputs.
/// * `owned_pkgs` - Sorted set of Protobuf package names owned by this unit.
/// * `out_dir` - Unit Cargo `OUT_DIR` containing generated `<pkg>.rs` files.
///
/// # Errors
///
/// Returns [`std::io::Error`] if reading any existing generated `<pkg>.rs` file fails.
pub fn collect_unit_codegen_manifest(
    shard_index: usize,
    fds_sha256: &str,
    owned_pkgs: &BTreeSet<String>,
    out_dir: &Path,
) -> std::io::Result<ShardCodegenManifest> {
    let mut hasher = Sha256::new();
    let mut owned_rs_files = Vec::new();
    let mut package_top_idents = BTreeMap::new();
    let mut struct_tags = BTreeMap::new();
    let mut enum_count = 0_usize;

    for pkg in owned_pkgs {
        let fname = package_to_prost_filename(pkg);
        let rs_path = out_dir.join(&fname);
        if !rs_path.is_file() {
            continue;
        }
        let rs_text = std::fs::read_to_string(&rs_path)?;
        hasher.update((fname.len() as u64).to_le_bytes());
        hasher.update(fname.as_bytes());
        hasher.update((rs_text.len() as u64).to_le_bytes());
        hasher.update(rs_text.as_bytes());

        let top_idents = extract_top_level_prost_idents_from_str(&rs_text);
        if !top_idents.is_empty() {
            package_top_idents.insert(pkg.clone(), top_idents);
        }
        let stem = fname.strip_suffix(".rs").unwrap_or(&fname);
        enum_count += parse_generated_prost_package_rs(stem, &rs_text, &mut struct_tags);
        owned_rs_files.push(fname);
    }

    Ok(ShardCodegenManifest {
        shard_index,
        fds_sha256: String::from(fds_sha256),
        out_dir: out_dir.to_string_lossy().into_owned(),
        owned_rs_files,
        rs_files_sha256: bytes_to_hex(&hasher.finalize()),
        package_top_idents,
        struct_tags,
        enum_count,
    })
}

/// Returns the cache file path for shard `shard_index` and `.proto` digest `fds_sha256`.
///
/// # Arguments
///
/// * `cache_dir` - Shared `<target_dir>/proto-fds-cache` directory.
/// * `shard_index` - Zero-based shard index in `0..NUM_PROTO_SHARDS`.
/// * `fds_sha256` - SHA-256 hex digest of `.proto` inputs.
#[must_use]
pub fn shard_manifest_cache_path(
    cache_dir: &Path,
    shard_index: usize,
    fds_sha256: &str,
) -> PathBuf {
    cache_dir.join(format!("shard_{shard_index}_{fds_sha256}.json"))
}

/// Compiles `prost-build` output for a specific shard into `out_dir` and returns its manifest.
///
/// # Arguments
///
/// * `shard_index` - Zero-based shard index in `0..NUM_PROTO_SHARDS`.
/// * `combined_fds` - Combined `FileDescriptorSet` covering all 744 `.proto` files.
/// * `pkg_to_shard` - Topological package-to-shard assignment map.
/// * `fds_sha256` - SHA-256 hex digest of `.proto` inputs.
/// * `out_dir` - Destination directory for `prost-build` output.
///
/// # Errors
///
/// Returns [`std::io::Error`] if `prost-build` or manifest collection fails.
pub(super) fn compile_shard_into_dir(
    shard_index: usize,
    combined_fds: &FileDescriptorSet,
    pkg_to_shard: &BTreeMap<String, usize>,
    fds_sha256: &str,
    out_dir: &Path,
) -> std::io::Result<ShardCodegenManifest> {
    let mut extern_map: BTreeMap<String, String> = BTreeMap::new();
    let mut shard_files = Vec::new();
    let mut owned_pkgs: BTreeSet<String> = BTreeSet::new();
    for file in &combined_fds.file {
        let pkg = file.package.as_deref().unwrap_or("");
        if is_core_local_package(pkg) {
            continue;
        }
        if pkg == "google.protobuf" {
            shard_files.push(file.clone());
            continue;
        }
        let assigned = pkg_to_shard.get(pkg).copied().unwrap_or(0);
        if assigned == shard_index {
            owned_pkgs.insert(String::from(pkg));
        }
        if assigned <= shard_index {
            shard_files.push(file.clone());
        }
        if assigned < shard_index {
            let rust_mod = package_to_rust_mod_path(pkg);
            let crate_prefix = if rust_mod.is_empty() {
                format!("::libtpu_proto_s{assigned}")
            } else {
                format!("::libtpu_proto_s{assigned}::{rust_mod}")
            };
            for enm in &file.enum_type {
                collect_extern_enum(pkg, &crate_prefix, enm, &mut extern_map);
            }
            for msg in &file.message_type {
                collect_extern_message(pkg, &crate_prefix, msg, &mut extern_map);
            }
        }
    }

    let mut config = prost_build::Config::new();
    config.out_dir(out_dir);
    config.btree_map(["."]);
    for eq_ty in EXTRA_EQ_TYPES {
        config.type_attribute(eq_ty, "#[derive(Eq)]");
    }
    for (fq_proto, fq_rust) in &extern_map {
        config.extern_path(fq_proto, fq_rust);
    }
    config.include_file("generated_shard_include.rs");
    config.compile_fds(FileDescriptorSet { file: shard_files })?;
    if !out_dir.join("generated_shard_include.rs").exists() {
        std::fs::write(out_dir.join("generated_shard_include.rs"), "")?;
    }
    ensure_doc_comments_in_generated_rs(out_dir, "generated_shard_include.rs")?;

    collect_unit_codegen_manifest(shard_index, fds_sha256, &owned_pkgs, out_dir)
}

/// Compiles a single topological Protobuf shard crate (`libtpu-proto-s{shard_index}`).
///
/// # Arguments
///
/// * `shard_index` - Zero-based shard index in `0..NUM_PROTO_SHARDS`.
///
/// # Errors
///
/// Returns [`std::io::Error`] if `protox`, `prost-build`, or `OUT_DIR` file emission fails.
pub fn build_proto_shard(shard_index: usize) -> std::io::Result<()> {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap_or_default());
    clean_stale_generated_rs(&out_dir)?;

    let (_golden_fds, combined_fds, fds_sha256) =
        load_golden_and_combined_fds_cached(&manifest_dir, &out_dir)?;
    let pkg_to_shard = compute_package_shards(&combined_fds);
    let shard_manifest = compile_shard_into_dir(
        shard_index,
        &combined_fds,
        &pkg_to_shard,
        &fds_sha256,
        &out_dir,
    )?;

    let cache_dir = resolve_proto_cache_dir(&out_dir)?;
    let manifest_json = serde_json::to_string(&shard_manifest).map_err(std::io::Error::other)?;
    atomic_write_cache_file(
        &shard_manifest_cache_path(&cache_dir, shard_index, &fds_sha256),
        manifest_json.as_bytes(),
    )?;

    let trait_path = if shard_index == 0 {
        "crate::ProtoSchemaId"
    } else {
        "::libtpu_proto_s0::ProtoSchemaId"
    };
    let mut entries: BTreeMap<String, String> = BTreeMap::new();
    for file in &combined_fds.file {
        let pkg = file.package.as_deref().unwrap_or("");
        if pkg == "google.protobuf" || is_core_local_package(pkg) {
            continue;
        }
        if pkg_to_shard.get(pkg).copied().unwrap_or(0) != shard_index {
            continue;
        }
        let rust_mod = package_to_rust_mod_path(pkg);
        for msg in &file.message_type {
            collect_message_bijection_entries(pkg, &rust_mod, "crate", msg, &mut entries);
        }
    }
    let mut trait_code = String::with_capacity(entries.len() * 360);
    for (full_name, rust_ty) in &entries {
        let _ = writeln!(trait_code, "impl {trait_path} for {rust_ty} {{");
        let _ = writeln!(
            trait_code,
            "    const PROTO_FULL_NAME: &'static str = {full_name:?};"
        );
        let _ = writeln!(trait_code, "    #[inline(never)]");
        let _ = writeln!(trait_code, "    fn encode_vec_opt_z(&self) -> Vec<u8> {{");
        let _ = writeln!(
            trait_code,
            "        <Self as ::prost::Message>::encode_to_vec(self)"
        );
        let _ = writeln!(trait_code, "    }}");
        let _ = writeln!(trait_code, "    #[inline(never)]");
        let _ = writeln!(
            trait_code,
            "    fn decode_slice_opt_z(bytes: &[u8]) -> Result<Self, ::prost::DecodeError> {{"
        );
        let _ = writeln!(
            trait_code,
            "        <Self as ::prost::Message>::decode(bytes)"
        );
        let _ = writeln!(trait_code, "    }}");
        let _ = writeln!(trait_code, "}}");
    }
    std::fs::write(out_dir.join("generated_shard_traits.rs"), trait_code)?;
    Ok(())
}

/// Loads cached [`ShardCodegenManifest`]s for `0..NUM_PROTO_SHARDS`, reconstructing into a
/// cache directory on demand if any shard cache file was manually deleted.
///
/// # Arguments
///
/// * `combined_fds` - Combined `FileDescriptorSet` covering all 744 `.proto` files.
/// * `pkg_to_shard` - Topological package-to-shard assignment map.
/// * `fds_sha256` - SHA-256 hex digest of `.proto` inputs.
/// * `cache_dir` - Shared `<target_dir>/proto-fds-cache` directory.
///
/// # Errors
///
/// Returns [`std::io::Error`] if reconstructing a missing shard manifest fails.
pub fn load_all_shard_manifests(
    combined_fds: &FileDescriptorSet,
    pkg_to_shard: &BTreeMap<String, usize>,
    fds_sha256: &str,
    cache_dir: &Path,
) -> std::io::Result<Vec<ShardCodegenManifest>> {
    let mut manifests = Vec::with_capacity(NUM_PROTO_SHARDS);
    for shard_idx in 0..NUM_PROTO_SHARDS {
        let path = shard_manifest_cache_path(cache_dir, shard_idx, fds_sha256);
        if let Ok(raw) = std::fs::read_to_string(&path)
            && let Ok(parsed) = serde_json::from_str::<ShardCodegenManifest>(&raw)
            && Path::new(&parsed.out_dir).is_dir()
        {
            manifests.push(parsed);
            continue;
        }
        let fallback_dir = cache_dir.join(format!("reconstructed_s{shard_idx}_{fds_sha256}"));
        std::fs::create_dir_all(&fallback_dir)?;
        clean_stale_generated_rs(&fallback_dir)?;
        let rebuilt = compile_shard_into_dir(
            shard_idx,
            combined_fds,
            pkg_to_shard,
            fds_sha256,
            &fallback_dir,
        )?;
        let json = serde_json::to_string(&rebuilt).map_err(std::io::Error::other)?;
        atomic_write_cache_file(&path, json.as_bytes())?;
        manifests.push(rebuilt);
    }
    Ok(manifests)
}

/// Compiles ONLY the `libtpu.ext.*` local packages into `out_dir` (referencing `libtpu-proto-s0..s5`
/// via `extern_path`) and returns the core unit's [`ShardCodegenManifest`].
///
/// # Arguments
///
/// * `combined_fds` - Combined `FileDescriptorSet` covering all 744 `.proto` files.
/// * `pkg_to_shard` - Topological package-to-shard assignment map.
/// * `fds_sha256` - SHA-256 hex digest of `.proto` inputs.
/// * `out_dir` - `libtpu-core` (or `libtpu-proto`) Cargo `OUT_DIR`.
///
/// # Errors
///
/// Returns [`std::io::Error`] if `prost-build` fails to compile `libtpu.ext.*` schemas.
pub fn compile_core_local_packages(
    combined_fds: &FileDescriptorSet,
    pkg_to_shard: &BTreeMap<String, usize>,
    fds_sha256: &str,
    out_dir: &Path,
) -> std::io::Result<ShardCodegenManifest> {
    let mut extern_map: BTreeMap<String, String> = BTreeMap::new();
    let mut local_pkgs: BTreeSet<String> = BTreeSet::new();
    for file in &combined_fds.file {
        let pkg = file.package.as_deref().unwrap_or("");
        if pkg == "google.protobuf" {
            continue;
        }
        if is_core_local_package(pkg) {
            local_pkgs.insert(String::from(pkg));
            continue;
        }
        let assigned = pkg_to_shard.get(pkg).copied().unwrap_or(0);
        let rust_mod = package_to_rust_mod_path(pkg);
        let crate_prefix = if rust_mod.is_empty() {
            format!("::libtpu_proto_s{assigned}")
        } else {
            format!("::libtpu_proto_s{assigned}::{rust_mod}")
        };
        for enm in &file.enum_type {
            collect_extern_enum(pkg, &crate_prefix, enm, &mut extern_map);
        }
        for msg in &file.message_type {
            collect_extern_message(pkg, &crate_prefix, msg, &mut extern_map);
        }
    }

    let mut config = prost_build::Config::new();
    config.out_dir(out_dir);
    config.btree_map(["."]);
    for eq_ty in EXTRA_EQ_TYPES {
        config.type_attribute(eq_ty, "#[derive(Eq)]");
    }
    for (fq_proto, fq_rust) in &extern_map {
        config.extern_path(fq_proto, fq_rust);
    }
    config.include_file("generated_proto_include.rs");
    config.compile_fds(combined_fds.clone())?;
    ensure_doc_comments_in_generated_rs(out_dir, "generated_proto_include.rs")?;

    collect_unit_codegen_manifest(NUM_PROTO_SHARDS, fds_sha256, &local_pkgs, out_dir)
}

/// Tree node representing a Rust module segment in the unified `generated_prost_schemas` facade.
#[derive(Default)]
pub(super) struct ReexportModuleNode {
    /// Optional `(shard_index, rust_mod_path, top_level_idents)` when re-exported from a shard crate.
    pub(super) leaf_reexport: Option<(usize, String, Vec<String>)>,
    /// Optional local `OUT_DIR` `.rs` filename when compiled directly inside `libtpu-core`.
    pub(super) local_include_file: Option<String>,
    /// Nested child package segments.
    pub(super) children: BTreeMap<String, Self>,
}

impl ReexportModuleNode {
    /// Recursively inserts a package's re-exported items into the module hierarchy.
    ///
    /// # Arguments
    ///
    /// * `segments` - Remaining `snake_case` Rust module segments.
    /// * `shard_idx` - Owning shard index `0..NUM_PROTO_SHARDS`.
    /// * `rust_mod` - Full `::`-joined Rust module path inside the shard crate.
    /// * `items` - Top-level `pub struct` / `pub enum` / `pub mod` identifiers in the package.
    pub(super) fn insert(
        &mut self,
        segments: &[String],
        shard_idx: usize,
        rust_mod: String,
        items: Vec<String>,
    ) {
        if let Some((first, rest)) = segments.split_first() {
            self.children
                .entry(first.clone())
                .or_default()
                .insert(rest, shard_idx, rust_mod, items);
        } else {
            self.leaf_reexport = Some((shard_idx, rust_mod, items));
        }
    }

    /// Recursively inserts a locally compiled `OUT_DIR` `.rs` file into the module hierarchy.
    ///
    /// # Arguments
    ///
    /// * `segments` - Remaining `snake_case` Rust module segments.
    /// * `filename` - Generated `.rs` filename in `libtpu-core` `OUT_DIR`.
    pub(super) fn insert_local(&mut self, segments: &[String], filename: String) {
        if let Some((first, rest)) = segments.split_first() {
            self.children
                .entry(first.clone())
                .or_default()
                .insert_local(rest, filename);
        } else {
            self.local_include_file = Some(filename);
        }
    }

    /// Recursively emits `pub mod` and `pub use` / `include!` statements into `out`.
    ///
    /// # Arguments
    ///
    /// * `out` - Destination Rust source buffer.
    /// * `depth` - Current indentation depth.
    pub(super) fn emit(&self, out: &mut String, depth: usize) {
        let indent = "    ".repeat(depth);
        if let Some(ref fname) = self.local_include_file {
            let _ = writeln!(
                out,
                "{indent}include!(concat!(env!(\"OUT_DIR\"), \"/{fname}\"));"
            );
        }
        if let Some((shard_idx, ref rust_mod, ref items)) = self.leaf_reexport
            && !items.is_empty()
        {
            let joined = items.join(", ");
            if rust_mod.is_empty() {
                let _ = writeln!(
                    out,
                    "{indent}pub use ::libtpu_proto_s{shard_idx}::{{{joined}}};"
                );
            } else {
                let _ = writeln!(
                    out,
                    "{indent}pub use ::libtpu_proto_s{shard_idx}::{rust_mod}::{{{joined}}};"
                );
            }
        }
        for (seg, child) in &self.children {
            let _ = writeln!(out, "{indent}/// Generated protobuf package module.");
            let _ = writeln!(out, "{indent}pub mod {seg} {{");
            child.emit(out, depth + 1);
            let _ = writeln!(out, "{indent}}}");
        }
    }
}

/// Emits `generated_proto_include.rs` re-exporting all 6 pre-compiled shard crates into the canonical `generated_prost_schemas` module tree using pre-extracted shard
///
/// package manifests.
///
/// # Arguments
///
/// * `fds` - Combined `FileDescriptorSet` covering all 744 `.proto` files.
/// * `pkg_to_shard` - Deterministic package-to-shard map.
/// * `shard_manifests` - Loaded [`ShardCodegenManifest`] slice for shards `0..NUM_PROTO_SHARDS`.
/// * `out_dir` - Target `OUT_DIR` receiving `generated_proto_include.rs`.
///
/// # Errors
///
/// Returns [`std::io::Error`] if writing `generated_proto_include.rs` fails.
pub fn write_core_reexport_include_from_manifests(
    fds: &FileDescriptorSet,
    pkg_to_shard: &BTreeMap<String, usize>,
    shard_manifests: &[ShardCodegenManifest],
    out_dir: &Path,
) -> std::io::Result<()> {
    let mut root = ReexportModuleNode::default();
    let mut seen_pkgs: BTreeSet<String> = BTreeSet::new();
    for file in &fds.file {
        let pkg = file.package.as_deref().unwrap_or("");
        if pkg == "google.protobuf" || !seen_pkgs.insert(String::from(pkg)) {
            continue;
        }
        let segments: Vec<String> = if pkg.is_empty() {
            Vec::new()
        } else {
            pkg.split('.').map(prost_to_snake).collect()
        };
        if is_core_local_package(pkg) {
            root.insert_local(&segments, package_to_prost_filename(pkg));
            continue;
        }
        let shard_idx = pkg_to_shard.get(pkg).copied().unwrap_or(0);
        let items = shard_manifests
            .get(shard_idx)
            .and_then(|m| m.package_top_idents.get(pkg))
            .cloned()
            .unwrap_or_default();
        if items.is_empty() {
            continue;
        }
        let rust_mod = package_to_rust_mod_path(pkg);
        root.insert(&segments, shard_idx, rust_mod, items);
    }

    let mut out = String::with_capacity(16_384);
    root.emit(&mut out, 0);
    std::fs::write(out_dir.join("generated_proto_include.rs"), out)
}

/// Emits `OUT_DIR/generated_proto_sync_manifest.json` and updates
/// `<cache_dir>/latest_prost_out_dir.txt` for `< 0.15s` `proto-sync` verification.
///
/// # Arguments
///
/// * `fds_sha256` - SHA-256 hex digest of `.proto` inputs.
/// * `bijection_entries` - Canonical `full_proto_name -> rust_type_path` bijection table.
/// * `shard_manifests` - Loaded [`ShardCodegenManifest`] slice for shards `0..NUM_PROTO_SHARDS`.
/// * `core_manifest` - Local `libtpu.ext.*` [`ShardCodegenManifest`].
/// * `out_dir` - Target `OUT_DIR` containing `generated_proto_traits.rs`.
/// * `cache_dir` - Shared `<target_dir>/proto-fds-cache` directory.
///
/// # Errors
///
/// Returns [`std::io::Error`] if serializing or writing the manifest fails.
pub fn write_proto_sync_manifest(
    fds_sha256: &str,
    bijection_entries: &BTreeMap<String, String>,
    shard_manifests: &[ShardCodegenManifest],
    core_manifest: &ShardCodegenManifest,
    out_dir: &Path,
    cache_dir: &Path,
) -> std::io::Result<()> {
    let mut rpath_to_fqn: BTreeMap<&str, &str> = BTreeMap::new();
    for (fqn, rpath) in bijection_entries {
        rpath_to_fqn.insert(rpath.as_str(), fqn.as_str());
    }

    let mut combined_hasher = Sha256::new();
    let traits_bytes = std::fs::read(out_dir.join("generated_proto_traits.rs"))?;
    combined_hasher.update((traits_bytes.len() as u64).to_le_bytes());
    combined_hasher.update(&traits_bytes);

    let mut units = Vec::with_capacity(NUM_PROTO_SHARDS + 1);
    let mut all_struct_tags: BTreeMap<String, BTreeMap<i32, String>> = BTreeMap::new();
    let mut rust_enums = 0_usize;

    for (idx, sm) in shard_manifests.iter().enumerate() {
        let unit_label = format!("s{idx}");
        combined_hasher.update(unit_label.as_bytes());
        combined_hasher.update(sm.rs_files_sha256.as_bytes());
        units.push(ManifestUnitDigest {
            unit: unit_label,
            out_dir: sm.out_dir.clone(),
            owned_rs_files: sm.owned_rs_files.clone(),
            rs_files_sha256: sm.rs_files_sha256.clone(),
        });
        rust_enums += sm.enum_count;
        for (rpath, tags) in &sm.struct_tags {
            all_struct_tags.insert(rpath.clone(), tags.clone());
        }
    }

    combined_hasher.update(b"core");
    combined_hasher.update(core_manifest.rs_files_sha256.as_bytes());
    units.push(ManifestUnitDigest {
        unit: String::from("core"),
        out_dir: core_manifest.out_dir.clone(),
        owned_rs_files: core_manifest.owned_rs_files.clone(),
        rs_files_sha256: core_manifest.rs_files_sha256.clone(),
    });
    rust_enums += core_manifest.enum_count;
    for (rpath, tags) in &core_manifest.struct_tags {
        all_struct_tags.insert(rpath.clone(), tags.clone());
    }

    let mut mapped_structs: BTreeMap<String, (String, BTreeMap<i32, String>)> = BTreeMap::new();
    let mut unregistered_structs: Vec<String> = Vec::new();
    for (rpath, tags) in all_struct_tags {
        let sname = rpath.rsplit("::").next().unwrap_or(&rpath).to_owned();
        if let Some(&fqn) = rpath_to_fqn.get(rpath.as_str()) {
            mapped_structs.insert(String::from(fqn), (sname, tags));
        } else {
            unregistered_structs.push(sname);
        }
    }

    let manifest = GeneratedProtoSyncManifest {
        schema_version: PROTO_CACHE_SCHEMA_VERSION,
        fds_sha256: String::from(fds_sha256),
        combined_rs_sha256: bytes_to_hex(&combined_hasher.finalize()),
        units,
        rust_enums,
        unregistered_structs,
        mapped_structs,
    };
    let manifest_json = serde_json::to_string(&manifest).map_err(std::io::Error::other)?;
    std::fs::write(
        out_dir.join("generated_proto_sync_manifest.json"),
        manifest_json.as_bytes(),
    )?;
    atomic_write_cache_file(
        &cache_dir.join("latest_prost_out_dir.txt"),
        out_dir.to_string_lossy().as_bytes(),
    )?;
    Ok(())
}
