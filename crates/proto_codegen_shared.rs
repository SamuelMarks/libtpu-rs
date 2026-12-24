//! Shared `protox` + `prost-build` topological shard planner, descriptor cache, and code generator.
//!
//! Partitions all 744 `.proto` schemas (`738` carved `protodesc_cold` files + `6` `libtpu_ext`
//! schemas) across `NUM_PROTO_SHARDS` workspace crates using Tarjan's strongly-connected
//! components algorithm, caches compiled `FileDescriptorSet` artifacts keyed by SHA-256 under
//! `target/proto-fds-cache/`, and emits deterministic `generated_proto_sync_manifest.json`
//! metadata for sub-second `proto-sync` verification.
#![allow(unused_imports)]

use heck::{ToSnakeCase, ToUpperCamelCase};
use prost::Message as _;
use prost_types::{DescriptorProto, EnumDescriptorProto, FileDescriptorSet};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Total number of topological Protobuf workspace shard crates (`libtpu-proto-s0`..`s5`).
pub const NUM_PROTO_SHARDS: usize = 6;

/// Soft message-count threshold per non-leaf shard before advancing to the next shard.
pub(super) const NON_LEAF_SHARD_TARGET_MSGS: usize = 1250;

/// Schema version tag embedded in `proto-fds-cache` filenames and `generated_proto_sync_manifest.json`.
pub const PROTO_CACHE_SCHEMA_VERSION: u32 = 1;

/// Types receiving an extra `#[derive(Eq)]` attribute in `prost-build`.
pub const EXTRA_EQ_TYPES: &[&str] = &[
    ".libtpu.ext.deepsea.LloBundleScheduleProto",
    ".libtpu.ext.deepsea.LloSoftwarePipelineScheduleProto",
    ".libtpu.ext.deepsea.SiliconKernelCaptureProto",
    ".libtpu.ext.megascale.MegascaleCongestionControlConfigProto",
];

/// Rust strict keywords escaped as `r#<kw>` in package module segments.
pub(super) const RUST_RAW_KEYWORDS: &[&str] = &[
    "as", "async", "await", "break", "const", "continue", "crate", "dyn", "else", "enum", "extern",
    "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub", "ref",
    "return", "self", "static", "struct", "super", "trait", "type", "unsafe", "use", "where",
    "while",
];

/// Cached metadata emitted by `build_proto_shard` for downstream re-exports and `proto-sync`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ShardCodegenManifest {
    /// Zero-based shard index (`0..NUM_PROTO_SHARDS`).
    pub shard_index: usize,
    /// SHA-256 hex digest of all `.proto` source inputs.
    pub fds_sha256: String,
    /// Absolute path to the shard crate's `OUT_DIR`.
    pub out_dir: String,
    /// Sorted `<pkg>.rs` filenames owned by this shard.
    pub owned_rs_files: Vec<String>,
    /// SHA-256 hex digest over all owned `<pkg>.rs` files in `out_dir`.
    pub rs_files_sha256: String,
    /// Top-level `pub struct` / `pub enum` / `pub mod` identifiers per owned Protobuf package.
    pub package_top_idents: BTreeMap<String, Vec<String>>,
    /// Parsed `generated_prost_schemas::...` struct field tags (`rust_path -> {tag: field_name}`).
    pub struct_tags: BTreeMap<String, BTreeMap<i32, String>>,
    /// Count of `#[derive(..., Enumeration, ...)]` items across owned `<pkg>.rs` files.
    pub enum_count: usize,
}

/// Per-crate `OUT_DIR` digest record inside [`GeneratedProtoSyncManifest`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ManifestUnitDigest {
    /// Unit label (`"s0"`..`"s5"` or `"core"`).
    pub unit: String,
    /// Absolute path to the unit's Cargo `OUT_DIR`.
    pub out_dir: String,
    /// Sorted `<pkg>.rs` filenames owned by this unit.
    pub owned_rs_files: Vec<String>,
    /// SHA-256 hex digest over the unit's owned `<pkg>.rs` files.
    pub rs_files_sha256: String,
}

/// Unified `proto-sync` manifest emitted into `OUT_DIR/generated_proto_sync_manifest.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GeneratedProtoSyncManifest {
    /// Manifest format version (`PROTO_CACHE_SCHEMA_VERSION`).
    pub schema_version: u32,
    /// SHA-256 hex digest of all `.proto` source inputs compiled by `protox`.
    pub fds_sha256: String,
    /// Combined SHA-256 hex digest over all unit `rs_files_sha256` digests and `generated_proto_traits.rs`.
    pub combined_rs_sha256: String,
    /// Per-unit `(out_dir, owned_rs_files, rs_files_sha256)` records for tamper-evident verification.
    pub units: Vec<ManifestUnitDigest>,
    /// Total `prost::Enumeration` count across all 6 shards + core local packages.
    pub rust_enums: usize,
    /// Any `prost::Message` struct names missing from `ALL_GENERATED_PROTO_BIJECTION`.
    pub unregistered_structs: Vec<String>,
    /// Canonical `full_proto_name -> (rust_struct_name, {field_tag: rust_field_name})` map.
    pub mapped_structs: BTreeMap<String, (String, BTreeMap<i32, String>)>,
}

/// Formats a byte slice (such as a SHA-256 digest) as lowercase hexadecimal.
///
/// # Arguments
///
/// * `bytes` - Raw byte slice to encode as lowercase hex.
#[must_use]
pub fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let hi = char::from_digit(u32::from(b >> 4), 16).unwrap_or('0');
        let lo = char::from_digit(u32::from(b & 0x0F), 16).unwrap_or('0');
        out.push(hi);
        out.push(lo);
    }
    out
}

/// Computes the full 64-character lowercase SHA-256 hex digest of `payload`.
///
/// # Arguments
///
/// * `payload` - Input byte slice to hash.
#[must_use]
pub fn sha256_hex(payload: &[u8]) -> String {
    let digest = Sha256::digest(payload);
    bytes_to_hex(&digest)
}

/// Resolves the shared `<target_dir>/proto-fds-cache` directory from a Cargo `OUT_DIR`.
///
/// # Arguments
///
/// * `out_dir` - Cargo `OUT_DIR` path for the active build script.
///
/// # Errors
///
/// Returns [`std::io::Error`] if creating the cache directory fails.
pub fn resolve_proto_cache_dir(out_dir: &Path) -> std::io::Result<PathBuf> {
    let mut target_root: Option<PathBuf> = None;
    for ancestor in out_dir.ancestors() {
        if ancestor.file_name().and_then(|s| s.to_str()) == Some("build") {
            if let Some(profile_dir) = ancestor.parent() {
                target_root = Some(profile_dir.parent().unwrap_or(profile_dir).to_path_buf());
            }
            break;
        }
    }
    let cache_dir = target_root
        .unwrap_or_else(|| out_dir.to_path_buf())
        .join("proto-fds-cache");
    std::fs::create_dir_all(&cache_dir)?;
    Ok(cache_dir)
}

/// Atomically writes `bytes` to `dest` via a process-unique temporary file rename.
///
/// # Arguments
///
/// * `dest` - Final cache file path.
/// * `bytes` - Raw bytes to persist atomically.
///
/// # Errors
///
/// Returns [`std::io::Error`] if creating parent directories, writing, or renaming fails.
pub fn atomic_write_cache_file(dest: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let pid = std::process::id();
    let stack_salt = std::ptr::from_ref(&pid) as usize;
    let file_name = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");
    let tmp_path = dest.with_file_name(format!(".{file_name}.{pid}.{stack_salt:x}.tmp"));
    std::fs::write(&tmp_path, bytes)?;
    match std::fs::rename(&tmp_path, dest) {
        Ok(()) => Ok(()),
        Err(err) if dest.exists() => {
            let _ = std::fs::remove_file(&tmp_path);
            let _ = err;
            Ok(())
        }
        Err(err) => {
            let _ = std::fs::remove_file(&tmp_path);
            Err(err)
        }
    }
}

/// Resolves the workspace root directory by walking ancestors of `manifest_dir`.
///
/// # Arguments
///
/// * `manifest_dir` - Crate `CARGO_MANIFEST_DIR` path.
#[must_use]
pub fn resolve_workspace_root(manifest_dir: &Path) -> PathBuf {
    for ancestor in manifest_dir.ancestors() {
        if ancestor.join("Cargo.toml").is_file()
            && ancestor.join("docs/reverse_engineering/protos").is_dir()
        {
            return ancestor.to_path_buf();
        }
    }
    manifest_dir
        .parent()
        .and_then(Path::parent)
        .unwrap_or(manifest_dir)
        .to_path_buf()
}

/// Sanitizes a Rust identifier following `prost-build`'s exact keyword and leading-digit rules.
///
/// # Arguments
///
/// * `raw` - Candidate Rust identifier produced by `heck` case conversion.
#[must_use]
pub fn prost_sanitize_identifier(raw: &str) -> String {
    match raw {
        "as" | "break" | "const" | "continue" | "else" | "enum" | "false" | "fn" | "for" | "if"
        | "impl" | "in" | "let" | "loop" | "match" | "mod" | "move" | "mut" | "pub" | "ref"
        | "return" | "static" | "struct" | "trait" | "true" | "type" | "unsafe" | "use"
        | "where" | "while" | "dyn" | "abstract" | "become" | "box" | "do" | "final" | "macro"
        | "override" | "priv" | "typeof" | "unsized" | "virtual" | "yield" | "async" | "await"
        | "try" | "gen" => format!("r#{raw}"),
        "_" | "super" | "self" | "Self" | "extern" | "crate" => format!("{raw}_"),
        s if s.chars().next().is_some_and(char::is_numeric) => format!("_{raw}"),
        _ => String::from(raw),
    }
}

/// Converts a Protobuf identifier to `prost-build`'s `snake_case` Rust module/field identifier.
///
/// # Arguments
///
/// * `ident` - Raw Protobuf package segment or message name.
#[must_use]
pub fn prost_to_snake(ident: &str) -> String {
    prost_sanitize_identifier(&ident.to_snake_case())
}

/// Converts a Protobuf identifier to `prost-build`'s `UpperCamelCase` Rust type identifier.
///
/// # Arguments
///
/// * `ident` - Raw Protobuf message or enum name.
#[must_use]
pub fn prost_to_upper_camel(ident: &str) -> String {
    prost_sanitize_identifier(&ident.to_upper_camel_case())
}

/// Converts a dotted Protobuf package name into its `::`-joined Rust module path.
///
/// # Arguments
///
/// * `pkg` - Protobuf package string (may be empty).
#[must_use]
pub fn package_to_rust_mod_path(pkg: &str) -> String {
    if pkg.is_empty() {
        String::new()
    } else {
        pkg.split('.')
            .map(prost_to_snake)
            .collect::<Vec<_>>()
            .join("::")
    }
}

/// Converts a dotted Protobuf package name into the `.rs` filename emitted by `prost-build`.
///
/// # Arguments
///
/// * `pkg` - Protobuf package string (may be empty).
#[must_use]
pub fn package_to_prost_filename(pkg: &str) -> String {
    if pkg.is_empty() {
        String::from("_.rs")
    } else {
        let joined = pkg
            .split('.')
            .map(prost_to_snake)
            .collect::<Vec<_>>()
            .join(".");
        format!("{joined}.rs")
    }
}

/// Recursively collects all `.proto` file paths under `dir` and registers `cargo:rerun-if-changed`.
///
/// # Arguments
///
/// * `dir` - Directory to traverse recursively.
/// * `out_files` - Output vector receiving discovered `.proto` paths.
///
/// # Errors
///
/// Returns [`std::io::Error`] if reading `dir` or any subdirectory fails.
pub(super) fn collect_proto_files_recursively(
    dir: &Path,
    out_files: &mut Vec<PathBuf>,
) -> std::io::Result<()> {
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|res| res.ok().map(|e| e.path()))
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_proto_files_recursively(&path, out_files)?;
        } else if path.extension().and_then(|s| s.to_str()) == Some("proto") {
            println!("cargo:rerun-if-changed={}", path.display());
            out_files.push(path);
        }
    }
    Ok(())
}

/// Removes stale `.rs` and `.json` files in `out_dir` prior to `prost-build` code generation.
///
/// # Arguments
///
/// * `out_dir` - Cargo `OUT_DIR` directory containing generated Rust artifacts.
///
/// # Errors
///
/// Returns [`std::io::Error`] if enumerating or removing stale generated files in `out_dir` fails.
pub fn clean_stale_generated_rs(out_dir: &Path) -> std::io::Result<()> {
    if !out_dir.exists() {
        return Ok(());
    }
    for entry in std::fs::read_dir(out_dir)? {
        let path = entry?.path();
        let ext = path.extension().and_then(|s| s.to_str());
        if matches!(ext, Some("rs" | "json")) {
            std::fs::remove_file(path)?;
        }
    }
    Ok(())
}

/// Returns `true` if `pkg` is a `libtpu.ext.*` schema compiled locally in `libtpu-core`.
///
/// # Arguments
///
/// * `pkg` - Dotted Protobuf package name.
#[must_use]
pub fn is_core_local_package(pkg: &str) -> bool {
    pkg == "libtpu" || pkg.starts_with("libtpu.")
}

/// Injects rustdoc comments onto every `prost-build` item in `out_dir`.
///
/// # Arguments
///
/// * `out_dir` - Cargo `OUT_DIR` directory containing `prost-build` generated `.rs` files.
/// * `include_filename` - Name of the `prost-build` module include file to document.
///
/// # Errors
///
/// Returns [`std::io::Error`] if reading or writing generated `.rs` files in `out_dir` fails.
pub fn ensure_doc_comments_in_generated_rs(
    out_dir: &Path,
    include_filename: &str,
) -> std::io::Result<()> {
    for entry in std::fs::read_dir(out_dir)? {
        let path = entry?.path();
        if path.extension().and_then(|s| s.to_str()) != Some("rs") {
            continue;
        }
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if fname == include_filename {
            let raw_inc = std::fs::read_to_string(&path)?;
            let mut doc_inc = String::with_capacity(raw_inc.len() + 4096);
            for line in raw_inc.lines() {
                if line.trim_start().starts_with("pub mod ") {
                    let indent: String = line.chars().take_while(|c| c.is_whitespace()).collect();
                    let _ = writeln!(doc_inc, "{indent}/// Generated protobuf package module.");
                }
                let _ = writeln!(doc_inc, "{line}");
            }
            std::fs::write(&path, doc_inc)?;
            continue;
        }
        if fname.starts_with("generated_") {
            continue;
        }

        let raw = std::fs::read_to_string(&path)?;
        let mut out = String::with_capacity(raw.len() + 4096);
        let mut pending_docs: Vec<String> = Vec::new();
        let mut pending_attrs: Vec<String> = Vec::new();
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("///") || trimmed.starts_with("//!") {
                pending_docs.push(String::from(line));
                continue;
            }
            if trimmed.starts_with("#[") {
                pending_attrs.push(String::from(line));
                continue;
            }
            let is_item = trimmed.starts_with("pub struct ")
                || trimmed.starts_with("pub enum ")
                || trimmed.starts_with("pub mod ")
                || trimmed.starts_with("pub type ")
                || (trimmed.starts_with("pub ") && trimmed.contains(": "))
                || (!pending_attrs.is_empty()
                    && !trimmed.is_empty()
                    && !trimmed.starts_with('}')
                    && !trimmed.starts_with("//"))
                || (trimmed.contains(" = ") && trimmed.ends_with(','));

            if is_item {
                let indent: String = line.chars().take_while(|c| c.is_whitespace()).collect();
                let _ = writeln!(out, "{indent}/// Generated protobuf schema item.");
                pending_docs.clear();
            }
            for doc_line in std::mem::take(&mut pending_docs) {
                let safe_doc = doc_line.replace('[', "(").replace(']', ")");
                let _ = writeln!(out, "{safe_doc}");
            }
            for attr_line in std::mem::take(&mut pending_attrs) {
                let _ = writeln!(out, "{attr_line}");
            }
            let _ = writeln!(out, "{line}");
        }
        for doc_line in pending_docs {
            let safe_doc = doc_line.replace('[', "(").replace(']', ")");
            let _ = writeln!(out, "{safe_doc}");
        }
        for attr_line in pending_attrs {
            let _ = writeln!(out, "{attr_line}");
        }
        std::fs::write(&path, out)?;
    }
    Ok(())
}

/// Counts non-map messages recursively within a Protobuf `DescriptorProto`.
///
/// # Arguments
///
/// * `msg` - Protobuf `DescriptorProto` subtree root.
#[must_use]
pub(super) fn count_non_map_messages(msg: &DescriptorProto) -> usize {
    if msg
        .options
        .as_ref()
        .and_then(|o| o.map_entry)
        .unwrap_or(false)
    {
        return 0;
    }
    let nested_sum: usize = msg.nested_type.iter().map(count_non_map_messages).sum();
    1 + nested_sum
}

/// Mutable state for Tarjan's strongly-connected components traversal over Protobuf packages.
pub(super) struct TarjanState<'a> {
    /// Directed package dependency adjacency map.
    pub(super) deps: &'a BTreeMap<String, BTreeSet<String>>,
    /// Next discovery index counter.
    pub(super) counter: usize,
    /// Discovery index per package.
    pub(super) index: BTreeMap<String, usize>,
    /// Low-link index per package.
    pub(super) lowlink: BTreeMap<String, usize>,
    /// Active DFS stack membership set.
    pub(super) on_stack: BTreeSet<String>,
    /// Active DFS stack.
    pub(super) stack: Vec<String>,
    /// Output SCCs in topological order (dependencies precede dependents).
    pub(super) sccs: Vec<Vec<String>>,
}

impl TarjanState<'_> {
    /// Visits `v` and its transitive dependencies in Tarjan's SCC DFS.
    ///
    /// # Arguments
    ///
    /// * `v` - Package name to visit.
    pub(super) fn strong_connect(&mut self, v: &str) {
        let v_idx = self.counter;
        self.counter += 1;
        self.index.insert(String::from(v), v_idx);
        self.lowlink.insert(String::from(v), v_idx);
        self.stack.push(String::from(v));
        self.on_stack.insert(String::from(v));

        if let Some(neighbors) = self.deps.get(v) {
            for w in neighbors {
                if !self.index.contains_key(w.as_str()) {
                    self.strong_connect(w);
                    let w_low = self.lowlink.get(w.as_str()).copied().unwrap_or(v_idx);
                    if let Some(v_low) = self.lowlink.get_mut(v) {
                        *v_low = (*v_low).min(w_low);
                    }
                } else if self.on_stack.contains(w.as_str()) {
                    let w_idx = self.index.get(w.as_str()).copied().unwrap_or(v_idx);
                    if let Some(v_low) = self.lowlink.get_mut(v) {
                        *v_low = (*v_low).min(w_idx);
                    }
                }
            }
        }

        let is_root = self.lowlink.get(v).copied() == self.index.get(v).copied();
        if is_root {
            let mut comp = Vec::new();
            while let Some(w) = self.stack.pop() {
                self.on_stack.remove(&w);
                let done = w == v;
                comp.push(w);
                if done {
                    break;
                }
            }
            comp.sort();
            self.sccs.push(comp);
        }
    }
}

/// Package dependency graph and message counts extracted from a `FileDescriptorSet`.
pub(super) type PackageGraph = (
    BTreeMap<String, usize>,
    BTreeMap<String, BTreeSet<String>>,
    BTreeMap<String, BTreeSet<String>>,
);

/// Builds `(pkg_msgs, pkg_deps, rev_deps)` over all non-core-local packages in `fds`.
///
/// # Arguments
///
/// * `fds` - Combined `FileDescriptorSet` covering all 744 `.proto` files.
#[must_use]
pub(super) fn build_package_dependency_graph(fds: &FileDescriptorSet) -> PackageGraph {
    let mut file_to_pkg: BTreeMap<String, String> = BTreeMap::new();
    let mut pkg_msgs: BTreeMap<String, usize> = BTreeMap::new();
    for file in &fds.file {
        let pkg = file.package.as_deref().unwrap_or("");
        if pkg == "google.protobuf" || is_core_local_package(pkg) {
            continue;
        }
        if let Some(name) = file.name.as_deref() {
            file_to_pkg.insert(String::from(name), String::from(pkg));
        }
        let msg_cnt: usize = file.message_type.iter().map(count_non_map_messages).sum();
        let enum_cnt = file.enum_type.len();
        *pkg_msgs.entry(String::from(pkg)).or_insert(0) += msg_cnt + enum_cnt;
    }

    let mut pkg_deps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut rev_deps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for pkg in pkg_msgs.keys() {
        pkg_deps.entry(pkg.clone()).or_default();
        rev_deps.entry(pkg.clone()).or_default();
    }
    for file in &fds.file {
        let pkg = file.package.as_deref().unwrap_or("");
        if pkg == "google.protobuf" || is_core_local_package(pkg) {
            continue;
        }
        for dep_file in &file.dependency {
            if let Some(dep_pkg) = file_to_pkg.get(dep_file.as_str())
                && dep_pkg != pkg
                && dep_pkg != "google.protobuf"
            {
                pkg_deps
                    .entry(String::from(pkg))
                    .or_default()
                    .insert(dep_pkg.clone());
                rev_deps
                    .entry(dep_pkg.clone())
                    .or_default()
                    .insert(String::from(pkg));
            }
        }
    }
    (pkg_msgs, pkg_deps, rev_deps)
}

/// Computes a deterministic topological mapping from Protobuf `package` name to shard index `0..NUM_PROTO_SHARDS` such that every imported package resides in a shard `<=`
///
/// its importer.
///
/// # Arguments
///
/// * `fds` - Combined `FileDescriptorSet` covering all 744 `.proto` files.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn compute_package_shards(fds: &FileDescriptorSet) -> BTreeMap<String, usize> {
    let (pkg_msgs, pkg_deps, rev_deps) = build_package_dependency_graph(fds);

    let mut tarjan = TarjanState {
        deps: &pkg_deps,
        counter: 0,
        index: BTreeMap::new(),
        lowlink: BTreeMap::new(),
        on_stack: BTreeSet::new(),
        stack: Vec::new(),
        sccs: Vec::new(),
    };
    for pkg in pkg_msgs.keys() {
        if !tarjan.index.contains_key(pkg.as_str()) {
            tarjan.strong_connect(pkg);
        }
    }

    let mut non_leaves: Vec<Vec<String>> = Vec::new();
    let mut leaves: Vec<Vec<String>> = Vec::new();
    for comp in tarjan.sccs {
        let comp_set: BTreeSet<&str> = comp.iter().map(String::as_str).collect();
        let has_external_dependent = comp.iter().any(|p| {
            rev_deps
                .get(p.as_str())
                .is_some_and(|rds| rds.iter().any(|r| !comp_set.contains(r.as_str())))
        });
        if has_external_dependent {
            non_leaves.push(comp);
        } else {
            leaves.push(comp);
        }
    }

    let mut pkg_to_shard: BTreeMap<String, usize> = BTreeMap::new();
    let mut loads = [0_usize; NUM_PROTO_SHARDS];

    for comp in &non_leaves {
        let comp_set: BTreeSet<&str> = comp.iter().map(String::as_str).collect();
        let min_shard = comp
            .iter()
            .filter_map(|p| pkg_deps.get(p.as_str()))
            .flatten()
            .filter(|d| !comp_set.contains(d.as_str()))
            .filter_map(|d| pkg_to_shard.get(d.as_str()).copied())
            .max()
            .unwrap_or(0);
        let weight: usize = comp
            .iter()
            .map(|p| pkg_msgs.get(p.as_str()).copied().unwrap_or(0))
            .sum();
        let mut target = min_shard;
        while target + 1 < NUM_PROTO_SHARDS
            && loads.get(target).copied().unwrap_or(0) > 0
            && loads.get(target).copied().unwrap_or(0) + weight > NON_LEAF_SHARD_TARGET_MSGS
        {
            target += 1;
        }
        for p in comp {
            pkg_to_shard.insert(p.clone(), target);
        }
        if let Some(slot) = loads.get_mut(target) {
            *slot += weight;
        }
    }

    leaves.sort_by(|a, b| {
        let wa: usize = a
            .iter()
            .map(|p| pkg_msgs.get(p.as_str()).copied().unwrap_or(0))
            .sum();
        let wb: usize = b
            .iter()
            .map(|p| pkg_msgs.get(p.as_str()).copied().unwrap_or(0))
            .sum();
        wb.cmp(&wa).then_with(|| a.cmp(b))
    });

    for comp in &leaves {
        let comp_set: BTreeSet<&str> = comp.iter().map(String::as_str).collect();
        let min_shard = comp
            .iter()
            .filter_map(|p| pkg_deps.get(p.as_str()))
            .flatten()
            .filter(|d| !comp_set.contains(d.as_str()))
            .filter_map(|d| pkg_to_shard.get(d.as_str()).copied())
            .max()
            .unwrap_or(0);
        let weight: usize = comp
            .iter()
            .map(|p| pkg_msgs.get(p.as_str()).copied().unwrap_or(0))
            .sum();
        let best = (min_shard..NUM_PROTO_SHARDS)
            .min_by_key(|&k| loads.get(k).copied().unwrap_or(usize::MAX))
            .unwrap_or(min_shard);
        for p in comp {
            pkg_to_shard.insert(p.clone(), best);
        }
        if let Some(slot) = loads.get_mut(best) {
            *slot += weight;
        }
    }

    if pkg_msgs.contains_key("") {
        pkg_to_shard.entry(String::new()).or_insert(0);
    }

    pkg_to_shard
}

/// Recursively registers exact `extern_path` mappings for an external enum descriptor.
///
/// # Arguments
///
/// * `proto_prefix` - Dotted Protobuf scope (leading dot excluded; may be empty).
/// * `rust_prefix` - Fully-qualified Rust module path (e.g., `"::libtpu_proto_s0::xla"`).
/// * `enm` - Protobuf `EnumDescriptorProto` to register.
/// * `extern_map` - Output map from `".pkg.Enum"` to `"::shard::pkg::Enum"`.
pub fn collect_extern_enum(
    proto_prefix: &str,
    rust_prefix: &str,
    enm: &EnumDescriptorProto,
    extern_map: &mut BTreeMap<String, String>,
) {
    let Some(name) = enm.name.as_deref().filter(|s| !s.is_empty()) else {
        return;
    };
    let fq_proto = if proto_prefix.is_empty() {
        format!(".{name}")
    } else {
        format!(".{proto_prefix}.{name}")
    };
    let ident = prost_to_upper_camel(name);
    let fq_rust = format!("{rust_prefix}::{ident}");
    extern_map.insert(fq_proto, fq_rust);
}

/// Recursively registers exact `extern_path` mappings for a message and all nested messages/enums.
///
/// # Arguments
///
/// * `proto_prefix` - Dotted Protobuf scope (leading dot excluded; may be empty).
/// * `rust_prefix` - Fully-qualified Rust module path (e.g., `"::libtpu_proto_s0::xla"`).
/// * `msg` - Protobuf `DescriptorProto` to traverse.
/// * `extern_map` - Output map from `".pkg.Msg"` to `"::shard::pkg::Msg"`.
pub fn collect_extern_message(
    proto_prefix: &str,
    rust_prefix: &str,
    msg: &DescriptorProto,
    extern_map: &mut BTreeMap<String, String>,
) {
    if msg
        .options
        .as_ref()
        .and_then(|o| o.map_entry)
        .unwrap_or(false)
    {
        return;
    }
    let Some(name) = msg.name.as_deref().filter(|s| !s.is_empty()) else {
        return;
    };
    let next_proto = if proto_prefix.is_empty() {
        String::from(name)
    } else {
        format!("{proto_prefix}.{name}")
    };
    let fq_proto = format!(".{next_proto}");
    let ident = prost_to_upper_camel(name);
    let fq_rust = format!("{rust_prefix}::{ident}");
    extern_map.insert(fq_proto, fq_rust);

    let child_mod = prost_to_snake(name);
    let next_rust = format!("{rust_prefix}::{child_mod}");
    for enm in &msg.enum_type {
        collect_extern_enum(&next_proto, &next_rust, enm, extern_map);
    }
    for nested in &msg.nested_type {
        collect_extern_message(&next_proto, &next_rust, nested, extern_map);
    }
}

/// Recursively collects `(full_proto_name, rust_type_path)` entries for a message and its nested
/// non-map messages relative to `root_prefix`.
///
/// # Arguments
///
/// * `proto_prefix` - Enclosing Protobuf scope (e.g., `"xla"` or `"xla.OuterMsg"`).
/// * `rust_mod_prefix` - Enclosing Rust module path (e.g., `"xla"` or `"xla::outer_msg"`).
/// * `root_prefix` - Leading Rust prefix (`"crate"` inside a shard crate or `"generated_prost_schemas"` in `libtpu-core`).
/// * `msg` - Protobuf `DescriptorProto` to traverse.
/// * `entries` - Output map from canonical `full_proto_name` to `rust_type_path`.
pub fn collect_message_bijection_entries(
    proto_prefix: &str,
    rust_mod_prefix: &str,
    root_prefix: &str,
    msg: &DescriptorProto,
    entries: &mut BTreeMap<String, String>,
) {
    if msg
        .options
        .as_ref()
        .and_then(|o| o.map_entry)
        .unwrap_or(false)
    {
        return;
    }
    let Some(msg_name) = msg.name.as_deref().filter(|s| !s.is_empty()) else {
        return;
    };
    let full_proto_name = if proto_prefix.is_empty() {
        String::from(msg_name)
    } else {
        format!("{proto_prefix}.{msg_name}")
    };
    let struct_ident = prost_to_upper_camel(msg_name);
    let rust_type_path = if rust_mod_prefix.is_empty() {
        format!("{root_prefix}::{struct_ident}")
    } else {
        format!("{root_prefix}::{rust_mod_prefix}::{struct_ident}")
    };
    entries.insert(full_proto_name.clone(), rust_type_path);

    let child_mod = prost_to_snake(msg_name);
    let next_rust_mod = if rust_mod_prefix.is_empty() {
        child_mod
    } else {
        format!("{rust_mod_prefix}::{child_mod}")
    };
    for nested in &msg.nested_type {
        collect_message_bijection_entries(
            &full_proto_name,
            &next_rust_mod,
            root_prefix,
            nested,
            entries,
        );
    }
}

/// Computes the deterministic SHA-256 hex digest over all sorted `.proto` relative paths and bytes.
///
/// # Arguments
///
/// * `workspace_root` - Workspace root directory for portable relative path hashing.
/// * `golden_paths` - Sorted `.proto` paths under `docs/reverse_engineering/protos`.
/// * `ext_paths` - Sorted `.proto` paths under `protos`.
///
/// # Errors
///
/// Returns [`std::io::Error`] if reading any `.proto` file fails.
pub(super) fn compute_proto_inputs_sha256(
    workspace_root: &Path,
    golden_paths: &[PathBuf],
    ext_paths: &[PathBuf],
) -> std::io::Result<String> {
    let mut hasher = Sha256::new();
    hasher.update(PROTO_CACHE_SCHEMA_VERSION.to_le_bytes());
    for group in [golden_paths, ext_paths] {
        hasher.update((group.len() as u64).to_le_bytes());
        for proto_path in group {
            let rel = proto_path
                .strip_prefix(workspace_root)
                .unwrap_or(proto_path)
                .to_string_lossy();
            hasher.update((rel.len() as u64).to_le_bytes());
            hasher.update(rel.as_bytes());
            let body = std::fs::read(proto_path)?;
            hasher.update((body.len() as u64).to_le_bytes());
            hasher.update(&body);
        }
    }
    Ok(bytes_to_hex(&hasher.finalize()))
}

/// Loads or compiles cached `(golden_fds, combined_fds, fds_sha256)` descriptor sets.
///
/// Caches serialized `FileDescriptorSet` artifacts under `<target_dir>/proto-fds-cache/` so
/// `protox` runs once across all 7 workspace build scripts instead of 14 times.
///
/// # Arguments
///
/// * `manifest_dir` - Crate `CARGO_MANIFEST_DIR` path (`crates/<crate-name>`).
/// * `out_dir` - Crate Cargo `OUT_DIR` path.
///
/// # Errors
///
/// Returns [`std::io::Error`] if discovering `.proto` files, reading cache files, or running `protox` fails.
pub fn load_golden_and_combined_fds_cached(
    manifest_dir: &Path,
    out_dir: &Path,
) -> std::io::Result<(FileDescriptorSet, FileDescriptorSet, String)> {
    let ws_root = resolve_workspace_root(manifest_dir);
    let proto_dir = ws_root
        .join("docs/reverse_engineering/protos")
        .canonicalize()
        .unwrap_or_else(|_| ws_root.join("docs/reverse_engineering/protos"));
    let ext_proto_dir = ws_root
        .join("protos")
        .canonicalize()
        .unwrap_or_else(|_| ws_root.join("protos"));

    let mut golden_proto_paths = Vec::new();
    collect_proto_files_recursively(&proto_dir, &mut golden_proto_paths)?;
    golden_proto_paths.sort();

    let mut ext_proto_paths = Vec::new();
    if ext_proto_dir.exists() {
        collect_proto_files_recursively(&ext_proto_dir, &mut ext_proto_paths)?;
        ext_proto_paths.sort();
    }

    let fds_sha256 = compute_proto_inputs_sha256(&ws_root, &golden_proto_paths, &ext_proto_paths)?;
    let cache_dir = resolve_proto_cache_dir(out_dir)?;
    let golden_cache = cache_dir.join(format!("fds_{fds_sha256}.golden.bin"));
    let combined_cache = cache_dir.join(format!("fds_{fds_sha256}.combined.bin"));

    if let (Ok(g_bytes), Ok(c_bytes)) =
        (std::fs::read(&golden_cache), std::fs::read(&combined_cache))
        && let (Ok(g_fds), Ok(c_fds)) = (
            FileDescriptorSet::decode(g_bytes.as_slice()),
            FileDescriptorSet::decode(c_bytes.as_slice()),
        )
    {
        return Ok((g_fds, c_fds, fds_sha256));
    }

    let golden_fds =
        protox::compile(&golden_proto_paths, [&proto_dir]).map_err(std::io::Error::other)?;
    let mut all_proto_paths = golden_proto_paths;
    all_proto_paths.extend(ext_proto_paths);
    let combined_fds = protox::compile(&all_proto_paths, [&proto_dir, &ext_proto_dir])
        .map_err(std::io::Error::other)?;

    atomic_write_cache_file(&golden_cache, &golden_fds.encode_to_vec())?;
    atomic_write_cache_file(&combined_cache, &combined_fds.encode_to_vec())?;
    Ok((golden_fds, combined_fds, fds_sha256))
}

/// Generated `prost` `.rs` manifest parser, shard builder, and re-export tree emitter.
///
#[path = "proto_codegen_manifest.rs"]
mod proto_codegen_manifest;
pub use self::proto_codegen_manifest::*;
