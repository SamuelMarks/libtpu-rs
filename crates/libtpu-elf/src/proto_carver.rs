//! Ground-truth ELF64 `protodesc_cold`, `filewrapper_toc`, and `encoded_gcsr` binary forensics.
//!
//! Extracts `DescriptorTable` protobuf descriptors, decompiles `.proto` schemas, verifies
//! `FileToc` MD5 digests, and decodes Brotli-compressed GCSR hardware register trees.
#![allow(unused_imports)]

use crate::carver::{
    BrotliRegisterTreeEntry, FileTocEntry, compute_rfc1321_md5, decompress_brotli_csr_table,
    proto_scalar_type_name,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::{
    BarnaCoreConstantParameters, BarnaCoreModelParameters, EncodedRegister, ErrorSources,
    GcsrRegister, ProtoSchemaMessage as _, RegisterTranslatorData,
};
use goblin::elf::Elf;
use goblin::elf::section_header::SHT_NOBITS;
use prost::Message as _;
use prost_types::FileDescriptorProto;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;

/// Decoded `google::protobuf::internal::DescriptorTable` entry recovered from an ELF64 binary.
#[derive(Debug, Clone, PartialEq)]
pub struct DescriptorTableRecord {
    /// Virtual address of the 32/48-byte `DescriptorTable` structure in `.data` / `.data.rel.ro`.
    pub table_vaddr: u64,
    /// Virtual address of the wire-encoded `FileDescriptorProto` inside `protodesc_cold`.
    pub descriptor_vaddr: u64,
    /// Exact serialized byte length from `DescriptorTable::size`.
    pub descriptor_size: usize,
    /// Decoded `google.protobuf.FileDescriptorProto` message.
    pub file_descriptor: FileDescriptorProto,
    /// Verbatim wire-encoded `FileDescriptorProto` byte slice.
    pub raw_wire_bytes: Vec<u8>,
}

/// File-backed virtual-address span for an allocated ELF64 section.
#[derive(Debug, Clone, Copy)]
pub(super) struct AllocSectionSpan {
    /// Section base virtual address (`sh_addr`).
    pub(super) addr: u64,
    /// Section file byte offset (`sh_offset`).
    pub(super) offset: u64,
    /// Section byte length (`sh_size`).
    pub(super) size: u64,
}

/// Translates an ELF64 virtual address `vaddr` into a file byte offset using `spans`.
///
/// # Arguments
///
/// * `spans` - Slice of allocated file-backed ELF64 section spans.
/// * `vaddr` - Target virtual address to translate.
#[must_use]
pub(super) fn vaddr_to_file_offset(spans: &[AllocSectionSpan], vaddr: u64) -> Option<usize> {
    for span in spans {
        let end = span.addr.saturating_add(span.size);
        if vaddr >= span.addr && vaddr < end {
            let delta = vaddr - span.addr;
            return usize::try_from(span.offset.saturating_add(delta)).ok();
        }
    }
    None
}

/// Collects allocated non-`SHT_NOBITS` section spans from a parsed [`Elf`] binary.
///
/// # Arguments
///
/// * `elf` - Parsed `goblin::elf::Elf` binary descriptor.
#[must_use]
pub(super) fn collect_alloc_spans(elf: &Elf<'_>) -> Vec<AllocSectionSpan> {
    elf.section_headers
        .iter()
        .filter(|sh| sh.sh_addr > 0 && sh.sh_size > 0 && sh.sh_type != SHT_NOBITS)
        .map(|sh| AllocSectionSpan {
            addr: sh.sh_addr,
            offset: sh.sh_offset,
            size: sh.sh_size,
        })
        .collect()
}

/// Reads a NUL-terminated UTF-8 C string starting at virtual address `vaddr` in `elf_bytes`.
///
/// # Arguments
///
/// * `elf_bytes` - Full raw ELF64 binary slice.
/// * `spans` - Allocated section spans for virtual-address translation.
/// * `vaddr` - Starting virtual address of the C string.
#[must_use]
pub(super) fn read_elf_cstring(
    elf_bytes: &[u8],
    spans: &[AllocSectionSpan],
    vaddr: u64,
) -> Option<String> {
    let start = vaddr_to_file_offset(spans, vaddr)?;
    let tail = elf_bytes.get(start..)?;
    let nul_pos = tail.iter().position(|&b| b == 0)?;
    let name_bytes = tail.get(..nul_pos)?;
    if name_bytes.is_empty() {
        return None;
    }
    Some(String::from_utf8_lossy(name_bytes).into_owned())
}

/// Extracts wire-encoded `FileDescriptorProto` records via `.rela.dyn` `DescriptorTable` relocations.
///
/// Scans dynamic relocations targeting `protodesc_cold` without requiring `.symtab`.
///
/// # Arguments
///
/// * `elf_bytes` - Raw byte slice of the 64-bit ELF shared object (`libtpu.so`).
///
/// # Errors
///
/// Returns [`LibTpuError`] if `elf_bytes` is not a valid 64-bit ELF or lacks a `protodesc_cold` section.
pub fn extract_elf64_descriptor_table_protos(
    elf_bytes: &[u8],
) -> LibTpuResult<Vec<DescriptorTableRecord>> {
    let elf = Elf::parse(elf_bytes)?;
    if !elf.is_64 {
        return Err(LibTpuError::BinaryFormatError {
            reason: String::from("expected 64-bit ELF shared object"),
        });
    }
    let pdesc_sh = elf
        .section_headers
        .iter()
        .find(|sh| elf.shdr_strtab.get_at(sh.sh_name) == Some("protodesc_cold"))
        .ok_or_else(|| LibTpuError::BinaryFormatError {
            reason: String::from("missing protodesc_cold section in ELF64 binary"),
        })?;

    let pdesc_start = pdesc_sh.sh_addr;
    let pdesc_end = pdesc_start.saturating_add(pdesc_sh.sh_size);
    let spans = collect_alloc_spans(&elf);
    let mut by_name: BTreeMap<String, DescriptorTableRecord> = BTreeMap::new();

    for rela in &elf.dynrelas {
        let Ok(target_vaddr) = u64::try_from(rela.r_addend.unwrap_or(-1)) else {
            continue;
        };
        if target_vaddr < pdesc_start || target_vaddr >= pdesc_end || rela.r_offset < 8 {
            continue;
        }
        let table_vaddr = rela.r_offset - 8;
        let Some(hdr_bytes) = vaddr_to_file_offset(&spans, table_vaddr)
            .and_then(|off| elf_bytes.get(off..off.saturating_add(8)))
        else {
            continue;
        };
        let flags_u32 = u32::from_le(bytemuck::pod_read_unaligned::<u32>(
            hdr_bytes.get(0..4).unwrap_or(&[1; 4]),
        ));
        let desc_size = u32::from_le(bytemuck::pod_read_unaligned::<u32>(
            hdr_bytes.get(4..8).unwrap_or(&[0; 4]),
        )) as usize;
        if flags_u32 != 0 || desc_size < 8 {
            continue;
        }
        let Some(wire_slice) = vaddr_to_file_offset(&spans, target_vaddr)
            .and_then(|off| elf_bytes.get(off..off.saturating_add(desc_size)))
        else {
            continue;
        };
        if let Ok(fd) = FileDescriptorProto::decode(wire_slice) {
            let name = fd.name.clone().unwrap_or_default();
            if std::path::Path::new(&name)
                .extension()
                .is_some_and(|ext| ext == "proto")
            {
                by_name.insert(
                    name,
                    DescriptorTableRecord {
                        table_vaddr,
                        descriptor_vaddr: target_vaddr,
                        descriptor_size: desc_size,
                        file_descriptor: fd,
                        raw_wire_bytes: wire_slice.to_vec(),
                    },
                );
            }
        }
    }

    Ok(by_name.into_values().collect())
}

/// Sanitizes dotted protobuf package or type names whose segments start with an ASCII digit,
/// optionally preserving a leading `.` for root-anchored `.proto` type resolution.
///
/// # Arguments
///
/// * `raw_name` - Raw protobuf package or qualified type name.
/// * `preserve_leading_dot` - Whether to keep a leading `.` when present on `raw_name`.
#[must_use]
pub fn sanitize_proto_ident(raw_name: &str, preserve_leading_dot: bool) -> String {
    let has_dot = raw_name.starts_with('.');
    let trimmed = raw_name.trim_start_matches('.');
    if trimmed.is_empty() {
        return String::new();
    }
    let mut parts = Vec::new();
    for seg in trimmed.split('.') {
        if seg.as_bytes().first().is_some_and(u8::is_ascii_digit) {
            parts.push(format!("c_{seg}"));
        } else {
            parts.push(String::from(seg));
        }
    }
    let joined = parts.join(".");
    if preserve_leading_dot && has_dot {
        format!(".{joined}")
    } else {
        joined
    }
}

/// Sanitizes dotted protobuf package or type names whose segments start with an ASCII digit
/// (e.g., Google codename-scrubbed `.xla.tpu.6acc60406` -> `xla.tpu.c_6acc60406`).
///
/// # Arguments
///
/// * `raw_name` - Raw protobuf package or qualified type name.
#[must_use]
pub fn sanitize_proto_qualified_name(raw_name: &str) -> String {
    sanitize_proto_ident(raw_name, false)
}

/// Checks whether an `EnumDescriptorProto` requires `proto2` closed-enum semantics because its
/// first enum discriminant is non-zero.
///
/// # Arguments
///
/// * `en` - Enum descriptor to inspect.
#[must_use]
pub(super) fn enum_requires_proto2(en: &prost_types::EnumDescriptorProto) -> bool {
    en.value.first().and_then(|v| v.number).unwrap_or(0) != 0
}

/// Recursively checks whether a `DescriptorProto` requires `proto2` syntax due to closed enums, `extensions`, `extend`, `required` fields,
///
/// or explicit `default_value` annotations.
///
/// # Arguments
///
/// * `msg` - Message descriptor to inspect.
#[must_use]
pub(super) fn message_requires_proto2(msg: &prost_types::DescriptorProto) -> bool {
    msg.enum_type.iter().any(enum_requires_proto2)
        || !msg.extension_range.is_empty()
        || !msg.extension.is_empty()
        || msg.field.iter().any(|f| {
            f.label == Some(2)
                || f.default_value
                    .as_deref()
                    .is_some_and(|d| !d.trim().is_empty())
        })
        || msg.nested_type.iter().any(message_requires_proto2)
}

/// Checks whether a `FileDescriptorProto` must be emitted as `syntax = "proto2";` to preserve `proto2` or `EDITION_2023` features (closed enums, extensions, `required`,
///
/// or defaults).
///
/// # Arguments
///
/// * `fd` - File descriptor to inspect.
#[must_use]
pub(super) fn file_requires_proto2(fd: &FileDescriptorProto) -> bool {
    let raw_syntax = fd.syntax.as_deref().unwrap_or("");
    if raw_syntax.is_empty() || raw_syntax == "proto2" {
        return true;
    }
    !fd.extension.is_empty()
        || fd.enum_type.iter().any(enum_requires_proto2)
        || fd.message_type.iter().any(message_requires_proto2)
}

/// Resolves the sanitized, root-anchored `.proto` field type token for a `FieldDescriptorProto`.
///
/// # Arguments
///
/// * `field` - Protobuf field descriptor to inspect.
#[must_use]
pub(super) fn resolve_decompiled_field_type(field: &prost_types::FieldDescriptorProto) -> String {
    field
        .type_name
        .as_deref()
        .filter(|t| !t.is_empty())
        .map_or_else(
            || String::from(proto_scalar_type_name(field.r#type).unwrap_or("bytes")),
            |t| sanitize_proto_ident(t, true),
        )
}

/// Formats a `proto2` `default = ...` field option clause when `field.default_value` is non-empty.
///
/// # Arguments
///
/// * `field` - Protobuf field descriptor carrying an optional `default_value`.
/// * `enum_val_renames` - Map of `(enum_fqn:orig_name) -> disambiguated_name` for scrubbed enums.
#[must_use]
pub(super) fn format_decompiled_default_option(
    field: &prost_types::FieldDescriptorProto,
    enum_val_renames: &BTreeMap<String, String>,
) -> Option<String> {
    let raw_def = field.default_value.as_deref()?.trim();
    if raw_def.is_empty() {
        return None;
    }
    match field.r#type.unwrap_or(9) {
        9 => {
            let mut escaped = String::from("\"");
            for ch in raw_def.chars() {
                match ch {
                    '\\' => escaped.push_str("\\\\"),
                    '"' => escaped.push_str("\\\""),
                    '\n' => escaped.push_str("\\n"),
                    '\r' => escaped.push_str("\\r"),
                    '\t' => escaped.push_str("\\t"),
                    c => escaped.push(c),
                }
            }
            escaped.push('"');
            Some(format!("default = {escaped}"))
        }
        12 => Some(format!("default = \"{raw_def}\"")),
        14 => {
            let clean = sanitize_proto_ident(raw_def, false);
            let target_ty = sanitize_proto_ident(field.type_name.as_deref().unwrap_or(""), true);
            let key = format!("{target_ty}:{clean}");
            let final_ident = enum_val_renames.get(&key).cloned().unwrap_or(clean);
            Some(format!("default = {final_ident}"))
        }
        _ => Some(format!("default = {raw_def}")),
    }
}

/// Formats bracketed `[default = ..., packed = ...]` field options for a decompiled field.
///
/// # Arguments
///
/// * `field` - Protobuf field descriptor to inspect.
/// * `is_proto3` - Whether the enclosing file uses `proto3` syntax.
/// * `enum_val_renames` - Map of `(enum_fqn:orig_name) -> disambiguated_name` for scrubbed enums.
#[must_use]
pub(super) fn format_decompiled_field_options(
    field: &prost_types::FieldDescriptorProto,
    is_proto3: bool,
    enum_val_renames: &BTreeMap<String, String>,
) -> String {
    let mut opts = Vec::new();
    if !is_proto3 {
        if let Some(def_opt) = format_decompiled_default_option(field, enum_val_renames) {
            opts.push(def_opt);
        }
    }
    if field.label == Some(3) {
        if let Some(packed) = field.options.as_ref().and_then(|o| o.packed) {
            opts.push(format!("packed = {packed}"));
        }
    }
    if opts.is_empty() {
        String::new()
    } else {
        format!(" [{}]", opts.join(", "))
    }
}

/// Renders an `EnumDescriptorProto` (including `option allow_alias = true;` and sibling-scope
/// collision disambiguation for scrubbed codenames) into `out`.
///
/// # Arguments
///
/// * `out` - Destination `.proto` text buffer.
/// * `en` - Enum descriptor to render.
/// * `parent_fqn` - Root-anchored fully-qualified parent scope (e.g., `".pkg.Msg"`).
/// * `indent` - Indentation prefix string.
/// * `sibling_names` - Mutable set of names already claimed in the enclosing scope.
/// * `enum_val_renames` - Output map recording any disambiguated enum constant names.
pub(super) fn render_decompiled_enum(
    out: &mut String,
    en: &prost_types::EnumDescriptorProto,
    parent_fqn: &str,
    indent: &str,
    sibling_names: &mut BTreeSet<String>,
    enum_val_renames: &mut BTreeMap<String, String>,
) {
    let en_name = sanitize_proto_ident(en.name.as_deref().unwrap_or("UnnamedEnum"), false);
    let enum_fqn = format!("{parent_fqn}.{en_name}");
    let _ = writeln!(out, "{indent}enum {en_name} {{");
    let mut seen_numbers = BTreeSet::new();
    let has_alias = en
        .value
        .iter()
        .any(|v| !seen_numbers.insert(v.number.unwrap_or(0)));
    if has_alias {
        let _ = writeln!(out, "{indent}  option allow_alias = true;");
    }
    for val in &en.value {
        let orig_clean = sanitize_proto_ident(val.name.as_deref().unwrap_or("UNKNOWN"), false);
        let mut v_name = orig_clean.clone();
        if sibling_names.contains(&v_name) {
            let upper = v_name.to_ascii_uppercase();
            v_name = if sibling_names.contains(&upper) {
                format!("{en_name}_{v_name}")
            } else {
                upper
            };
            enum_val_renames.insert(format!("{enum_fqn}:{orig_clean}"), v_name.clone());
        }
        sibling_names.insert(v_name.clone());
        let v_num = val.number.unwrap_or(0);
        let _ = writeln!(out, "{indent}  {v_name} = {v_num};");
    }
    let _ = writeln!(out, "{indent}}}");
}

/// Renders grouped `extend .target { ... }` blocks for a slice of extension `FieldDescriptorProto`s.
///
/// # Arguments
///
/// * `out` - Destination `.proto` text buffer.
/// * `extensions` - Extension field descriptors to group by `extendee`.
/// * `indent` - Indentation prefix string.
/// * `is_proto3` - Whether the enclosing file uses `proto3` syntax.
/// * `enum_val_renames` - Map of disambiguated enum value identifiers.
pub(super) fn render_decompiled_extensions(
    out: &mut String,
    extensions: &[prost_types::FieldDescriptorProto],
    indent: &str,
    is_proto3: bool,
    enum_val_renames: &BTreeMap<String, String>,
) {
    let mut by_extendee: BTreeMap<String, Vec<&prost_types::FieldDescriptorProto>> =
        BTreeMap::new();
    for ext in extensions {
        if let Some(target) = ext.extendee.as_deref().filter(|t| !t.is_empty()) {
            by_extendee
                .entry(sanitize_proto_ident(target, true))
                .or_default()
                .push(ext);
        }
    }
    for (target, fields) in by_extendee {
        let _ = writeln!(out, "{indent}extend {target} {{");
        for field in fields {
            let f_name = sanitize_proto_ident(field.name.as_deref().unwrap_or("ext_field"), false);
            let f_num = field.number.unwrap_or(1);
            let f_ty = resolve_decompiled_field_type(field);
            let prefix = if field.label == Some(3) {
                "repeated "
            } else {
                "optional "
            };
            let opts = format_decompiled_field_options(field, is_proto3, enum_val_renames);
            let _ = writeln!(out, "{indent}  {prefix}{f_ty} {f_name} = {f_num}{opts};");
        }
        let _ = writeln!(out, "{indent}}}");
    }
}

/// Renders a `DescriptorProto` message (including `extensions`, `reserved`, nested enums/messages, direct-child `map<K, V>`, `oneof`, `proto3_optional`, defaults,
///
/// and nested `extend`) into `out`.
///
/// # Arguments
///
/// * `out` - Destination `.proto` text buffer.
/// * `msg` - Message descriptor to render.
/// * `parent_fqn` - Root-anchored fully-qualified parent scope (e.g., `".pkg"`).
/// * `indent` - Indentation prefix string.
/// * `is_proto3` - Whether enclosing syntax uses `proto3` implicit-presence defaults.
/// * `enum_val_renames` - Output map recording any disambiguated enum constant names.
#[allow(clippy::too_many_lines)]
pub(super) fn render_decompiled_message(
    out: &mut String,
    msg: &prost_types::DescriptorProto,
    parent_fqn: &str,
    indent: &str,
    is_proto3: bool,
    enum_val_renames: &mut BTreeMap<String, String>,
) {
    let raw_msg_name = msg.name.as_deref().unwrap_or("UnnamedMessage");
    let msg_name = sanitize_proto_ident(raw_msg_name, false);
    let msg_fqn = format!("{parent_fqn}.{msg_name}");
    let _ = writeln!(out, "{indent}message {msg_name} {{");
    let inner = format!("{indent}  ");

    for er in &msg.extension_range {
        let start = er.start.unwrap_or(1);
        let end_excl = er.end.unwrap_or(start + 1);
        if end_excl >= 536_870_912 {
            let _ = writeln!(out, "{inner}extensions {start} to max;");
        } else {
            let end_incl = end_excl - 1;
            if start == end_incl {
                let _ = writeln!(out, "{inner}extensions {start};");
            } else {
                let _ = writeln!(out, "{inner}extensions {start} to {end_incl};");
            }
        }
    }

    let mut map_entries: BTreeMap<&str, (String, String)> = BTreeMap::new();
    for nested in &msg.nested_type {
        let is_map = nested
            .options
            .as_ref()
            .and_then(|o| o.map_entry)
            .unwrap_or(false);
        if is_map {
            let entry_name = nested.name.as_deref().unwrap_or_default();
            let k_opt = nested
                .field
                .iter()
                .find(|f| f.number == Some(1))
                .map(resolve_decompiled_field_type);
            let v_opt = nested
                .field
                .iter()
                .find(|f| f.number == Some(2))
                .map(resolve_decompiled_field_type);
            let k_ty = String::from(k_opt.as_deref().unwrap_or("string"));
            let v_ty = String::from(v_opt.as_deref().unwrap_or("bytes"));
            map_entries.insert(entry_name, (k_ty, v_ty));
        }
    }

    for rr in &msg.reserved_range {
        let start = rr.start.unwrap_or(1);
        let end_incl = rr.end.unwrap_or(start + 1) - 1;
        if start == end_incl {
            let _ = writeln!(out, "{inner}reserved {start};");
        } else {
            let _ = writeln!(out, "{inner}reserved {start} to {end_incl};");
        }
    }
    for rname in &msg.reserved_name {
        let _ = writeln!(out, "{inner}reserved {rname:?};");
    }

    let mut scope_names: BTreeSet<String> = msg
        .field
        .iter()
        .map(|f| sanitize_proto_ident(f.name.as_deref().unwrap_or("field"), false))
        .collect();
    for nested in &msg.nested_type {
        if let Some(n) = nested.name.as_deref() {
            scope_names.insert(sanitize_proto_ident(n, false));
        }
    }

    for en in &msg.enum_type {
        render_decompiled_enum(
            out,
            en,
            &msg_fqn,
            &inner,
            &mut scope_names,
            enum_val_renames,
        );
    }
    for nested in &msg.nested_type {
        let is_map = nested
            .options
            .as_ref()
            .and_then(|o| o.map_entry)
            .unwrap_or(false);
        if !is_map {
            render_decompiled_message(out, nested, &msg_fqn, &inner, is_proto3, enum_val_renames);
        }
    }

    render_decompiled_message_fields(out, msg, &inner, is_proto3, &map_entries, enum_val_renames);
    render_decompiled_extensions(out, &msg.extension, &inner, is_proto3, enum_val_renames);
    let _ = writeln!(out, "{indent}}}");
}

/// Renders `oneof` declarations and non-`oneof` fields (including direct-child `map<K, V>`) for a `DescriptorProto`.
///
/// # Arguments
///
/// * `out` - Destination `.proto` text buffer.
/// * `msg` - Message descriptor whose `oneof`s and fields are emitted.
/// * `inner` - Indentation prefix string for message body members.
/// * `is_proto3` - Whether enclosing syntax uses `proto3` implicit-presence defaults.
/// * `map_entries` - Direct-child synthetic `map_entry` types keyed by short entry message name.
/// * `enum_val_renames` - Map of disambiguated enum constant names for default options.
pub(super) fn render_decompiled_message_fields(
    out: &mut String,
    msg: &prost_types::DescriptorProto,
    inner: &str,
    is_proto3: bool,
    map_entries: &BTreeMap<&str, (String, String)>,
    enum_val_renames: &BTreeMap<String, String>,
) {
    let raw_msg_name = msg.name.as_deref().unwrap_or("UnnamedMessage");
    for (idx, oneof) in msg.oneof_decl.iter().enumerate() {
        let idx_i32 = i32::try_from(idx).unwrap_or(-1);
        let members: Vec<&prost_types::FieldDescriptorProto> = msg
            .field
            .iter()
            .filter(|f| f.oneof_index == Some(idx_i32) && !f.proto3_optional.unwrap_or(false))
            .collect();
        if !members.is_empty() {
            let oo_name =
                sanitize_proto_ident(oneof.name.as_deref().unwrap_or("unnamed_oneof"), false);
            let _ = writeln!(out, "{inner}oneof {oo_name} {{");
            for field in members {
                let f_name = sanitize_proto_ident(field.name.as_deref().unwrap_or("field"), false);
                let f_num = field.number.unwrap_or(1);
                let f_ty = resolve_decompiled_field_type(field);
                let opts = format_decompiled_field_options(field, is_proto3, enum_val_renames);
                let _ = writeln!(out, "{inner}  {f_ty} {f_name} = {f_num}{opts};");
            }
            let _ = writeln!(out, "{inner}}}");
        }
    }

    for field in &msg.field {
        if field.oneof_index.is_some() && !field.proto3_optional.unwrap_or(false) {
            continue;
        }
        let f_name = sanitize_proto_ident(field.name.as_deref().unwrap_or("field"), false);
        let f_num = field.number.unwrap_or(1);
        let f_ty = resolve_decompiled_field_type(field);
        let direct_map = field
            .type_name
            .as_deref()
            .and_then(|full| {
                let short = full.rsplit('.').next().unwrap_or(full);
                let expected = format!(".{raw_msg_name}.{short}");
                full.ends_with(&expected).then_some(short)
            })
            .and_then(|short| map_entries.get(short));
        if let Some((k_ty, v_ty)) = direct_map {
            let _ = writeln!(out, "{inner}map<{k_ty}, {v_ty}> {f_name} = {f_num};");
            continue;
        }
        let prefix = match field.label {
            Some(3) => "repeated ",
            Some(2) => "required ",
            Some(1) if !is_proto3 || field.proto3_optional.unwrap_or(false) => "optional ",
            _ => "",
        };
        let opts = format_decompiled_field_options(field, is_proto3, enum_val_renames);
        let _ = writeln!(out, "{inner}{prefix}{f_ty} {f_name} = {f_num}{opts};");
    }
}

/// Renders a `ServiceDescriptorProto` (`rpc Name(stream? Req) returns (stream? Resp);`) into `out`.
///
/// # Arguments
///
/// * `out` - Destination `.proto` text buffer.
/// * `svc` - Service descriptor to render.
pub(super) fn render_decompiled_service(
    out: &mut String,
    svc: &prost_types::ServiceDescriptorProto,
) {
    let svc_name = sanitize_proto_ident(svc.name.as_deref().unwrap_or("UnnamedService"), false);
    let _ = writeln!(out, "service {svc_name} {{");
    for method in &svc.method {
        let m_name = sanitize_proto_ident(method.name.as_deref().unwrap_or("Call"), false);
        let in_ty = sanitize_proto_ident(
            method
                .input_type
                .as_deref()
                .unwrap_or(".google.protobuf.Empty"),
            true,
        );
        let out_ty = sanitize_proto_ident(
            method
                .output_type
                .as_deref()
                .unwrap_or(".google.protobuf.Empty"),
            true,
        );
        let c_stream = if method.client_streaming.unwrap_or(false) {
            "stream "
        } else {
            ""
        };
        let s_stream = if method.server_streaming.unwrap_or(false) {
            "stream "
        } else {
            ""
        };
        let _ = writeln!(
            out,
            "  rpc {m_name}({c_stream}{in_ty}) returns ({s_stream}{out_ty});"
        );
    }
    let _ = writeln!(out, "}}");
}

/// Checks whether a `FileDescriptorProto` declares extensions against `.google.protobuf.*Options` so `import "google/protobuf/descriptor.proto";` is emitted when not
///
/// explicitly listed.
///
/// # Arguments
///
/// * `fd` - File descriptor to inspect.
#[must_use]
pub(super) fn file_extends_google_descriptor(fd: &FileDescriptorProto) -> bool {
    /// Checks whether `m` or any of its nested messages declare `.google.protobuf.*` extensions.
    ///
    /// # Arguments
    ///
    /// * `m` - Message descriptor to inspect recursively.
    fn msg_extends_desc(m: &prost_types::DescriptorProto) -> bool {
        m.extension.iter().any(|e| {
            e.extendee
                .as_deref()
                .is_some_and(|t| t.starts_with(".google.protobuf."))
        }) || m.nested_type.iter().any(msg_extends_desc)
    }
    fd.extension.iter().any(|e| {
        e.extendee
            .as_deref()
            .is_some_and(|t| t.starts_with(".google.protobuf."))
    }) || fd.message_type.iter().any(msg_extends_desc)
}

/// Decompiles a wire-decoded `FileDescriptorProto` into lossless, `protox`-compilable `.proto` text.
///
/// Preserves root-anchored `.pkg.Type` references, `import public`, `option allow_alias = true;`,
/// `extensions`, `extend`, `service`, `default = ...`, `packed = ...`, direct-child `map<K, V>`,
/// and disambiguates Google codename-scrubbed enum/field scope collisions.
///
/// # Arguments
///
/// * `fd` - Decoded `google.protobuf.FileDescriptorProto` to decompile.
#[must_use]
pub fn decompile_file_descriptor_to_proto(fd: &FileDescriptorProto) -> String {
    let mut out = String::new();
    let is_proto3 = !file_requires_proto2(fd);
    let emitted_syntax = if is_proto3 { "proto3" } else { "proto2" };
    let _ = writeln!(out, r#"syntax = "{emitted_syntax}";"#);

    let pkg_fqn = fd
        .package
        .as_deref()
        .filter(|p| !p.is_empty())
        .map_or_else(String::new, |pkg| {
            let clean_pkg = sanitize_proto_ident(pkg, false);
            let _ = writeln!(out, "package {clean_pkg};");
            format!(".{clean_pkg}")
        });

    let public_indices: BTreeSet<i32> = fd.public_dependency.iter().copied().collect();
    let mut has_descriptor_dep = false;
    for (idx, dep) in fd.dependency.iter().enumerate() {
        if dep == "google/protobuf/descriptor.proto" || dep == "net/proto2/proto/descriptor.proto" {
            has_descriptor_dep = true;
        }
        let is_pub = i32::try_from(idx).is_ok_and(|i| public_indices.contains(&i));
        if is_pub {
            let _ = writeln!(out, r#"import public "{dep}";"#);
        } else {
            let _ = writeln!(out, r#"import "{dep}";"#);
        }
    }
    if !has_descriptor_dep && file_extends_google_descriptor(fd) {
        let _ = writeln!(out, r#"import "google/protobuf/descriptor.proto";"#);
    }

    let mut enum_val_renames = BTreeMap::new();
    let mut top_names: BTreeSet<String> = fd
        .message_type
        .iter()
        .filter_map(|m| m.name.as_deref())
        .map(|n| sanitize_proto_ident(n, false))
        .collect();
    for en in &fd.enum_type {
        render_decompiled_enum(
            &mut out,
            en,
            &pkg_fqn,
            "",
            &mut top_names,
            &mut enum_val_renames,
        );
    }
    for msg in &fd.message_type {
        render_decompiled_message(
            &mut out,
            msg,
            &pkg_fqn,
            "",
            is_proto3,
            &mut enum_val_renames,
        );
    }
    render_decompiled_extensions(&mut out, &fd.extension, "", is_proto3, &enum_val_renames);
    for svc in &fd.service {
        render_decompiled_service(&mut out, svc);
    }
    out
}

/// Topologically sorts a slice of `FileDescriptorProto` schemas so all `dependency` imports
/// precede the files that import them.
///
/// # Arguments
///
/// * `descriptors` - Unordered slice of `FileDescriptorProto` schemas.
///
/// # Errors
///
/// Returns [`LibTpuError::BinaryFormatError`] if a cyclic `import` graph is detected.
pub fn topological_sort_file_descriptors(
    descriptors: &[FileDescriptorProto],
) -> LibTpuResult<Vec<FileDescriptorProto>> {
    let mut by_name: BTreeMap<String, FileDescriptorProto> = BTreeMap::new();
    for fd in descriptors {
        if let Some(name) = fd.name.clone() {
            by_name.insert(name, fd.clone());
        }
    }

    let mut in_degree: BTreeMap<String, usize> = BTreeMap::new();
    let mut dependents: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (name, fd) in &by_name {
        let mut deg = 0_usize;
        for dep in &fd.dependency {
            if by_name.contains_key(dep) {
                deg += 1;
                dependents
                    .entry(dep.clone())
                    .or_default()
                    .push(name.clone());
            }
        }
        in_degree.insert(name.clone(), deg);
    }

    let mut ready: VecDeque<String> = in_degree
        .iter()
        .filter(|&(_, &deg)| deg == 0)
        .map(|(k, _)| k.clone())
        .collect();
    let mut sorted = Vec::with_capacity(by_name.len());

    while let Some(cur) = ready.pop_front() {
        sorted.extend(by_name.get(&cur).cloned());
        if let Some(children) = dependents.get(&cur) {
            for child in children {
                let deg = in_degree.entry(child.clone()).or_default();
                *deg = deg.saturating_sub(1);
                if *deg == 0 {
                    ready.push_back(child.clone());
                }
            }
        }
    }

    if sorted.len() != by_name.len() {
        return Err(LibTpuError::BinaryFormatError {
            reason: String::from("cyclic import dependency detected in FileDescriptorSet"),
        });
    }
    Ok(sorted)
}

/// Extracts all embedded `FileToc` resources from an ELF64 `filewrapper_toc` section.
///
/// Resolves `.rela.dyn` pointer chains and sets `md5_verified` per entry using RFC 1321 MD5.
///
/// # Arguments
///
/// * `elf_bytes` - Raw byte slice of the 64-bit ELF shared object (`libtpu.so`).
///
/// # Errors
///
/// Returns [`LibTpuError`] if `elf_bytes` is malformed or lacks a `filewrapper_toc` section.
pub fn extract_elf64_filewrapper_toc_entries(elf_bytes: &[u8]) -> LibTpuResult<Vec<FileTocEntry>> {
    let elf = Elf::parse(elf_bytes)?;
    let ftoc_sh = elf
        .section_headers
        .iter()
        .find(|sh| elf.shdr_strtab.get_at(sh.sh_name) == Some("filewrapper_toc"))
        .ok_or_else(|| LibTpuError::BinaryFormatError {
            reason: String::from("missing filewrapper_toc section in ELF64 binary"),
        })?;

    let spans = collect_alloc_spans(&elf);
    let mut relocs: BTreeMap<u64, u64> = BTreeMap::new();
    for rela in &elf.dynrelas {
        if let Ok(target) = u64::try_from(rela.r_addend.unwrap_or(-1)) {
            relocs.insert(rela.r_offset, target);
        }
    }

    let mut entries = Vec::new();
    let mut slot_off = 0_u64;
    while slot_off.saturating_add(8) <= ftoc_sh.sh_size {
        let slot_vaddr = ftoc_sh.sh_addr.saturating_add(slot_off);
        slot_off = slot_off.saturating_add(8);
        let Some(&first_toc_vaddr) = relocs.get(&slot_vaddr) else {
            continue;
        };
        let mut cur_vaddr = first_toc_vaddr;
        while let Some(&name_vaddr) = relocs.get(&cur_vaddr) {
            let entry_vaddr = cur_vaddr;
            cur_vaddr = cur_vaddr.saturating_add(40);
            let Some(&data_vaddr) = relocs.get(&entry_vaddr.saturating_add(8)) else {
                break;
            };
            let Some(entry_raw) = vaddr_to_file_offset(&spans, entry_vaddr)
                .and_then(|off| elf_bytes.get(off..off.saturating_add(40)))
            else {
                break;
            };
            let size_u64 = u64::from_le(bytemuck::pod_read_unaligned::<u64>(
                entry_raw.get(16..24).unwrap_or(&[0; 8]),
            ));
            let data_len = usize::try_from(size_u64).unwrap_or(usize::MAX);
            let Some(name) = read_elf_cstring(elf_bytes, &spans, name_vaddr) else {
                continue;
            };
            let Some(payload) = vaddr_to_file_offset(&spans, data_vaddr)
                .and_then(|off| elf_bytes.get(off..off.saturating_add(data_len)))
            else {
                continue;
            };
            let md5_digest =
                bytemuck::pod_read_unaligned::<[u8; 16]>(entry_raw.get(24..40).unwrap_or(&[0; 16]));
            let md5_verified =
                (md5_digest == [0_u8; 16]) || (compute_rfc1321_md5(payload) == md5_digest);
            entries.push(FileTocEntry {
                name,
                data: payload.to_vec(),
                md5_digest,
                md5_verified,
            });
        }
    }

    Ok(entries)
}

/// Decompresses a Brotli `*_pf_csrs.br` blob and decodes its `RegisterTranslatorData` CSR map.
///
/// Resolves both inline `EncodedNode` registers and shared `node_layout_table` templates.
///
/// # Arguments
///
/// * `compressed_br` - Raw Brotli-compressed `RegisterTranslatorData` bytes from `filewrapper_toc`.
///
/// # Errors
///
/// Returns [`LibTpuError`] if Brotli decompression or protobuf wire decoding fails.
pub fn decode_encoded_gcsr_brotli_csr_map(
    compressed_br: &[u8],
) -> LibTpuResult<Vec<BrotliRegisterTreeEntry>> {
    let decompressed = decompress_brotli_csr_table(compressed_br)?;
    let reg_data = RegisterTranslatorData::decode_proto(&decompressed)?;
    let mut flattened = Vec::new();

    for node in &reg_data.nodes {
        let active_regs: &[EncodedRegister] = if !node.registers.is_empty() {
            &node.registers
        } else if let Ok(layout_idx) = usize::try_from(node.layout_index)
            && let Some(template) = reg_data.node_layout_table.get(layout_idx)
        {
            &template.registers
        } else {
            &[]
        };

        for reg in active_regs {
            let width_bits = u32::try_from(reg.width)
                .ok()
                .filter(|&w| w > 0)
                .map_or(64, |w| w.saturating_mul(8));
            flattened.push(BrotliRegisterTreeEntry {
                full_path: format!("{}.{}", node.mnemonic, reg.name),
                bar0_offset: node.base_offset.saturating_add(reg.offset),
                width_bits,
            });
        }
    }

    Ok(flattened)
}

/// Brotli `GCSR` register-map decoder and x86-64 static CSR shard table carver.
///
mod static_csr_carver;
pub use self::static_csr_carver::*;

/// Unit tests for static CSR forensics and 738-file `.proto` decompiler parity.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests_csr_decompiler;
/// Unit tests for ELF64 descriptor-table carving, `FileTocEntry`, and Brotli CSR maps.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests_proto_carver;
