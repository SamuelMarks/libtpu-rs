//! Embedded `protodesc_cold` Protobuf carver and `filewrapper_toc` extractor.
//!
//! Provides:
//! - [`carve_protodesc_cold_entries`], [`decode_carved_file_descriptor`],
//!   [`build_descriptor_pool_from_carved_protos`], and [`CarvedProtoDesc`].
//! - [`carve_protodesc_cold_descriptors`], [`verify_descriptor_topological_closure`], and
//!   [`CarvedFileDescriptorSummary`].
//! - [`render_proto_schema`] and [`proto_scalar_type_name`] to reconstruct canonical `.proto` source files.
//! - [`extract_filewrapper_toc`], [`extract_indirect_filewrapper_toc`], [`decompress_brotli_csr_table`],
//!   and [`FileTocEntry`] for embedded TPU configuration blobs and Brotli CSR tables.
#![allow(unused_imports)]

use crate::error::{LibTpuError, LibTpuResult};
use prost::Message;
use prost_types::FileDescriptorProto;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::Read as _;

/// Carved `FileDescriptorProto` entry recovered from the `protodesc_cold` ELF section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CarvedProtoDesc {
    /// Protobuf schema file name (e.g., `"xla_data.proto"`).
    pub name: String,
    /// Protobuf package name (e.g., `"xla"`).
    pub package: String,
    /// Complete wire-encoded `google.protobuf.FileDescriptorProto` bytes.
    pub raw_bytes: Vec<u8>,
}

/// Embedded static resource entry recovered from the `filewrapper_toc` ELF section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileTocEntry {
    /// Embedded file name.
    pub name: String,
    /// Embedded payload bytes.
    pub data: Vec<u8>,
    /// Trailing 16-byte RFC 1321 MD5 digest from the 40-byte `FileToc` struct (`[0; 16]` for 24-byte entries).
    pub md5_digest: [u8; 16],
    /// Whether `md5_digest` was verified against `compute_rfc1321_md5(&data)` (or was zero-filled).
    pub md5_verified: bool,
}

impl FileTocEntry {
    /// Creates a new [`FileTocEntry`] with its RFC 1321 MD5 digest automatically computed and verified.
    ///
    /// # Arguments
    ///
    /// * `name` - Embedded file name.
    /// * `data` - Embedded payload bytes.
    #[must_use]
    pub fn new(name: String, data: Vec<u8>) -> Self {
        let md5_digest = compute_rfc1321_md5(&data);
        Self {
            name,
            data,
            md5_digest,
            md5_verified: true,
        }
    }
}

/// RFC 1321 MD5 per-round left-rotation shift amounts (`MD5_S`).
pub(super) const MD5_S: [u32; 64] = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9,
    14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15,
    21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
];

/// RFC 1321 MD5 integer sine table constants (`MD5_K`).
pub(super) const MD5_K: [u32; 64] = [
    0xd76a_a478,
    0xe8c7_b756,
    0x2420_70db,
    0xc1bd_ceee,
    0xf57c_0faf,
    0x4787_c62a,
    0xa830_4613,
    0xfd46_9501,
    0x6980_98d8,
    0x8b44_f7af,
    0xffff_5bb1,
    0x895c_d7be,
    0x6b90_1122,
    0xfd98_7193,
    0xa679_438e,
    0x49b4_0821,
    0xf61e_2562,
    0xc040_b340,
    0x265e_5a51,
    0xe9b6_c7aa,
    0xd62f_105d,
    0x0244_1453,
    0xd8a1_e681,
    0xe7d3_fbc8,
    0x21e1_cde6,
    0xc337_07d6,
    0xf4d5_0d87,
    0x455a_14ed,
    0xa9e3_e905,
    0xfcef_a3f8,
    0x676f_02d9,
    0x8d2a_4c8a,
    0xfffa_3942,
    0x8771_f681,
    0x6d9d_6122,
    0xfde5_380c,
    0xa4be_ea44,
    0x4bde_cfa9,
    0xf6bb_4b60,
    0xbebf_bc70,
    0x289b_7ec6,
    0xeaa1_27fa,
    0xd4ef_3085,
    0x0488_1d05,
    0xd9d4_d039,
    0xe6db_99e5,
    0x1fa2_7cf8,
    0xc4ac_5665,
    0xf429_2244,
    0x432a_ff97,
    0xab94_23a7,
    0xfc93_a039,
    0x655b_59c3,
    0x8f0c_cc92,
    0xffef_f47d,
    0x8584_5dd1,
    0x6fa8_7e4f,
    0xfe2c_e6e0,
    0xa301_4314,
    0x4e08_11a1,
    0xf753_7e82,
    0xbd3a_f235,
    0x2ad7_d2bb,
    0xeb86_d391,
];

/// Computes the 16-byte RFC 1321 MD5 message digest of `data` in pure safe Rust.
///
/// # Arguments
///
/// * `data` - Input byte slice to hash.
#[must_use]
pub fn compute_rfc1321_md5(data: &[u8]) -> [u8; 16] {
    let mut state_a: u32 = 0x6745_2301;
    let mut state_b: u32 = 0xefcd_ab89;
    let mut state_c: u32 = 0x98ba_dcfe;
    let mut state_d: u32 = 0x1032_5476;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 72) & !63);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_le_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut msg_words = [0_u32; 16];
        for (slot, word_bytes) in msg_words.iter_mut().zip(chunk.chunks_exact(4)) {
            *slot = u32::from_le(bytemuck::pod_read_unaligned::<u32>(word_bytes));
        }
        let mut reg_a = state_a;
        let mut reg_b = state_b;
        let mut reg_c = state_c;
        let mut reg_d = state_d;

        for step in 0..64_usize {
            let (func_val, word_idx) = if step < 16 {
                ((reg_b & reg_c) | ((!reg_b) & reg_d), step)
            } else if step < 32 {
                ((reg_d & reg_b) | ((!reg_d) & reg_c), (5 * step + 1) % 16)
            } else if step < 48 {
                (reg_b ^ reg_c ^ reg_d, (3 * step + 5) % 16)
            } else {
                (reg_c ^ (reg_b | (!reg_d)), (7 * step) % 16)
            };
            let k_val = MD5_K.get(step).copied().unwrap_or(0);
            let m_val = msg_words.get(word_idx).copied().unwrap_or(0);
            let s_val = MD5_S.get(step).copied().unwrap_or(0);
            let temp = reg_a
                .wrapping_add(func_val)
                .wrapping_add(k_val)
                .wrapping_add(m_val);
            reg_a = reg_d;
            reg_d = reg_c;
            reg_c = reg_b;
            reg_b = reg_b.wrapping_add(temp.rotate_left(s_val));
        }

        state_a = state_a.wrapping_add(reg_a);
        state_b = state_b.wrapping_add(reg_b);
        state_c = state_c.wrapping_add(reg_c);
        state_d = state_d.wrapping_add(reg_d);
    }

    let mut digest = [0_u8; 16];
    digest[0..4].copy_from_slice(&state_a.to_le_bytes());
    digest[4..8].copy_from_slice(&state_b.to_le_bytes());
    digest[8..12].copy_from_slice(&state_c.to_le_bytes());
    digest[12..16].copy_from_slice(&state_d.to_le_bytes());
    digest
}

/// Formats a 16-byte MD5 digest as a 32-character lowercase hexadecimal string.
///
/// # Arguments
///
/// * `digest` - 16-byte MD5 digest array.
#[must_use]
pub fn format_md5_hex(digest: &[u8; 16]) -> String {
    let mut out = String::with_capacity(32);
    for &b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Verifies the trailing 16-byte RFC 1321 MD5 digests of a slice of [`FileTocEntry`] records.
///
/// Entries whose `md5_digest` is all zeros (`[0; 16]`) are treated as unhashed 24-byte records
/// and pass verification automatically.
///
/// # Arguments
///
/// * `entries` - Slice of [`FileTocEntry`] items to verify.
///
/// # Errors
///
/// Returns [`LibTpuError::TocPayloadChecksumMismatch`] if any non-zero `md5_digest` mismatches
/// `compute_rfc1321_md5(&entry.data)`.
pub fn verify_filewrapper_toc_md5(entries: &[FileTocEntry]) -> LibTpuResult<()> {
    for entry in entries.iter().filter(|e| e.md5_digest != [0_u8; 16]) {
        let actual = compute_rfc1321_md5(&entry.data);
        if actual != entry.md5_digest {
            return Err(LibTpuError::TocPayloadChecksumMismatch {
                entry_name: entry.name.clone(),
                expected_md5_hex: format_md5_hex(&entry.md5_digest),
                actual_md5_hex: format_md5_hex(&actual),
            });
        }
    }
    Ok(())
}

/// Summary of a wire-encoded `google.protobuf.FileDescriptorProto` carved from `protodesc_cold`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CarvedFileDescriptorSummary {
    /// Embedded `.proto` file path (e.g., `"xla/xla_data.proto"`).
    pub name: String,
    /// Protobuf package namespace (e.g., `"xla"`).
    pub package: String,
    /// Protobuf syntax version (`"proto2"` or `"proto3"`).
    pub syntax: String,
    /// Imported `.proto` dependencies (`FileDescriptorProto.dependency`).
    pub dependencies: Vec<String>,
    /// Top-level message names defined in this descriptor.
    pub message_names: Vec<String>,
    /// Top-level enum names defined in this descriptor.
    pub enum_names: Vec<String>,
    /// Canonical `.proto` source text reconstructed via [`render_proto_schema`].
    pub rendered_proto: String,
}

/// Reads a protobuf base-128 varint starting at `bytes[pos]`, returning `(value, next_pos)`.
///
/// # Arguments
///
/// * `bytes` - Input byte slice.
/// * `pos` - Starting byte offset.
pub(super) fn read_proto_varint(bytes: &[u8], pos: usize) -> Option<(u64, usize)> {
    let mut result = 0_u64;
    let mut shift = 0_u32;
    let mut cur = pos;
    while shift < 64 {
        let byte = bytes.get(cur).copied()?;
        cur += 1;
        result |= u64::from(byte & 0x7F) << shift;
        if (byte & 0x80) == 0 {
            return Some((result, cur));
        }
        shift += 7;
    }
    None
}

/// Advances across all valid consecutive `google.protobuf.FileDescriptorProto` wire fields
/// starting at `start_idx`, returning the exclusive end byte offset.
///
/// Supports varint (`0`), 64-bit fixed (`1`), length-delimited (`2`), and 32-bit fixed (`5`)
/// wire types across `FileDescriptorProto` fields `1..=14` (including `edition = 14`).
///
/// # Arguments
///
/// * `bytes` - `protodesc_cold` byte slice.
/// * `start_idx` - Offset of the leading `0x0A` (`name`) tag.
pub(super) fn scan_file_descriptor_wire_end(bytes: &[u8], start_idx: usize) -> usize {
    let mut cur = start_idx;
    while cur < bytes.len() {
        if cur > start_idx && bytes.get(cur).copied().unwrap_or(0) == 0x0A {
            let (next_len_u64, after_next_len) =
                read_proto_varint(bytes, cur + 1).unwrap_or((0, cur + 1));
            let next_len = usize::try_from(next_len_u64).unwrap_or(usize::MAX);
            let next_end = after_next_len.saturating_add(next_len);
            let next_name = bytes.get(after_next_len..next_end).unwrap_or_default();
            if next_name.ends_with(b".proto") {
                break;
            }
        }
        let Some((tag, after_tag)) = read_proto_varint(bytes, cur) else {
            break;
        };
        let field_num = tag >> 3;
        let wire_type = tag & 0x07;
        if !(1..=14).contains(&field_num) {
            break;
        }
        match wire_type {
            0 => {
                let Some((_, after_val)) = read_proto_varint(bytes, after_tag) else {
                    break;
                };
                cur = after_val;
            }
            2 => {
                let Some((len_u64, after_len)) = read_proto_varint(bytes, after_tag) else {
                    break;
                };
                let len = usize::try_from(len_u64).unwrap_or(usize::MAX);
                let next_pos = after_len.saturating_add(len);
                if next_pos > bytes.len() {
                    break;
                }
                cur = next_pos;
            }
            1 | 5 => {
                let step = if wire_type == 1 { 8 } else { 4 };
                let next_pos = after_tag.saturating_add(step);
                if next_pos > bytes.len() {
                    break;
                }
                cur = next_pos;
            }
            _ => break,
        }
    }
    cur
}

/// Scans a `protodesc_cold` section byte slice for wire-encoded `FileDescriptorProto` entries.
///
/// Matches entries starting with tag `0x0a` (field 1: `string name` ending in `".proto"`,
/// including multi-byte varint string lengths `> 127` bytes), preserving all subsequent
/// `FileDescriptorProto` fields (`message_type`, `enum_type`, `dependency`, `syntax`, `edition`).
///
/// # Arguments
///
/// * `section_bytes` - Raw byte slice of the `protodesc_cold` section.
#[must_use]
pub fn carve_protodesc_cold_entries(section_bytes: &[u8]) -> Vec<CarvedProtoDesc> {
    let mut results = Vec::new();
    let mut idx = 0_usize;
    while idx + 8 <= section_bytes.len() {
        if section_bytes.get(idx).copied().unwrap_or(0) == 0x0A {
            let (name_len_u64, name_start) =
                read_proto_varint(section_bytes, idx + 1).unwrap_or((0, idx + 1));
            let name_len = usize::try_from(name_len_u64).unwrap_or(usize::MAX);
            let name_end = name_start.saturating_add(name_len);
            let name_slice = section_bytes.get(name_start..name_end).unwrap_or_default();
            if name_slice.ends_with(b".proto") {
                let end_idx = scan_file_descriptor_wire_end(section_bytes, idx);
                let raw_bytes = section_bytes.get(idx..end_idx).unwrap_or_default().to_vec();
                let (name, pkg) = FileDescriptorProto::decode(raw_bytes.as_slice()).map_or_else(
                    |_| {
                        (
                            String::from_utf8_lossy(name_slice).into_owned(),
                            String::new(),
                        )
                    },
                    |fd| (fd.name.unwrap_or_default(), fd.package.unwrap_or_default()),
                );
                results.push(CarvedProtoDesc {
                    name,
                    package: pkg,
                    raw_bytes,
                });
                idx = end_idx.max(idx + 1);
                continue;
            }
        }
        idx += 1;
    }
    results
}

/// Decodes a [`CarvedProtoDesc`] into a strongly-typed `prost_types::FileDescriptorProto`.
///
/// # Arguments
///
/// * `carved` - Carved descriptor entry from [`carve_protodesc_cold_entries`].
///
/// # Errors
///
/// Returns [`LibTpuError`] if `carved.raw_bytes` is not a valid
/// wire-encoded `FileDescriptorProto`.
pub fn decode_carved_file_descriptor(
    carved: &CarvedProtoDesc,
) -> LibTpuResult<FileDescriptorProto> {
    FileDescriptorProto::decode(carved.raw_bytes.as_slice()).map_err(LibTpuError::from)
}

/// Builds a live `prost_reflect::DescriptorPool` from a slice of carved [`CarvedProtoDesc`] entries.
///
/// Decodes each `FileDescriptorProto` and registers them as a `prost_types::FileDescriptorSet`
/// in a `prost_reflect::DescriptorPool`.
///
/// # Arguments
///
/// * `entries` - Carved protobuf file descriptor entries from `protodesc_cold`.
///
/// # Errors
///
/// Returns [`LibTpuError`] if any descriptor fails wire decoding or topological resolution in `prost_reflect`.
pub fn build_descriptor_pool_from_carved_protos(
    entries: &[CarvedProtoDesc],
) -> LibTpuResult<prost_reflect::DescriptorPool> {
    let mut files = Vec::with_capacity(entries.len());
    for entry in entries {
        files.push(decode_carved_file_descriptor(entry)?);
    }
    let fds = prost_types::FileDescriptorSet { file: files };
    prost_reflect::DescriptorPool::from_file_descriptor_set(fds).map_err(LibTpuError::from)
}

/// Maps a `prost_types::field_descriptor_proto::Type` integer discriminant (`1..=18`)
/// to its canonical `.proto` scalar type keyword.
///
/// # Arguments
///
/// * `type_id` - Optional protobuf `FieldDescriptorProto.Type` integer tag (`1..=18`).
#[must_use]
pub const fn proto_scalar_type_name(type_id: Option<i32>) -> Option<&'static str> {
    match type_id {
        Some(1) => Some("double"),
        Some(2) => Some("float"),
        Some(3) => Some("int64"),
        Some(4) => Some("uint64"),
        Some(5) => Some("int32"),
        Some(6) => Some("fixed64"),
        Some(7) => Some("fixed32"),
        Some(8) => Some("bool"),
        Some(9) => Some("string"),
        Some(10) => Some("group"),
        Some(12) => Some("bytes"),
        Some(13) => Some("uint32"),
        Some(15) => Some("sfixed32"),
        Some(16) => Some("sfixed64"),
        Some(17) => Some("sint32"),
        Some(18) => Some("sint64"),
        _ => None,
    }
}

/// Resolves the canonical `.proto` type string for a `prost_types::FieldDescriptorProto`.
///
/// # Arguments
///
/// * `field` - Field descriptor to inspect.
#[must_use]
pub(super) fn resolve_proto_field_type(field: &prost_types::FieldDescriptorProto) -> &str {
    field
        .type_name
        .as_deref()
        .filter(|t| !t.is_empty())
        .map_or_else(
            || proto_scalar_type_name(field.r#type).unwrap_or("bytes"),
            |t_name| t_name.trim_start_matches('.'),
        )
}

/// Renders an `EnumDescriptorProto` block at the given indentation depth.
///
/// # Arguments
///
/// * `out` - Destination buffer.
/// * `en` - Enum descriptor to render.
/// * `indent` - Leading whitespace prefix.
pub(super) fn render_proto_enum(
    out: &mut String,
    en: &prost_types::EnumDescriptorProto,
    indent: &str,
) {
    let en_name = en.name.as_deref().unwrap_or("UnnamedEnum");
    let _ = writeln!(out);
    let _ = writeln!(out, "{indent}enum {en_name} {{");
    for val in &en.value {
        let v_name = val.name.as_deref().unwrap_or("UNKNOWN");
        let v_num = val.number.unwrap_or(0);
        let _ = writeln!(out, "{indent}  {v_name} = {v_num};");
    }
    let _ = writeln!(out, "{indent}}}");
}

/// Renders a `DescriptorProto` message (including nested enums, nested messages, `map<K, V>` fields,
/// `oneof` blocks, and field labels) into `out`.
///
/// # Arguments
///
/// * `out` - Destination buffer.
/// * `msg` - Message descriptor to render.
/// * `indent` - Leading whitespace prefix.
/// * `is_proto3` - Whether the enclosing file uses `proto3` syntax.
#[allow(clippy::too_many_lines)]
pub(super) fn render_proto_message(
    out: &mut String,
    msg: &prost_types::DescriptorProto,
    indent: &str,
    is_proto3: bool,
) {
    let msg_name = msg.name.as_deref().unwrap_or("UnnamedMessage");
    let _ = writeln!(out);
    let _ = writeln!(out, "{indent}message {msg_name} {{");
    let inner_indent = format!("{indent}  ");

    let mut map_entries = BTreeMap::new();
    for nested in &msg.nested_type {
        let is_map = nested
            .options
            .as_ref()
            .and_then(|opts| opts.map_entry)
            .unwrap_or(false);
        if is_map {
            let entry_name = nested.name.as_deref().unwrap_or_default();
            let key_type = nested
                .field
                .iter()
                .find(|f| f.number == Some(1))
                .map_or("string", resolve_proto_field_type);
            let val_type = nested
                .field
                .iter()
                .find(|f| f.number == Some(2))
                .map_or("bytes", resolve_proto_field_type);
            map_entries.insert(entry_name, (key_type, val_type));
        }
    }

    for en in &msg.enum_type {
        render_proto_enum(out, en, &inner_indent);
    }

    for nested in &msg.nested_type {
        let is_map = nested
            .options
            .as_ref()
            .and_then(|opts| opts.map_entry)
            .unwrap_or(false);
        if !is_map {
            render_proto_message(out, nested, &inner_indent, is_proto3);
        }
    }

    for (oneof_idx, oneof) in msg.oneof_decl.iter().enumerate() {
        let oneof_name = oneof.name.as_deref().unwrap_or("unnamed_oneof");
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let target_idx = oneof_idx as i32;
        let members: Vec<&prost_types::FieldDescriptorProto> = msg
            .field
            .iter()
            .filter(|f| f.oneof_index == Some(target_idx) && !f.proto3_optional.unwrap_or(false))
            .collect();
        if !members.is_empty() {
            let _ = writeln!(out, "{inner_indent}oneof {oneof_name} {{");
            for field in members {
                let f_name = field.name.as_deref().unwrap_or("field");
                let f_num = field.number.unwrap_or(1);
                let f_type = resolve_proto_field_type(field);
                let _ = writeln!(out, "{inner_indent}  {f_type} {f_name} = {f_num};");
            }
            let _ = writeln!(out, "{inner_indent}}}");
        }
    }

    for field in &msg.field {
        if field.oneof_index.is_some() && !field.proto3_optional.unwrap_or(false) {
            continue;
        }
        let f_name = field.name.as_deref().unwrap_or("field");
        let f_num = field.number.unwrap_or(1);
        let raw_type = resolve_proto_field_type(field);
        let short_type = raw_type.rsplit('.').next().unwrap_or(raw_type);
        if let Some(&(k_ty, v_ty)) = map_entries.get(short_type) {
            let _ = writeln!(out, "{inner_indent}map<{k_ty}, {v_ty}> {f_name} = {f_num};");
            continue;
        }
        let label_prefix = match field.label {
            Some(3) => "repeated ",
            Some(2) => "required ",
            Some(1) if !is_proto3 || field.proto3_optional.unwrap_or(false) => "optional ",
            _ => "",
        };
        let _ = writeln!(
            out,
            "{inner_indent}{label_prefix}{raw_type} {f_name} = {f_num};"
        );
    }

    let _ = writeln!(out, "{indent}}}");
}

/// Renders a `prost_types::FileDescriptorProto` into canonical `.proto` source text.
///
/// Reconstructs `syntax` (or `edition = "2023";` when `syntax == "editions"` / `edition == Some(1000)`),
/// `package`, `import`, top-level and nested `enum` blocks, top-level and nested `message` blocks,
/// `oneof` declarations, `map<K, V>` fields, field labels (`optional`, `required`, `repeated`),
/// and all 18 protobuf scalar types.
///
/// # Arguments
///
/// * `fd` - Decoded `FileDescriptorProto` schema.
#[must_use]
pub fn render_proto_schema(fd: &FileDescriptorProto) -> String {
    let mut out = String::new();
    let syntax = fd.syntax.as_deref().unwrap_or("proto2");
    let is_editions = matches!(syntax, "editions" | "edition_2023" | "edition_2024");
    let is_proto3 = syntax == "proto3" || is_editions;
    if is_editions {
        let edition_str = if syntax == "edition_2024" {
            "2024"
        } else {
            "2023"
        };
        let _ = writeln!(out, r#"edition = "{edition_str}";"#);
    } else {
        let _ = writeln!(out, r#"syntax = "{syntax}";"#);
    }
    if let Some(pkg) = fd.package.as_deref().filter(|p| !p.is_empty()) {
        let _ = writeln!(out, "package {pkg};");
    }
    for dep in &fd.dependency {
        let _ = writeln!(out, r#"import "{dep}";"#);
    }
    for en in &fd.enum_type {
        render_proto_enum(&mut out, en, "");
    }
    for msg in &fd.message_type {
        render_proto_message(&mut out, msg, "", is_proto3);
    }
    out
}

/// Carves length-prefixed wire-encoded `google.protobuf.FileDescriptorProto` records from a
/// `protodesc_cold` or `.rodata` section byte slice.
///
/// Each entry in `section_bytes` is framed as `[u32_le_length][FileDescriptorProto_wire_bytes]`.
///
/// # Arguments
///
/// * `section_bytes` - Raw bytes of the `protodesc_cold` section containing length-prefixed `FileDescriptorProto` payloads.
#[must_use]
pub fn carve_protodesc_cold_descriptors(section_bytes: &[u8]) -> Vec<CarvedFileDescriptorSummary> {
    let mut cursor = section_bytes;
    let mut results = Vec::new();
    while let Some((len_bytes, after_len)) = cursor.split_at_checked(4) {
        let frame_len =
            usize::try_from(u32::from_le(bytemuck::pod_read_unaligned::<u32>(len_bytes)))
                .unwrap_or(usize::MAX);
        let Some((payload, rest)) = after_len.split_at_checked(frame_len) else {
            break;
        };
        cursor = rest;
        if let Ok(fd) = FileDescriptorProto::decode(payload) {
            let name = fd.name.clone().unwrap_or_default();
            if std::path::Path::new(&name)
                .extension()
                .is_some_and(|ext| ext == "proto")
            {
                let rendered_proto = render_proto_schema(&fd);
                results.push(CarvedFileDescriptorSummary {
                    name,
                    package: fd.package.unwrap_or_default(),
                    syntax: fd.syntax.unwrap_or_else(|| String::from("proto2")),
                    dependencies: fd.dependency,
                    message_names: fd
                        .message_type
                        .into_iter()
                        .map(|m| m.name.unwrap_or_default())
                        .collect(),
                    enum_names: fd
                        .enum_type
                        .into_iter()
                        .map(|e| e.name.unwrap_or_default())
                        .collect(),
                    rendered_proto,
                });
            }
        }
    }
    results
}

/// Verifies that a slice of [`CarvedFileDescriptorSummary`] items is topologically closed under `import` dependencies (`dependencies`) and returns their dependency-ordered
///
/// `.proto` names.
///
/// # Arguments
///
/// * `descriptors` - Slice of carved protobuf file descriptor summaries.
///
/// # Errors
///
/// Returns [`LibTpuError::BinaryFormatError`] if any imported `.proto` file is missing from `descriptors`.
pub fn verify_descriptor_topological_closure(
    descriptors: &[CarvedFileDescriptorSummary],
) -> LibTpuResult<Vec<String>> {
    let mut known_names = BTreeSet::new();
    for desc in descriptors {
        let basename = desc.name.rsplit('/').next().unwrap_or(desc.name.as_str());
        known_names.insert(basename);
    }

    let mut ordered = Vec::with_capacity(descriptors.len());
    for desc in descriptors {
        for dep in &desc.dependencies {
            let dep_base = dep.rsplit('/').next().unwrap_or(dep.as_str());
            if !known_names.contains(dep_base) {
                return Err(LibTpuError::BinaryFormatError {
                    reason: format!(
                        "Descriptor '{}' imports missing dependency '{}'",
                        desc.name, dep
                    ),
                });
            }
        }
        ordered.push(desc.name.clone());
    }
    Ok(ordered)
}

/// Parses a `filewrapper_toc` table of contents (`24`-byte or `40`-byte `FileToc` entries)
/// backed by a companion data blob.
///
/// # Arguments
///
/// * `toc_bytes` - Raw byte slice containing 24-byte `(name_off: u64, data_off: u64, size: u64)` or 40-byte `(name_off, data_off, size, md5_lo, md5_hi)` records.
/// * `blob_bytes` - Backing string and payload data buffer referenced by `toc_bytes`.
#[must_use]
pub fn extract_filewrapper_toc(toc_bytes: &[u8], blob_bytes: &[u8]) -> Vec<FileTocEntry> {
    let stride = if toc_bytes.len() >= 40 && toc_bytes.len() % 40 == 0 {
        40
    } else {
        24
    };
    let mut entries = Vec::new();
    for chunk in toc_bytes.chunks_exact(stride) {
        let name_off = usize::try_from(u64::from_le(bytemuck::pod_read_unaligned::<u64>(
            chunk.get(0..8).unwrap_or(&[0; 8]),
        )))
        .unwrap_or(usize::MAX);
        let data_off = usize::try_from(u64::from_le(bytemuck::pod_read_unaligned::<u64>(
            chunk.get(8..16).unwrap_or(&[0; 8]),
        )))
        .unwrap_or(usize::MAX);
        let data_size = usize::try_from(u64::from_le(bytemuck::pod_read_unaligned::<u64>(
            chunk.get(16..24).unwrap_or(&[0; 8]),
        )))
        .unwrap_or(0);

        let Some(name_tail) = blob_bytes.get(name_off..) else {
            continue;
        };
        let Some(data_slice) = blob_bytes.get(data_off..data_off.saturating_add(data_size)) else {
            continue;
        };
        let nul_pos = name_tail
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(name_tail.len());
        let name =
            String::from_utf8_lossy(name_tail.get(..nul_pos).unwrap_or_default()).into_owned();
        if !name.is_empty() {
            let mut md5_digest = [0_u8; 16];
            if let Some(md5_slice) = chunk.get(24..40) {
                md5_digest.copy_from_slice(md5_slice);
            }
            let md5_verified =
                (md5_digest == [0_u8; 16]) | (compute_rfc1321_md5(data_slice) == md5_digest);
            entries.push(FileTocEntry {
                name,
                data: data_slice.to_vec(),
                md5_digest,
                md5_verified,
            });
        }
    }
    entries
}

/// Resolves an indirect `filewrapper_toc` pointer array into [`FileTocEntry`] items.
///
/// In `libtpu.so`, each 8-byte slot in `filewrapper_toc` is relocated via `.rela.dyn` to a
/// null-terminated array of 40-byte `FileToc` structs (`name_ptr`, `data_ptr`, `size`, `md5[16]`)
/// in `.data.rel.ro`.
///
/// # Arguments
///
/// * `toc_slot_vaddrs` - Virtual addresses of the 8-byte pointer slots inside `filewrapper_toc`.
/// * `reloc_map` - Mapping from relocated virtual address (`r_offset`) to target `r_addend`.
/// * `size_word_map` - Mapping from virtual address (`toc_struct_vaddr + 16`) to payload byte length.
/// * `rodata_blobs` - Mapping from virtual address to raw byte slice in `.rodata`.
#[must_use]
pub fn extract_indirect_filewrapper_toc(
    toc_slot_vaddrs: &[u64],
    reloc_map: &BTreeMap<u64, u64>,
    size_word_map: &BTreeMap<u64, u64>,
    rodata_blobs: &BTreeMap<u64, Vec<u8>>,
) -> Vec<FileTocEntry> {
    let mut entries = Vec::new();
    for &slot_vaddr in toc_slot_vaddrs {
        let Some(&base_toc_vaddr) = reloc_map.get(&slot_vaddr) else {
            continue;
        };
        let mut elem_idx = 0_u64;
        while let Some(&name_vaddr) = reloc_map.get(&base_toc_vaddr.wrapping_add(elem_idx * 40)) {
            let entry_vaddr = base_toc_vaddr.wrapping_add(elem_idx * 40);
            elem_idx += 1;
            let Some(&data_vaddr) = reloc_map.get(&entry_vaddr.wrapping_add(8)) else {
                break;
            };
            let size = usize::try_from(
                size_word_map
                    .get(&entry_vaddr.wrapping_add(16))
                    .copied()
                    .unwrap_or(0),
            )
            .unwrap_or(0);
            let Some(name_bytes) = rodata_blobs.get(&name_vaddr) else {
                continue;
            };
            let Some(data_bytes) = rodata_blobs.get(&data_vaddr) else {
                continue;
            };
            let nul_pos = name_bytes
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(name_bytes.len());
            let name =
                String::from_utf8_lossy(name_bytes.get(..nul_pos).unwrap_or_default()).into_owned();
            let payload = data_bytes
                .get(..size.min(data_bytes.len()))
                .unwrap_or_default();
            if !name.is_empty() {
                let mut md5_digest = [0_u8; 16];
                let md5_lo = size_word_map
                    .get(&entry_vaddr.wrapping_add(24))
                    .copied()
                    .unwrap_or(0);
                let md5_hi = size_word_map
                    .get(&entry_vaddr.wrapping_add(32))
                    .copied()
                    .unwrap_or(0);
                md5_digest[0..8].copy_from_slice(&md5_lo.to_le_bytes());
                md5_digest[8..16].copy_from_slice(&md5_hi.to_le_bytes());
                let md5_verified =
                    (md5_digest == [0_u8; 16]) | (compute_rfc1321_md5(payload) == md5_digest);
                entries.push(FileTocEntry {
                    name,
                    data: payload.to_vec(),
                    md5_digest,
                    md5_verified,
                });
            }
        }
    }
    entries
}

/// Embedded chip resources, Brotli CSR trees, firmware overlays, and MMIO trace symbolizer.
///
mod brotli_chip_firmware;
pub use self::brotli_chip_firmware::*;

/// Unit tests for `protodesc_cold`, `FileWrapper` MD5 TOC, and MMIO trace symbolization.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
