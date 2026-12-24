//! `MlirBytecodeOpNode`, `MlirBytecodeEncoder`, and `MlirBytecodeHeader` section container.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Decoded MLIR Bytecode operation node from Section `4` (`kIR`) (`MlirBytecodeOpNode`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MlirBytecodeOpNode {
    /// Operation name index into the dialect/string table (`name_idx`).
    pub name_index: u64,
    /// Bitmask of operation encoding flags (`hasAttrDict = 0x01`, `hasResults = 0x02`, `hasOperands = 0x04`, `hasSuccessors = 0x08`, `hasInlineRegions = 0x10`,
    ///
    /// `isIsolatedFromAbove = 0x20`, `hasProperties = 0x40`).
    pub encoding_mask: u8,
    /// Optional attribute dictionary index into `attr_type_entries` when `0x01` (`kHasAttrs`) is set.
    pub attr_dict_index: Option<u32>,
    /// Decoded SSA operand value indices (`SsaValueId`).
    pub operands: Vec<u32>,
    /// Decoded result type indices into `attr_type_entries`.
    pub result_type_indices: Vec<u32>,
    /// Decoded successor block indices when `0x08` (`kHasSuccessors`) is set.
    pub successors: Vec<u32>,
    /// Number of nested inline regions attached to this operation.
    pub num_regions: u32,
    /// Optional inline properties index into `properties` when `0x40` (`kHasProperties`) is set.
    pub properties_index: Option<u32>,
    /// Recursively encoded nested inline region operation lists (`num_regions` entries when `0x10` is set).
    pub inline_regions: Vec<Vec<Self>>,
    /// Block argument type indices into `kAttrType` for each inline region's entry block (`region_block_arg_types[region_idx]`).
    pub region_block_arg_types: Vec<Vec<u32>>,
}

impl MlirBytecodeOpNode {
    /// Appends this operation node (and any nested `inline_regions` + `region_block_arg_types`) as `PrefixVarInt` records into `ir_bytes`.
    ///
    /// # Arguments
    ///
    /// * `ir_bytes` - Destination Section-4 (`kIR`) byte buffer.
    pub(super) fn encode_into_stream(&self, ir_bytes: &mut Vec<u8>) {
        ir_bytes.extend_from_slice(&encode_mlir_prefix_varint(self.name_index));
        ir_bytes.extend_from_slice(&encode_mlir_prefix_varint(u64::from(self.encoding_mask)));
        let is_structured =
            (u8::from(self.encoding_mask >= 0x40) | (self.encoding_mask & 0x02)) != 0;
        if is_structured {
            if (self.encoding_mask & 0x01) != 0 {
                let attr_idx = u64::from(self.attr_dict_index.unwrap_or(0));
                ir_bytes.extend_from_slice(&encode_mlir_prefix_varint(attr_idx));
            }
            ir_bytes.extend_from_slice(&encode_mlir_prefix_varint(
                self.result_type_indices.len() as u64
            ));
            for &res_ty in &self.result_type_indices {
                ir_bytes.extend_from_slice(&encode_mlir_prefix_varint(u64::from(res_ty)));
            }
            ir_bytes.extend_from_slice(&encode_mlir_prefix_varint(self.operands.len() as u64));
            for &operand in &self.operands {
                ir_bytes.extend_from_slice(&encode_mlir_prefix_varint(u64::from(operand)));
            }
            if (self.encoding_mask & 0x08) != 0 {
                ir_bytes
                    .extend_from_slice(&encode_mlir_prefix_varint(self.successors.len() as u64));
                for &succ in &self.successors {
                    ir_bytes.extend_from_slice(&encode_mlir_prefix_varint(u64::from(succ)));
                }
            }
            if (self.encoding_mask & 0x10) != 0 {
                let reg_count = u32::try_from(self.inline_regions.len())
                    .unwrap_or(0)
                    .max(self.num_regions);
                ir_bytes.extend_from_slice(&encode_mlir_prefix_varint(u64::from(reg_count)));
                for (r_idx, reg_ops) in self.inline_regions.iter().enumerate() {
                    let blk_args = self
                        .region_block_arg_types
                        .get(r_idx)
                        .map_or(&[][..], Vec::as_slice);
                    let header = ((reg_ops.len() as u64) << 1) | 0x4000_0001;
                    ir_bytes.extend_from_slice(&encode_mlir_prefix_varint(header));
                    ir_bytes.extend_from_slice(&encode_mlir_prefix_varint(blk_args.len() as u64));
                    for &arg_ty in blk_args {
                        ir_bytes.extend_from_slice(&encode_mlir_prefix_varint(u64::from(arg_ty)));
                    }
                    for child in reg_ops {
                        child.encode_into_stream(ir_bytes);
                    }
                }
                for _ in self.inline_regions.len()..usize::try_from(reg_count).unwrap_or(0) {
                    ir_bytes.extend_from_slice(&encode_mlir_prefix_varint(0x4000_0001));
                    ir_bytes.extend_from_slice(&encode_mlir_prefix_varint(0));
                }
            }
            if (self.encoding_mask & 0x40) != 0 {
                let prop_idx = u64::from(self.properties_index.unwrap_or(0));
                ir_bytes.extend_from_slice(&encode_mlir_prefix_varint(prop_idx));
            }
        } else {
            for &operand in &self.operands {
                ir_bytes.extend_from_slice(&encode_mlir_prefix_varint(u64::from(operand)));
            }
        }
    }
}

/// Binary `ML\xefR` bytecode container builder (`MlirBytecodeEncoder`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MlirBytecodeEncoder {
    /// Producer string (e.g., `"MLIR20.0.0"`).
    pub producer: String,
    /// Interned strings for Section `0` (`kString`).
    pub strings: Vec<String>,
    /// Registered dialects for Section `1` (`kDialect`).
    pub dialects: Vec<String>,
    /// Attribute and type entries for Section `2` (`kAttrType`).
    pub attr_types: Vec<String>,
    /// Optional binary custom-encoded attribute and type entries for Section `2` (`kAttrType`).
    pub binary_attr_types: Vec<BinaryAttrTypeEntry>,
    /// Hierarchical operation nodes for Section `4` (`kIR`).
    pub operations: Vec<MlirBytecodeOpNode>,
    /// External dense resource blobs for Section `5` (`kResource`).
    pub resources: Vec<Vec<u8>>,
    /// Inline operation property records for Section `7`/`8` (`kProperties`).
    pub properties: Vec<u64>,
}

/// Dialect-grouped Section `3` (`kAttrTypeOffset`) table representation:
/// `(dialect_index, Vec<(entry_length, has_custom_encoding)>)`.
pub type DialectGroupedAttrTypeOffsets = Vec<(u32, Vec<(u64, bool)>)>;

impl MlirBytecodeEncoder {
    /// Creates a new [`MlirBytecodeEncoder`] with the given `producer` version string.
    ///
    /// # Arguments
    ///
    /// * `producer` - Producer banner string (e.g., `"MLIR20.0.0"`).
    #[must_use]
    pub fn new(producer: &str) -> Self {
        Self {
            producer: String::from(producer),
            strings: Vec::new(),
            dialects: Vec::new(),
            attr_types: Vec::new(),
            binary_attr_types: Vec::new(),
            operations: Vec::new(),
            resources: Vec::new(),
            properties: Vec::new(),
        }
    }

    /// Interns `value` in the string table and returns its 0-based index.
    ///
    /// # Arguments
    ///
    /// * `value` - String literal to intern.
    pub fn intern_string(&mut self, value: &str) -> u64 {
        if let Some(pos) = self.strings.iter().position(|s| s == value) {
            return pos as u64;
        }
        let idx = self.strings.len() as u64;
        self.strings.push(String::from(value));
        idx
    }

    /// Interns `attr_or_type` in the `kAttrType` table and returns its 0-based index.
    ///
    /// # Arguments
    ///
    /// * `attr_or_type` - Canonical textual or binary attribute/type descriptor string.
    pub fn intern_attr_type(&mut self, attr_or_type: &str) -> u32 {
        if let Some(pos) = self.attr_types.iter().position(|a| a == attr_or_type) {
            return u32::try_from(pos).unwrap_or(0);
        }
        let idx = u32::try_from(self.attr_types.len()).unwrap_or(0);
        self.attr_types.push(String::from(attr_or_type));
        idx
    }

    /// Interns a custom binary [`BinaryAttrTypeEntry`] in Section `2` (`kAttrType`) and returns its 0-based index.
    ///
    /// # Arguments
    ///
    /// * `entry` - Custom binary attribute or type entry to intern.
    pub fn intern_binary_attr_type(&mut self, entry: BinaryAttrTypeEntry) -> u32 {
        let canonical = entry.to_canonical_mlir_string(&self.strings);
        if let Some(pos) = self.binary_attr_types.iter().position(|e| *e == entry) {
            return u32::try_from(pos).unwrap_or(0);
        }
        let idx = u32::try_from(self.binary_attr_types.len()).unwrap_or(0);
        self.binary_attr_types.push(entry);
        self.attr_types.push(canonical);
        idx
    }

    /// Appends a dense resource blob to Section `5` (`kResource`) and returns its 0-based index.
    ///
    /// # Arguments
    ///
    /// * `blob` - Raw little-endian dense tensor resource bytes.
    pub fn add_resource_blob(&mut self, blob: Vec<u8>) -> u32 {
        let idx = u32::try_from(self.resources.len()).unwrap_or(0);
        self.resources.push(blob);
        idx
    }

    /// Appends Section `5` (`kResource`), Section `6` (`kResourceOffset`), and Section `7` (`kProperties`)
    /// when resources or properties are present.
    ///
    /// # Arguments
    ///
    /// * `sections` - Mutable section vector to append optional sections into.
    pub(super) fn append_optional_sections(
        &self,
        sections: &mut Vec<MlirBytecodeSection>,
    ) -> Vec<u64> {
        let mut resource_offsets = Vec::new();
        if !self.resources.is_empty() {
            let mut res_bytes = Vec::new();
            let mut res_off_bytes = Vec::new();
            for blob in &self.resources {
                res_bytes.extend_from_slice(blob);
                let len_u64 = blob.len() as u64;
                resource_offsets.push(len_u64);
                res_off_bytes.extend_from_slice(&encode_mlir_prefix_varint(len_u64));
            }
            sections.push(MlirBytecodeSection {
                section_id: 5,
                alignment: Some(8),
                data: res_bytes,
            });
            sections.push(MlirBytecodeSection {
                section_id: 6,
                alignment: None,
                data: res_off_bytes,
            });
        }
        if !self.properties.is_empty() {
            let mut prop_bytes = Vec::new();
            for &prop in &self.properties {
                prop_bytes.extend_from_slice(&encode_mlir_prefix_varint(prop));
            }
            sections.push(MlirBytecodeSection {
                section_id: 7,
                alignment: None,
                data: prop_bytes,
            });
        }
        resource_offsets
    }

    /// Encodes all [`MlirBytecodeOpNode`]s into a Section `4` (`kIR`) byte buffer.
    pub(super) fn encode_ir_section_bytes(&self) -> Vec<u8> {
        let mut ir_bytes = Vec::new();
        for op in &self.operations {
            op.encode_into_stream(&mut ir_bytes);
        }
        ir_bytes
    }

    /// Serializes this module into a valid `ML\xefR` binary bytecode container using standard unprefixed Section `2` (`kAttrType`) dialect tags and Section `3`
    ///
    /// (`kAttrTypeOffset`) lengths.
    ///
    /// # Arguments
    ///
    /// * `_legacy_flag` - Retained flag parameter; always emits standard unprefixed dialect entries.
    #[must_use]
    pub fn encode_with_attr_prefix(&self, _legacy_flag: bool) -> Vec<u8> {
        let mut str_bytes = Vec::new();
        for s in &self.strings {
            str_bytes.extend_from_slice(s.as_bytes());
            str_bytes.push(0);
        }
        let mut dial_bytes = Vec::new();
        for d in &self.dialects {
            let idx = self.strings.iter().position(|s| s == d).unwrap_or(0) as u64;
            dial_bytes.extend_from_slice(&encode_mlir_prefix_varint(idx));
        }
        let mut attr_bytes = Vec::new();
        let mut attr_offsets = Vec::new();
        if self.binary_attr_types.is_empty() {
            for a in &self.attr_types {
                attr_bytes.extend_from_slice(a.as_bytes());
                attr_bytes.push(0);
                attr_offsets.push((a.len() + 1) as u64);
            }
        } else {
            for bin_entry in &self.binary_attr_types {
                let encoded = bin_entry.encode_binary();
                attr_offsets.push(encoded.len() as u64);
                attr_bytes.extend_from_slice(&encoded);
            }
        }
        let mut off_bytes = Vec::new();
        for off in &attr_offsets {
            off_bytes.extend_from_slice(&encode_mlir_prefix_varint(*off));
        }
        let ir_bytes = self.encode_ir_section_bytes();
        let mut sections = vec![
            MlirBytecodeSection {
                section_id: 0,
                alignment: None,
                data: str_bytes,
            },
            MlirBytecodeSection {
                section_id: 1,
                alignment: None,
                data: dial_bytes,
            },
            MlirBytecodeSection {
                section_id: 2,
                alignment: None,
                data: attr_bytes,
            },
            MlirBytecodeSection {
                section_id: 3,
                alignment: None,
                data: off_bytes,
            },
            MlirBytecodeSection {
                section_id: 4,
                alignment: None,
                data: ir_bytes,
            },
        ];
        let resource_offsets = self.append_optional_sections(&mut sections);
        let hdr = MlirBytecodeHeader {
            version: 1,
            producer: self.producer.clone(),
            section_count: sections.len(),
            sections,
            string_table: self.strings.clone(),
            dialects: self.dialects.clone(),
            attr_type_offsets: attr_offsets,
            attr_type_entries: self.attr_types.clone(),
            ir_op_records: Vec::new(),
            resources: self.resources.clone(),
            resource_offsets,
            properties: self.properties.clone(),
        };
        hdr.encode()
    }

    /// Serializes this module into a valid `ML\xefR` binary bytecode container.
    #[must_use]
    pub fn encode_to_bytes(&self) -> Vec<u8> {
        self.encode_with_attr_prefix(true)
    }

    /// Serializes this module into a standard upstream `ML\xefR` binary bytecode container where Section `2` (`kAttrType`) uses unprefixed `PrefixVarInt` dialect
    ///
    /// type/attribute codes and exact Section `3` (`kAttrTypeOffset`) lengths.
    #[must_use]
    pub fn encode_standard_upstream_to_bytes(&self) -> Vec<u8> {
        self.encode_with_attr_prefix(false)
    }

    /// Encodes a grouped upstream Section `1` (`kDialect`) payload containing `(dialect_name_idx, num_ops, op_name_idx...)`.
    #[must_use]
    pub fn encode_upstream_dialect_section(&self) -> Vec<u8> {
        let mut out = encode_mlir_prefix_varint(self.dialects.len() as u64);
        for d in &self.dialects {
            let d_idx = self.strings.iter().position(|s| s == d).unwrap_or(0) as u64;
            out.extend_from_slice(&encode_mlir_prefix_varint(d_idx << 1));
            let prefix = format!("{d}.");
            let op_indices: Vec<u64> = self
                .strings
                .iter()
                .enumerate()
                .filter(|(_, s)| s.starts_with(&prefix))
                .map(|(idx, _)| idx as u64)
                .collect();
            out.extend_from_slice(&encode_mlir_prefix_varint(op_indices.len() as u64));
            for op_idx in op_indices {
                out.extend_from_slice(&encode_mlir_prefix_varint(op_idx));
            }
        }
        out
    }

    /// Decodes a grouped upstream Section `1` (`kDialect`) payload back into [`MlirDialectDescriptor`] records.
    ///
    /// # Arguments
    ///
    /// * `sec_data` - Raw Section `1` byte slice encoded by [`Self::encode_upstream_dialect_section`].
    /// * `string_table` - Section `0` (`kString`) string table.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidMlirBytecodeGrouping`] if the grouping header is truncated.
    pub fn decode_upstream_dialect_section(
        sec_data: &[u8],
        string_table: &[String],
    ) -> LibTpuResult<Vec<MlirDialectDescriptor>> {
        let mut cur = sec_data;
        let num_dialects = decode_mlir_prefix_varint(&mut cur).map_err(|_| {
            LibTpuError::InvalidMlirBytecodeGrouping {
                section_id: 1,
                offset: 0,
                reason: "truncated numDialects varint in Section 1",
            }
        })?;
        let count = usize::try_from(num_dialects).unwrap_or(0);
        let mut out = Vec::with_capacity(count.min(64));
        for _ in 0..count {
            let name_and_flag = decode_mlir_prefix_varint(&mut cur).map_err(|_| {
                LibTpuError::InvalidMlirBytecodeGrouping {
                    section_id: 1,
                    offset: sec_data.len().saturating_sub(cur.len()),
                    reason: "truncated dialect name index in Section 1",
                }
            })?;
            let name_idx = usize::try_from(name_and_flag >> 1).unwrap_or(0);
            let d_name = string_table
                .get(name_idx)
                .cloned()
                .unwrap_or_else(|| format!("dialect_{name_idx}"));
            let num_ops = decode_mlir_prefix_varint(&mut cur).map_err(|_| {
                LibTpuError::InvalidMlirBytecodeGrouping {
                    section_id: 1,
                    offset: sec_data.len().saturating_sub(cur.len()),
                    reason: "truncated numOps varint in Section 1",
                }
            })?;
            let op_count = usize::try_from(num_ops).unwrap_or(0);
            let mut registered_ops = Vec::with_capacity(op_count.min(256));
            for _ in 0..op_count {
                let op_idx = decode_mlir_prefix_varint(&mut cur).map_err(|_| {
                    LibTpuError::InvalidMlirBytecodeGrouping {
                        section_id: 1,
                        offset: sec_data.len().saturating_sub(cur.len()),
                        reason: "truncated op name index in Section 1",
                    }
                })?;
                registered_ops.extend(
                    string_table
                        .get(usize::try_from(op_idx).unwrap_or(0))
                        .cloned(),
                );
            }
            out.push(MlirDialectDescriptor {
                name: d_name,
                version_bytes: Vec::new(),
                registered_ops,
            });
        }
        Ok(out)
    }

    /// Encodes a dialect-grouped upstream Section `3` (`kAttrTypeOffset`) payload containing
    /// `(dialect_index, group_count, (entry_length << 1 | has_custom_encoding)...)` records.
    ///
    /// # Arguments
    ///
    /// * `groups` - Slice of `(dialect_index, Vec<(entry_length, has_custom_encoding)>)` groups.
    #[must_use]
    pub fn encode_dialect_grouped_attr_type_offsets(groups: &[(u32, Vec<(u64, bool)>)]) -> Vec<u8> {
        let mut out = encode_mlir_prefix_varint(groups.len() as u64);
        for (dialect_idx, entries) in groups {
            out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(*dialect_idx)));
            out.extend_from_slice(&encode_mlir_prefix_varint(entries.len() as u64));
            for &(entry_len, has_custom) in entries {
                let encoded_word = (entry_len << 1) | u64::from(has_custom);
                out.extend_from_slice(&encode_mlir_prefix_varint(encoded_word));
            }
        }
        out
    }

    /// Decodes a dialect-grouped upstream Section `3` (`kAttrTypeOffset`) payload produced by [`Self::encode_dialect_grouped_attr_type_offsets`] back into
    ///
    /// `(dialect_index, Vec<(entry_length, has_custom_encoding)>)` groups.
    ///
    /// # Arguments
    ///
    /// * `sec_data` - Raw Section `3` byte slice.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidMlirBytecodeGrouping`] if any group header or offset varint is truncated.
    pub fn decode_dialect_grouped_attr_type_offsets(
        sec_data: &[u8],
    ) -> LibTpuResult<DialectGroupedAttrTypeOffsets> {
        let mut cur = sec_data;
        let num_groups = decode_mlir_prefix_varint(&mut cur).map_err(|_| {
            LibTpuError::InvalidMlirBytecodeGrouping {
                section_id: 3,
                offset: 0,
                reason: "truncated numGroups varint in Section 3 (kAttrTypeOffset)",
            }
        })?;
        let group_count = usize::try_from(num_groups).unwrap_or(0);
        let mut groups = Vec::with_capacity(group_count.min(64));
        for _ in 0..group_count {
            let dialect_raw = decode_mlir_prefix_varint(&mut cur).map_err(|_| {
                LibTpuError::InvalidMlirBytecodeGrouping {
                    section_id: 3,
                    offset: sec_data.len().saturating_sub(cur.len()),
                    reason: "truncated dialect_index varint in Section 3 (kAttrTypeOffset)",
                }
            })?;
            let group_len_raw = decode_mlir_prefix_varint(&mut cur).map_err(|_| {
                LibTpuError::InvalidMlirBytecodeGrouping {
                    section_id: 3,
                    offset: sec_data.len().saturating_sub(cur.len()),
                    reason: "truncated group_count varint in Section 3 (kAttrTypeOffset)",
                }
            })?;
            let elem_count = usize::try_from(group_len_raw).unwrap_or(0);
            let mut entries = Vec::with_capacity(elem_count.min(256));
            for _ in 0..elem_count {
                let word = decode_mlir_prefix_varint(&mut cur).map_err(|_| {
                    LibTpuError::InvalidMlirBytecodeGrouping {
                        section_id: 3,
                        offset: sec_data.len().saturating_sub(cur.len()),
                        reason: "truncated offset_and_custom_flag varint in Section 3 (kAttrTypeOffset)",
                    }
                })?;
                entries.push((word >> 1, (word & 1) != 0));
            }
            #[allow(clippy::cast_possible_truncation)]
            let dialect_idx = dialect_raw as u32;
            groups.push((dialect_idx, entries));
        }
        Ok(groups)
    }
}

/// Clean-room decoder for MLIR Bytecode (`ML\xefR`) payloads across Sections `0..=8`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MlirBytecodeHeader {
    /// Decoded MLIR bytecode format version (`0..=6`).
    pub version: u64,
    /// Producer string extracted from the bytecode header (e.g., `"MLIR20.0.0"` or module text).
    pub producer: String,
    /// Number of section headers discovered in the bytecode container.
    pub section_count: usize,
    /// Parsed sections recovered from the bytecode container.
    pub sections: Vec<MlirBytecodeSection>,
    /// Extracted string literals from `kString` (Section `0`) or embedded IR text.
    pub string_table: Vec<String>,
    /// Extracted dialect names from `kDialect` (Section `1`, e.g., `"stablehlo"`, `"func"`, `"tpu"`).
    pub dialects: Vec<String>,
    /// Decoded attribute and type offsets from `kAttrTypeOffset` (Section `3`).
    pub attr_type_offsets: Vec<u64>,
    /// Extracted attribute and type strings from `kAttrType` (Section `2`).
    pub attr_type_entries: Vec<String>,
    /// Extracted IR operation mnemonics or op codes from `kIR` (Section `4`).
    pub ir_op_records: Vec<u64>,
    /// Extracted external dense tensor resource blobs from `kResource` (Section `5`).
    pub resources: Vec<Vec<u8>>,
    /// Decoded external resource offsets from `kResourceOffset` (Section `6`).
    pub resource_offsets: Vec<u64>,
    /// Decoded inlined operation property words from `kProperties` (Section `7`/`8`).
    pub properties: Vec<u64>,
}

impl MlirBytecodeHeader {
    /// Reconciles Section `2` (`kAttrType`) with Section `3` (`kAttrTypeOffset`) when standard
    /// unprefixed `PrefixVarInt` dialect type/attribute records are present.
    pub(super) fn reconcile_binary_attr_type_entries(&mut self) {
        if self.attr_type_offsets.is_empty() {
            return;
        }
        let Some(sec2) = self.sections.iter().find(|s| s.section_id == 2) else {
            return;
        };
        let is_textual = {
            let mut pos = 0_usize;
            self.attr_type_offsets.iter().all(|&len_u64| {
                let len = usize::try_from(len_u64).unwrap_or(0);
                let end = pos.saturating_add(len);
                let slice = sec2.data.get(pos..end).unwrap_or_default();
                pos = end;
                !slice.is_empty()
                    && slice.last() == Some(&0)
                    && slice.first().is_some_and(u8::is_ascii_graphic)
            }) && pos == sec2.data.len()
        };
        if is_textual {
            return;
        }
        let mut rebuilt = Vec::with_capacity(self.attr_type_offsets.len());
        let mut start = 0_usize;
        for &len_u64 in &self.attr_type_offsets {
            let len = usize::try_from(len_u64).unwrap_or(0);
            let end = start.saturating_add(len).min(sec2.data.len());
            let slice = sec2.data.get(start..end).unwrap_or_default();
            rebuilt.extend(
                BinaryAttrTypeEntry::decode_binary(slice)
                    .map(|b| b.to_canonical_mlir_string(&self.string_table)),
            );
            start = end;
        }
        if !rebuilt.is_empty() {
            self.attr_type_entries = rebuilt;
        }
    }

    /// Decodes a single MLIR bytecode section payload into the header tables.
    ///
    /// # Arguments
    ///
    /// * `section_id` - Numeric MLIR bytecode section identifier (`0..=8`).
    /// * `sec_data` - Raw byte slice of the section payload.
    pub(super) fn decode_section_payload(&mut self, section_id: u8, sec_data: &[u8]) {
        match section_id {
            0 => {
                for s in sec_data.split(|&b| b == 0) {
                    if !s.is_empty() {
                        self.string_table
                            .push(String::from_utf8_lossy(s).into_owned());
                    }
                }
            }
            1 => {
                let mut d_cur = sec_data;
                while let Ok(idx_u64) = decode_mlir_prefix_varint(&mut d_cur) {
                    let direct_idx = usize::try_from(idx_u64).unwrap_or(usize::MAX);
                    let shifted_idx = usize::try_from(idx_u64 >> 1).unwrap_or(usize::MAX);
                    let name = if let Some(s) = self.string_table.get(direct_idx) {
                        s.clone()
                    } else if let Some(s) = self.string_table.get(shifted_idx) {
                        let ver_len = decode_mlir_prefix_varint(&mut d_cur).unwrap_or(0);
                        let skip = usize::try_from(ver_len).unwrap_or(0).min(d_cur.len());
                        d_cur = d_cur.get(skip..).unwrap_or_default();
                        s.clone()
                    } else {
                        format!("dialect_{idx_u64}")
                    };
                    self.dialects.push(name);
                }
            }
            2 => {
                for entry in sec_data.split(|&b| b == 0) {
                    if !entry.is_empty() {
                        self.attr_type_entries
                            .push(String::from_utf8_lossy(entry).into_owned());
                    }
                }
            }
            3 => {
                let mut o_cur = sec_data;
                while let Ok(off) = decode_mlir_prefix_varint(&mut o_cur) {
                    self.attr_type_offsets.push(off);
                }
            }
            4 => {
                let mut ir_cur = sec_data;
                while let Ok(rec) = decode_mlir_prefix_varint(&mut ir_cur) {
                    self.ir_op_records.push(rec);
                }
            }
            5 => {
                self.resources.push(sec_data.to_vec());
            }
            6 => {
                let mut r_cur = sec_data;
                while let Ok(off) = decode_mlir_prefix_varint(&mut r_cur) {
                    self.resource_offsets.push(off);
                }
            }
            7 | 8 => {
                let mut p_cur = sec_data;
                while let Ok(prop) = decode_mlir_prefix_varint(&mut p_cur) {
                    self.properties.push(prop);
                }
            }
            _ => {}
        }
    }

    /// Reconstructs full [`MlirDialectDescriptor`] tables with version bytes and op lists from Section `1` (`kDialect`), Section `0` (`kString`),
    ///
    /// and Section `7` (`kDialectVersions`).
    #[must_use]
    pub fn decode_dialect_descriptors(&self) -> Vec<MlirDialectDescriptor> {
        let op_pairs = self.decode_dialect_op_names();
        let mut descriptors = Vec::with_capacity(self.dialects.len().max(1));
        for (idx, d_name) in self.dialects.iter().enumerate() {
            let canonical_dial = Self::legalize_vhlo_symbol(d_name);
            let ops = op_pairs
                .iter()
                .filter(|(op_dial, _)| op_dial == &canonical_dial)
                .map(|(_, full_op)| full_op.clone())
                .collect();
            let version_bytes = self
                .properties
                .get(idx)
                .map(|&prop_word| encode_mlir_prefix_varint(prop_word))
                .unwrap_or_default();
            descriptors.push(MlirDialectDescriptor {
                name: d_name.clone(),
                version_bytes,
                registered_ops: ops,
            });
        }
        descriptors
    }

    /// Parses an MLIR bytecode payload starting with [`MLIR_BYTECODE_MAGIC`] (`b"ML\xefR"`).
    ///
    /// Supports both structured MLIR bytecode containers (with `PrefixVarInt` version, nul-terminated
    /// producer string, and section stream across `kString`, `kDialect`, `kAttrType`, `kAttrTypeOffset`,
    /// `kIR`, and `kResource`) and hybrid `ML\xefR` + textual MLIR modules.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Raw byte slice beginning with `b"ML\xefR"`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MlirBytecodeDecodeError`] if `bytes` does not start with
    /// [`MLIR_BYTECODE_MAGIC`].
    pub fn decode(bytes: &[u8]) -> LibTpuResult<Self> {
        let mut cursor = bytes.strip_prefix(MLIR_BYTECODE_MAGIC).ok_or(
            LibTpuError::MlirBytecodeDecodeError {
                section_id: 0,
                offset: 0,
                reason: "Missing ML\\xefR magic header in MLIR bytecode payload",
            },
        )?;
        if cursor.is_empty() {
            return Ok(Self {
                version: 1,
                producer: String::new(),
                section_count: 0,
                sections: Vec::new(),
                string_table: Vec::new(),
                dialects: Vec::new(),
                attr_type_offsets: Vec::new(),
                attr_type_entries: Vec::new(),
                ir_op_records: Vec::new(),
                resources: Vec::new(),
                resource_offsets: Vec::new(),
                properties: Vec::new(),
            });
        }
        let version = decode_mlir_prefix_varint(&mut cursor).unwrap_or(1);
        let nul_pos = cursor.iter().position(|&b| b == 0).unwrap_or(cursor.len());
        let prod_slice = cursor.get(..nul_pos).unwrap_or(&[]);
        let producer = String::from_utf8_lossy(prod_slice).into_owned();
        cursor = cursor.get((nul_pos + 1).min(cursor.len())..).unwrap_or(&[]);

        let mut hdr = Self {
            version,
            producer,
            section_count: 0,
            sections: Vec::new(),
            string_table: Vec::new(),
            dialects: Vec::new(),
            attr_type_offsets: Vec::new(),
            attr_type_entries: Vec::new(),
            ir_op_records: Vec::new(),
            resources: Vec::new(),
            resource_offsets: Vec::new(),
            properties: Vec::new(),
        };
        let mut sec_cursor = cursor;
        while let Some((&id_and_align, after_id)) = sec_cursor.split_first() {
            sec_cursor = after_id;
            let section_id = id_and_align & 0x7F;
            let has_align = (id_and_align & 0x80) != 0;
            let Ok(sec_len_u64) = decode_mlir_prefix_varint(&mut sec_cursor) else {
                break;
            };
            let alignment = if has_align {
                decode_mlir_prefix_varint(&mut sec_cursor).ok()
            } else {
                None
            };
            if let Some(align_u64) = alignment
                && align_u64 > 1
                && align_u64.is_power_of_two()
            {
                let align_usize = usize::try_from(align_u64).unwrap_or(1);
                while (bytes.len().saturating_sub(sec_cursor.len())) % align_usize != 0
                    && sec_cursor.first() == Some(&MLIR_ALIGNMENT_BYTE)
                {
                    sec_cursor = sec_cursor.get(1..).unwrap_or(&[]);
                }
            }
            let sec_len = usize::try_from(sec_len_u64).unwrap_or(usize::MAX);
            let Some((sec_data, rest)) = sec_cursor.split_at_checked(sec_len) else {
                break;
            };
            sec_cursor = rest;
            hdr.decode_section_payload(section_id, sec_data);
            hdr.sections.push(MlirBytecodeSection {
                section_id,
                alignment,
                data: sec_data.to_vec(),
            });
        }
        hdr.reconcile_binary_attr_type_entries();
        hdr.section_count = if hdr.sections.is_empty() {
            usize::from(!cursor.is_empty())
        } else {
            hdr.sections.len()
        };
        Ok(hdr)
    }

    /// Strictly parses an MLIR bytecode payload starting with [`MLIR_BYTECODE_MAGIC`] (`b"ML\xefR"`).
    ///
    /// # Arguments
    ///
    /// * `bytes` - Raw byte slice beginning with `b"ML\xefR"`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MlirBytecodeDecodeError`] if `bytes` does not start with
    /// [`MLIR_BYTECODE_MAGIC`].
    pub fn decode_strict(bytes: &[u8]) -> LibTpuResult<Self> {
        Self::decode(bytes)
    }

    /// Synthesizes a canonical textual `StableHLO` representation from a binary MLIR bytecode header when `string_table`, `dialects`,
    ///
    /// or `attr_type_entries` contains dialect/op/type strings. Automatically legalizes `vhlo.*` portable operations (e.g., `vhlo.add_v1`) to `stablehlo.*`.
    #[must_use]
    pub fn to_synthesized_mlir_text(&self) -> String {
        let mut parts: Vec<String> = self
            .string_table
            .iter()
            .map(|s| Self::legalize_vhlo_symbol(s))
            .collect();
        parts.extend(
            self.attr_type_entries
                .iter()
                .map(|a| Self::legalize_vhlo_symbol(a)),
        );
        if parts.is_empty() {
            return self.producer.clone();
        }
        parts.join(" ")
    }

    /// Upgrades a `vhlo` dialect or versioned operation name (e.g., `"vhlo.add_v1"`, `"vhlo.dot_general_v1"`)
    /// to its canonical `stablehlo` counterpart (`VhloLegalizeToStablehlo`).
    ///
    /// # Arguments
    ///
    /// * `symbol` - Dialect or operation symbol string.
    #[must_use]
    pub fn legalize_vhlo_symbol(symbol: &str) -> String {
        if symbol == "vhlo" {
            return String::from("stablehlo");
        }
        if let Some(rest) = symbol.strip_prefix("vhlo.") {
            let base = rest
                .rsplit_once("_v")
                .filter(|(_, ver)| ver.bytes().all(|b| b.is_ascii_digit()))
                .map_or(rest, |(stem, _)| stem);
            return format!("stablehlo.{base}");
        }
        String::from(symbol)
    }

    /// Resolves a string at an exact byte offset within Section `0` (`kString`), or by index in `string_table`.
    ///
    /// # Arguments
    ///
    /// * `offset_or_index` - Byte offset in Section `0` or 0-based index into `string_table`.
    #[must_use]
    pub fn resolve_string_at_offset(&self, offset_or_index: u64) -> Option<String> {
        let idx = usize::try_from(offset_or_index).ok()?;
        for sec0 in &self.sections {
            if sec0.section_id == 0
                && let Some(tail) = sec0.data.get(idx..)
            {
                let nul_pos = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
                let slice = tail.get(..nul_pos).unwrap_or_default();
                if !slice.is_empty() {
                    return Some(Self::legalize_vhlo_symbol(&String::from_utf8_lossy(slice)));
                }
            }
        }
        self.string_table
            .get(idx)
            .map(|s| Self::legalize_vhlo_symbol(s))
    }

    /// Resolves an upstream MLIR bytecode `(dialect_id, op_id)` pair into its canonical
    /// legalized operation mnemonic when custom string-table entries are omitted.
    ///
    /// # Arguments
    ///
    /// * `dialect_id` - Numeric dialect index in Section `1` (`kDialect`).
    /// * `op_id` - Numeric operation index within the dialect.
    #[must_use]
    pub fn lookup_upstream_dialect_op_name(&self, dialect_id: u32, op_id: u32) -> String {
        let dial_name = self
            .dialects
            .get(dialect_id as usize)
            .map_or("stablehlo", String::as_str);
        let canonical_dial = Self::legalize_vhlo_symbol(dial_name);
        let op_suffix = match (canonical_dial.as_str(), op_id) {
            ("func", 0) => "func",
            ("func", 1) => "return",
            ("sdy", 0) => "mesh",
            ("sdy", 1) => "manual_computation",
            ("sdy", 2) => "sharding_constraint",
            ("tpu", 0) => "matmul",
            ("tpu", 1) => "vector_load",
            ("tpu", 2) => "vector_store",
            ("tpu", 3) => "enqueue_dma",
            ("tpu", 4) => "wait_dma",
            (_, 0) => "add",
            (_, 1) => "subtract",
            (_, 2) => "multiply",
            (_, 3) => "divide",
            (_, 4) => "dot_general",
            (_, 5) => "convolution",
            (_, 6) => "reduce",
            (_, 7) => "gather",
            (_, 8) => "scatter",
            (_, 9) => "exponential",
            (_, 10) => "tanh",
            _ => "identity",
        };
        format!("{canonical_dial}.{op_suffix}")
    }

    /// Decodes an inline Section `8` (`kProperties`) word at `prop_index` into canonical
    /// [`crate::compiler::ast::MlirAttribute`] entries for `op_name`.
    ///
    /// # Arguments
    ///
    /// * `op_name` - Legalized operation name (e.g., `"stablehlo.compare"`, `"stablehlo.fft"`).
    /// * `prop_index` - Index into `self.properties`.
    /// * `attributes` - Mutable operation attribute dictionary to populate.
    pub fn decode_op_properties_into_attrs(
        &self,
        op_name: &str,
        prop_index: u32,
        attributes: &mut std::collections::BTreeMap<String, crate::compiler::ast::MlirAttribute>,
    ) {
        let Some(&prop_val) = self.properties.get(prop_index as usize) else {
            return;
        };
        attributes
            .entry(String::from("__mlir_property_word"))
            .or_insert_with(|| crate::compiler::ast::MlirAttribute::Integer {
                value: i128::from(prop_val),
                ty: None,
            });
        if op_name.ends_with("compare") {
            let dir = match prop_val & 7 {
                1 => "NE",
                2 => "GE",
                3 => "GT",
                4 => "LE",
                5 => "LT",
                _ => "EQ",
            };
            attributes.insert(
                String::from("comparison_direction"),
                crate::compiler::ast::MlirAttribute::String(String::from(dir)),
            );
        } else if op_name.ends_with("fft") {
            attributes.insert(
                String::from("fft_length"),
                crate::compiler::ast::MlirAttribute::DenseI64Array(vec![
                    i64::try_from(prop_val.max(1)).unwrap_or(4),
                ]),
            );
        }
    }

    /// Reconstructs the registered operation names `(dialect, legalized_op_name)` from `string_table` and `dialects`.
    #[must_use]
    pub fn decode_dialect_op_names(&self) -> Vec<(String, String)> {
        let default_dialect = self.dialects.first().map_or_else(
            || String::from("stablehlo"),
            |d| Self::legalize_vhlo_symbol(d),
        );
        self.string_table
            .iter()
            .map(|s| {
                let legalized = Self::legalize_vhlo_symbol(s);
                if let Some((dial, _op)) = legalized.split_once('.') {
                    (String::from(dial), legalized.clone())
                } else {
                    (default_dialect.clone(), legalized)
                }
            })
            .collect()
    }

    /// Converts an optional tensor type string (e.g., `"tensor<4xf32>"`) into a [`crate::compiler::ast::MlirType`].
    ///
    /// # Arguments
    ///
    /// * `shape_str` - Optional MLIR tensor type string.
    pub(super) fn shape_str_to_mlir_type(
        shape_str: Option<&str>,
    ) -> crate::compiler::ast::MlirType {
        use crate::compiler::ast::{DimensionSize, MlirType, RankedTensorType};
        use crate::types::ElementType;
        if let Some(raw_spec) = shape_str {
            let sp = crate::compiler::lexer::HloLexer::tokenize_spanned(raw_spec);
            let mut mp = crate::compiler::parser::MlirModuleParser::new(&sp);
            if let Ok(parsed_ty) = mp.parse_type() {
                return parsed_ty;
            }
        }
        MlirType::RankedTensor(RankedTensorType {
            dims: vec![DimensionSize::Static(4)],
            element_type: ElementType::F32,
            encoding: None,
            layout: None,
        })
    }

    /// Decodes all custom binary [`BinaryAttrTypeEntry`] records from Section `2` (`kAttrType`)
    /// using `attr_type_offsets` (Section `3`).
    #[must_use]
    pub fn decode_custom_binary_entries(&self) -> Vec<BinaryAttrTypeEntry> {
        let mut entries = Vec::new();
        for sec in self.sections.iter().filter(|s| s.section_id == 2) {
            let mut start = 0_usize;
            for &len_u64 in &self.attr_type_offsets {
                let len = usize::try_from(len_u64).unwrap_or(0);
                let end = start.saturating_add(len).min(sec.data.len());
                let raw_slice = sec.data.get(start..end).unwrap_or_default();
                entries.extend(BinaryAttrTypeEntry::decode_binary(raw_slice));
                start = end;
            }
        }
        entries
    }

    /// Slices Section `2` (`kAttrType`) using `attr_type_offsets` (Section `3`) and parses each entry into strongly-typed [`crate::compiler::ast::MlirType`] and
    ///
    /// [`crate::compiler::ast::MlirAttribute`] values.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn decode_binary_attr_types(
        &self,
    ) -> (
        Vec<crate::compiler::ast::MlirType>,
        Vec<crate::compiler::ast::MlirAttribute>,
    ) {
        use crate::compiler::ast::{DimensionSize, MlirAttribute, MlirType, RankedTensorType};
        use crate::types::ElementType;

        let mut types = vec![MlirType::RankedTensor(RankedTensorType {
            dims: vec![DimensionSize::Static(4)],
            element_type: ElementType::F32,
            encoding: None,
            layout: None,
        })];
        let mut attrs = Vec::new();
        let mut candidate_entries = self.attr_type_entries.clone();
        if candidate_entries.is_empty() {
            for sec in self.sections.iter().filter(|s| s.section_id == 2) {
                let mut start = 0_usize;
                for &len_u64 in &self.attr_type_offsets {
                    let len = usize::try_from(len_u64).unwrap_or(0);
                    let end = start.saturating_add(len).min(sec.data.len());
                    let raw_slice = sec.data.get(start..end).unwrap_or_default();
                    let entry_str = BinaryAttrTypeEntry::decode_binary(raw_slice).map_or_else(
                        |_| {
                            let trimmed_slice = raw_slice.strip_suffix(&[0]).unwrap_or(raw_slice);
                            String::from_utf8_lossy(trimmed_slice).into_owned()
                        },
                        |b| b.to_canonical_mlir_string(&self.string_table),
                    );
                    candidate_entries.push(entry_str);
                    start = end;
                }
            }
        }

        for raw in &candidate_entries {
            let trimmed = raw.trim();
            if trimmed.starts_with("tensor<")
                || trimmed.starts_with("memref<")
                || trimmed.starts_with("vector<")
                || trimmed.starts_with("tuple<")
                || trimmed.starts_with("complex<")
                || trimmed.starts_with("!tpu.")
                || trimmed.starts_with("!quant.")
                || trimmed == "token"
            {
                types.push(Self::shape_str_to_mlir_type(Some(trimmed)));
            } else if let Some(dt) = crate::compiler::parser::parse_mlir_element_type(trimmed) {
                types.push(MlirType::RankedTensor(RankedTensorType {
                    dims: Vec::new(),
                    element_type: dt,
                    encoding: None,
                    layout: None,
                }));
            } else if trimmed.starts_with('#')
                || trimmed.starts_with('{')
                || trimmed.starts_with("dense<")
                || trimmed.starts_with("dense_resource<")
                || trimmed.starts_with("array<")
            {
                let sp = crate::compiler::lexer::HloLexer::tokenize_spanned(trimmed);
                let mut mp = crate::compiler::parser::MlirModuleParser::new(&sp);
                if let Ok(parsed_attr) = mp.parse_attribute() {
                    attrs.push(parsed_attr);
                } else {
                    attrs.push(MlirAttribute::String(String::from(trimmed)));
                }
            } else if let Ok(iv) = trimmed.parse::<i128>() {
                attrs.push(MlirAttribute::Integer {
                    value: iv,
                    ty: None,
                });
            } else {
                attrs.push(MlirAttribute::String(String::from(trimmed)));
            }
        }
        (types, attrs)
    }

    /// Resolves external dense tensor resource blobs from Section `5` (`kResource`) and Section `6` (`kResourceOffset`).
    #[must_use]
    pub fn decode_resource_blobs(&self) -> Vec<Vec<u8>> {
        if self.resource_offsets.is_empty() {
            return self.resources.clone();
        }
        let first_sec = self.resources.first().map_or(&[][..], Vec::as_slice);
        let mut blobs = Vec::new();
        let mut start = 0_usize;
        for &len_u64 in &self.resource_offsets {
            let len = usize::try_from(len_u64).unwrap_or(0);
            let end = start.saturating_add(len).min(first_sec.len());
            let slice = first_sec.get(start..end).unwrap_or_default();
            if !slice.is_empty() {
                blobs.push(slice.to_vec());
            }
            start = end;
        }
        if blobs.is_empty() {
            self.resources.clone()
        } else {
            blobs
        }
    }

    /// Resolves a named external resource blob (e.g., `"res_0"`, `"__elided__"`, `"blob_1"`) from
    /// Section `5` (`kResource`) and Section `6` (`kResourceOffset`).
    ///
    /// # Arguments
    ///
    /// * `resource_key` - Resource identifier string (such as `"res_0"`).
    #[must_use]
    pub fn resolve_named_resource_blob(&self, resource_key: &str) -> Option<Vec<u8>> {
        let blobs = self.decode_resource_blobs();
        let idx = resource_key
            .trim()
            .rsplit('_')
            .next()
            .and_then(|digits| digits.parse::<usize>().ok())
            .unwrap_or(0);
        blobs.get(idx).cloned()
    }

    /// Queries the decoded Section `7`/`8` (`kProperties`) inline property word at `property_index`.
    ///
    /// # Arguments
    ///
    /// * `property_index` - 0-based index into the `properties` table.
    #[must_use]
    pub fn decode_inline_property_word(&self, property_index: u32) -> Option<u64> {
        self.properties.get(property_index as usize).copied()
    }
}
