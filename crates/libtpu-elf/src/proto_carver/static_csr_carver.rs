//! Brotli `GCSR` register-map decoder and x86-64 static CSR shard table carver.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::ProtoSchemaMessage as _;
use prost::Message as _;
use std::fmt::Write as _;

/// Hardware ASIC family identifier for static `.lrodata` CSR range shards in `libtpu.so`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StaticCsrFamily {
    /// Cloud TPU v2 (`jf` / Jellyfish) and v3 (`df` / Dragonfish) shared `jxc` ASIC family.
    Jxc,
    /// Cloud TPU v4 (`pf` / Pufferfish) `pfc` ASIC family.
    Pfc,
    /// Cloud TPU v4lite (`pf_lite` / Pufferfish Lite) `plc` ASIC family.
    Plc,
    /// Cloud TPU v5e (`vf_lite` / Viperfish Lite) `vlc` ASIC family.
    Vlc,
    /// Cloud TPU v5p (`vf` / Viperfish) `vfc` ASIC family.
    Vfc,
    /// Cloud TPU v6e (`gf` / Ghostlite / Trillium) `glc` ASIC family.
    Glc,
    /// Cloud TPU v7x (`iw` / Ironwood / `6acc60406`) `gfc` ASIC family.
    Gfc,
}

impl StaticCsrFamily {
    /// Classifies an Itanium-mangled `PerformanceCounterNameToString{0..N}` symbol into its [`StaticCsrFamily`].
    ///
    /// Returns `None` for non-`PerformanceCounterNameToString` symbols, top-level dispatchers
    /// lacking a numeric shard suffix before `ENS`, or unrecognized namespaces.
    ///
    /// # Arguments
    ///
    /// * `sym_name` - Mangled C++ symbol name from `.symtab`.
    #[must_use]
    pub fn from_mangled_shard_symbol(sym_name: &str) -> Option<Self> {
        if !sym_name.contains("PerformanceCounterNameToString") {
            return None;
        }
        let ens_pos = sym_name.find("ENS")?;
        if !sym_name
            .as_bytes()
            .get(ens_pos.wrapping_sub(1))
            .is_some_and(u8::is_ascii_digit)
        {
            return None;
        }
        if sym_name.contains("3jxc") {
            Some(Self::Jxc)
        } else if sym_name.contains("3pfc") {
            Some(Self::Pfc)
        } else if sym_name.contains("3plc") {
            Some(Self::Plc)
        } else if sym_name.contains("3vlc") {
            Some(Self::Vlc)
        } else if sym_name.contains("3vfc") {
            Some(Self::Vfc)
        } else if sym_name.contains("3glc") {
            Some(Self::Glc)
        } else if sym_name.contains("3gfc") {
            Some(Self::Gfc)
        } else {
            None
        }
    }

    /// Returns the `PCIe` BAR aperture index (`0` or `2`) for `byte_offset` on this ASIC family.
    ///
    /// # Arguments
    ///
    /// * `byte_offset` - Physical CSR byte offset within the BAR window.
    #[must_use]
    pub const fn default_bar_index(self, byte_offset: u64) -> u8 {
        match self {
            Self::Jxc | Self::Pfc | Self::Plc => 2,
            Self::Vlc | Self::Vfc | Self::Glc | Self::Gfc => {
                if byte_offset < 0x8000_0000 {
                    0
                } else {
                    2
                }
            }
        }
    }
}

/// Decoded architectural bitfield inside an [`ExtractedHardwareCsrEntry`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedCsrBitfield {
    /// Bitfield mnemonic identifier (e.g., `"run_status"`, `"pc"`, `"tracemark"`).
    pub mnemonic: String,
    /// Least-significant bit index (`0..63`).
    pub lsb: u32,
    /// Most-significant bit index (`lsb..63`).
    pub msb: u32,
    /// Software access mode string (`"RO"`, `"RW"`, `"W1C"`, `"WO"`).
    pub access: String,
    /// Hardware power-on reset value of this bitfield.
    pub reset_value: u64,
}

/// Complete ground-truth hardware CSR specification extracted from `libtpu.so` Brotli or `.lrodata` tables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedHardwareCsrEntry {
    /// Hierarchical GCSR or `asic_sw` register name.
    pub full_path: String,
    /// `PCIe` BAR aperture index (`0` = BAR0 VF/Gasket aperture, `2` = BAR2 `DeepSea` CSR aperture).
    pub bar_index: u8,
    /// Physical MMIO byte offset within `bar_index`.
    pub byte_offset: u64,
    /// Register width in bits (`32` or `64`).
    pub width_bits: u32,
    /// Software access mode (`"RO"`, `"RW"`, `"W1C"`, `"WO"`).
    pub access: String,
    /// Composite 64-bit hardware power-on reset value.
    pub reset_value: u64,
    /// Ordered bitfield specifications inside this register.
    pub bitfields: Vec<ExtractedCsrBitfield>,
}

/// Maps a `gcsr.proto` `SWAccessType` enum integer (or `0` when unspecified) and `reg_name`
/// to a canonical access mode code (`"RO"`, `"RW"`, `"W1C"`, `"WO"`).
///
/// # Arguments
///
/// * `swaccess` - `GcsrSwAccessType` integer discriminant from `RegField`.
/// * `reg_name` - Register or bitfield name used when `swaccess == 0`.
#[must_use]
pub fn gcsr_swaccess_to_code(swaccess: i32, reg_name: &str) -> &'static str {
    match swaccess {
        1 | 3 | 4 => "RO",
        2 | 5..=10 => "RW",
        11..=20 => "W1C",
        21..=25 => "WO",
        _ => {
            let upper = reg_name.to_ascii_uppercase();
            if upper.contains("CORE_RESET") || upper.contains("DOORBELL") {
                "WO"
            } else if upper.contains("FAULT")
                || upper.contains("PARITY")
                || upper.contains("ERROR_LOG")
                || upper.contains("INTERRUPT_STATUS")
            {
                "W1C"
            } else if upper.contains("STATUS")
                || upper.contains("STATE")
                || upper.contains("COUNTER")
                || upper.ends_with("_COUNT")
                || upper.contains("OCCUPANCY")
                || upper.contains("TIMESTAMP")
            {
                "RO"
            } else {
                "RW"
            }
        }
    }
}

/// Decompresses a Brotli `*_pf_csrs.br` blob and decodes full [`ExtractedHardwareCsrEntry`] descriptors including `gcsr.proto` `RegField` bitfields, access modes,
///
/// BAR apertures, and reset values.
///
/// # Arguments
///
/// * `compressed_br` - Raw Brotli-compressed `RegisterTranslatorData` bytes from `filewrapper_toc`.
///
/// # Errors
///
/// Returns [`LibTpuError`] if Brotli decompression or protobuf wire decoding fails.
pub fn decode_encoded_gcsr_brotli_detailed(
    compressed_br: &[u8],
) -> LibTpuResult<Vec<ExtractedHardwareCsrEntry>> {
    let decompressed = decompress_brotli_csr_table(compressed_br)?;
    let reg_data = RegisterTranslatorData::decode_proto(&decompressed)?;
    let mut entries = Vec::new();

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
            let full_path = format!("{}.{}", node.mnemonic, reg.name);
            let byte_offset = node.base_offset.saturating_add(reg.offset);
            let bar_index = if byte_offset < 0x8000_0000 { 0 } else { 2 };
            let default_access = gcsr_swaccess_to_code(0, &full_path);

            let raw_meta: &[u8] = if !reg.register_data.is_empty() {
                &reg.register_data
            } else if let Ok(data_idx) = usize::try_from(reg.register_data_index)
                && let Some(shared_meta) = reg_data.register_data_table.get(data_idx)
            {
                shared_meta
            } else {
                &[]
            };

            let mut width_bits = u32::try_from(reg.width)
                .ok()
                .filter(|&w| w > 0)
                .map_or(64, |w| w.saturating_mul(8));
            let mut bitfields = Vec::new();
            let mut reset_value = 0_u64;
            let mut reg_access = String::from(default_access);

            if !raw_meta.is_empty() {
                let gcsr_reg = GcsrRegister::decode_proto(raw_meta)?;
                if let Some(gw) = gcsr_reg.width.filter(|&w| w > 0) {
                    width_bits = gw;
                }
                for rf in gcsr_reg.field {
                    let bf_acc = gcsr_swaccess_to_code(rf.swaccess.unwrap_or(0), &full_path);
                    if bitfields.is_empty() {
                        reg_access = String::from(bf_acc);
                    }
                    let lsb = rf.lsb.unwrap_or(0);
                    let msb = rf.msb.unwrap_or(lsb);
                    let init_val = rf.init.unwrap_or(0);
                    let bit_span = msb.saturating_sub(lsb).saturating_add(1);
                    let mask = 1_u64
                        .checked_shl(bit_span)
                        .map_or(u64::MAX, |v| v.wrapping_sub(1));
                    reset_value |= (init_val & mask).checked_shl(lsb).unwrap_or(0);
                    bitfields.push(ExtractedCsrBitfield {
                        mnemonic: rf.mnemonic.unwrap_or_default(),
                        lsb,
                        msb,
                        access: String::from(bf_acc),
                        reset_value: init_val,
                    });
                }
            }

            if bitfields.is_empty() {
                bitfields.push(ExtractedCsrBitfield {
                    mnemonic: String::from("value"),
                    lsb: 0,
                    msb: width_bits.saturating_sub(1),
                    access: reg_access.clone(),
                    reset_value: 0,
                });
            }

            entries.push(ExtractedHardwareCsrEntry {
                full_path,
                bar_index,
                byte_offset,
                width_bits,
                access: reg_access,
                reset_value,
                bitfields,
            });
        }
    }

    Ok(entries)
}

/// Decompresses a Brotli `*_error_collector_error_sources.br` blob and decodes its
/// `asic_sw.generators.errors.ErrorSources` hardware fault and SRAM/HBM ECC CSR map.
///
/// # Arguments
///
/// * `compressed_br` - Raw Brotli-compressed `ErrorSources` bytes from `filewrapper_toc`.
///
/// # Errors
///
/// Returns [`LibTpuError`] if Brotli decompression or protobuf wire decoding fails.
pub fn decode_brotli_error_sources(compressed_br: &[u8]) -> LibTpuResult<ErrorSources> {
    let decompressed = decompress_brotli_csr_table(compressed_br)?;
    ErrorSources::decode_proto(&decompressed)
}

/// Decodes a `*_model_parameters.binarypb` (`jfc`, `dfc`, `pfc`) cost-model blob from `filewrapper_toc`.
///
/// # Arguments
///
/// * `binarypb` - Raw wire-encoded `BarnaCoreModelParameters` bytes.
///
/// # Errors
///
/// Returns [`LibTpuError`] if protobuf wire decoding fails.
pub fn decode_barna_core_model_parameters(
    binarypb: &[u8],
) -> LibTpuResult<BarnaCoreModelParameters> {
    BarnaCoreModelParameters::decode_proto(binarypb)
}

/// Decodes a `barna_core_constant_param_*.binarypb` (`jfc`, `dfc`, `pfc`) cost-model blob from `filewrapper_toc`.
///
/// # Arguments
///
/// * `binarypb` - Raw wire-encoded `BarnaCoreConstantParameters` bytes.
///
/// # Errors
///
/// Returns [`LibTpuError`] if protobuf wire decoding fails.
pub fn decode_barna_core_constant_parameters(
    binarypb: &[u8],
) -> LibTpuResult<BarnaCoreConstantParameters> {
    BarnaCoreConstantParameters::decode_proto(binarypb)
}

/// Reads an unaligned little-endian `u16` at `offset` in `bytes` (`0` if out of bounds).
///
/// # Arguments
///
/// * `bytes` - Source byte slice.
/// * `offset` - Byte offset of the 2-byte integer.
#[inline]
pub(super) fn read_le_u16(bytes: &[u8], offset: usize) -> u16 {
    bytes
        .get(offset..offset.saturating_add(2))
        .map_or(0, |s| u16::from_le(bytemuck::pod_read_unaligned::<u16>(s)))
}

/// Reads an unaligned little-endian `u32` at `offset` in `bytes` (`0` if out of bounds).
///
/// # Arguments
///
/// * `bytes` - Source byte slice.
/// * `offset` - Byte offset of the 4-byte integer.
#[inline]
pub(super) fn read_le_u32(bytes: &[u8], offset: usize) -> u32 {
    bytes
        .get(offset..offset.saturating_add(4))
        .map_or(0, |s| u32::from_le(bytemuck::pod_read_unaligned::<u32>(s)))
}

/// Reads an unaligned little-endian `i32` at `offset` in `bytes` (`0` if out of bounds).
///
/// # Arguments
///
/// * `bytes` - Source byte slice.
/// * `offset` - Byte offset of the 4-byte signed integer.
#[inline]
pub(super) fn read_le_i32(bytes: &[u8], offset: usize) -> i32 {
    bytes
        .get(offset..offset.saturating_add(4))
        .map_or(0, |s| i32::from_le(bytemuck::pod_read_unaligned::<i32>(s)))
}

/// Reads an unaligned little-endian `u64` at `offset` in `bytes` (`0` if out of bounds).
///
/// # Arguments
///
/// * `bytes` - Source byte slice.
/// * `offset` - Byte offset of the 8-byte integer.
#[inline]
pub(super) fn read_le_u64(bytes: &[u8], offset: usize) -> u64 {
    bytes
        .get(offset..offset.saturating_add(8))
        .map_or(0, |s| u64::from_le(bytemuck::pod_read_unaligned::<u64>(s)))
}

/// Reads an unaligned little-endian `i64` at `offset` in `bytes` (`0` if out of bounds).
///
/// # Arguments
///
/// * `bytes` - Source byte slice.
/// * `offset` - Byte offset of the 8-byte signed integer.
#[inline]
pub(super) fn read_le_i64(bytes: &[u8], offset: usize) -> i64 {
    bytes
        .get(offset..offset.saturating_add(8))
        .map_or(0, |s| i64::from_le(bytemuck::pod_read_unaligned::<i64>(s)))
}

/// Decoded RIP-relative / GOT-relative table pointers inside a `PerformanceCounterNameToString` shard.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct ShardTablePointers {
    /// Virtual address of `kCounterRanges` (`24`-byte descriptors), if multi-range.
    pub(super) ranges_va: Option<u64>,
    /// Number of `24`-byte `CounterRange` entries.
    pub(super) num_ranges: usize,
    /// Virtual address of `kRelStrOffsets` (`u16[]`).
    pub(super) rel_str_va: Option<u64>,
    /// Virtual address of the concatenated CSR string pool.
    pub(super) pool_va: Option<u64>,
    /// Base CSR byte offset for single-range shards.
    pub(super) single_base: Option<u64>,
    /// Number of 8-byte CSRs in a single-range shard.
    pub(super) single_count: usize,
}

/// Scans x86-64 machine `code` at `fn_vaddr` for `kCounterRanges`, `kRelStrOffsets`, and string-pool pointers.
///
/// # Arguments
///
/// * `fn_vaddr` - Function start virtual address (`st_value`).
/// * `code` - Function machine-code byte slice.
pub(super) fn scan_shard_table_pointers(fn_vaddr: u64, code: &[u8]) -> ShardTablePointers {
    let mut got_va = 0_u64;
    let mut ptrs = ShardTablePointers::default();
    let mut i = 0_usize;
    while i.saturating_add(12) <= code.len() {
        let cur_va = fn_vaddr.saturating_add(i as u64);
        let pfx3 = code.get(i..i + 3);
        let pfx2 = code.get(i..i + 2);
        if pfx3 == Some(&[0x48, 0x8d, 0x35]) {
            let disp = i64::from(read_le_i32(code, i + 3));
            got_va = cur_va.saturating_add(7).wrapping_add_signed(disp);
        } else if pfx3 == Some(&[0x4c, 0x8d, 0x05]) {
            let disp = i64::from(read_le_i32(code, i + 3));
            ptrs.ranges_va = Some(cur_va.saturating_add(7).wrapping_add_signed(disp));
            if code.get(i + 7) == Some(&0xba) {
                ptrs.num_ranges = usize::try_from(read_le_u32(code, i + 8)).unwrap_or(0);
            }
        } else if pfx3 == Some(&[0x48, 0x8d, 0x15]) {
            let disp = i64::from(read_le_i32(code, i + 3));
            ptrs.rel_str_va = Some(cur_va.saturating_add(7).wrapping_add_signed(disp));
        } else if pfx2 == Some(&[0x48, 0xba]) {
            ptrs.rel_str_va = Some(got_va.wrapping_add_signed(read_le_i64(code, i + 2)));
        } else if pfx2 == Some(&[0x48, 0xb9]) || pfx2 == Some(&[0x48, 0xb8]) {
            ptrs.pool_va = Some(got_va.wrapping_add_signed(read_le_i64(code, i + 2)));
        } else if pfx3 == Some(&[0x48, 0x8d, 0x87]) {
            let neg_disp = i64::from(read_le_i32(code, i + 3));
            ptrs.single_base = u64::try_from(neg_disp.wrapping_neg()).ok();
        } else if pfx2 == Some(&[0x48, 0x3d]) && ptrs.single_count == 0 {
            let span_plus_1 = read_le_u32(code, i + 2);
            ptrs.single_count = usize::try_from(span_plus_1.saturating_sub(1) / 8 + 1).unwrap_or(0);
        }
        i += 1;
    }
    ptrs
}

/// Decodes a single `PerformanceCounterNameToString` x86-64 function shard into `out_entries`.
///
/// # Arguments
///
/// * `elf_bytes` - Complete ELF64 file byte slice.
/// * `spans` - Allocated section spans for virtual-address translation.
/// * `family` - Target [`StaticCsrFamily`].
/// * `fn_vaddr` - Function start virtual address (`st_value`).
/// * `code` - Function machine-code byte slice.
/// * `out_entries` - Output vector receiving decoded [`ExtractedHardwareCsrEntry`] records.
pub(super) fn decode_static_csr_shard_x86_64(
    elf_bytes: &[u8],
    spans: &[AllocSectionSpan],
    family: StaticCsrFamily,
    fn_vaddr: u64,
    code: &[u8],
    out_entries: &mut Vec<ExtractedHardwareCsrEntry>,
) {
    let ptrs = scan_shard_table_pointers(fn_vaddr, code);
    let push_csr = |out: &mut Vec<ExtractedHardwareCsrEntry>, csr_off: u64, cname: String| {
        let access = String::from(gcsr_swaccess_to_code(0, &cname));
        let bar_index = family.default_bar_index(csr_off);
        out.push(ExtractedHardwareCsrEntry {
            full_path: cname,
            bar_index,
            byte_offset: csr_off,
            width_bits: 64,
            access: access.clone(),
            reset_value: 0,
            bitfields: vec![ExtractedCsrBitfield {
                mnemonic: String::from("value"),
                lsb: 0,
                msb: 63,
                access,
                reset_value: 0,
            }],
        });
    };

    let rel_off_opt = ptrs
        .rel_str_va
        .and_then(|va| vaddr_to_file_offset(spans, va));
    let pool_off_opt = ptrs.pool_va.and_then(|va| vaddr_to_file_offset(spans, va));

    if let (Some(ranges_file_off), Some(rel_file_off), Some(pool_file_off)) = (
        ptrs.ranges_va
            .and_then(|va| vaddr_to_file_offset(spans, va)),
        rel_off_opt,
        pool_off_opt,
    ) {
        for r_idx in 0..ptrs.num_ranges {
            let rec_off = ranges_file_off.saturating_add(r_idx.saturating_mul(24));
            let base_off = read_le_u64(elf_bytes, rec_off);
            let stride = u64::from(read_le_u32(elf_bytes, rec_off.saturating_add(8)));
            let str_base =
                usize::try_from(read_le_u32(elf_bytes, rec_off.saturating_add(12))).unwrap_or(0);
            let cnt = usize::from(read_le_u16(elf_bytes, rec_off.saturating_add(16)));
            let rel_idx = usize::from(read_le_u16(elf_bytes, rec_off.saturating_add(18)));

            for k in 0..cnt {
                let u16_off =
                    rel_file_off.saturating_add(rel_idx.saturating_add(k).saturating_mul(2));
                let s0 = usize::from(read_le_u16(elf_bytes, u16_off));
                let s1 = usize::from(read_le_u16(elf_bytes, u16_off.saturating_add(2)));
                let start = pool_file_off.saturating_add(str_base).saturating_add(s0);
                let end = pool_file_off.saturating_add(str_base).saturating_add(s1);
                if let Some(name_slice) = elf_bytes.get(start..end) {
                    let cname = String::from_utf8_lossy(name_slice).into_owned();
                    push_csr(
                        out_entries,
                        base_off.saturating_add((k as u64).saturating_mul(stride)),
                        cname,
                    );
                }
            }
        }
    } else if let (Some(base_off), Some(rel_file_off), Some(pool_file_off)) =
        (ptrs.single_base, rel_off_opt, pool_off_opt)
    {
        for k in 0..ptrs.single_count {
            let u16_off = rel_file_off.saturating_add(k.saturating_mul(2));
            let s0 = usize::from(read_le_u16(elf_bytes, u16_off));
            let s1 = usize::from(read_le_u16(elf_bytes, u16_off.saturating_add(2)));
            let start = pool_file_off.saturating_add(s0);
            let end = pool_file_off.saturating_add(s1);
            if let Some(name_slice) = elf_bytes.get(start..end) {
                let cname = String::from_utf8_lossy(name_slice).into_owned();
                push_csr(
                    out_entries,
                    base_off.saturating_add((k as u64).saturating_mul(8)),
                    cname,
                );
            }
        }
    }
}

/// Extracts all static `.lrodata` / `.rodata` hardware CSR register maps across `jxc` (v2/v3), `pfc` (v4), `plc` (v4lite), `vlc` (v5e), `vfc` (v5p), `glc` (v6e),
///
/// and `gfc` (v7x) from an ELF64 `libtpu.so`.
///
/// # Arguments
///
/// * `elf_bytes` - Complete ELF64 binary image of `libtpu.so`.
///
/// # Errors
///
/// Returns [`LibTpuError::BinaryFormatError`] if `elf_bytes` is not a valid ELF64 object.
pub fn extract_elf64_static_csr_maps(
    elf_bytes: &[u8],
) -> LibTpuResult<BTreeMap<StaticCsrFamily, Vec<ExtractedHardwareCsrEntry>>> {
    let elf = Elf::parse(elf_bytes).map_err(|err| LibTpuError::BinaryFormatError {
        reason: format!("ELF64 static CSR parse failed: {err}"),
    })?;

    let spans = collect_alloc_spans(&elf);

    let mut shards_by_family: BTreeMap<StaticCsrFamily, Vec<(u64, usize)>> = BTreeMap::new();
    for sym in &elf.syms {
        if sym.is_function()
            && sym.st_value > 0
            && sym.st_size > 0
            && let Some(sym_name) = elf.strtab.get_at(sym.st_name)
            && let Some(family) = StaticCsrFamily::from_mangled_shard_symbol(sym_name)
        {
            shards_by_family
                .entry(family)
                .or_default()
                .push((sym.st_value, usize::try_from(sym.st_size).unwrap_or(0)));
        }
    }

    let mut result: BTreeMap<StaticCsrFamily, Vec<ExtractedHardwareCsrEntry>> = BTreeMap::new();
    for (family, mut shards) in shards_by_family {
        shards.sort_unstable_by_key(|&(va, _)| va);
        let mut entries = Vec::new();
        for (fn_va, fn_sz) in shards {
            if let Some(code) = vaddr_to_file_offset(&spans, fn_va)
                .and_then(|off| elf_bytes.get(off..off.saturating_add(fn_sz)))
            {
                decode_static_csr_shard_x86_64(
                    elf_bytes,
                    &spans,
                    family,
                    fn_va,
                    code,
                    &mut entries,
                );
            }
        }
        entries.sort_by(|a, b| (a.byte_offset, &a.full_path).cmp(&(b.byte_offset, &b.full_path)));
        result.insert(family, entries);
    }

    Ok(result)
}

/// Decompiles all carved [`DescriptorTableRecord`] schemas and writes each `.proto` file under `out_dir`.
///
/// # Arguments
///
/// * `records` - Slice of carved [`DescriptorTableRecord`] entries from `protodesc_cold`.
/// * `out_dir` - Root output directory where relative `.proto` paths are written.
///
/// # Errors
///
/// Returns [`LibTpuError::IoError`] if creating parent directories or writing a `.proto` file fails.
pub fn export_decompiled_protos_to_dir(
    records: &[DescriptorTableRecord],
    out_dir: &std::path::Path,
) -> LibTpuResult<usize> {
    let mut written = 0usize;
    for rec in records {
        let Some(rel_name) = rec.file_descriptor.name.as_deref() else {
            continue;
        };
        let target_path = out_dir.join(rel_name);
        let parent = target_path.parent().unwrap_or(out_dir);
        std::fs::create_dir_all(parent)?;
        let rendered = decompile_file_descriptor_to_proto(&rec.file_descriptor);
        let unchanged =
            std::fs::read_to_string(&target_path).is_ok_and(|existing| existing == rendered);
        if !unchanged {
            std::fs::write(&target_path, rendered)?;
        }
        written += 1;
    }
    Ok(written)
}
