//! Embedded chip resources, Brotli CSR trees, firmware overlays, and MMIO trace symbolizer.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use std::fmt::Write as _;
use std::io::Read as _;

/// Decoded collection of embedded `filewrapper_toc` chip configurations, die parts, CSR tables, and runtime ABI descriptors (`EmbeddedChipResourceBundle`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EmbeddedChipResourceBundle {
    /// Decoded `*_chip_configs_*.binarypb` descriptors.
    pub chip_configs: Vec<crate::proto::TpuChipConfigProto>,
    /// Decoded `*_chip_parts.binarypb` descriptors.
    pub chip_parts: Vec<crate::proto::TpuChipPartsProto>,
    /// Decoded `tpu_platform_configs.binarypb` descriptors.
    pub platform_configs: Vec<crate::proto::TpuPlatformConfigsProto>,
    /// Decompressed and decoded `*_csrs.br` (`RegisterTranslatorDataProto`) CSR tables.
    pub csr_tables: Vec<crate::proto::RegisterTranslatorDataProto>,
    /// Decoded `current_tpu_runtime_abi.binarypb` descriptor, if present.
    pub runtime_abi: Option<crate::proto::TpuRuntimeAbiProto>,
    /// Decoded `deepsea_compiler_hash.txt` string, if present.
    pub compiler_hash: Option<String>,
}

/// Decodes embedded chip config, chip parts, platform configs, Brotli CSR tables, and runtime ABI resources from `filewrapper_toc`.
///
/// Inspects `*_chip_configs*.binarypb`, `*_chip_parts*.binarypb`, `*_platform_configs*.binarypb`,
/// `*_csrs.br`, `current_tpu_runtime_abi.binarypb`, and `deepsea_compiler_hash.txt` entries.
///
/// # Arguments
///
/// * `entries` - Slice of [`FileTocEntry`] records carved from `filewrapper_toc`.
///
/// # Errors
///
/// Returns [`LibTpuError`] if any matching `.binarypb` or `.br` payload is malformed.
pub fn decode_embedded_chip_resources(
    entries: &[FileTocEntry],
) -> LibTpuResult<EmbeddedChipResourceBundle> {
    use crate::proto::ProtoSchemaMessage as _;
    let mut bundle = EmbeddedChipResourceBundle::default();
    for entry in entries {
        if entry.name.contains("chip_configs") {
            bundle
                .chip_configs
                .push(crate::proto::TpuChipConfigProto::decode_proto(&entry.data)?);
        } else if entry.name.contains("chip_parts") {
            bundle
                .chip_parts
                .push(crate::proto::TpuChipPartsProto::decode_proto(&entry.data)?);
        } else if entry.name.contains("platform_configs") {
            bundle
                .platform_configs
                .push(crate::proto::TpuPlatformConfigsProto::decode_proto(
                    &entry.data,
                )?);
        } else if entry.name.ends_with("csrs.br") {
            let decompressed = decompress_brotli_csr_table(&entry.data)?;
            let csr_proto = crate::proto::RegisterTranslatorDataProto::decode_proto(&decompressed)?;
            bundle.csr_tables.push(csr_proto);
        } else if entry.name.ends_with("tpu_runtime_abi.binarypb") {
            bundle.runtime_abi = Some(crate::proto::TpuRuntimeAbiProto::decode_proto(&entry.data)?);
        } else if entry.name.ends_with("deepsea_compiler_hash.txt") {
            bundle.compiler_hash = Some(String::from_utf8_lossy(&entry.data).trim().to_owned());
        }
    }
    Ok(bundle)
}

/// Decompresses an embedded Brotli-compressed (`*_pf_csrs.br`) hardware CSR table from `libtpu.so`.
///
/// # Arguments
///
/// * `compressed` - Raw Brotli-compressed payload extracted from `filewrapper_toc`.
///
/// # Errors
///
/// Returns [`LibTpuError::BinaryFormatError`] if `compressed` is not a valid Brotli stream.
pub fn decompress_brotli_csr_table(compressed: &[u8]) -> LibTpuResult<Vec<u8>> {
    let mut decompressor = brotli::Decompressor::new(compressed, 4096);
    let mut out = Vec::new();
    decompressor
        .read_to_end(&mut out)
        .map_err(|err| LibTpuError::BinaryFormatError {
            reason: format!("brotli CSR decompression failed: {err}"),
        })?;
    Ok(out)
}

/// Parsed register tree entry extracted from a decompressed `*_pf_csrs.br` (`asic_sw.tools.RegisterTranslatorData`) table (`BrotliRegisterTreeEntry`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrotliRegisterTreeEntry {
    /// Hierarchical CSR path (e.g., `"tile.tensor_core_0.program_location"` or `"bar0.tc0_pc_csr"`).
    pub full_path: String,
    /// Byte offset inside the `PCIe` BAR0 MMIO aperture (`MmioOffset`).
    pub bar0_offset: u64,
    /// Register width in bits (`32` or `64`).
    pub width_bits: u32,
}

/// Parses a decompressed `*_pf_csrs.br` register tree payload and verifies its offsets.
///
/// Cross-checks known register names against a [`crate::hal::ChipRegisterMap`].
///
/// # Arguments
///
/// * `decompressed_bytes` - Raw decompressed CSR table bytes from [`decompress_brotli_csr_table`].
/// * `register_map` - Target generation [`crate::hal::ChipRegisterMap`] to verify against.
///
/// # Errors
///
/// Returns [`LibTpuError::BinaryFormatError`] if any CSR path in `decompressed_bytes` conflicts
/// with the architectural offset in `register_map`.
pub fn parse_and_verify_brotli_csr_tree(
    decompressed_bytes: &[u8],
    register_map: &crate::hal::ChipRegisterMap,
) -> LibTpuResult<Vec<BrotliRegisterTreeEntry>> {
    use crate::proto::ProtoSchemaMessage as _;
    if !decompressed_bytes.contains(&b'=') {
        if let Ok(proto) =
            crate::proto::RegisterTranslatorDataProto::decode_proto(decompressed_bytes)
        {
            if !proto.nodes.is_empty() {
                let mut out = Vec::new();
                for node in proto.nodes {
                    for r in node.registers {
                        let w_bytes = u32::try_from(r.width.max(0)).unwrap_or(0);
                        out.push(BrotliRegisterTreeEntry {
                            full_path: format!("{}.{}", node.mnemonic, r.name),
                            bar0_offset: node.base_offset.saturating_add(r.offset),
                            width_bits: if w_bytes == 0 {
                                64
                            } else {
                                w_bytes.saturating_mul(8)
                            },
                        });
                    }
                }
                return Ok(out);
            }
        }
    }
    let text = String::from_utf8_lossy(decompressed_bytes);
    let mut entries = Vec::new();
    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some((name_part, rhs_part)) = trimmed.split_once('=') {
            let full_path = String::from(name_part.trim());
            let mut rhs_tokens = rhs_part.split_whitespace();
            let off_str = rhs_tokens.next().unwrap_or("0");
            let width_str = rhs_tokens.next().unwrap_or("64");
            let stripped_hex = off_str
                .strip_prefix("0x")
                .or_else(|| off_str.strip_prefix("0X"));
            let parsed_off = stripped_hex.map_or_else(
                || off_str.parse::<u64>(),
                |hex| u64::from_str_radix(hex, 16),
            );
            let bar0_offset = parsed_off.map_err(|_| LibTpuError::BinaryFormatError {
                reason: format!("Invalid CSR offset '{off_str}' for '{full_path}'"),
            })?;
            let width_bits = width_str.parse::<u32>().unwrap_or(64);
            let expected_opt = match full_path.as_str() {
                "tc0_program_location_csr" => Some(register_map.tc0_program_location_csr),
                "tc0_pc_csr" => Some(register_map.tc0_pc_csr),
                "tc0_run_status_csr" => Some(register_map.tc0_run_status_csr),
                "tc0_vwait_state_csr" => Some(register_map.tc0_vwait_state_csr),
                "tc0_vwait_sync_flag_state_csr" => Some(register_map.tc0_vwait_sync_flag_state_csr),
                "sc0_run_status_csr" => Some(register_map.sc0_run_status_csr),
                "global_chip_id_csr" => Some(register_map.global_chip_id_csr),
                _ => None,
            };
            if let Some(expected) = expected_opt {
                if bar0_offset != expected {
                    return Err(LibTpuError::BinaryFormatError {
                        reason: format!(
                            "CSR offset mismatch for '{full_path}': expected {expected:#x}, got {bar0_offset:#x}"
                        ),
                    });
                }
            }
            entries.push(BrotliRegisterTreeEntry {
                full_path,
                bar0_offset,
                width_bits,
            });
        }
    }
    Ok(entries)
}

/// Hardware target engine for an embedded microcode/firmware overlay (`FirmwareOverlayTarget`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FirmwareOverlayTarget {
    /// Primary `TensorCore` (`TC0` / `TC1`) VLIW instruction memory initialization overlay (`tc_init.bin`).
    TensorCore,
    /// `SparseCore` (`SCS` / `TAC` / `TEC`) embedding processor initialization overlay (`sc_init.bin`).
    SparseCore,
    /// Inter-Chip Interconnect (`ICI`) `SerDes` & router link training sequence (`ici_init.bin`).
    IciRouter,
}

/// Extracted microcode or link-training firmware overlay from `filewrapper_toc` (`CarvedFirmwareOverlay`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CarvedFirmwareOverlay {
    /// Original TOC resource filename (e.g., `"vfc_tc_init.bin"`, `"vfi_sc_init.bin"`, `"ici_link_train.bin"`).
    pub name: String,
    /// Classified hardware subsystem target ([`FirmwareOverlayTarget`]).
    pub target: FirmwareOverlayTarget,
    /// Target `IMEM` or BAR0 load offset in bytes.
    pub load_offset_bytes: u64,
    /// Raw firmware microcode payload bytes.
    pub payload: Vec<u8>,
}

/// Extracts `TensorCore` (`tc_init.bin`), `SparseCore` (`sc_init.bin`), and `ICI` link training
/// (`ici_*.bin`) firmware overlays from a slice of carved `filewrapper_toc` entries.
///
/// # Arguments
///
/// * `entries` - Slice of [`FileTocEntry`] records carved from `filewrapper_toc`.
#[must_use]
pub fn extract_carved_firmware_overlays(entries: &[FileTocEntry]) -> Vec<CarvedFirmwareOverlay> {
    let mut overlays = Vec::new();
    for entry in entries {
        let lower = entry.name.to_ascii_lowercase();
        let tensor_match =
            (u8::from(lower.contains("tc_init")) | u8::from(lower.ends_with(".tc.bin"))) != 0;
        let sparse_match =
            (u8::from(lower.contains("sc_init")) | u8::from(lower.ends_with(".sc.bin"))) != 0;
        let ici_match =
            (u8::from(lower.contains("ici_")) | u8::from(lower.ends_with(".ici.bin"))) != 0;
        let target_and_offset = if tensor_match {
            Some((FirmwareOverlayTarget::TensorCore, 0x0080_0000_u64))
        } else if sparse_match {
            Some((FirmwareOverlayTarget::SparseCore, 0x00C0_0000_u64))
        } else if ici_match {
            Some((FirmwareOverlayTarget::IciRouter, 0x0010_0000_u64))
        } else {
            None
        };
        if let Some((target, load_offset_bytes)) = target_and_offset {
            overlays.push(CarvedFirmwareOverlay {
                name: entry.name.clone(),
                target,
                load_offset_bytes,
                payload: entry.data.clone(),
            });
        }
    }
    overlays
}

/// Extractor and validator for `TensorCore`, `SparseCore` (`scs` / `tac`),
///
/// and `ICI` firmware overlays embedded inside `libtpu.so`'s `filewrapper_toc` section (`FileTocFirmwareExtractor`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FileTocFirmwareExtractor {
    /// Extracted and classified firmware overlays.
    pub overlays: Vec<CarvedFirmwareOverlay>,
    /// Decoded chip configurations, parts, and runtime ABI descriptors.
    pub chip_resources: EmbeddedChipResourceBundle,
}

impl FileTocFirmwareExtractor {
    /// Extracts all firmware overlays and chip configuration descriptors from `entries`.
    ///
    /// # Arguments
    ///
    /// * `entries` - Slice of [`FileTocEntry`] records carved from `filewrapper_toc`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if any embedded `.binarypb` chip config or ABI descriptor is malformed.
    pub fn extract_and_validate(entries: &[FileTocEntry]) -> LibTpuResult<Self> {
        verify_filewrapper_toc_md5(entries)?;
        let overlays = extract_carved_firmware_overlays(entries);
        let chip_resources = decode_embedded_chip_resources(entries)?;
        Ok(Self {
            overlays,
            chip_resources,
        })
    }

    /// Returns all extracted overlays targeting `target` ([`FirmwareOverlayTarget`]).
    ///
    /// # Arguments
    ///
    /// * `target` - Hardware subsystem target to filter by.
    #[must_use]
    pub fn overlays_for_target(
        &self,
        target: FirmwareOverlayTarget,
    ) -> Vec<&CarvedFirmwareOverlay> {
        self.overlays
            .iter()
            .filter(|ov| ov.target == target)
            .collect()
    }
}

pub use libtpu_proto::{
    CanonicalProtoPathMapping, PROTODESC_COLD_293_CATALOG_COUNT, ProtodescColdCatalogEntry,
    protodesc_cold_293_catalog, resolve_embedded_proto_canonical_target,
    verify_protodesc_cold_293_catalog_closure, verify_protodesc_cold_293_closure,
};

/// Synthesizes a binary `protodesc_cold` ELF section payload containing all 293
/// `google.protobuf.FileDescriptorProto` wire records registered in [`protodesc_cold_293_catalog`].
///
/// Each entry is encoded as a canonical wire `FileDescriptorProto` with its `.proto` name,
/// package, syntax, dependencies, and message/enum definitions resolved from
/// [`crate::proto::global_descriptor_pool`], so [`carve_protodesc_cold_entries`] recovers all 293
/// descriptors without any empty placeholder blobs.
#[must_use]
pub fn synthesize_protodesc_cold_293_section_bytes() -> Vec<u8> {
    let fds = prost_types::FileDescriptorSet::decode(
        crate::proto::descriptor::embedded_file_descriptor_set_bytes(),
    )
    .unwrap_or_default();
    let by_name: BTreeMap<String, FileDescriptorProto> = fds
        .file
        .into_iter()
        .map(|f| (f.name.clone().unwrap_or_default(), f))
        .collect();
    let mut section = Vec::new();
    for entry in protodesc_cold_293_catalog() {
        let mut fd = by_name
            .get(entry.canonical_filename)
            .cloned()
            .unwrap_or_default();
        fd.name = Some(String::from(entry.embedded_path));
        fd.package = Some(String::from(entry.package));
        fd.syntax = Some(String::from(entry.syntax));
        section.extend_from_slice(&fd.encode_to_vec());
        section.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
    }
    section
}

/// Hardware interaction event category captured by the `LD_PRELOAD` MMIO/`ioctl` tracer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MmioTraceRecordKind {
    /// Opening `/dev/accel<N>` (`value_or_size` carries `reset_on_open` `0` or `1`).
    Open,
    /// Advisory lock / descriptor control `fcntl` call on `/dev/accel<N>`.
    Fcntl,
    /// Kernel BAR aperture `mmap` (`offset_or_cmd == 0x0` for BAR0, `0x1000_0000` for BAR2).
    Mmap,
    /// Gasket (`0xDC`) or VFIO (`0x3B`) `ioctl` command.
    Ioctl,
    /// 64-bit BAR0 or BAR2 MMIO register read.
    MmioRead,
    /// 64-bit BAR0 or BAR2 MMIO register write.
    MmioWrite,
}

impl MmioTraceRecordKind {
    /// Parses a JSON trace `"kind"` string into [`MmioTraceRecordKind`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Event kind token (`"open"`, `"fcntl"`, `"mmap"`, `"ioctl"`, `"mmio_read"`, `"mmio_write"`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `raw` is not a recognized trace kind.
    pub fn parse_str(raw: &str) -> LibTpuResult<Self> {
        match raw {
            "open" => Ok(Self::Open),
            "fcntl" => Ok(Self::Fcntl),
            "mmap" => Ok(Self::Mmap),
            "ioctl" => Ok(Self::Ioctl),
            "mmio_read" => Ok(Self::MmioRead),
            "mmio_write" => Ok(Self::MmioWrite),
            _ => Err(LibTpuError::InvalidArgument {
                parameter: "mmio_trace.kind",
                reason: format!("unrecognized MMIO trace kind '{raw}'"),
            }),
        }
    }
}

/// Single parsed hardware interaction record from an `LD_PRELOAD` JSON/JSONL trace (`MmioTraceRecord`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MmioTraceRecord {
    /// Monotonic chronological event sequence number (`>= 1`).
    pub seq: u64,
    /// Event category (`open`, `fcntl`, `mmap`, `ioctl`, `mmio_read`, `mmio_write`).
    pub kind: MmioTraceRecordKind,
    /// Kernel file descriptor (for syscall events) or BAR index (`0` or `2` for MMIO events).
    pub fd_or_bar: i32,
    /// `mmap` offset, `ioctl` command number, or BAR byte offset.
    pub offset_or_cmd: u64,
    /// Observed 64-bit register value, `mmap` byte size, or `reset_on_open` flag.
    pub value_or_size: u64,
}

/// Polling convergence predicate extracted from coalesced MMIO status reads (`CsrPollPredicate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CsrPollPredicate {
    /// Single non-polled read, write, or syscall transition.
    None,
    /// Repeat-polled status CSR until `(value & mask) == mask` (`mask != 0`).
    AllBitsSet,
    /// Repeat-polled status CSR until `value == expected_value` (e.g., reset clear to `0`).
    Equals,
}

/// Symbolized hardware state transition cross-referenced against `csr_register_map.json` (`SymbolizedCsrTransition`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolizedCsrTransition {
    /// Zero-based stage ordinal in the coalesced state-transition sequence.
    pub stage_index: usize,
    /// Target Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: crate::types::TpuGeneration,
    /// BAR aperture index (`0` = BAR0, `2` = BAR2, `-1` = kernel syscall/`ioctl`).
    pub bar_index: i8,
    /// Physical BAR MMIO byte offset or `ioctl` command code.
    pub byte_offset: u64,
    /// Resolved hierarchical CSR name (`csr_register_map.json`), HIB/PLL symbol, or `GASKET_IOCTL_*` name.
    pub register_name: String,
    /// Underlying interaction category.
    pub access_kind: MmioTraceRecordKind,
    /// Whether consecutive `mmio_read` samples were coalesced into a bounded poll transition.
    pub is_poll: bool,
    /// Bitmask of significant bits tested or written during this transition.
    pub mask: u64,
    /// Expected terminal value (for reads/polls) or programmed value (for writes).
    pub expected_value: u64,
    /// Polling convergence predicate (`None`, `AllBitsSet`, or `Equals`).
    pub poll_predicate: CsrPollPredicate,
    /// Estimated microsecond backoff delay across coalesced polling iterations.
    pub delay_us: u64,
}

/// Extracts a string or integer value for `"key": ...` inside a flat JSON object body.
///
/// # Arguments
///
/// * `obj_body` - Slice between `{` and `}` of a flat JSON record.
/// * `key` - Quoted JSON field name without quotes (e.g., `"seq"`).
pub(super) fn extract_flat_json_field<'a>(obj_body: &'a str, key: &str) -> Option<&'a str> {
    for part in obj_body.split(',') {
        let (raw_k, raw_v) = part.split_once(':')?;
        let clean_k = raw_k.trim().trim_matches('"');
        if clean_k == key {
            return Some(raw_v.trim().trim_matches('"'));
        }
    }
    None
}

/// Parses a JSON array (`[...]`) or newline-delimited JSONL trace string into ordered [`MmioTraceRecord`]s.
///
/// # Arguments
///
/// * `json_text` - Raw JSON array or JSONL text produced by `scripts/differential_oracle.py`.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if any object record is missing required fields or has invalid integers.
pub fn parse_mmio_trace_json_records(json_text: &str) -> LibTpuResult<Vec<MmioTraceRecord>> {
    let mut records = Vec::new();
    let mut rest = json_text;
    while let Some(open_idx) = rest.find('{') {
        let after_open = rest.get(open_idx + 1..).unwrap_or("");
        let Some(close_rel) = after_open.find('}') else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "mmio_trace_json",
                reason: String::from("unterminated JSON object in MMIO trace"),
            });
        };
        let body = after_open.get(..close_rel).unwrap_or("");
        rest = after_open.get(close_rel + 1..).unwrap_or("");

        let seq_str =
            extract_flat_json_field(body, "seq").ok_or_else(|| LibTpuError::InvalidArgument {
                parameter: "mmio_trace.seq",
                reason: String::from("missing 'seq' field in MMIO trace object"),
            })?;
        let kind_str =
            extract_flat_json_field(body, "kind").ok_or_else(|| LibTpuError::InvalidArgument {
                parameter: "mmio_trace.kind",
                reason: String::from("missing 'kind' field in MMIO trace object"),
            })?;
        let fb_str = extract_flat_json_field(body, "fd_or_bar").ok_or_else(|| {
            LibTpuError::InvalidArgument {
                parameter: "mmio_trace.fd_or_bar",
                reason: String::from("missing 'fd_or_bar' field in MMIO trace object"),
            }
        })?;
        let off_str = extract_flat_json_field(body, "offset_or_cmd").ok_or_else(|| {
            LibTpuError::InvalidArgument {
                parameter: "mmio_trace.offset_or_cmd",
                reason: String::from("missing 'offset_or_cmd' field in MMIO trace object"),
            }
        })?;
        let val_str = extract_flat_json_field(body, "value_or_size").ok_or_else(|| {
            LibTpuError::InvalidArgument {
                parameter: "mmio_trace.value_or_size",
                reason: String::from("missing 'value_or_size' field in MMIO trace object"),
            }
        })?;

        let seq = seq_str
            .parse::<u64>()
            .map_err(|_| LibTpuError::InvalidArgument {
                parameter: "mmio_trace.seq",
                reason: format!("invalid integer seq '{seq_str}'"),
            })?;
        let kind = MmioTraceRecordKind::parse_str(kind_str)?;
        let fd_or_bar = fb_str
            .parse::<i32>()
            .map_err(|_| LibTpuError::InvalidArgument {
                parameter: "mmio_trace.fd_or_bar",
                reason: format!("invalid integer fd_or_bar '{fb_str}'"),
            })?;
        let offset_or_cmd = off_str
            .parse::<u64>()
            .map_err(|_| LibTpuError::InvalidArgument {
                parameter: "mmio_trace.offset_or_cmd",
                reason: format!("invalid integer offset_or_cmd '{off_str}'"),
            })?;
        let value_or_size = val_str
            .parse::<u64>()
            .map_err(|_| LibTpuError::InvalidArgument {
                parameter: "mmio_trace.value_or_size",
                reason: format!("invalid integer value_or_size '{val_str}'"),
            })?;

        records.push(MmioTraceRecord {
            seq,
            kind,
            fd_or_bar,
            offset_or_cmd,
            value_or_size,
        });
    }
    Ok(records)
}

/// Resolves a `(bar_index, byte_offset)` pair for `generation` against HIB/PLL BAR0 registers and
/// [`crate::hal::global_csr_register_catalog`] (`csr_register_map.json`).
///
/// # Arguments
///
/// * `generation` - Target [`crate::types::TpuGeneration`].
/// * `bar_index` - `PCIe` BAR index (`0` or `2`).
/// * `byte_offset` - Physical MMIO byte offset within the BAR aperture.
#[must_use]
pub fn resolve_csr_symbol_name(
    generation: crate::types::TpuGeneration,
    bar_index: u8,
    byte_offset: u64,
) -> String {
    if bar_index == 0 {
        let hib_sym = match byte_offset {
            0x0001_0000 => Some("hib.HIB_REVISION_ID"),
            0x0001_0008 => Some("hib.HIB_INIT_CONTROL"),
            0x0001_0010 => Some("hib.HIB_DMA_HOST_QUEUE_BASE"),
            0x0001_0018 => Some("hib.HIB_DMA_HOST_QUEUE_SIZE"),
            0x0001_0100 => Some("hib_pll.PLL_MULTIPLIER_CONFIG"),
            0x0001_0108 => Some("hib_pll.PLL_LOCK_STATUS"),
            0x0001_0110 => Some("hib_pll.CLOCK_ISLAND_POWER_CONTROL"),
            0x0001_0118 => Some("hib_pll.CLOCK_ISLAND_POWER_STATUS"),
            0x0001_0120 => Some("hbm_mc.HBM_ECC_SCRUB_CONTROL"),
            0x0000_9018 => Some("hib.SYNC_FLAG_ZERO_CONTROL"),
            0xA106_7000 => Some("chip_id.GLOBAL_CHIP_ID"),
            _ => None,
        };
        if let Some(s) = hib_sym {
            return String::from(s);
        }
    }
    if let Some(found) = crate::hal::global_csr_register_catalog().iter().find(|e| {
        e.generation == generation && e.bar_index == bar_index && e.byte_offset == byte_offset
    }) {
        return String::from(found.full_path);
    }
    format!("BAR{bar_index}_UNNAMED_{byte_offset:#010x}")
}

/// Resolves a Gasket (`0xDC`) `ioctl` command number into its symbolic constant name.
///
/// # Arguments
///
/// * `cmd` - Raw 64-bit Linux `ioctl` request number.
#[must_use]
pub fn resolve_gasket_ioctl_symbol(cmd: u64) -> String {
    match cmd {
        crate::hal::GASKET_IOCTL_RESET => String::from("GASKET_IOCTL_RESET"),
        crate::hal::GASKET_IOCTL_SET_EVENTFD => String::from("GASKET_IOCTL_SET_EVENTFD"),
        crate::hal::GASKET_IOCTL_CLEAR_EVENTFD => String::from("GASKET_IOCTL_CLEAR_EVENTFD"),
        crate::hal::GASKET_IOCTL_NUMBER_PAGE_TABLES => {
            String::from("GASKET_IOCTL_NUMBER_PAGE_TABLES")
        }
        crate::hal::GASKET_IOCTL_PAGE_TABLE_SIZE => String::from("GASKET_IOCTL_PAGE_TABLE_SIZE"),
        crate::hal::GASKET_IOCTL_SIMPLE_PAGE_TABLE_SIZE => {
            String::from("GASKET_IOCTL_SIMPLE_PAGE_TABLE_SIZE")
        }
        crate::hal::GASKET_IOCTL_PARTITION_PAGE_TABLE => {
            String::from("GASKET_IOCTL_PARTITION_PAGE_TABLE")
        }
        crate::hal::GASKET_IOCTL_MAP_BUFFER => String::from("GASKET_IOCTL_MAP_BUFFER"),
        crate::hal::GASKET_IOCTL_UNMAP_BUFFER => String::from("GASKET_IOCTL_UNMAP_BUFFER"),
        crate::hal::GASKET_IOCTL_CLEAR_INTERRUPT_COUNTS => {
            String::from("GASKET_IOCTL_CLEAR_INTERRUPT_COUNTS")
        }
        crate::hal::GASKET_IOCTL_REGISTER_INTERRUPT => {
            String::from("GASKET_IOCTL_REGISTER_INTERRUPT")
        }
        crate::hal::GASKET_IOCTL_UNREGISTER_INTERRUPT => {
            String::from("GASKET_IOCTL_UNREGISTER_INTERRUPT")
        }
        crate::hal::GASKET_IOCTL_MAP_DMABUF => String::from("GASKET_IOCTL_MAP_DMABUF"),
        _ => format!("IOCTL_{cmd:#010x}"),
    }
}

/// Cross-references an ordered slice of [`MmioTraceRecord`] events against `csr_register_map.json` for `generation`,
///
/// coalescing consecutive MMIO poll loops into [`SymbolizedCsrTransition`] items. Coalesces a contiguous run of identical BAR MMIO read records into a single [`SymbolizedCsrTransition`] and returns `(transition, consumed_count)`.
///
/// # Arguments
///
/// * `generation` - Target [`crate::types::TpuGeneration`].
/// * `rec` - Starting `MmioRead` trace record at `records[idx]`.
/// * `records` - Full [`MmioTraceRecord`] slice.
/// * `idx` - Starting index of the `MmioRead` record.
/// * `stage_index` - Monotonic transition stage index.
pub(super) fn symbolize_coalesced_mmio_read(
    generation: crate::types::TpuGeneration,
    rec: MmioTraceRecord,
    records: &[MmioTraceRecord],
    idx: usize,
    stage_index: usize,
) -> (SymbolizedCsrTransition, usize) {
    let unsigned_bar = u8::try_from(rec.fd_or_bar).unwrap_or(0);
    let signed_bar = i8::try_from(rec.fd_or_bar).unwrap_or(0);
    let mut repeats = 1_usize;
    let mut final_val = rec.value_or_size;
    while let Some(&next_rec) = records.get(idx + repeats) {
        if next_rec.kind == MmioTraceRecordKind::MmioRead
            && next_rec.fd_or_bar == rec.fd_or_bar
            && next_rec.offset_or_cmd == rec.offset_or_cmd
        {
            final_val = next_rec.value_or_size;
            repeats += 1;
        } else {
            break;
        }
    }
    let is_poll = repeats > 1;
    let poll_predicate = if is_poll && final_val != 0 {
        CsrPollPredicate::AllBitsSet
    } else if is_poll {
        CsrPollPredicate::Equals
    } else {
        CsrPollPredicate::None
    };
    let transition = SymbolizedCsrTransition {
        stage_index,
        generation,
        bar_index: signed_bar,
        byte_offset: rec.offset_or_cmd,
        register_name: resolve_csr_symbol_name(generation, unsigned_bar, rec.offset_or_cmd),
        access_kind: MmioTraceRecordKind::MmioRead,
        is_poll,
        mask: if final_val != 0 { final_val } else { u64::MAX },
        expected_value: final_val,
        poll_predicate,
        delay_us: ((repeats - 1) as u64).saturating_mul(10),
    };
    (transition, repeats)
}

/// Converts a chronological [`MmioTraceRecord`] slice into symbolized [`SymbolizedCsrTransition`]s,
///
/// coalescing repeated reads of the same BAR/offset into polling state transitions.
///
/// # Arguments
///
/// * `generation` - Target [`crate::types::TpuGeneration`].
/// * `records` - Chronological slice of parsed [`MmioTraceRecord`] events.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn symbolize_mmio_trace_for_generation(
    generation: crate::types::TpuGeneration,
    records: &[MmioTraceRecord],
) -> Vec<SymbolizedCsrTransition> {
    let mut out = Vec::new();
    let mut idx = 0_usize;
    while let Some(&rec) = records.get(idx) {
        let stage_index = out.len();
        match rec.kind {
            MmioTraceRecordKind::MmioRead => {
                let (transition, repeats) =
                    symbolize_coalesced_mmio_read(generation, rec, records, idx, stage_index);
                out.push(transition);
                idx += repeats;
                continue;
            }
            MmioTraceRecordKind::MmioWrite => {
                let unsigned_bar = u8::try_from(rec.fd_or_bar).unwrap_or(0);
                let signed_bar = i8::try_from(rec.fd_or_bar).unwrap_or(0);
                out.push(SymbolizedCsrTransition {
                    stage_index,
                    generation,
                    bar_index: signed_bar,
                    byte_offset: rec.offset_or_cmd,
                    register_name: resolve_csr_symbol_name(
                        generation,
                        unsigned_bar,
                        rec.offset_or_cmd,
                    ),
                    access_kind: MmioTraceRecordKind::MmioWrite,
                    is_poll: false,
                    mask: u64::MAX,
                    expected_value: rec.value_or_size,
                    poll_predicate: CsrPollPredicate::None,
                    delay_us: 0,
                });
            }
            MmioTraceRecordKind::Ioctl => {
                out.push(SymbolizedCsrTransition {
                    stage_index,
                    generation,
                    bar_index: -1,
                    byte_offset: rec.offset_or_cmd,
                    register_name: resolve_gasket_ioctl_symbol(rec.offset_or_cmd),
                    access_kind: MmioTraceRecordKind::Ioctl,
                    is_poll: false,
                    mask: 0,
                    expected_value: rec.value_or_size,
                    poll_predicate: CsrPollPredicate::None,
                    delay_us: 0,
                });
            }
            MmioTraceRecordKind::Mmap => {
                let aperture_name = if rec.offset_or_cmd == 0 {
                    String::from("BAR0_APERTURE")
                } else if rec.offset_or_cmd == 0x1000_0000 {
                    String::from("BAR2_APERTURE")
                } else {
                    format!("MMAP_{:#x}", rec.offset_or_cmd)
                };
                out.push(SymbolizedCsrTransition {
                    stage_index,
                    generation,
                    bar_index: -1,
                    byte_offset: rec.offset_or_cmd,
                    register_name: aperture_name,
                    access_kind: MmioTraceRecordKind::Mmap,
                    is_poll: false,
                    mask: 0,
                    expected_value: rec.value_or_size,
                    poll_predicate: CsrPollPredicate::None,
                    delay_us: 0,
                });
            }
            MmioTraceRecordKind::Open | MmioTraceRecordKind::Fcntl => {
                let sys_name = if rec.kind == MmioTraceRecordKind::Open {
                    "SYS_OPEN"
                } else {
                    "SYS_FCNTL"
                };
                out.push(SymbolizedCsrTransition {
                    stage_index,
                    generation,
                    bar_index: -1,
                    byte_offset: rec.offset_or_cmd,
                    register_name: String::from(sys_name),
                    access_kind: rec.kind,
                    is_poll: false,
                    mask: 0,
                    expected_value: rec.value_or_size,
                    poll_predicate: CsrPollPredicate::None,
                    delay_us: 0,
                });
            }
        }
        idx += 1;
    }
    out
}

/// Validates that a symbolized bare-metal bring-up trace obeys all HIB/PLL/`PXC_CSRS` invariants.
///
/// Specifically verifies BAR0 revision and PLL/clock-island lock before any BAR2 `PXC_CSRS` access,
/// Gasket page-table partitioning, and final `TensorCore` `RUN_STATUS == 1` readiness.
///
/// # Arguments
///
/// * `generation` - Target [`crate::types::TpuGeneration`].
/// * `transitions` - Slice of [`SymbolizedCsrTransition`] items produced by [`symbolize_mmio_trace_for_generation`].
///
/// # Errors
///
/// Returns [`LibTpuError::HibSequencerHandshakeFailed`] if any required stage is missing, out of
/// order, touches BAR2 prior to clock-island ungating, or fails to settle required PLL/island bits.
#[allow(clippy::too_many_lines)]
pub fn validate_golden_bringup_transitions_for_generation(
    generation: crate::types::TpuGeneration,
    transitions: &[SymbolizedCsrTransition],
) -> LibTpuResult<()> {
    let required_ordered = [
        "SYS_OPEN",
        "BAR0_APERTURE",
        "BAR2_APERTURE",
        "hib.HIB_REVISION_ID",
        "GASKET_IOCTL_NUMBER_PAGE_TABLES",
        "GASKET_IOCTL_PAGE_TABLE_SIZE",
        "GASKET_IOCTL_PARTITION_PAGE_TABLE",
        "hib_pll.PLL_LOCK_STATUS",
        "hib_pll.CLOCK_ISLAND_POWER_STATUS",
    ];
    let mut cursor = 0_usize;
    for &req in &required_ordered {
        let rel = transitions
            .get(cursor..)
            .and_then(|tail| tail.iter().position(|t| t.register_name == req));
        let Some(offset) = rel else {
            return Err(LibTpuError::HibSequencerHandshakeFailed {
                device_id: 0,
                generation: generation.short_name(),
                hib_status_csr: 0,
                pll_lock_csr: 0,
                reason: format!("missing ordered bring-up stage '{req}'"),
            });
        };
        cursor = cursor + offset + 1;
    }

    let island_stage = transitions
        .iter()
        .position(|t| t.register_name == "hib_pll.CLOCK_ISLAND_POWER_STATUS")
        .unwrap_or(0);
    if let Some(early_bar2) = transitions.iter().position(|t| t.bar_index == 2)
        && early_bar2 < island_stage
    {
        return Err(LibTpuError::HibSequencerHandshakeFailed {
            device_id: 0,
            generation: generation.short_name(),
            hib_status_csr: early_bar2 as u64,
            pll_lock_csr: island_stage as u64,
            reason: format!(
                "BAR2 accessed at stage {early_bar2} before clock-island ungate ({island_stage})"
            ),
        });
    }

    let req_pll = crate::hal::PllLockStatusFlags::required_for_generation(generation).bits();
    let req_islands = crate::hal::ClockIslandPowerFlags::required_for_generation(generation).bits();
    let pll_ok = transitions.iter().any(|t| {
        t.register_name == "hib_pll.PLL_LOCK_STATUS"
            && t.poll_predicate == CsrPollPredicate::AllBitsSet
            && (t.expected_value & req_pll) == req_pll
    });
    if !pll_ok {
        return Err(LibTpuError::HibSequencerHandshakeFailed {
            device_id: 0,
            generation: generation.short_name(),
            hib_status_csr: 0,
            pll_lock_csr: req_pll,
            reason: format!("PLL lock poll did not converge to required mask {req_pll:#x}"),
        });
    }
    let island_ok = transitions.iter().any(|t| {
        t.register_name == "hib_pll.CLOCK_ISLAND_POWER_STATUS"
            && t.poll_predicate == CsrPollPredicate::AllBitsSet
            && (t.expected_value & req_islands) == req_islands
    });
    if !island_ok {
        return Err(LibTpuError::HibSequencerHandshakeFailed {
            device_id: 0,
            generation: generation.short_name(),
            hib_status_csr: req_islands,
            pll_lock_csr: req_pll,
            reason: format!("clock-island poll did not converge to required mask {req_islands:#x}"),
        });
    }
    let run_status_ok = transitions
        .iter()
        .any(|t| t.register_name.contains("RUN_STATUS") && t.expected_value == 1);
    if !run_status_ok {
        return Err(LibTpuError::HibSequencerHandshakeFailed {
            device_id: 0,
            generation: generation.short_name(),
            hib_status_csr: req_islands,
            pll_lock_csr: req_pll,
            reason: String::from("missing final TensorCore RUN_STATUS == 1 readiness transition"),
        });
    }
    Ok(())
}
