//! Authentic `TpuChipConfigProto` and 8-generation `DeepSea` GCSR layout loader.
//!
//! Decodes all `30` `*_chip_configs_*.binarypb` descriptors, all `8` `*_chip_parts.binarypb`
//! descriptors, and `current_tpu_runtime_abi.binarypb` (`base_abi_version == 167`) carved from
//! official `libtpu.so` (`v0.0.54`) `filewrapper_toc` directly into generated `prost` structs
//! (`1:1` `.proto` sync), and maps every physical BAR0/BAR2 GCSR base address across `jxc`
//! (`v2`/`v3`), `pxc` (`v4`/`v4lite`), `vxc` (`v5e`/`v5p`), `glc` (`v6e`), and `gfc` (`v7x`) into
//! strongly-typed [`GenerationGcsrLayout`] tables.
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::iommu::BuddySlabHbmAllocator;
use crate::proto::{
    DeepseaHbmHashProto, ProtoSchemaMessage, TpuChipConfigProto, TpuChipPartsProto,
    TpuMemoryReservationTypeProto, TpuRuntimeAbiProto,
};
use crate::types::{
    Bar0MmioOffset, Bar2MmioOffset, ByteSize, CompletionSyncFlagWordOffset, GcsrPhysicalAddr,
    PhysicalHbmAddr, ReservedHbmWordOffset, TpuGeneration,
};

/// Canonical runtime ABI version enforced by `libtpu==0.0.54` (`current_tpu_runtime_abi.binarypb`).
pub const OFFICIAL_TPU_RUNTIME_BASE_ABI_VERSION: i64 = 167;

/// Embedded `current_tpu_runtime_abi.binarypb` carved from `libtpu==0.0.54` `filewrapper_toc`.
pub(super) const RAW_RUNTIME_ABI_PB: &[u8] = include_bytes!(
    "../../../../docs/reverse_engineering/chip_configs/current_tpu_runtime_abi.binarypb"
);

/// Table of `(archive_name, raw_binarypb_bytes)` for all `30` `*_chip_configs_*.binarypb`
/// descriptors embedded in `libtpu.so` (`v0.0.54`) `filewrapper_toc`.
pub const EMBEDDED_CHIP_CONFIG_ARCHIVES: &[(&str, &[u8])] = &[
    (
        "jellyfish_chip_configs_default.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/jellyfish_chip_configs_default.binarypb"
        ),
    ),
    (
        "jellyfish_chip_configs_inference.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/jellyfish_chip_configs_inference.binarypb"
        ),
    ),
    (
        "dragonfish_chip_configs_default.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/dragonfish_chip_configs_default.binarypb"
        ),
    ),
    (
        "dragonfish_chip_configs_inference.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/dragonfish_chip_configs_inference.binarypb"
        ),
    ),
    (
        "pufferfish_chip_configs_inference.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/pufferfish_chip_configs_inference.binarypb"
        ),
    ),
    (
        "pufferfish_chip_configs_legacy.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/pufferfish_chip_configs_legacy.binarypb"
        ),
    ),
    (
        "pufferfish_chip_configs_legacy_dense.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/pufferfish_chip_configs_legacy_dense.binarypb"
        ),
    ),
    (
        "pufferfish_chip_configs_legacy_inference.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/pufferfish_chip_configs_legacy_inference.binarypb"
        ),
    ),
    (
        "pufferfish_chip_configs_megacore.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/pufferfish_chip_configs_megacore.binarypb"
        ),
    ),
    (
        "pufferfish_chip_configs_megacore_dense.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/pufferfish_chip_configs_megacore_dense.binarypb"
        ),
    ),
    (
        "pufferfish_chip_configs_megacore_inference.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/pufferfish_chip_configs_megacore_inference.binarypb"
        ),
    ),
    (
        "pufferfish_lite_chip_configs_default.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/pufferfish_lite_chip_configs_default.binarypb"
        ),
    ),
    (
        "pufferfish_lite_chip_configs_inference.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/pufferfish_lite_chip_configs_inference.binarypb"
        ),
    ),
    (
        "viperfish_lite_chip_configs_default.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/viperfish_lite_chip_configs_default.binarypb"
        ),
    ),
    (
        "viperfish_lite_chip_configs_inference.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/viperfish_lite_chip_configs_inference.binarypb"
        ),
    ),
    (
        "viperfish_chip_configs_inference.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/viperfish_chip_configs_inference.binarypb"
        ),
    ),
    (
        "viperfish_chip_configs_legacy.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/viperfish_chip_configs_legacy.binarypb"
        ),
    ),
    (
        "viperfish_chip_configs_legacy_sparse_core.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/viperfish_chip_configs_legacy_sparse_core.binarypb"
        ),
    ),
    (
        "viperfish_chip_configs_megacore.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/viperfish_chip_configs_megacore.binarypb"
        ),
    ),
    (
        "viperfish_chip_configs_mpmd.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/viperfish_chip_configs_mpmd.binarypb"
        ),
    ),
    (
        "ghostlite_chip_configs_inference.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/ghostlite_chip_configs_inference.binarypb"
        ),
    ),
    (
        "ghostlite_chip_configs_legacy.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/ghostlite_chip_configs_legacy.binarypb"
        ),
    ),
    (
        "ghostlite_chip_configs_legacy_sparse_core.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/ghostlite_chip_configs_legacy_sparse_core.binarypb"
        ),
    ),
    (
        "ghostlite_chip_configs_megachip.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/ghostlite_chip_configs_megachip.binarypb"
        ),
    ),
    (
        "ghostlite_chip_configs_mpmd.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/ghostlite_chip_configs_mpmd.binarypb"
        ),
    ),
    (
        "6acc60406_chip_configs_inference.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/6acc60406_chip_configs_inference.binarypb"
        ),
    ),
    (
        "6acc60406_chip_configs_legacy.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/6acc60406_chip_configs_legacy.binarypb"
        ),
    ),
    (
        "6acc60406_chip_configs_legacy_sparse_core.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/6acc60406_chip_configs_legacy_sparse_core.binarypb"
        ),
    ),
    (
        "6acc60406_chip_configs_megachip.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/6acc60406_chip_configs_megachip.binarypb"
        ),
    ),
    (
        "6acc60406_chip_configs_mpmd.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/6acc60406_chip_configs_mpmd.binarypb"
        ),
    ),
];

/// Table of `(archive_name, raw_binarypb_bytes)` for all `8` `*_chip_parts.binarypb` descriptors
/// embedded in `libtpu.so` (`v0.0.54`) `filewrapper_toc`.
pub const EMBEDDED_CHIP_PARTS_ARCHIVES: &[(&str, &[u8])] = &[
    (
        "jellyfish_chip_parts.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/jellyfish_chip_parts.binarypb"
        ),
    ),
    (
        "dragonfish_chip_parts.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/dragonfish_chip_parts.binarypb"
        ),
    ),
    (
        "pufferfish_chip_parts.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/pufferfish_chip_parts.binarypb"
        ),
    ),
    (
        "pufferfish_lite_chip_parts.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/pufferfish_lite_chip_parts.binarypb"
        ),
    ),
    (
        "viperfish_lite_chip_parts.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/viperfish_lite_chip_parts.binarypb"
        ),
    ),
    (
        "viperfish_chip_parts.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/viperfish_chip_parts.binarypb"
        ),
    ),
    (
        "ghostlite_chip_parts.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/ghostlite_chip_parts.binarypb"
        ),
    ),
    (
        "6acc60406_chip_parts.binarypb",
        include_bytes!(
            "../../../../docs/reverse_engineering/chip_configs/6acc60406_chip_parts.binarypb"
        ),
    ),
];

/// Decodes a raw `tpu.TpuRuntimeAbiProto` binary payload and validates non-empty wire input.
///
/// # Arguments
///
/// * `raw_bytes` - Serialized `tpu.TpuRuntimeAbiProto` wire bytes.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `raw_bytes` is empty or
/// [`LibTpuError::ProtobufDecodeError`] if `raw_bytes` is malformed.
pub fn decode_runtime_abi_bytes(raw_bytes: &[u8]) -> LibTpuResult<TpuRuntimeAbiProto> {
    if raw_bytes.is_empty() {
        return Err(LibTpuError::InvalidArgument {
            parameter: "raw_bytes",
            reason: String::from("TpuRuntimeAbiProto binarypb payload cannot be empty"),
        });
    }
    TpuRuntimeAbiProto::decode_proto(raw_bytes)
}

/// Decodes the embedded official `current_tpu_runtime_abi.binarypb` (`base_abi_version == 167`).
///
/// # Errors
///
/// Returns [`LibTpuError`] if decoding the embedded `TpuRuntimeAbiProto` fails.
pub fn load_embedded_tpu_runtime_abi() -> LibTpuResult<TpuRuntimeAbiProto> {
    decode_runtime_abi_bytes(RAW_RUNTIME_ABI_PB)
}

/// Decodes a raw `tpu.TpuChipConfigProto` binary payload and validates non-empty wire input.
///
/// # Arguments
///
/// * `raw_bytes` - Serialized `tpu.TpuChipConfigProto` wire bytes.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `raw_bytes` is empty or
/// [`LibTpuError::ProtobufDecodeError`] if `raw_bytes` is malformed.
pub fn decode_chip_config_bytes(raw_bytes: &[u8]) -> LibTpuResult<TpuChipConfigProto> {
    if raw_bytes.is_empty() {
        return Err(LibTpuError::InvalidArgument {
            parameter: "raw_bytes",
            reason: String::from("TpuChipConfigProto binarypb payload cannot be empty"),
        });
    }
    TpuChipConfigProto::decode_proto(raw_bytes)
}

/// Decodes a raw `tpu.TpuChipPartsProto` binary payload and validates non-empty wire input.
///
/// # Arguments
///
/// * `raw_bytes` - Serialized `tpu.TpuChipPartsProto` wire bytes.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `raw_bytes` is empty or
/// [`LibTpuError::ProtobufDecodeError`] if `raw_bytes` is malformed.
pub fn decode_chip_parts_bytes(raw_bytes: &[u8]) -> LibTpuResult<TpuChipPartsProto> {
    if raw_bytes.is_empty() {
        return Err(LibTpuError::InvalidArgument {
            parameter: "raw_bytes",
            reason: String::from("TpuChipPartsProto binarypb payload cannot be empty"),
        });
    }
    TpuChipPartsProto::decode_proto(raw_bytes)
}

/// Loads and decodes a named `*_chip_configs_*.binarypb` descriptor from `filewrapper_toc`.
///
/// Supports `"6acc60406_chip_configs_torch.binarypb"` compatibility aliasing to
/// `"6acc60406_chip_configs_megachip.binarypb"`.
///
/// # Arguments
///
/// * `archive_name` - Exact `filewrapper_toc` `.binarypb` filename.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `archive_name` is not a known `TpuChipConfigProto`
/// archive, or [`LibTpuError::ProtobufDecodeError`] if decoding fails.
pub fn load_chip_config_by_archive_name(archive_name: &str) -> LibTpuResult<TpuChipConfigProto> {
    let canonical = if archive_name == "6acc60406_chip_configs_torch.binarypb" {
        "6acc60406_chip_configs_megachip.binarypb"
    } else {
        archive_name
    };
    let &(_, raw) = EMBEDDED_CHIP_CONFIG_ARCHIVES
        .iter()
        .find(|&&(name, _)| name == canonical)
        .ok_or_else(|| LibTpuError::InvalidArgument {
            parameter: "archive_name",
            reason: format!("Unknown embedded TpuChipConfigProto archive '{archive_name}'"),
        })?;
    decode_chip_config_bytes(raw)
}

/// Returns the default `filewrapper_toc` `*_chip_configs_*.binarypb` filename for `(generation, megacore)`.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `megacore` - Whether Megacore / Megachip unified mode is active (`true` by default on `v4`, `v5p`, `v6e`, `v7x`).
#[must_use]
pub const fn canonical_chip_config_archive_name(
    generation: TpuGeneration,
    megacore: bool,
) -> &'static str {
    match (generation, megacore) {
        (TpuGeneration::V2, _) => "jellyfish_chip_configs_default.binarypb",
        (TpuGeneration::V3, _) => "dragonfish_chip_configs_default.binarypb",
        (TpuGeneration::V4, true) => "pufferfish_chip_configs_megacore_dense.binarypb",
        (TpuGeneration::V4, false) => "pufferfish_chip_configs_legacy.binarypb",
        (TpuGeneration::V4Lite, _) => "pufferfish_lite_chip_configs_default.binarypb",
        (TpuGeneration::V5e, _) => "viperfish_lite_chip_configs_default.binarypb",
        (TpuGeneration::V5p, true) => "viperfish_chip_configs_megacore.binarypb",
        (TpuGeneration::V5p, false) => "viperfish_chip_configs_legacy.binarypb",
        (TpuGeneration::V6e, true) => "ghostlite_chip_configs_megachip.binarypb",
        (TpuGeneration::V6e, false) => "ghostlite_chip_configs_legacy.binarypb",
        (TpuGeneration::V7x, true) => "6acc60406_chip_configs_megachip.binarypb",
        (TpuGeneration::V7x, false) => "6acc60406_chip_configs_legacy.binarypb",
    }
}

/// Returns the `filewrapper_toc` `*_chip_parts.binarypb` filename for `generation`.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
#[must_use]
pub const fn canonical_chip_parts_archive_name(generation: TpuGeneration) -> &'static str {
    match generation {
        TpuGeneration::V2 => "jellyfish_chip_parts.binarypb",
        TpuGeneration::V3 => "dragonfish_chip_parts.binarypb",
        TpuGeneration::V4 => "pufferfish_chip_parts.binarypb",
        TpuGeneration::V4Lite => "pufferfish_lite_chip_parts.binarypb",
        TpuGeneration::V5e => "viperfish_lite_chip_parts.binarypb",
        TpuGeneration::V5p => "viperfish_chip_parts.binarypb",
        TpuGeneration::V6e => "ghostlite_chip_parts.binarypb",
        TpuGeneration::V7x => "6acc60406_chip_parts.binarypb",
    }
}

/// Loads and decodes the canonical [`TpuChipConfigProto`] for `(generation, megacore)`.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `megacore` - Whether Megacore / Megachip unified mode is active.
///
/// # Errors
///
/// Returns [`LibTpuError`] if decoding fails.
pub fn load_chip_config_for_generation(
    generation: TpuGeneration,
    megacore: bool,
) -> LibTpuResult<TpuChipConfigProto> {
    load_chip_config_by_archive_name(canonical_chip_config_archive_name(generation, megacore))
}

/// Loads and decodes a named `*_chip_parts.binarypb` descriptor from `filewrapper_toc`.
///
/// # Arguments
///
/// * `archive_name` - Exact `filewrapper_toc` `*_chip_parts.binarypb` filename.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `archive_name` is unknown or
/// [`LibTpuError::ProtobufDecodeError`] if decoding fails.
pub fn load_chip_parts_by_archive_name(archive_name: &str) -> LibTpuResult<TpuChipPartsProto> {
    let &(_, raw) = EMBEDDED_CHIP_PARTS_ARCHIVES
        .iter()
        .find(|&&(name, _)| name == archive_name)
        .ok_or_else(|| LibTpuError::InvalidArgument {
            parameter: "archive_name",
            reason: format!("Unknown embedded TpuChipPartsProto archive '{archive_name}'"),
        })?;
    decode_chip_parts_bytes(raw)
}

/// Loads and decodes the canonical [`TpuChipPartsProto`] for `generation`.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
///
/// # Errors
///
/// Returns [`LibTpuError`] if decoding fails.
pub fn load_chip_parts_for_generation(
    generation: TpuGeneration,
) -> LibTpuResult<TpuChipPartsProto> {
    load_chip_parts_by_archive_name(canonical_chip_parts_archive_name(generation))
}

/// Strongly-typed physical BAR2 GCSR register bank for a single `TensorCore` (`TC0` or `TC1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorCoreGcsrWindow {
    /// Zero-based `TensorCore` ordinal on the chip (`0` or `1`).
    pub core_ordinal: u8,
    /// `tcs_core_state.CORE_RESET` write-only reset trigger offset (`RUN_STATUS - 0x18`).
    pub core_reset: Bar2MmioOffset,
    /// `tcs_core_state.RUN_STATUS` read-only sequencer state & `W1C` `fatal_error` offset.
    pub run_status: Bar2MmioOffset,
    /// `tcs_core_state.BREAKPOINT` debug breakpoint CSR offset (`RUN_STATUS + 0x08`).
    pub breakpoint: Bar2MmioOffset,
    /// `tcs_core_state.HALT_MODE` sequencer halt-mode CSR offset (`RUN_STATUS + 0x20`).
    pub halt_mode: Bar2MmioOffset,
    /// `tcs_core_state.PC` hardware bundle program counter offset (`RUN_STATUS + 0x40`).
    pub pc: Bar2MmioOffset,
    /// `tcs_core_state.PROGRAM_LOCATION` tracemark/tag/PC offset (`RUN_STATUS + 0x88`).
    pub program_location: Bar2MmioOffset,
    /// `tc_main_status.VWAIT_STATE` vector wait status offset.
    pub vwait_state: Bar2MmioOffset,
    /// `tc_main_status.VWAIT_SYNC_FLAG_STATE` sync-flag wait status offset.
    pub vwait_sync_flag_state: Bar2MmioOffset,
    /// Global chip GCSR physical address corresponding to `run_status`.
    pub gcsr_physical_base: GcsrPhysicalAddr,
}

impl TensorCoreGcsrWindow {
    /// Constructs a [`TensorCoreGcsrWindow`] from `run_status_addr` and `vwait_state_addr`.
    ///
    /// # Arguments
    ///
    /// * `core_ordinal` - `TensorCore` ordinal (`0` or `1`).
    /// * `run_status_addr` - BAR2 byte offset of `tcs_core_state.RUN_STATUS`.
    /// * `vwait_state_addr` - BAR2 byte offset of `tc_main_status.VWAIT_STATE`.
    #[must_use]
    pub const fn new(core_ordinal: u8, run_status_addr: u64, vwait_state_addr: u64) -> Self {
        Self {
            core_ordinal,
            core_reset: Bar2MmioOffset(run_status_addr - 0x18),
            run_status: Bar2MmioOffset(run_status_addr),
            breakpoint: Bar2MmioOffset(run_status_addr + 0x08),
            halt_mode: Bar2MmioOffset(run_status_addr + 0x20),
            pc: Bar2MmioOffset(run_status_addr + 0x40),
            program_location: Bar2MmioOffset(run_status_addr + 0x88),
            vwait_state: Bar2MmioOffset(vwait_state_addr),
            vwait_sync_flag_state: Bar2MmioOffset(vwait_state_addr + 0x08),
            gcsr_physical_base: GcsrPhysicalAddr(run_status_addr & !0xFFF_u64),
        }
    }
}

/// Strongly-typed physical BAR2 GCSR register bank for a single `SparseCore` (`SC0..SC3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseCoreGcsrWindow {
    /// Zero-based `SparseCore` ordinal on the chip (`0..=3`).
    pub sparse_core_ordinal: u8,
    /// `scs_core_state.CORE_RESET` write-only reset trigger offset (`RUN_STATUS - 0x18`, or `0xA7F1_F100` on `gfc`).
    pub core_reset: Bar2MmioOffset,
    /// `scs_core_state.RUN_STATUS` read-only `SparseCore` sequencer status offset.
    pub run_status: Bar2MmioOffset,
    /// `scs_core_state.PROGRAM_LOCATION` `SparseCore` tracemark/PC offset (`RUN_STATUS + 0x88`).
    pub program_location: Bar2MmioOffset,
    /// Global chip GCSR physical address corresponding to this `SparseCore` tile.
    pub gcsr_physical_base: GcsrPhysicalAddr,
}

impl SparseCoreGcsrWindow {
    /// Constructs a [`SparseCoreGcsrWindow`] from `core_reset_addr` and `run_status_addr`.
    ///
    /// # Arguments
    ///
    /// * `sparse_core_ordinal` - `SparseCore` ordinal (`0..=3`).
    /// * `core_reset_addr` - BAR2 byte offset of `scs_core_state.CORE_RESET`.
    /// * `run_status_addr` - BAR2 byte offset of `scs_core_state.RUN_STATUS`.
    #[must_use]
    pub const fn new(sparse_core_ordinal: u8, core_reset_addr: u64, run_status_addr: u64) -> Self {
        Self {
            sparse_core_ordinal,
            core_reset: Bar2MmioOffset(core_reset_addr),
            run_status: Bar2MmioOffset(run_status_addr),
            program_location: Bar2MmioOffset(run_status_addr + 0x88),
            gcsr_physical_base: GcsrPhysicalAddr(run_status_addr & !0xFFF_u64),
        }
    }
}

/// Complete generation-exact BAR0 HIB/OCI and BAR2 `DeepSea` GCSR physical address layout
/// (`GenerationGcsrLayout`, mapped from `docs/reverse_engineering/csr_register_map.json`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationGcsrLayout {
    /// Target Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Silicon ASIC family identifier (`"jxc"`, `"pxc"`, `"vlc"`, `"vfc"`, `"glc"`, `"gfc"`).
    pub asic_family: &'static str,
    /// Canonical `filewrapper_toc` chip variant name (`"jellyfish"` .. `"6acc60406"`).
    pub chip_variant: &'static str,
    /// Always-on BAR0 Host Interface Block (`HIB`) revision CSR (`0x0001_0000`).
    pub bar0_hib_revision: Bar0MmioOffset,
    /// Always-on BAR0 HIB error-mask / ATU / MSI-X coalescing init control CSR (`0x0001_0008`).
    pub bar0_hib_init_control: Bar0MmioOffset,
    /// Always-on BAR0 HIB DMA / host-command descriptor ring base IOVA CSR (`0x0001_0010`).
    pub bar0_hib_dma_ring_base: Bar0MmioOffset,
    /// Always-on BAR0 HIB DMA / host-command descriptor ring capacity CSR (`0x0001_0018`).
    pub bar0_hib_dma_ring_size: Bar0MmioOffset,
    /// Always-on BAR0 / OCI `GLOBAL_CHIP_ID` CSR (`0xA106_7000`).
    pub bar0_global_chip_id: Bar0MmioOffset,
    /// BAR0 PLL frequency target CSR in kHz (`0x0001_0100`).
    pub bar0_pll_target_khz: Bar0MmioOffset,
    /// BAR0 PLL lock status poll CSR (`0x0001_0108`).
    pub bar0_pll_lock_status: Bar0MmioOffset,
    /// BAR0 power/clock-island un-gate control CSR (`0x0001_0110`).
    pub bar0_clock_island_control: Bar0MmioOffset,
    /// BAR0 power/clock-island ready status poll CSR (`0x0001_0118`).
    pub bar0_clock_island_status: Bar0MmioOffset,
    /// BAR0 sticky `error_collector` clear / HBM ECC scrub CSR (`0x0001_0120`).
    pub bar0_error_collector_clear: Bar0MmioOffset,
    /// BAR0 hardware `SyncFlag` register file base (`0x0000_9018`).
    pub bar0_sync_flag_base: Bar0MmioOffset,
    /// Required PLL lock bitmask for this generation (`0x1F` single-TC, `0x3F` dual-TC).
    pub required_pll_lock_mask: u64,
    /// Required power/clock-island un-gate bitmask (`0x1D` single-TC, `0x3F` dual-TC).
    pub required_clock_island_mask: u64,
    /// Bring-up PLL frequency target in kHz (`1_050_000` kHz baseline / generation nominal).
    pub bringup_pll_khz: u64,
    /// Primary `TensorCore 0` BAR2 GCSR register bank.
    pub tc0: TensorCoreGcsrWindow,
    /// Optional `TensorCore 1` BAR2 GCSR register bank (present on dual-core `v2`, `v3`, `v4`, `v5p`, `v7x`).
    pub tc1: Option<TensorCoreGcsrWindow>,
    /// Per-`SparseCore` (`SC0..SC3`) BAR2 GCSR register banks from `csr_register_map.json`.
    pub sparse_cores: Vec<SparseCoreGcsrWindow>,
    /// Runtime ABI `completion_state_sync_flag_word_offset` for this generation.
    pub completion_sync_flag_word_offset: CompletionSyncFlagWordOffset,
    /// Runtime ABI `hbm_reserved_word_offset` carving the firmware/runtime high-HBM window.
    pub hbm_reserved_word_offset: ReservedHbmWordOffset,
}

impl GenerationGcsrLayout {
    /// Returns the authentic physical [`GenerationGcsrLayout`] for `generation` mapped from
    /// `docs/reverse_engineering/csr_register_map.json`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn for_generation(generation: TpuGeneration) -> Self {
        let (
            asic_family,
            chip_variant,
            pll_mask,
            island_mask,
            tc0,
            tc1,
            sparse_cores,
            comp_sync_off,
            hbm_res_words,
        ) = match generation {
            TpuGeneration::V2 => (
                "jxc",
                "jellyfish",
                0x3F_u64,
                0x3F_u64,
                TensorCoreGcsrWindow::new(0, 0x0042_2018, 0x0042_30F8),
                Some(TensorCoreGcsrWindow::new(1, 0x0142_2018, 0x0142_30F8)),
                Vec::new(),
                CompletionSyncFlagWordOffset(507),
                ReservedHbmWordOffset(536_608_768),
            ),
            TpuGeneration::V3 => (
                "jxc",
                "dragonfish",
                0x3F_u64,
                0x3F_u64,
                TensorCoreGcsrWindow::new(0, 0x0042_2018, 0x0042_30F8),
                Some(TensorCoreGcsrWindow::new(1, 0x0142_2018, 0x0142_30F8)),
                Vec::new(),
                CompletionSyncFlagWordOffset(507),
                ReservedHbmWordOffset(1_073_479_680),
            ),
            TpuGeneration::V4 => (
                "pxc",
                "pufferfish",
                0x3F_u64,
                0x3F_u64,
                TensorCoreGcsrWindow::new(0, 0x0403_A018, 0x0403_B0F8),
                Some(TensorCoreGcsrWindow::new(1, 0x0413_A018, 0x0413_B0F8)),
                Vec::new(),
                CompletionSyncFlagWordOffset(507),
                ReservedHbmWordOffset(2_147_221_504),
            ),
            TpuGeneration::V4Lite => (
                "pxc",
                "pufferfish_lite",
                0x1F_u64,
                0x1D_u64,
                TensorCoreGcsrWindow::new(0, 0x0403_A018, 0x0403_B0F8),
                None,
                Vec::new(),
                CompletionSyncFlagWordOffset(507),
                ReservedHbmWordOffset(1_073_479_680),
            ),
            TpuGeneration::V5e => (
                "vlc",
                "viperfish_lite",
                0x1F_u64,
                0x1D_u64,
                TensorCoreGcsrWindow::new(0, 0xA842_2018, 0xA842_30F8),
                None,
                vec![SparseCoreGcsrWindow::new(0, 0xD184_1000, 0xD184_1018)],
                CompletionSyncFlagWordOffset(2041),
                ReservedHbmWordOffset(1_073_479_680),
            ),
            TpuGeneration::V5p => (
                "vfc",
                "viperfish",
                0x3F_u64,
                0x3F_u64,
                TensorCoreGcsrWindow::new(0, 0xC403_A018, 0xC403_B1B8),
                Some(TensorCoreGcsrWindow::new(1, 0xCC03_A018, 0xCC03_B1B8)),
                vec![
                    SparseCoreGcsrWindow::new(0, 0xD184_1000, 0xD184_1018),
                    SparseCoreGcsrWindow::new(1, 0xD384_1000, 0xD384_1018),
                    SparseCoreGcsrWindow::new(2, 0xD584_1000, 0xD584_1018),
                    SparseCoreGcsrWindow::new(3, 0xD784_1000, 0xD784_1018),
                ],
                CompletionSyncFlagWordOffset(4089),
                ReservedHbmWordOffset(3_187_408_896),
            ),
            TpuGeneration::V6e => (
                "glc",
                "ghostlite",
                0x1F_u64,
                0x1D_u64,
                TensorCoreGcsrWindow::new(0, 0xC220_2018, 0xC220_3048),
                None,
                vec![
                    SparseCoreGcsrWindow::new(0, 0xD284_1000, 0xD284_1018),
                    SparseCoreGcsrWindow::new(1, 0xD524_1000, 0xD524_1018),
                ],
                CompletionSyncFlagWordOffset(4089),
                ReservedHbmWordOffset(2_147_221_504),
            ),
            TpuGeneration::V7x => (
                "gfc",
                "6acc60406",
                0x3F_u64,
                0x3F_u64,
                TensorCoreGcsrWindow::new(0, 0xA668_0618, 0xA668_0248),
                Some(TensorCoreGcsrWindow::new(1, 0xC668_0618, 0xC668_0248)),
                vec![
                    SparseCoreGcsrWindow::new(0, 0xA7F2_0100, 0xA7F2_0118),
                    SparseCoreGcsrWindow::new(1, 0xA992_0100, 0xA992_0118),
                    SparseCoreGcsrWindow::new(2, 0xC7F2_0100, 0xC7F2_0118),
                    SparseCoreGcsrWindow::new(3, 0xC992_0100, 0xC992_0118),
                ],
                CompletionSyncFlagWordOffset(8185),
                ReservedHbmWordOffset(3_187_408_896),
            ),
        };
        Self {
            generation,
            asic_family,
            chip_variant,
            bar0_hib_revision: Bar0MmioOffset(0x0001_0000),
            bar0_hib_init_control: Bar0MmioOffset(0x0001_0008),
            bar0_hib_dma_ring_base: Bar0MmioOffset(0x0001_0010),
            bar0_hib_dma_ring_size: Bar0MmioOffset(0x0001_0018),
            bar0_global_chip_id: Bar0MmioOffset(0xA106_7000),
            bar0_pll_target_khz: Bar0MmioOffset(0x0001_0100),
            bar0_pll_lock_status: Bar0MmioOffset(0x0001_0108),
            bar0_clock_island_control: Bar0MmioOffset(0x0001_0110),
            bar0_clock_island_status: Bar0MmioOffset(0x0001_0118),
            bar0_error_collector_clear: Bar0MmioOffset(0x0001_0120),
            bar0_sync_flag_base: Bar0MmioOffset(0x0000_9018),
            required_pll_lock_mask: pll_mask,
            required_clock_island_mask: island_mask,
            bringup_pll_khz: 1_050_000,
            tc0,
            tc1,
            sparse_cores,
            completion_sync_flag_word_offset: comp_sync_off,
            hbm_reserved_word_offset: hbm_res_words,
        }
    }
}

/// Physical HBM channel interleaving, reservation decoding, and core partition maps.
///
mod physical_hbm_partition;
pub use self::physical_hbm_partition::*;

/// Unit tests for embedded `ChipConfigs` `.binarypb` decoding and HBM partition maps.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
