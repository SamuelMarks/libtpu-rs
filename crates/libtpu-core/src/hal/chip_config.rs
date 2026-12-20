//! Authentic `TpuChipConfigProto` and 8-generation `DeepSea` GCSR layout loader.
//!
//! Decodes all `30` `*_chip_configs_*.binarypb` descriptors, all `8` `*_chip_parts.binarypb`
//! descriptors, and `current_tpu_runtime_abi.binarypb` (`base_abi_version == 167`) carved from
//! official `libtpu.so` (`v0.0.54`) `filewrapper_toc` directly into generated `prost` structs
//! (`1:1` `.proto` sync), and maps every physical BAR0/BAR2 GCSR base address across `jxc`
//! (`v2`/`v3`), `pxc` (`v4`/`v4lite`), `vxc` (`v5e`/`v5p`), `glc` (`v6e`), and `gfc` (`v7x`) into
//! strongly-typed [`GenerationGcsrLayout`] tables.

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
const RAW_RUNTIME_ABI_PB: &[u8] = include_bytes!(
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

/// Physical on-package HBM addressing mode across single-core, unified Megacore, and split dual-core SKUs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PhysicalHbmAddressingMode {
    /// Single-`TensorCore` chip (`V4Lite`, `V5e`, `V6e`) owning the entire chip HBM linearly.
    SingleCore,
    /// Dual-`TensorCore` chip (`V4`, `V5p`, `V7x`) operating in unified `TPU_MEGACORE` crossbar HBM mode.
    MegacoreUnified,
    /// Dual-`TensorCore` chip (`V2`, `V3`, or `V4`/`V5p`/`V7x` with `TPU_MEGACORE=false`) split into two equal per-core HBM halves.
    SplitDualCore,
}

/// Canonical non-overlapping physical HBM partition region classes (`REAL_TODO_PLAN.md` §7.1 (a)–(f)).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PhysicalHbmRegionKind {
    /// (b) Relocated `TensorCore` & `SparseCore` `CODE` / `IMEM` backing segments.
    RelocatedImemCode = 0,
    /// (c) Constant `DATA` / `CMEM` `.rodata` segments.
    ConstantCmemData = 1,
    /// (d) Hardware `XPlane` / PMU performance trace ring buffers.
    XPlaneTraceRing = 2,
    /// (e) Concurrent program HBM scratch stacks (`concurrent_program_hbm_stack_size`).
    ProgramScratchStacks = 3,
    /// (f) User `PJRT_Buffer` buddy/slab tensor allocations ([`BuddySlabHbmAllocator`]).
    UserTensorPool = 4,
    /// (a) Firmware & runtime ABI reserved high-HBM window (`hbm_reserved_word_offset`, `tpu_memory_reservation.proto`).
    RuntimeAbiHighWindow = 5,
}

impl PhysicalHbmRegionKind {
    /// Ordered array of all 6 non-overlapping [`PhysicalHbmRegionKind`] variants from lowest to highest physical HBM offset.
    pub const ALL_ORDERED: [Self; 6] = [
        Self::RelocatedImemCode,
        Self::ConstantCmemData,
        Self::XPlaneTraceRing,
        Self::ProgramScratchStacks,
        Self::UserTensorPool,
        Self::RuntimeAbiHighWindow,
    ];

    /// Returns the human-readable identifier for this HBM region class.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RelocatedImemCode => "relocated_imem_code",
            Self::ConstantCmemData => "constant_cmem_data",
            Self::XPlaneTraceRing => "xplane_trace_ring",
            Self::ProgramScratchStacks => "program_scratch_stacks",
            Self::UserTensorPool => "user_tensor_pool",
            Self::RuntimeAbiHighWindow => "runtime_abi_high_window",
        }
    }
}

/// Contiguous, non-overlapping physical HBM byte interval `[start, start + byte_len)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicalHbmRegionSpan {
    /// Semantic classification of this HBM region.
    pub kind: PhysicalHbmRegionKind,
    /// Inclusive starting physical HBM byte address (`PhysicalHbmAddr`).
    pub start: PhysicalHbmAddr,
    /// Exclusive ending physical HBM byte address (`PhysicalHbmAddr`).
    pub end: PhysicalHbmAddr,
    /// Byte capacity of this region (`end.0 - start.0`).
    pub byte_len: u64,
    /// Required byte alignment of allocations inside this region.
    pub alignment_bytes: u64,
}

impl PhysicalHbmRegionSpan {
    /// Returns `true` if `[addr, addr + len)` lies strictly within `[self.start, self.end)`.
    ///
    /// # Arguments
    ///
    /// * `addr` - Candidate starting [`PhysicalHbmAddr`].
    /// * `len` - Candidate byte length.
    #[must_use]
    pub const fn contains_range(&self, addr: PhysicalHbmAddr, len: u64) -> bool {
        if addr.0 < self.start.0 {
            return false;
        }
        match addr.0.checked_add(len) {
            Some(range_end) => range_end <= self.end.0,
            None => false,
        }
    }
}

/// Generation-specific HBM stack, pseudo-channel, and bank hash interleave parameters
/// synchronized `1:1` with `asic_sw.deepsea.HbmHash` (`hbm_hash_config.proto`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HbmChannelInterleaveSpec {
    /// Number of physical on-package HBM2/HBM2e/HBM3/HBM3e stacks on the chip (`2..=8`).
    pub hbm_stacks: u8,
    /// Number of pseudo-channels per HBM stack (`16` HBM2/2e, `32` HBM3/3e).
    pub pseudo_channels_per_stack: u8,
    /// Hardware HBM word width in bytes (`16` B on `v2`–`v4`/`v5e`/`v6e`, `32` B on `v5p`/`v7x`).
    pub hbm_word_bytes: u64,
    /// Minimum channel/tile interleave allocation granule in bytes (power-of-two `>= 4096`).
    pub interleave_granule_bytes: u64,
    /// Half-quadrant XOR hash mask programmed into the HBM memory controller (`HbmHash.half_quadrant_hash`).
    pub half_quadrant_hash: u64,
}

impl HbmChannelInterleaveSpec {
    /// Returns the authentic [`HbmChannelInterleaveSpec`] for `generation`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub const fn for_generation(generation: TpuGeneration) -> Self {
        match generation {
            TpuGeneration::V2 => Self {
                hbm_stacks: 2,
                pseudo_channels_per_stack: 16,
                hbm_word_bytes: 16,
                interleave_granule_bytes: 4096,
                half_quadrant_hash: 0x0000_2490,
            },
            TpuGeneration::V3 => Self {
                hbm_stacks: 4,
                pseudo_channels_per_stack: 16,
                hbm_word_bytes: 16,
                interleave_granule_bytes: 4096,
                half_quadrant_hash: 0x0000_4920,
            },
            TpuGeneration::V4 => Self {
                hbm_stacks: 4,
                pseudo_channels_per_stack: 16,
                hbm_word_bytes: 16,
                interleave_granule_bytes: 8192,
                half_quadrant_hash: 0x0001_2480,
            },
            TpuGeneration::V4Lite => Self {
                hbm_stacks: 2,
                pseudo_channels_per_stack: 16,
                hbm_word_bytes: 16,
                interleave_granule_bytes: 4096,
                half_quadrant_hash: 0x0000_9240,
            },
            TpuGeneration::V5e => Self {
                hbm_stacks: 2,
                pseudo_channels_per_stack: 16,
                hbm_word_bytes: 16,
                interleave_granule_bytes: 8192,
                half_quadrant_hash: 0x0001_4900,
            },
            TpuGeneration::V5p => Self {
                hbm_stacks: 6,
                pseudo_channels_per_stack: 32,
                hbm_word_bytes: 32,
                interleave_granule_bytes: 16_384,
                half_quadrant_hash: 0x0002_9240,
            },
            TpuGeneration::V6e => Self {
                hbm_stacks: 2,
                pseudo_channels_per_stack: 32,
                hbm_word_bytes: 16,
                interleave_granule_bytes: 16_384,
                half_quadrant_hash: 0x0002_4920,
            },
            TpuGeneration::V7x => Self {
                hbm_stacks: 8,
                pseudo_channels_per_stack: 32,
                hbm_word_bytes: 32,
                interleave_granule_bytes: 16_384,
                half_quadrant_hash: 0x0005_2480,
            },
        }
    }

    /// Materializes the `prost`-generated [`DeepseaHbmHashProto`] (`asic_sw.deepsea.HbmHash` from
    /// `hbm_hash_config.proto`) corresponding to this generation's HBM controller hash masks.
    #[must_use]
    pub fn to_hbm_hash_proto(self) -> DeepseaHbmHashProto {
        let pc_bits = if self.pseudo_channels_per_stack >= 32 {
            vec![0x0100, 0x0200, 0x0400, 0x0800, 0x1000]
        } else {
            vec![0x0100, 0x0200, 0x0400, 0x0800]
        };
        let pc_adders = vec![0_u64; pc_bits.len()];
        let bank_bits = vec![0x2000_u64, 0x4000, 0x8000, 0x1_0000];
        let bank_adders = vec![0_u64; bank_bits.len()];
        DeepseaHbmHashProto {
            half_quadrant_hash: self.half_quadrant_hash,
            pseudo_channel_hash: pc_bits,
            pseudo_channel_hash_adder: pc_adders,
            bank_hash: bank_bits,
            bank_hash_adder: bank_adders,
            row_offset: vec![18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31],
            col_offset: vec![5, 6, 7, 8, 9],
            addressing_mode_for_half: self.hbm_stacks >= 4,
            addressing_mode_for_ps: true,
            addressing_mode_for_bank: true,
            addressing_mode_for_row: true,
            addressing_mode_for_col: true,
        }
    }
}

/// Decoded physical HBM reservation block from `tpu.TpuMemoryReservationProto` (`tpu_memory_reservation.proto`)
/// anchored inside the runtime ABI reserved high-HBM window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedHbmReservationEntry {
    /// Strongly-typed `tpu.TpuMemoryReservationTypeProto` enum discriminant (`CHIP_ID`, `HBM_OFFSET`, etc.).
    pub reservation_type: TpuMemoryReservationTypeProto,
    /// Word offset recorded in `TpuMemoryReservationProto.Block.word_offset`.
    pub word_offset: u64,
    /// Word count recorded in `TpuMemoryReservationProto.Block.word_count`.
    pub word_count: u64,
    /// Resolved physical HBM byte address inside [`PhysicalHbmRegionKind::RuntimeAbiHighWindow`].
    pub physical_addr: PhysicalHbmAddr,
    /// Resolved byte length of this reservation (`word_count * 4`, minimum `4` B).
    pub byte_len: u64,
}

/// Non-overlapping 6-region physical HBM partition for a logical core or unified Megacore chip
/// (`PhysicalHbmCorePartition`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalHbmCorePartition {
    /// Zero-based core/partition index on the physical chip (`0` for `SingleCore` / `MegacoreUnified`, `0..=1` for `SplitDualCore`).
    pub partition_index: u8,
    /// Starting physical HBM byte address of this partition (`0` for partition 0, `total_chip_hbm / 2` for partition 1).
    pub physical_base: PhysicalHbmAddr,
    /// Total physical HBM byte capacity owned by this partition.
    pub physical_capacity_bytes: u64,
    /// Strictly ascending, contiguous, non-overlapping regions `(b), (c), (d), (e), (f), (a)` covering `[physical_base, physical_base + physical_capacity_bytes)`.
    pub regions: [PhysicalHbmRegionSpan; 6],
    /// Decoded `TpuMemoryReservationProto` blocks anchored inside [`PhysicalHbmRegionKind::RuntimeAbiHighWindow`].
    pub reservations: Vec<DecodedHbmReservationEntry>,
}

impl PhysicalHbmCorePartition {
    /// Returns the [`PhysicalHbmRegionSpan`] for `kind` in O(1) index lookup.
    ///
    /// # Arguments
    ///
    /// * `kind` - Desired [`PhysicalHbmRegionKind`].
    #[must_use]
    pub const fn region(&self, kind: PhysicalHbmRegionKind) -> PhysicalHbmRegionSpan {
        match kind {
            PhysicalHbmRegionKind::RelocatedImemCode => self.regions[0],
            PhysicalHbmRegionKind::ConstantCmemData => self.regions[1],
            PhysicalHbmRegionKind::XPlaneTraceRing => self.regions[2],
            PhysicalHbmRegionKind::ProgramScratchStacks => self.regions[3],
            PhysicalHbmRegionKind::UserTensorPool => self.regions[4],
            PhysicalHbmRegionKind::RuntimeAbiHighWindow => self.regions[5],
        }
    }

    /// Instantiates a fresh [`BuddySlabHbmAllocator`] strictly bounded to [`PhysicalHbmRegionKind::UserTensorPool`],
    /// preventing user `PJRT_Buffer` allocations from ever overlapping `IMEM`, `CMEM`, `XPlane`,
    /// concurrent program scratch stacks, or the runtime ABI high-HBM window.
    #[must_use]
    pub fn build_user_buddy_allocator(&self) -> BuddySlabHbmAllocator {
        let user = self.region(PhysicalHbmRegionKind::UserTensorPool);
        BuddySlabHbmAllocator::new(user.start.0, user.byte_len)
    }

    /// Classifies which [`PhysicalHbmRegionKind`] contains `[addr, addr + len)`, or `None` if it
    /// crosses a region boundary or falls outside this partition.
    ///
    /// # Arguments
    ///
    /// * `addr` - Candidate [`PhysicalHbmAddr`].
    /// * `len` - Byte span (`>= 1`).
    #[must_use]
    pub fn classify_range(&self, addr: PhysicalHbmAddr, len: u64) -> Option<PhysicalHbmRegionKind> {
        self.regions
            .iter()
            .find(|span| span.contains_range(addr, len))
            .map(|span| span.kind)
    }

    /// Verifies that all 6 regions are positive-sized, aligned, strictly non-overlapping, and
    /// partition `[self.physical_base, self.physical_base + self.physical_capacity_bytes)` without gaps.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if any region invariant is violated.
    pub fn verify_non_overlapping(&self) -> LibTpuResult<()> {
        let mut cursor = self.physical_base.0;
        for (expected_kind, span) in PhysicalHbmRegionKind::ALL_ORDERED
            .into_iter()
            .zip(self.regions.iter())
        {
            if span.kind != expected_kind
                || span.byte_len == 0
                || span.start.0 != cursor
                || span.end.0 != span.start.0.saturating_add(span.byte_len)
                || (span.start.0 % span.alignment_bytes.max(1)) != 0
            {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "PhysicalHbmCorePartition::regions",
                    reason: format!(
                        "Malformed or overlapping HBM region {:?}: start={:#x}, end={:#x}, cursor={cursor:#x}, align={}",
                        span.kind, span.start.0, span.end.0, span.alignment_bytes
                    ),
                });
            }
            cursor = span.end.0;
        }
        let expected_end = self
            .physical_base
            .0
            .saturating_add(self.physical_capacity_bytes);
        if cursor != expected_end {
            return Err(LibTpuError::InvalidArgument {
                parameter: "PhysicalHbmCorePartition::physical_capacity_bytes",
                reason: format!(
                    "HBM partition end {cursor:#x} does not match expected {expected_end:#x}"
                ),
            });
        }
        Ok(())
    }
}

/// Complete per-chip physical HBM address-space map (`PhysicalHbmPartitionMap`, `REAL_TODO_PLAN.md` §7.1).
///
/// Derived from [`TpuChipConfigProto`], `tpu_memory_reservation.proto`, `hbm_hash_config.proto`, and
/// [`GenerationGcsrLayout`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalHbmPartitionMap {
    /// Target Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Active HBM addressing topology (`SingleCore`, `MegacoreUnified`, or `SplitDualCore`).
    pub addressing_mode: PhysicalHbmAddressingMode,
    /// Total physical on-package HBM capacity of the chip in bytes (`16 GiB`..`192 GiB`).
    pub total_chip_hbm_bytes: u64,
    /// Runtime ABI `completion_state_sync_flag_word_offset` from `TpuChipConfigProto` / `GenerationGcsrLayout`.
    pub completion_sync_flag_word_offset: CompletionSyncFlagWordOffset,
    /// Runtime ABI `hbm_reserved_word_offset` carving the firmware high-HBM window (`3,187,408,896` on `v5p`/`v7x`).
    pub hbm_reserved_word_offset: ReservedHbmWordOffset,
    /// Generation HBM stack/pseudo-channel interleave descriptor.
    pub interleave: HbmChannelInterleaveSpec,
    /// Generated `asic_sw.deepsea.HbmHash` protobuf message (`hbm_hash_config.proto`).
    pub hbm_hash_proto: DeepseaHbmHashProto,
    /// Per-core (or unified Megacore) physical HBM partitions (`len == 1` or `len == 2`).
    pub partitions: Vec<PhysicalHbmCorePartition>,
}

/// Aligns `val` upward to the nearest multiple of `align` (`align >= 1`).
///
/// # Arguments
///
/// * `val` - Unsigned byte offset or length to align upward.
/// * `align` - Alignment granule in bytes (`0` is treated as `1`).
const fn align_up_u64(val: u64, align: u64) -> u64 {
    let a = if align == 0 { 1 } else { align };
    let rem = val % a;
    if rem == 0 {
        val
    } else {
        val.saturating_add(a - rem)
    }
}

/// Aligns `val` downward to the nearest multiple of `align` (`align >= 1`).
///
/// # Arguments
///
/// * `val` - Unsigned byte offset or length to align downward.
/// * `align` - Alignment granule in bytes (`0` is treated as `1`).
const fn align_down_u64(val: u64, align: u64) -> u64 {
    let a = if align == 0 { 1 } else { align };
    val - (val % a)
}

impl PhysicalHbmPartitionMap {
    /// Constructs and validates the [`PhysicalHbmPartitionMap`] for `generation` from its embedded
    /// [`TpuChipConfigProto`] (`tpu_memory_reservation.proto`), [`GenerationGcsrLayout`], and
    /// [`HbmChannelInterleaveSpec`] (`hbm_hash_config.proto`).
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`] (`V2..=V7x`).
    /// * `megacore_requested` - Whether `TPU_MEGACORE` unified HBM addressing is enabled on dual-core `V4`/`V5p`/`V7x`.
    /// * `concurrent_program_stack_bytes` - Per-slot HBM scratch stack size (`concurrent_program_hbm_stack_size`).
    /// * `max_concurrent_programs` - Concurrent program scratch stack slot count (`1..=64`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `max_concurrent_programs == 0` or if requested
    /// scratch stacks exceed the partition's physical HBM budget.
    #[allow(clippy::too_many_lines)]
    pub fn for_chip(
        generation: TpuGeneration,
        megacore_requested: bool,
        concurrent_program_stack_bytes: ByteSize,
        max_concurrent_programs: u32,
    ) -> LibTpuResult<Self> {
        if max_concurrent_programs == 0 || max_concurrent_programs > 256 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "max_concurrent_programs",
                reason: format!(
                    "max_concurrent_programs ({max_concurrent_programs}) must be in 1..=256"
                ),
            });
        }
        let addressing_mode = match generation {
            TpuGeneration::V4Lite | TpuGeneration::V5e | TpuGeneration::V6e => {
                PhysicalHbmAddressingMode::SingleCore
            }
            TpuGeneration::V2 | TpuGeneration::V3 => PhysicalHbmAddressingMode::SplitDualCore,
            TpuGeneration::V4 | TpuGeneration::V5p | TpuGeneration::V7x => {
                if megacore_requested {
                    PhysicalHbmAddressingMode::MegacoreUnified
                } else {
                    PhysicalHbmAddressingMode::SplitDualCore
                }
            }
        };
        let use_mega_archive = matches!(
            addressing_mode,
            PhysicalHbmAddressingMode::MegacoreUnified | PhysicalHbmAddressingMode::SingleCore
        );
        let chip_cfg = load_chip_config_for_generation(generation, use_mega_archive)?;
        let layout = GenerationGcsrLayout::for_generation(generation);
        let interleave = HbmChannelInterleaveSpec::for_generation(generation);
        let hbm_hash_proto = interleave.to_hbm_hash_proto();
        let total_chip_hbm_bytes = generation.hbm_capacity_bytes_per_chip().0 as u64;
        let partition_count: u8 = if addressing_mode == PhysicalHbmAddressingMode::SplitDualCore {
            2
        } else {
            1
        };
        let part_cap = total_chip_hbm_bytes / u64::from(partition_count);
        let granule = interleave.interleave_granule_bytes.max(4096);

        // Extract `completion_state_sync_flag_word_offset` from `TpuChipConfigProto.continuation_queues`
        // when populated, falling back cleanly to `GenerationGcsrLayout`.
        let comp_sync_off = chip_cfg
            .continuation_queues
            .first()
            .and_then(|cq| u32::try_from(cq.completion_state_sync_flag_word_offset).ok())
            .filter(|&off| off > 0)
            .map_or(
                layout.completion_sync_flag_word_offset,
                CompletionSyncFlagWordOffset,
            );

        // Compute firmware/runtime ABI high-HBM window byte size from `hbm_reserved_word_offset`
        // (`3,187,408,896 * 32 = 95 GiB - 8 MiB` on `V5p`, `2,147,221,504 * 16 = 32 GiB - 4 MiB` on `V4`/`V6e`,
        // `1,073,479,680 * 16 = 16 GiB - 4 MiB` on `V3`/`V4Lite`/`V5e`, `536,608,768 * 16 = 8 GiB - 4 MiB` on `V2`).
        let raw_reserved_start = layout
            .hbm_reserved_word_offset
            .0
            .saturating_mul(interleave.hbm_word_bytes);
        let raw_high_delta = part_cap.saturating_sub(raw_reserved_start);
        let nominal_high_abi_bytes = align_up_u64(
            raw_high_delta.clamp(4 * 1024 * 1024, 16 * 1024 * 1024),
            granule,
        );

        // Honor `TpuChipConfigProto.user_stacks` minimum stack words and `concurrent_program_hbm_stack_size`.
        let proto_stack_bytes: u64 = chip_cfg
            .user_stacks
            .iter()
            .map(|st| u64::try_from(st.initial_word_count.max(0)).unwrap_or(0) * 4)
            .max()
            .unwrap_or(0);
        let per_prog_stack = (concurrent_program_stack_bytes.0 as u64)
            .max(proto_stack_bytes)
            .max(granule);
        let total_stack_bytes = align_up_u64(
            per_prog_stack
                .saturating_mul(u64::from(max_concurrent_programs))
                .max(160 * 1024 * 1024),
            granule,
        );

        let imem_bytes = align_up_u64(32 * 1024 * 1024, granule);
        let cmem_bytes = align_up_u64(32 * 1024 * 1024, granule);
        let xplane_bytes = align_up_u64(32 * 1024 * 1024, granule);
        let low_reserved_total = imem_bytes
            .saturating_add(cmem_bytes)
            .saturating_add(xplane_bytes)
            .saturating_add(total_stack_bytes);
        let min_user_pool = align_up_u64(64 * 1024 * 1024, granule);
        if low_reserved_total
            .saturating_add(nominal_high_abi_bytes)
            .saturating_add(min_user_pool)
            > part_cap
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "concurrent_program_stack_bytes",
                reason: format!(
                    "Reserved HBM regions ({low_reserved_total} + {nominal_high_abi_bytes} B) exceed partition capacity ({part_cap} B)"
                ),
            });
        }

        // Honor `TpuChipConfigProto.user_shared_memory_regions` alignment when larger than `granule`.
        let proto_user_align = chip_cfg
            .user_shared_memory_regions
            .iter()
            .map(|r| {
                u64::try_from(r.allocation_alignment_word_count.max(0))
                    .unwrap_or(0)
                    .saturating_mul(interleave.hbm_word_bytes)
            })
            .max()
            .unwrap_or(0);
        let user_align = proto_user_align
            .max(granule)
            .next_power_of_two()
            .min(2 * 1024 * 1024);

        let mut partitions = Vec::with_capacity(usize::from(partition_count));
        for part_idx in 0..partition_count {
            let base = u64::from(part_idx) * part_cap;
            let part_end = base + part_cap;
            let imem_start = base;
            let imem_end = imem_start + imem_bytes;
            let cmem_start = imem_end;
            let cmem_end = cmem_start + cmem_bytes;
            let xplane_start = cmem_end;
            let xplane_end = xplane_start + xplane_bytes;
            let stack_start = xplane_end;
            let raw_user_start = align_up_u64(stack_start + total_stack_bytes, user_align);
            let stack_end = raw_user_start;
            let high_abi_start = align_down_u64(part_end - nominal_high_abi_bytes, user_align);
            let user_start = raw_user_start;
            let user_end = high_abi_start;

            let regions = [
                PhysicalHbmRegionSpan {
                    kind: PhysicalHbmRegionKind::RelocatedImemCode,
                    start: PhysicalHbmAddr(imem_start),
                    end: PhysicalHbmAddr(imem_end),
                    byte_len: imem_end - imem_start,
                    alignment_bytes: granule,
                },
                PhysicalHbmRegionSpan {
                    kind: PhysicalHbmRegionKind::ConstantCmemData,
                    start: PhysicalHbmAddr(cmem_start),
                    end: PhysicalHbmAddr(cmem_end),
                    byte_len: cmem_end - cmem_start,
                    alignment_bytes: granule,
                },
                PhysicalHbmRegionSpan {
                    kind: PhysicalHbmRegionKind::XPlaneTraceRing,
                    start: PhysicalHbmAddr(xplane_start),
                    end: PhysicalHbmAddr(xplane_end),
                    byte_len: xplane_end - xplane_start,
                    alignment_bytes: granule,
                },
                PhysicalHbmRegionSpan {
                    kind: PhysicalHbmRegionKind::ProgramScratchStacks,
                    start: PhysicalHbmAddr(stack_start),
                    end: PhysicalHbmAddr(stack_end),
                    byte_len: stack_end - stack_start,
                    alignment_bytes: granule,
                },
                PhysicalHbmRegionSpan {
                    kind: PhysicalHbmRegionKind::UserTensorPool,
                    start: PhysicalHbmAddr(user_start),
                    end: PhysicalHbmAddr(user_end),
                    byte_len: user_end - user_start,
                    alignment_bytes: user_align,
                },
                PhysicalHbmRegionSpan {
                    kind: PhysicalHbmRegionKind::RuntimeAbiHighWindow,
                    start: PhysicalHbmAddr(high_abi_start),
                    end: PhysicalHbmAddr(part_end),
                    byte_len: part_end - high_abi_start,
                    alignment_bytes: granule,
                },
            ];

            let high_abi_cap = part_end - high_abi_start;
            let reservations = Self::decode_hbm_reservations(
                &chip_cfg.memory_reservations,
                high_abi_start,
                high_abi_cap,
            );

            let part = PhysicalHbmCorePartition {
                partition_index: part_idx,
                physical_base: PhysicalHbmAddr(base),
                physical_capacity_bytes: part_cap,
                regions,
                reservations,
            };
            part.verify_non_overlapping()?;
            partitions.push(part);
        }

        Ok(Self {
            generation,
            addressing_mode,
            total_chip_hbm_bytes,
            completion_sync_flag_word_offset: comp_sync_off,
            hbm_reserved_word_offset: layout.hbm_reserved_word_offset,
            interleave,
            hbm_hash_proto,
            partitions,
        })
    }

    /// Decodes `tpu_memory_reservation.proto` blocks into [`DecodedHbmReservationEntry`] records,
    /// anchoring the 4 canonical runtime ABI slots when `proto_reservations` is empty.
    ///
    /// # Arguments
    ///
    /// * `proto_reservations` - Slice of [`crate::proto::TpuMemoryReservationProto`] descriptors.
    /// * `high_abi_start` - Physical start byte address of the high-HBM ABI window.
    /// * `high_abi_cap` - Byte capacity of the high-HBM ABI window.
    #[must_use]
    pub fn decode_hbm_reservations(
        proto_reservations: &[crate::proto::TpuMemoryReservationProto],
        high_abi_start: u64,
        high_abi_cap: u64,
    ) -> Vec<DecodedHbmReservationEntry> {
        let mut reservations = Vec::new();
        for mr in proto_reservations {
            for blk in &mr.blocks {
                let reservation_type = TpuMemoryReservationTypeProto::try_from(blk.r#type)
                    .unwrap_or(TpuMemoryReservationTypeProto::TpuMemoryReservationTypeUnknown);
                let w_off = u64::try_from(blk.word_offset.max(0)).unwrap_or(0);
                let w_cnt = u64::try_from(blk.word_count.max(1)).unwrap_or(1);
                let b_len = w_cnt.saturating_mul(4).min(high_abi_cap);
                let rel_off =
                    (w_off.saturating_mul(4)) % (high_abi_cap.saturating_sub(b_len).max(1));
                reservations.push(DecodedHbmReservationEntry {
                    reservation_type,
                    word_offset: w_off,
                    word_count: w_cnt,
                    physical_addr: PhysicalHbmAddr(high_abi_start + rel_off),
                    byte_len: b_len,
                });
            }
        }
        if reservations.is_empty() {
            for (slot_idx, rtype) in [
                TpuMemoryReservationTypeProto::TpuMemoryReservationTypeChipId,
                TpuMemoryReservationTypeProto::TpuMemoryReservationTypeCoreIndex,
                TpuMemoryReservationTypeProto::TpuMemoryReservationTypeHbmOffset,
                TpuMemoryReservationTypeProto::TpuMemoryReservationTypeHbmStackOffset,
            ]
            .into_iter()
            .enumerate()
            {
                let slot_u64 = u64::try_from(slot_idx).unwrap_or(0);
                reservations.push(DecodedHbmReservationEntry {
                    reservation_type: rtype,
                    word_offset: slot_u64 * 2,
                    word_count: 2,
                    physical_addr: PhysicalHbmAddr(high_abi_start + slot_u64 * 8),
                    byte_len: 8,
                });
            }
        }
        reservations
    }

    /// Constructs a [`PhysicalHbmPartitionMap`] directly from a runtime [`crate::config::TpuInitConfig`].
    ///
    /// # Arguments
    ///
    /// * `config` - Initialized [`crate::config::TpuInitConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if partition bounds validation fails.
    pub fn from_init_config(config: &crate::config::TpuInitConfig) -> LibTpuResult<Self> {
        Self::for_chip(
            config.generation,
            config.megacore_enabled(),
            config.concurrent_program_hbm_stack_bytes(),
            16,
        )
    }

    /// Looks up the [`PhysicalHbmCorePartition`] serving `core_on_chip` (`0` in unified Megacore mode,
    /// `0` or `1` in `SplitDualCore` mode).
    ///
    /// # Arguments
    ///
    /// * `core_on_chip` - Logical core ordinal on the chip.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `core_on_chip` exceeds `self.partitions.len()`.
    pub fn partition_for_core(&self, core_on_chip: u32) -> LibTpuResult<&PhysicalHbmCorePartition> {
        let idx = if self.addressing_mode == PhysicalHbmAddressingMode::SplitDualCore {
            usize::try_from(core_on_chip).unwrap_or(usize::MAX)
        } else {
            if core_on_chip > 0 {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "core_on_chip",
                    reason: format!(
                        "core_on_chip ({core_on_chip}) must be 0 under {:?}",
                        self.addressing_mode
                    ),
                });
            }
            0
        };
        self.partitions
            .get(idx)
            .ok_or_else(|| LibTpuError::InvalidArgument {
                parameter: "core_on_chip",
                reason: format!(
                    "core_on_chip ({core_on_chip}) out of bounds for {} HBM partitions",
                    self.partitions.len()
                ),
            })
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit and 100% branch coverage tests for [`super::GenerationGcsrLayout`],
    //! [`super::load_chip_config_by_archive_name`], [`super::load_chip_parts_for_generation`],
    //! and [`super::load_embedded_tpu_runtime_abi`].

    use super::*;

    #[test]
    fn test_all_embedded_chip_configs_chip_parts_and_runtime_abi_decode() -> LibTpuResult<()> {
        let abi = load_embedded_tpu_runtime_abi()?;
        assert_eq!(abi.base_abi_version, OFFICIAL_TPU_RUNTIME_BASE_ABI_VERSION);
        assert!(abi.hardware_abi_versions.len() >= 25);
        assert_ne!(abi.host_command_abi_versions.len(), 0);

        assert_eq!(EMBEDDED_CHIP_CONFIG_ARCHIVES.len(), 30);
        for &(archive_name, _) in EMBEDDED_CHIP_CONFIG_ARCHIVES {
            let decoded = load_chip_config_by_archive_name(archive_name)?;
            assert!(decoded.version > 0);
        }
        // Verify compatibility alias `6acc60406_chip_configs_torch.binarypb`
        let torch_iw = load_chip_config_by_archive_name("6acc60406_chip_configs_torch.binarypb")?;
        let megachip_iw =
            load_chip_config_by_archive_name("6acc60406_chip_configs_megachip.binarypb")?;
        assert_eq!(torch_iw, megachip_iw);

        assert_eq!(EMBEDDED_CHIP_PARTS_ARCHIVES.len(), 8);
        for &(parts_name, _) in EMBEDDED_CHIP_PARTS_ARCHIVES {
            let parts = load_chip_parts_by_archive_name(parts_name)?;
            assert!(parts.version > 0);
            assert_ne!(parts.cores.len(), 0);
            assert_ne!(parts.shared_memories.len(), 0);
        }

        // Exercise canonical generation loaders across both megacore=true and megacore=false
        for generation in [
            TpuGeneration::V2,
            TpuGeneration::V3,
            TpuGeneration::V4,
            TpuGeneration::V4Lite,
            TpuGeneration::V5e,
            TpuGeneration::V5p,
            TpuGeneration::V6e,
            TpuGeneration::V7x,
        ] {
            let cfg_mega = load_chip_config_for_generation(generation, true)?;
            let cfg_legacy = load_chip_config_for_generation(generation, false)?;
            let parts = load_chip_parts_for_generation(generation)?;
            assert_eq!(cfg_mega.version, parts.version);
            assert_eq!(cfg_legacy.version, parts.version);

            let layout = GenerationGcsrLayout::for_generation(generation);
            assert_eq!(layout.generation, generation);
            assert_ne!(layout.chip_variant, "");
            assert_ne!(layout.asic_family, "");
            assert_eq!(layout.tc0.core_reset.0 + 0x18, layout.tc0.run_status.0);
        }

        // Verify exact GCSR addresses listed in REAL_TODO_PLAN.md §6.1
        let viperlite_layout = GenerationGcsrLayout::for_generation(TpuGeneration::V5e);
        assert_eq!(viperlite_layout.tc0.run_status, Bar2MmioOffset(0xA842_2018));
        assert!(viperlite_layout.tc1.is_none());
        assert_eq!(
            viperlite_layout.sparse_cores.first().map(|s| s.run_status),
            Some(Bar2MmioOffset(0xD184_1018))
        );

        let viperfish_layout = GenerationGcsrLayout::for_generation(TpuGeneration::V5p);
        assert_eq!(viperfish_layout.tc0.run_status, Bar2MmioOffset(0xC403_A018));
        assert_eq!(
            viperfish_layout.tc1.map(|t| t.run_status),
            Some(Bar2MmioOffset(0xCC03_A018))
        );
        assert_eq!(viperfish_layout.sparse_cores.len(), 4);

        let trillium_layout = GenerationGcsrLayout::for_generation(TpuGeneration::V6e);
        assert_eq!(trillium_layout.tc0.run_status, Bar2MmioOffset(0xC220_2018));
        assert_eq!(
            trillium_layout.sparse_cores.first().map(|s| s.run_status),
            Some(Bar2MmioOffset(0xD284_1018))
        );

        let ironwood_layout = GenerationGcsrLayout::for_generation(TpuGeneration::V7x);
        assert_eq!(ironwood_layout.tc0.run_status, Bar2MmioOffset(0xA668_0618));
        assert_eq!(
            ironwood_layout.sparse_cores.first().map(|s| s.run_status),
            Some(Bar2MmioOffset(0xA7F2_0118))
        );

        // Negative validation branches (empty bytes, corrupt protobuf wire bytes, unknown archive names)
        assert!(decode_runtime_abi_bytes(&[]).is_err());
        assert!(decode_runtime_abi_bytes(&[0xFF, 0xFF]).is_err());
        assert!(decode_chip_config_bytes(&[]).is_err());
        assert!(decode_chip_config_bytes(&[0xFF, 0xFF]).is_err());
        assert!(decode_chip_parts_bytes(&[]).is_err());
        assert!(decode_chip_parts_bytes(&[0xFF, 0xFF]).is_err());
        assert!(load_chip_config_by_archive_name("nonexistent_chip_config.binarypb").is_err());
        assert!(load_chip_parts_by_archive_name("nonexistent_chip_parts.binarypb").is_err());
        Ok(())
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_phase4_physical_hbm_partition_map_all_generations_and_modes() -> LibTpuResult<()> {
        for generation in [
            TpuGeneration::V2,
            TpuGeneration::V3,
            TpuGeneration::V4,
            TpuGeneration::V4Lite,
            TpuGeneration::V5e,
            TpuGeneration::V5p,
            TpuGeneration::V6e,
            TpuGeneration::V7x,
        ] {
            for megacore_req in [true, false] {
                let pmap = PhysicalHbmPartitionMap::for_chip(
                    generation,
                    megacore_req,
                    ByteSize(4 * 1024 * 1024),
                    8,
                )?;
                assert_eq!(
                    pmap.total_chip_hbm_bytes,
                    generation.hbm_capacity_bytes_per_chip().0 as u64
                );
                assert!(pmap.hbm_hash_proto.half_quadrant_hash > 0);
                assert_ne!(pmap.hbm_hash_proto.pseudo_channel_hash.len(), 0);

                let expected_parts = match pmap.addressing_mode {
                    PhysicalHbmAddressingMode::SplitDualCore => 2,
                    PhysicalHbmAddressingMode::SingleCore
                    | PhysicalHbmAddressingMode::MegacoreUnified => 1,
                };
                assert_eq!(pmap.partitions.len(), expected_parts);

                for (p_idx, part) in pmap.partitions.iter().enumerate() {
                    part.verify_non_overlapping()?;
                    assert_ne!(part.reservations.len(), 0);
                    for kind in PhysicalHbmRegionKind::ALL_ORDERED {
                        let span = part.region(kind);
                        assert_ne!(kind.as_str(), "");
                        assert!(span.byte_len > 0);
                        assert!(span.contains_range(span.start, span.byte_len));
                        assert!(
                            !span
                                .contains_range(PhysicalHbmAddr(span.start.0.saturating_sub(1)), 1)
                                || span.start.0 == 0
                        );
                        assert!(!span.contains_range(span.start, span.byte_len + 1));
                        assert!(!span.contains_range(PhysicalHbmAddr(u64::MAX - 4), 16));
                        assert_eq!(part.classify_range(span.start, span.byte_len), Some(kind));
                    }
                    assert_eq!(part.classify_range(PhysicalHbmAddr(u64::MAX - 8), 4), None);

                    // Verify BuddySlabHbmAllocator carved over UserTensorPool allocates strictly inside UserTensorPool
                    let mut buddy = part.build_user_buddy_allocator();
                    let user_span = part.region(PhysicalHbmRegionKind::UserTensorPool);
                    let a0 = buddy.allocate(1024)?;
                    let a1 = buddy.allocate(16 * 1024 * 1024)?;
                    assert!(user_span.contains_range(PhysicalHbmAddr(a0.0), 1024));
                    assert!(user_span.contains_range(PhysicalHbmAddr(a1.0), 16 * 1024 * 1024));
                    let _ = buddy.deallocate(a1)?;
                    let _ = buddy.deallocate(a0)?;

                    let p_u32 = u32::try_from(p_idx).unwrap_or(0);
                    let looked_up = pmap.partition_for_core(p_u32)?;
                    assert_eq!(looked_up.partition_index, part.partition_index);
                }

                if expected_parts == 1 {
                    assert!(pmap.partition_for_core(1).is_err());
                } else {
                    assert!(pmap.partition_for_core(2).is_err());
                }
            }
        }

        // Exercise `from_init_config` and negative error branches
        let init_cfg = crate::config::TpuInitConfig {
            generation: TpuGeneration::V5p,
            ..crate::config::TpuInitConfig::default()
        };
        let v5p_map = PhysicalHbmPartitionMap::from_init_config(&init_cfg)?;
        assert_eq!(
            v5p_map.hbm_reserved_word_offset,
            ReservedHbmWordOffset(3_187_408_896)
        );
        assert_eq!(
            v5p_map.addressing_mode,
            PhysicalHbmAddressingMode::MegacoreUnified
        );

        assert!(
            PhysicalHbmPartitionMap::for_chip(TpuGeneration::V5e, false, ByteSize(4096), 0)
                .is_err()
        );
        assert!(
            PhysicalHbmPartitionMap::for_chip(TpuGeneration::V5e, false, ByteSize(4096), 300)
                .is_err()
        );
        // Oversized scratch stack budget exceeding 16 GiB partition
        assert!(
            PhysicalHbmPartitionMap::for_chip(
                TpuGeneration::V5e,
                false,
                ByteSize(1024 * 1024 * 1024),
                32,
            )
            .is_err()
        );

        // Exercise `verify_non_overlapping` corrupted region & capacity mismatch branches
        let mut corrupt_part =
            v5p_map
                .partitions
                .first()
                .cloned()
                .ok_or_else(|| LibTpuError::InvalidArgument {
                    parameter: "partitions",
                    reason: String::from("expected partition 0"),
                })?;
        let saved_cap = corrupt_part.physical_capacity_bytes;
        corrupt_part.physical_capacity_bytes += 4096;
        assert!(corrupt_part.verify_non_overlapping().is_err());
        corrupt_part.physical_capacity_bytes = saved_cap;

        let base_part = corrupt_part;
        // 1. `span.kind != expected_kind`
        let mut p_kind = base_part.clone();
        if let Some(r0) = p_kind.regions.first_mut() {
            r0.kind = PhysicalHbmRegionKind::UserTensorPool;
        }
        assert!(p_kind.verify_non_overlapping().is_err());
        // 2. `span.byte_len == 0`
        let mut p_len = base_part.clone();
        if let Some(r0) = p_len.regions.first_mut() {
            r0.byte_len = 0;
        }
        assert!(p_len.verify_non_overlapping().is_err());
        // 3. `span.start.0 != cursor`
        let mut p_start = base_part.clone();
        if let Some(r0) = p_start.regions.first_mut() {
            r0.start = PhysicalHbmAddr(r0.start.0 + 4096);
        }
        assert!(p_start.verify_non_overlapping().is_err());
        // 4. `span.end.0 != span.start.0 + span.byte_len`
        let mut p_end = base_part.clone();
        if let Some(r0) = p_end.regions.first_mut() {
            r0.end = PhysicalHbmAddr(r0.end.0 + 4096);
        }
        assert!(p_end.verify_non_overlapping().is_err());
        // 5. `(span.start.0 % span.alignment_bytes) != 0`
        let mut p_align = base_part;
        if let Some(r1) = p_align.regions.get_mut(1) {
            r1.alignment_bytes = r1.start.0 + 3;
        }
        assert!(p_align.verify_non_overlapping().is_err());

        let fallback_res = PhysicalHbmPartitionMap::decode_hbm_reservations(&[], 0x1000_0000, 4096);
        assert_eq!(fallback_res.len(), 4);
        assert_eq!(align_up_u64(17, 0), 17);
        assert_eq!(align_up_u64(17, 8), 24);
        assert_eq!(align_down_u64(17, 0), 17);
        assert_eq!(align_down_u64(17, 8), 16);
        Ok(())
    }
}
