//! Boxed diagnostic payloads for `libtpu==0.0.55` (`PJRT_Api` `v0.120`) strided host-buffer
//! gathers (`StridedGatherProto`), Mosaic `tpu` dialect container versioning, and relocatable
//! linker metadata fixups (`LinkerFixupOptions`).

use derive_more::{Display, Error};

/// Diagnostic payload for [`crate::error::LibTpuError::StridedGatherPlanInvalid`]
/// keeping `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display(
    "Invalid StridedGatherProto plan (element_size={element_size}, src_byte_offset={src_byte_offset}, src_byte_size={src_byte_size}, counts={counts:?}, strides={src_byte_strides:?}, host_buffer_len={host_buffer_len}): {reason}"
)]
pub struct StridedGatherErrorDetail {
    /// Element byte width (`StridedGatherProto.element_size`).
    pub element_size: u64,
    /// Starting signed byte offset into the source host buffer (`StridedGatherProto.src_byte_offset`).
    pub src_byte_offset: i64,
    /// Declared total source byte span (`StridedGatherProto.src_byte_size`).
    pub src_byte_size: i64,
    /// Per-dimension iteration extents (`StridedGatherProto.counts`).
    pub counts: Vec<i64>,
    /// Per-dimension signed byte strides (`StridedGatherProto.src_byte_strides`).
    pub src_byte_strides: Vec<i64>,
    /// Actual length in bytes of the caller-supplied host buffer slice.
    pub host_buffer_len: usize,
    /// Detailed bounds, rank, or arithmetic overflow failure explanation.
    pub reason: String,
}

/// Diagnostic payload for [`crate::error::LibTpuError::MosaicDialectVersionUnsupported`]
/// keeping `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display(
    "Unsupported {dialect_namespace} serialization version {observed_version} (expected <= {max_supported_version}): {reason}"
)]
pub struct MosaicDialectVersionDetail {
    /// Observed Mosaic / Pallas `tpu` dialect container serialization version.
    pub observed_version: u32,
    /// Maximum serialization version supported by this `libtpu-rs` runtime (`24` in `0.0.55`).
    pub max_supported_version: u32,
    /// Dialect or custom-call namespace (`"tpu"` / `"mosaic_custom_call"`).
    pub dialect_namespace: &'static str,
    /// Detailed compatibility diagnostic.
    pub reason: String,
}

/// Diagnostic payload for [`crate::error::LibTpuError::RelocatableLinkerFixupFailed`]
/// keeping `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display(
    "Relocatable linker metadata fixup failed in module '{module_name}' (fixup_kind={fixup_kind}, target='{symbol_or_hlo_id}'): {reason}"
)]
pub struct RelocatableLinkerFixupDetail {
    /// Relocatable module or partial executable identifier.
    pub module_name: String,
    /// Raw `LinkerFixupOptions.FixupKind` discriminant (`0..=3`).
    pub fixup_kind: i32,
    /// Target symbol name, HLO instruction identifier, or module ID being rewritten.
    pub symbol_or_hlo_id: String,
    /// Detailed linker fixup validation or rewrite failure diagnostic.
    pub reason: String,
}
