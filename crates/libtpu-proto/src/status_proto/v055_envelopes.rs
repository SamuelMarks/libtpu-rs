//! Lossless `SiliconErrorEnvelopeProto` bidirectional wire conversions for `libtpu==0.0.55`
//! (`PJRT_Api` `v0.120`) `StridedGatherProto`, Mosaic dialect version, and relocatable linker
//! fixup [`LibTpuError`] variants.

use libtpu_types::error::LibTpuError;

/// Maps wire strings back to static Mosaic dialect namespace labels.
///
/// # Arguments
///
/// * `raw` - Decoded Mosaic dialect namespace string.
fn intern_mosaic_namespace(raw: &str) -> &'static str {
    match raw {
        "mosaic_custom_call" => "mosaic_custom_call",
        _ => "tpu",
    }
}

/// Encodes a `0.0.55` [`LibTpuError`] variant into [`crate::SiliconErrorEnvelopeProto`].
///
/// # Arguments
///
/// * `err` - Candidate [`LibTpuError`] reference.
#[cold]
#[inline(never)]
#[must_use]
pub(super) fn to_v055_silicon_envelope(
    err: &LibTpuError,
) -> Option<crate::SiliconErrorEnvelopeProto> {
    let pjrt_code = err.error_code().as_raw();
    match err {
        LibTpuError::StridedGatherPlanInvalid(d) => Some(crate::SiliconErrorEnvelopeProto {
            variant_tag: String::from("StridedGatherPlanInvalid"),
            pjrt_code,
            primary_addr: d.element_size,
            secondary_addr: u64::from_ne_bytes(d.src_byte_offset.to_ne_bytes()),
            expected_or_mask: u64::from_ne_bytes(d.src_byte_size.to_ne_bytes()),
            observed_or_csr: d.host_buffer_len as u64,
            strided_counts: d.counts.clone(),
            strided_byte_strides: d.src_byte_strides.clone(),
            reason: d.reason.clone(),
            ..crate::SiliconErrorEnvelopeProto::default()
        }),
        LibTpuError::MosaicDialectVersionUnsupported(d) => Some(crate::SiliconErrorEnvelopeProto {
            variant_tag: String::from("MosaicDialectVersionUnsupported"),
            pjrt_code,
            device_or_chip_id: d.observed_version,
            region_or_port: d.max_supported_version,
            subsystem: String::from(d.dialect_namespace),
            reason: d.reason.clone(),
            ..crate::SiliconErrorEnvelopeProto::default()
        }),
        LibTpuError::RelocatableLinkerFixupFailed(d) => Some(crate::SiliconErrorEnvelopeProto {
            variant_tag: String::from("RelocatableLinkerFixupFailed"),
            pjrt_code,
            fd_or_group: d.fixup_kind,
            subsystem: d.module_name.clone(),
            context_label: d.symbol_or_hlo_id.clone(),
            reason: d.reason.clone(),
            ..crate::SiliconErrorEnvelopeProto::default()
        }),
        _ => super::vf_continuation_envelopes::to_vf_continuation_silicon_envelope(err),
    }
}

/// Reconstructs a `0.0.55` [`LibTpuError`] variant from [`crate::SiliconErrorEnvelopeProto`].
///
/// # Arguments
///
/// * `env` - Decoded [`crate::SiliconErrorEnvelopeProto`].
#[cold]
#[inline(never)]
#[must_use]
pub(super) fn from_v055_silicon_envelope(
    env: &crate::SiliconErrorEnvelopeProto,
) -> Option<LibTpuError> {
    match env.variant_tag.as_str() {
        "StridedGatherPlanInvalid" => Some(LibTpuError::strided_gather_plan_invalid(
            env.primary_addr,
            i64::from_ne_bytes(env.secondary_addr.to_ne_bytes()),
            i64::from_ne_bytes(env.expected_or_mask.to_ne_bytes()),
            env.strided_counts.clone(),
            env.strided_byte_strides.clone(),
            usize::try_from(env.observed_or_csr).unwrap_or(usize::MAX),
            env.reason.clone(),
        )),
        "MosaicDialectVersionUnsupported" => Some(LibTpuError::mosaic_dialect_version_unsupported(
            env.device_or_chip_id,
            env.region_or_port,
            intern_mosaic_namespace(&env.subsystem),
            env.reason.clone(),
        )),
        "RelocatableLinkerFixupFailed" => Some(LibTpuError::relocatable_linker_fixup_failed(
            env.subsystem.clone(),
            env.fd_or_group,
            env.context_label.clone(),
            env.reason.clone(),
        )),
        _ => super::vf_continuation_envelopes::from_vf_continuation_silicon_envelope(env),
    }
}
