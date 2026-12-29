//! Unit tests covering `libtpu==0.0.55` (`PJRT_Api` `v0.120`) [`LibTpuError`] variants,
//! projections, diagnostic payloads, and `SiliconErrorEnvelopeProto` wire encoding branches.

use super::{LibTpuError, PjrtErrorCode, assert_variant_projections_and_roundtrips};

/// Verifies status-code projections, diagnostic payloads, and zero-value vs non-zero-value
/// wire-envelope branches across all 3 `0.0.55` [`LibTpuError`] variants.
#[test]
fn test_v055_error_variants_and_wire_branches() {
    let cases = vec![
        (
            LibTpuError::strided_gather_plan_invalid(
                4,
                -16,
                128,
                vec![4, 8],
                vec![32, -4],
                64,
                String::from("gather span exceeds host buffer bounds"),
            ),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::strided_gather_plan_invalid(
                0,
                0,
                0,
                Vec::new(),
                Vec::new(),
                0,
                String::new(),
            ),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::mosaic_dialect_version_unsupported(
                99,
                24,
                "tpu",
                String::from("version exceeds 0.0.55 ceiling"),
            ),
            PjrtErrorCode::Unimplemented,
        ),
        (
            LibTpuError::mosaic_dialect_version_unsupported(0, 0, "", String::new()),
            PjrtErrorCode::Unimplemented,
        ),
        (
            LibTpuError::relocatable_linker_fixup_failed(
                String::from("reloc_shard_0"),
                2,
                String::from("%dot.14"),
                String::from("missing HLO instruction proto target"),
            ),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::relocatable_linker_fixup_failed(
                String::new(),
                0,
                String::new(),
                String::new(),
            ),
            PjrtErrorCode::InvalidArgument,
        ),
    ];

    for (err, _) in &cases {
        assert!(err.encode_silicon_error_envelope_wire_bytes().is_some());
    }
    assert_variant_projections_and_roundtrips(cases);

    let non_v055 = LibTpuError::NullPointer { parameter: "ptr" };
    let mut out = Vec::new();
    non_v055.append_v055_payload(&mut out);
    assert_eq!(out.len(), 0);
    assert!(non_v055.encode_v055_envelope_wire_bytes().is_none());
}
