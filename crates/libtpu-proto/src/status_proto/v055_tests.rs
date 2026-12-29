//! Unit tests verifying lossless `StatusProto`, `SiliconErrorEnvelopeProto`, and
//! `MegascaleErrorDigestEventProto` round-trips for `libtpu==0.0.55` [`LibTpuError`] variants.

use libtpu_types::error::LibTpuError;

use super::LibTpuErrorStatusProtoExt as _;

/// Verifies bidirectional `StatusProto`, `SiliconErrorEnvelopeProto`, and `MegascaleErrorDigestEventProto`
/// round-trips and all interner/CSV branches for `0.0.55` error variants.
#[test]
fn test_v055_status_and_silicon_envelope_roundtrips() {
    let cases = [
        LibTpuError::strided_gather_plan_invalid(
            2,
            16,
            128,
            vec![4, 8],
            vec![16, -2],
            64,
            String::from("negative stride out of bounds"),
        ),
        LibTpuError::strided_gather_plan_invalid(
            1,
            0,
            0,
            Vec::new(),
            Vec::new(),
            0,
            String::from("empty counts"),
        ),
        LibTpuError::mosaic_dialect_version_unsupported(
            25,
            24,
            "tpu",
            String::from("exceeds 0.0.55 Mosaic version 24"),
        ),
        LibTpuError::mosaic_dialect_version_unsupported(
            26,
            24,
            "mosaic_custom_call",
            String::from("custom_call version 26"),
        ),
        LibTpuError::relocatable_linker_fixup_failed(
            String::from("phase_module_a"),
            3,
            String::from("module_id_42"),
            String::from("duplicate HLO_MODULE_ID rewrite target"),
        ),
    ];

    for err in &cases {
        let env = err.to_silicon_error_envelope_proto();
        assert!(env.is_some());
        if let Some(env_pb) = env {
            assert_eq!(
                LibTpuError::from_silicon_error_envelope_proto(&env_pb),
                Some(err.clone())
            );
        }
        let st = err.to_status_proto();
        assert_eq!(LibTpuError::from_status_proto(&st), Err(err.clone()));
        let digest = err.to_megascale_error_digest_event_proto();
        assert_eq!(
            LibTpuError::from_megascale_error_digest_event_proto(&digest),
            Err(err.clone())
        );
    }

    assert!(
        super::v055_envelopes::to_v055_silicon_envelope(&LibTpuError::NullPointer {
            parameter: "x"
        })
        .is_none()
    );
    let unknown = crate::SiliconErrorEnvelopeProto {
        variant_tag: String::from("UnknownV055Tag"),
        ..crate::SiliconErrorEnvelopeProto::default()
    };
    assert!(super::v055_envelopes::from_v055_silicon_envelope(&unknown).is_none());

    // 0.0.55 MegaScaleRuntimeError::ErrorType::RETRYABLE_ERROR (`4`) projection from digest
    let retry_digest = crate::MegascaleErrorDigestEventProto {
        metadata: Some(crate::MegascaleErrorDigestEventMetadataProto {
            first_error_type: String::from("RETRYABLE_ERROR"),
        }),
        payload: Some(crate::MegascaleErrorDigestEventPayloadProto {
            potential_cause: String::from("transient_dcn_congestion"),
            formatted_digest: String::from("retryable DCN stall"),
            ..crate::MegascaleErrorDigestEventPayloadProto::default()
        }),
    };
    assert_eq!(
        LibTpuError::from_megascale_error_digest_event_proto(&retry_digest),
        Err(LibTpuError::MegascaleRuntimeFault {
            slice_id: 0,
            task_id: 0,
            error_type: 4,
            hang_error_type: 0,
            message: String::from("retryable DCN stall"),
        })
    );
}
