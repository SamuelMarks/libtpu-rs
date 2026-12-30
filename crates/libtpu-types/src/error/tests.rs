//! Unit tests verifying [`LibTpuError`], status codes, diagnostic payloads, and protobuf round-trips.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports)]
use super::*;
use std::error::Error;

/// Unit tests covering external wrappers, typed constructors, and core error variant projections.
///
mod codes_projections_tests;
/// Unit tests covering post-`v0.0.54` error variants, payloads, and `SiliconErrorEnvelopeProto` encoding.
///
mod post_v054_error_tests;
/// Unit tests covering strict hardware provenance, `dot_general` contract, and anti-emulation gate variants.
///
mod provenance_audit_error_tests;
/// Unit tests covering `libtpu==0.0.55` (`PJRT_Api` `v0.120`) strided gather, Mosaic version, and linker fixup variants.
///
mod v055_error_tests;
/// Unit tests covering SR-IOV VF `FirmwareQueue`, `ContinuationQueue`, and BAR2 `UHI` variants.
///
mod vf_continuation_error_tests;
/// Unit tests covering `WebGPU`, `WGSL`, and `WebAssembly` error variants and envelope payloads.
///
mod web_wgsl_error_tests;

/// Verifies status-code projections, `StatusProto` round-trips, payloads, and `Display`/`Debug` formatting.
///
/// # Arguments
///
/// * `variants` - Vector of `(LibTpuError, PjrtErrorCode)` test cases to validate.
pub(super) fn assert_variant_projections_and_roundtrips(
    variants: Vec<(LibTpuError, PjrtErrorCode)>,
) {
    for (err, expected_code) in variants {
        let cloned = err.clone();
        assert_eq!(cloned.to_string(), err.to_string());
        assert_eq!(cloned.error_code(), expected_code);
        assert_eq!(cloned.pjrt_code(), expected_code);
        assert_eq!(cloned.pjrt_error_code(), expected_code);
        assert_eq!(cloned.abseil_code(), expected_code);
        assert_eq!(cloned.abseil_status_code(), expected_code);
        assert_eq!(cloned.to_c_status_code(), expected_code.as_raw());
        assert_eq!(cloned.tensorflow_error_code(), expected_code.as_raw());
        let _ = cloned.megascale_error_type();
        assert_ne!(cloned.category(), "");
        assert_eq!(
            cloned.is_retriable(),
            matches!(
                expected_code,
                PjrtErrorCode::Unavailable | PjrtErrorCode::DeadlineExceeded
            )
        );
        assert_eq!(
            cloned.sdk_error_code(),
            LibtpuSdkErrorCode::from_pjrt_code(expected_code)
        );
        assert_eq!(
            cloned.sdk_code(),
            LibtpuSdkErrorCode::from_pjrt_code(expected_code)
        );
        let payloads = cloned.payloads();
        assert!(payloads.len() >= 2);
        assert_eq!(
            payloads.first().map(|p| p.key.as_str()),
            Some("type.googleapis.com/xla.TpuErrorPayload")
        );
        assert_eq!(
            payloads.get(1).map(|p| p.key.as_str()),
            Some("type.googleapis.com/xla.StatusCode")
        );
        let _ = cloned.is_predetermined_error();
        let _ = cloned.is_cancellation_placeholder_error();
        let cloned_payload = payloads.clone();
        assert_eq!(payloads, cloned_payload);
        assert_ne!(format!("{payloads:?}"), "");
        assert_ne!(cloned.to_string(), "");
        assert_ne!(format!("{cloned:?}"), "");
        let (grpc_code, grpc_msg) = cloned.clone().grpc_status_and_message();
        assert_eq!(grpc_code, expected_code.as_raw());
        assert_ne!(grpc_msg, "");
        assert!(cloned.source().is_none());
    }
}

/// Verifies bidirectional raw discriminant conversions for [`PjrtErrorCode`] and [`LibtpuSdkErrorCode`].
#[test]
#[allow(clippy::too_many_lines)]
fn test_pjrt_and_sdk_error_code_roundtrip() {
    let cases = [
        (0, PjrtErrorCode::Ok, "OK", LibtpuSdkErrorCode::Ok),
        (
            1,
            PjrtErrorCode::Cancelled,
            "CANCELLED",
            LibtpuSdkErrorCode::Internal,
        ),
        (
            2,
            PjrtErrorCode::Unknown,
            "UNKNOWN",
            LibtpuSdkErrorCode::Internal,
        ),
        (
            3,
            PjrtErrorCode::InvalidArgument,
            "INVALID_ARGUMENT",
            LibtpuSdkErrorCode::InvalidArgument,
        ),
        (
            4,
            PjrtErrorCode::DeadlineExceeded,
            "DEADLINE_EXCEEDED",
            LibtpuSdkErrorCode::Internal,
        ),
        (
            5,
            PjrtErrorCode::NotFound,
            "NOT_FOUND",
            LibtpuSdkErrorCode::NotFound,
        ),
        (
            6,
            PjrtErrorCode::AlreadyExists,
            "ALREADY_EXISTS",
            LibtpuSdkErrorCode::FailedPrecondition,
        ),
        (
            7,
            PjrtErrorCode::PermissionDenied,
            "PERMISSION_DENIED",
            LibtpuSdkErrorCode::Internal,
        ),
        (
            8,
            PjrtErrorCode::ResourceExhausted,
            "RESOURCE_EXHAUSTED",
            LibtpuSdkErrorCode::Internal,
        ),
        (
            9,
            PjrtErrorCode::FailedPrecondition,
            "FAILED_PRECONDITION",
            LibtpuSdkErrorCode::FailedPrecondition,
        ),
        (
            10,
            PjrtErrorCode::Aborted,
            "ABORTED",
            LibtpuSdkErrorCode::Internal,
        ),
        (
            11,
            PjrtErrorCode::OutOfRange,
            "OUT_OF_RANGE",
            LibtpuSdkErrorCode::InvalidArgument,
        ),
        (
            12,
            PjrtErrorCode::Unimplemented,
            "UNIMPLEMENTED",
            LibtpuSdkErrorCode::Internal,
        ),
        (
            13,
            PjrtErrorCode::Internal,
            "INTERNAL",
            LibtpuSdkErrorCode::Internal,
        ),
        (
            14,
            PjrtErrorCode::Unavailable,
            "UNAVAILABLE",
            LibtpuSdkErrorCode::Unavailable,
        ),
        (
            15,
            PjrtErrorCode::DataLoss,
            "DATA_LOSS",
            LibtpuSdkErrorCode::Internal,
        ),
        (
            16,
            PjrtErrorCode::Unauthenticated,
            "UNAUTHENTICATED",
            LibtpuSdkErrorCode::Internal,
        ),
    ];
    for (raw, expected, text, expected_sdk) in cases {
        let code = PjrtErrorCode::from_raw(raw);
        assert_eq!(code, expected);
        assert_eq!(code.as_raw(), raw);
        assert_eq!(code.to_string(), text);
        assert_ne!(format!("{code:?}"), "");
        let sdk = LibtpuSdkErrorCode::from_pjrt_code(code);
        assert_eq!(sdk, expected_sdk);
        assert_eq!(sdk.as_raw(), expected_sdk as i32);
        assert_ne!(sdk.to_string(), "");
        assert_ne!(format!("{sdk:?}"), "");
    }
    assert_eq!(PjrtErrorCode::from_raw(999), PjrtErrorCode::Unknown);
}
