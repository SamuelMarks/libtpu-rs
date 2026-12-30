//! Unit tests verifying lossless `StatusProto`, `SiliconErrorEnvelopeProto`, and
//! `MegascaleErrorDigestEventProto` round-trips for VF/UHI/Continuation [`LibTpuError`] variants.

use libtpu_types::error::LibTpuError;

use super::LibTpuErrorStatusProtoExt as _;

/// Verifies bidirectional `StatusProto`, `SiliconErrorEnvelopeProto`, and
/// `MegascaleErrorDigestEventProto` round-trips across all 5 VF/UHI/Continuation variants.
#[test]
fn test_vf_continuation_status_and_silicon_envelope_roundtrips() {
    let cases = [
        LibTpuError::vf_firmware_queue_open_error(
            0,
            "v5e",
            0x10000,
            0x10,
            0x04,
            250,
            String::from("timeout waiting for OPEN (0x04)"),
        ),
        LibTpuError::vf_firmware_command_failed(
            1,
            19,
            3,
            0x0002_0001,
            3,
            4,
            String::from("VfAttributes query rejected"),
        ),
        LibTpuError::continuation_bootloader_launch_error(
            2,
            0,
            String::from("continuation_bootloader_program_tensorcore_viperfish_lite_default.binarypb"),
            0x0,
            String::from("RunControl start failed"),
        ),
        LibTpuError::continuation_queue_dispatch_error(
            3,
            1,
            0x0123_4567_89AB_CDEF,
            505,
            42,
            41,
            String::from("completion SyncFlag timeout"),
        ),
        LibTpuError::uhi_synchronous_driver_error(
            0,
            0x000C_0000,
            0x80,
            String::from("MagicQueue error status"),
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
        super::vf_continuation_envelopes::to_vf_continuation_silicon_envelope(
            &LibTpuError::NullPointer { parameter: "p" }
        )
        .is_none()
    );
    let unknown = crate::SiliconErrorEnvelopeProto {
        variant_tag: String::from("UnknownVfContinuationTag"),
        ..crate::SiliconErrorEnvelopeProto::default()
    };
    assert!(
        super::vf_continuation_envelopes::from_vf_continuation_silicon_envelope(&unknown).is_none()
    );
}
