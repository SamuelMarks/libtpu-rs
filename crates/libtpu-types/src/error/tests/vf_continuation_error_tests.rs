//! Unit tests covering SR-IOV VF `FirmwareQueue`, `ContinuationQueue`, and BAR2 `UHI`
//! [`LibTpuError`] variants, projections, payloads, and zero/non-zero wire branches.

use super::{LibTpuError, PjrtErrorCode, assert_variant_projections_and_roundtrips};

/// Verifies status-code projections, diagnostic payloads, and zero vs non-zero wire-envelope
/// branches across all 5 VF/UHI/Continuation [`LibTpuError`] variants.
#[test]
fn test_vf_continuation_error_variants_and_wire_branches() {
    let cases = vec![
        (
            LibTpuError::vf_firmware_queue_open_error(
                1,
                "v6e",
                0x4080,
                0x10,
                0x04,
                500,
                String::from("queue status stayed CLOSED"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::vf_firmware_queue_open_error(0, "", 0, 0, 0, 0, String::new()),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::vf_firmware_command_failed(
                2,
                4,
                77,
                0x0001_0005,
                11,
                12,
                String::from("DMA descriptor rejected"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::vf_firmware_command_failed(0, 0, 0, 0, 0, 0, String::new()),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::continuation_bootloader_launch_error(
                1,
                1,
                String::from("continuation_bootloader_program_tensorcore_ghostlite_default.binarypb"),
                0xDEAD,
                String::from("TC1 remained halted"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::continuation_bootloader_launch_error(0, 0, String::new(), 0, String::new()),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::continuation_queue_dispatch_error(
                3,
                1,
                0xCAFE_BABE_1234_5678,
                505,
                9,
                0x8000_0008,
                String::from("completion sync flag reported trap bit"),
            ),
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::continuation_queue_dispatch_error(0, 0, 0, 0, 0, 0, String::new()),
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::uhi_synchronous_driver_error(
                1,
                0x000A_0000,
                0x20,
                String::from("DirectWriteQueue fault bit set"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::uhi_synchronous_driver_error(0, 0, 0, String::new()),
            PjrtErrorCode::Unavailable,
        ),
    ];

    for (err, _) in &cases {
        assert!(err.encode_silicon_error_envelope_wire_bytes().is_some());
        assert_eq!(err.megascale_error_type(), 3);
    }
    assert_variant_projections_and_roundtrips(cases);

    let other = LibTpuError::NullPointer { parameter: "ptr" };
    let mut out = Vec::new();
    other.append_vf_continuation_payload(&mut out);
    assert_eq!(out.len(), 0);
    assert!(other.encode_vf_continuation_envelope_wire_bytes().is_none());
}
