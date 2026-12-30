//! Lossless `SiliconErrorEnvelopeProto` bidirectional wire conversions for SR-IOV VF
//! `FirmwareQueue`, `ContinuationQueue`, and `v4` BAR2 `UHI` [`LibTpuError`] variants.

use libtpu_types::error::LibTpuError;
use libtpu_types::types::TpuGeneration;

/// Maps wire generation labels back to static short generation strings.
///
/// # Arguments
///
/// * `raw` - Decoded generation string from `SiliconErrorEnvelopeProto.subsystem`.
fn intern_vf_generation_label(raw: &str) -> &'static str {
    TpuGeneration::from_name(raw).map_or("v6e", TpuGeneration::short_name)
}

/// Encodes a VF/UHI/Continuation [`LibTpuError`] variant into [`crate::SiliconErrorEnvelopeProto`].
///
/// # Arguments
///
/// * `err` - Candidate [`LibTpuError`] reference.
#[cold]
#[inline(never)]
#[must_use]
pub(super) fn to_vf_continuation_silicon_envelope(
    err: &LibTpuError,
) -> Option<crate::SiliconErrorEnvelopeProto> {
    let pjrt_code = err.error_code().as_raw();
    match err {
        LibTpuError::VfFirmwareQueueOpenError(d) => Some(crate::SiliconErrorEnvelopeProto {
            variant_tag: String::from("VfFirmwareQueueOpenError"),
            pjrt_code,
            device_or_chip_id: d.device_id,
            primary_addr: d.bar0_queue_base,
            secondary_addr: d.timeout_ms,
            expected_or_mask: u64::from(d.expected_status),
            observed_or_csr: u64::from(d.observed_status),
            subsystem: String::from(d.generation),
            reason: d.reason.clone(),
            ..crate::SiliconErrorEnvelopeProto::default()
        }),
        LibTpuError::VfFirmwareCommandFailed(d) => Some(crate::SiliconErrorEnvelopeProto {
            variant_tag: String::from("VfFirmwareCommandFailed"),
            pjrt_code,
            device_or_chip_id: d.device_id,
            region_or_port: u32::from(d.command_opcode),
            primary_addr: u64::from(d.command_tag),
            secondary_addr: (u64::from(d.queue_head) << 32) | u64::from(d.queue_tail),
            observed_or_csr: u64::from(d.firmware_status_code),
            reason: d.reason.clone(),
            ..crate::SiliconErrorEnvelopeProto::default()
        }),
        LibTpuError::ContinuationBootloaderLaunchError(d) => {
            Some(crate::SiliconErrorEnvelopeProto {
                variant_tag: String::from("ContinuationBootloaderLaunchError"),
                pjrt_code,
                device_or_chip_id: d.device_id,
                region_or_port: u32::from(d.core_index),
                observed_or_csr: d.observed_run_status,
                context_label: d.bootloader_toc_name.clone(),
                reason: d.reason.clone(),
                ..crate::SiliconErrorEnvelopeProto::default()
            })
        }
        LibTpuError::ContinuationQueueDispatchError(d) => Some(crate::SiliconErrorEnvelopeProto {
            variant_tag: String::from("ContinuationQueueDispatchError"),
            pjrt_code,
            device_or_chip_id: d.device_id,
            region_or_port: u32::from(d.core_index),
            primary_addr: d.program_fingerprint,
            secondary_addr: u64::from(d.sync_flag_id),
            expected_or_mask: d.expected_sync_count,
            observed_or_csr: d.observed_sync_count,
            reason: d.reason.clone(),
            ..crate::SiliconErrorEnvelopeProto::default()
        }),
        LibTpuError::UhiSynchronousDriverError(d) => Some(crate::SiliconErrorEnvelopeProto {
            variant_tag: String::from("UhiSynchronousDriverError"),
            pjrt_code,
            device_or_chip_id: d.device_id,
            primary_addr: d.uhi_offset,
            observed_or_csr: d.status_word,
            reason: d.reason.clone(),
            ..crate::SiliconErrorEnvelopeProto::default()
        }),
        _ => None,
    }
}

/// Reconstructs a VF/UHI/Continuation [`LibTpuError`] variant from [`crate::SiliconErrorEnvelopeProto`].
///
/// # Arguments
///
/// * `env` - Decoded [`crate::SiliconErrorEnvelopeProto`].
#[cold]
#[inline(never)]
#[must_use]
pub(super) fn from_vf_continuation_silicon_envelope(
    env: &crate::SiliconErrorEnvelopeProto,
) -> Option<LibTpuError> {
    match env.variant_tag.as_str() {
        "VfFirmwareQueueOpenError" => Some(LibTpuError::vf_firmware_queue_open_error(
            env.device_or_chip_id,
            intern_vf_generation_label(&env.subsystem),
            env.primary_addr,
            u32::try_from(env.observed_or_csr).unwrap_or(u32::MAX),
            u32::try_from(env.expected_or_mask).unwrap_or(u32::MAX),
            env.secondary_addr,
            env.reason.clone(),
        )),
        "VfFirmwareCommandFailed" => Some(LibTpuError::vf_firmware_command_failed(
            env.device_or_chip_id,
            u16::try_from(env.region_or_port).unwrap_or(u16::MAX),
            u32::try_from(env.primary_addr).unwrap_or(u32::MAX),
            u32::try_from(env.observed_or_csr).unwrap_or(u32::MAX),
            u32::try_from(env.secondary_addr >> 32).unwrap_or(u32::MAX),
            u32::try_from(env.secondary_addr & 0xFFFF_FFFF).unwrap_or(u32::MAX),
            env.reason.clone(),
        )),
        "ContinuationBootloaderLaunchError" => {
            Some(LibTpuError::continuation_bootloader_launch_error(
                env.device_or_chip_id,
                u8::try_from(env.region_or_port).unwrap_or(u8::MAX),
                env.context_label.clone(),
                env.observed_or_csr,
                env.reason.clone(),
            ))
        }
        "ContinuationQueueDispatchError" => Some(LibTpuError::continuation_queue_dispatch_error(
            env.device_or_chip_id,
            u8::try_from(env.region_or_port).unwrap_or(u8::MAX),
            env.primary_addr,
            u32::try_from(env.secondary_addr).unwrap_or(u32::MAX),
            env.expected_or_mask,
            env.observed_or_csr,
            env.reason.clone(),
        )),
        "UhiSynchronousDriverError" => Some(LibTpuError::uhi_synchronous_driver_error(
            env.device_or_chip_id,
            env.primary_addr,
            env.observed_or_csr,
            env.reason.clone(),
        )),
        _ => None,
    }
}
