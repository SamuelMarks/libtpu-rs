//! Outlined `#[cold]` constructors, diagnostic payloads, and `SiliconErrorEnvelopeProto`
//! wire encoders for SR-IOV VF `FirmwareQueue`, `ContinuationQueue`, and BAR2 `UHI` variants.

use super::{
    ContinuationBootloaderDetail, ContinuationQueueDispatchDetail, ErrorPayload, LibTpuError,
    UhiSynchronousDriverDetail, VfFirmwareCommandDetail, VfFirmwareQueueOpenDetail,
};

impl LibTpuError {
    /// Constructs a [`LibTpuError::VfFirmwareQueueOpenError`] in an outlined cold frame.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical device ordinal.
    /// * `generation` - Short Cloud TPU generation name (`"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`).
    /// * `bar0_queue_base` - BAR0 `FirmwareQueue` base register offset (`0x10000` or `0x04080`).
    /// * `observed_status` - Last sampled `queue_status` CSR value.
    /// * `expected_status` - Target `queue_status` CSR value (`0x04` or `0x10`).
    /// * `timeout_ms` - Polling timeout window in milliseconds.
    /// * `reason` - Detailed queue open/close failure explanation.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn vf_firmware_queue_open_error(
        device_id: u32,
        generation: &'static str,
        bar0_queue_base: u64,
        observed_status: u32,
        expected_status: u32,
        timeout_ms: u64,
        reason: String,
    ) -> Self {
        Self::VfFirmwareQueueOpenError(Box::new(VfFirmwareQueueOpenDetail {
            device_id,
            generation,
            bar0_queue_base,
            observed_status,
            expected_status,
            timeout_ms,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::VfFirmwareCommandFailed`] in an outlined cold frame.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical device ordinal.
    /// * `command_opcode` - `asic_fw::deepsea::queue` `command_type` discriminant.
    /// * `command_tag` - Monotonic `32`-bit `command_id`.
    /// * `firmware_status_code` - Packed `(status_domain << 16) | status_code` response word.
    /// * `queue_head` - Command ring head index from state page.
    /// * `queue_tail` - Command ring tail doorbell index.
    /// * `reason` - Detailed firmware rejection or timeout diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn vf_firmware_command_failed(
        device_id: u32,
        command_opcode: u16,
        command_tag: u32,
        firmware_status_code: u32,
        queue_head: u32,
        queue_tail: u32,
        reason: String,
    ) -> Self {
        Self::VfFirmwareCommandFailed(Box::new(VfFirmwareCommandDetail {
            device_id,
            command_opcode,
            command_tag,
            firmware_status_code,
            queue_head,
            queue_tail,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::ContinuationBootloaderLaunchError`] in an outlined cold frame.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical device ordinal.
    /// * `core_index` - Zero-based physical core ordinal.
    /// * `bootloader_toc_name` - Embedded `filewrapper_toc` bootloader archive name.
    /// * `observed_run_status` - Observed hardware `RunStatus` word.
    /// * `reason` - Detailed bootloader staging or core start failure reason.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn continuation_bootloader_launch_error(
        device_id: u32,
        core_index: u8,
        bootloader_toc_name: String,
        observed_run_status: u64,
        reason: String,
    ) -> Self {
        Self::ContinuationBootloaderLaunchError(Box::new(ContinuationBootloaderDetail {
            device_id,
            core_index,
            bootloader_toc_name,
            observed_run_status,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::ContinuationQueueDispatchError`] in an outlined cold frame.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical device ordinal.
    /// * `core_index` - Zero-based physical core ordinal.
    /// * `program_fingerprint` - `64`-bit fingerprint of the dispatched program.
    /// * `sync_flag_id` - Completion `SyncFlag` word offset.
    /// * `expected_sync_count` - Expected completion counter value.
    /// * `observed_sync_count` - Observed completion counter or trap word.
    /// * `reason` - Detailed continuation enqueue or completion diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn continuation_queue_dispatch_error(
        device_id: u32,
        core_index: u8,
        program_fingerprint: u64,
        sync_flag_id: u32,
        expected_sync_count: u64,
        observed_sync_count: u64,
        reason: String,
    ) -> Self {
        Self::ContinuationQueueDispatchError(Box::new(ContinuationQueueDispatchDetail {
            device_id,
            core_index,
            program_fingerprint,
            sync_flag_id,
            expected_sync_count,
            observed_sync_count,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::UhiSynchronousDriverError`] in an outlined cold frame.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical device ordinal.
    /// * `uhi_offset` - BAR2 `HostQueue` or `UhiSyncFlag` byte offset.
    /// * `status_word` - Observed BAR2 status word.
    /// * `reason` - Detailed BAR2 `UHI` failure explanation.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn uhi_synchronous_driver_error(
        device_id: u32,
        uhi_offset: u64,
        status_word: u64,
        reason: String,
    ) -> Self {
        Self::UhiSynchronousDriverError(Box::new(UhiSynchronousDriverDetail {
            device_id,
            uhi_offset,
            status_word,
            reason,
        }))
    }

    /// Appends structured `PJRT_Error_ForEachPayload` entries for VF/UHI/Continuation variants.
    ///
    /// # Arguments
    ///
    /// * `out` - Destination [`ErrorPayload`] vector.
    #[cold]
    #[inline(never)]
    pub(super) fn append_vf_continuation_payload(&self, out: &mut Vec<ErrorPayload>) {
        let (key, body) = match self {
            Self::VfFirmwareQueueOpenError(d) => (
                "type.googleapis.com/libtpu.ext.deepsea.VfFirmwareQueueTelemetryProto",
                format!(
                    "device={},gen={},base={:#x},status={:#x},expected={:#x},timeout_ms={},reason={}",
                    d.device_id,
                    d.generation,
                    d.bar0_queue_base,
                    d.observed_status,
                    d.expected_status,
                    d.timeout_ms,
                    d.reason
                ),
            ),
            Self::VfFirmwareCommandFailed(d) => (
                "type.googleapis.com/libtpu.ext.deepsea.VfFirmwareQueueTelemetryProto",
                format!(
                    "device={},opcode={},tag={},fw_status={:#x},head={},tail={},reason={}",
                    d.device_id,
                    d.command_opcode,
                    d.command_tag,
                    d.firmware_status_code,
                    d.queue_head,
                    d.queue_tail,
                    d.reason
                ),
            ),
            Self::ContinuationBootloaderLaunchError(d) => (
                "type.googleapis.com/libtpu.ext.deepsea.ContinuationQueueSessionProto",
                format!(
                    "device={},core={},toc={},run_status={:#x},reason={}",
                    d.device_id,
                    d.core_index,
                    d.bootloader_toc_name,
                    d.observed_run_status,
                    d.reason
                ),
            ),
            Self::ContinuationQueueDispatchError(d) => (
                "type.googleapis.com/libtpu.ext.deepsea.ContinuationQueueSessionProto",
                format!(
                    "device={},core={},fp={:#018x},sflag={},expected={},observed={},reason={}",
                    d.device_id,
                    d.core_index,
                    d.program_fingerprint,
                    d.sync_flag_id,
                    d.expected_sync_count,
                    d.observed_sync_count,
                    d.reason
                ),
            ),
            Self::UhiSynchronousDriverError(d) => (
                "type.googleapis.com/xla.TpuHardwareFaultPayload",
                format!(
                    "device={},uhi_offset={:#x},status={:#x},reason={}",
                    d.device_id, d.uhi_offset, d.status_word, d.reason
                ),
            ),
            _ => return,
        };
        out.push(ErrorPayload::new(String::from(key), body.into_bytes()));
    }

    /// Encodes VF/UHI/Continuation [`LibTpuError`] variants into `SiliconErrorEnvelopeProto` wire bytes.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub(super) fn encode_vf_continuation_envelope_wire_bytes(&self) -> Option<Vec<u8>> {
        let pjrt_code = self.error_code().as_raw();
        let variant_tag: &str;
        let device_or_chip_id: u32;
        let mut region_or_port: u32 = 0;
        let mut primary_addr: u64 = 0;
        let mut secondary_addr: u64 = 0;
        let mut expected_or_mask: u64 = 0;
        let observed_or_csr: u64;
        let mut subsystem = String::new();
        let mut context_label = String::new();
        let reason: &str;

        match self {
            Self::VfFirmwareQueueOpenError(d) => {
                variant_tag = "VfFirmwareQueueOpenError";
                device_or_chip_id = d.device_id;
                primary_addr = d.bar0_queue_base;
                secondary_addr = d.timeout_ms;
                expected_or_mask = u64::from(d.expected_status);
                observed_or_csr = u64::from(d.observed_status);
                subsystem = String::from(d.generation);
                reason = &d.reason;
            }
            Self::VfFirmwareCommandFailed(d) => {
                variant_tag = "VfFirmwareCommandFailed";
                device_or_chip_id = d.device_id;
                region_or_port = u32::from(d.command_opcode);
                primary_addr = u64::from(d.command_tag);
                secondary_addr = (u64::from(d.queue_head) << 32) | u64::from(d.queue_tail);
                observed_or_csr = u64::from(d.firmware_status_code);
                reason = &d.reason;
            }
            Self::ContinuationBootloaderLaunchError(d) => {
                variant_tag = "ContinuationBootloaderLaunchError";
                device_or_chip_id = d.device_id;
                region_or_port = u32::from(d.core_index);
                observed_or_csr = d.observed_run_status;
                context_label.clone_from(&d.bootloader_toc_name);
                reason = &d.reason;
            }
            Self::ContinuationQueueDispatchError(d) => {
                variant_tag = "ContinuationQueueDispatchError";
                device_or_chip_id = d.device_id;
                region_or_port = u32::from(d.core_index);
                primary_addr = d.program_fingerprint;
                secondary_addr = u64::from(d.sync_flag_id);
                expected_or_mask = d.expected_sync_count;
                observed_or_csr = d.observed_sync_count;
                reason = &d.reason;
            }
            Self::UhiSynchronousDriverError(d) => {
                variant_tag = "UhiSynchronousDriverError";
                device_or_chip_id = d.device_id;
                primary_addr = d.uhi_offset;
                observed_or_csr = d.status_word;
                reason = &d.reason;
            }
            _ => return None,
        }

        let mut buf = Vec::with_capacity(128);
        prost::encoding::string::encode(1, &String::from(variant_tag), &mut buf);
        prost::encoding::int32::encode(2, &pjrt_code, &mut buf);
        if device_or_chip_id != 0 {
            prost::encoding::uint32::encode(3, &device_or_chip_id, &mut buf);
        }
        if region_or_port != 0 {
            prost::encoding::uint32::encode(5, &region_or_port, &mut buf);
        }
        if primary_addr != 0 {
            prost::encoding::uint64::encode(6, &primary_addr, &mut buf);
        }
        if secondary_addr != 0 {
            prost::encoding::uint64::encode(7, &secondary_addr, &mut buf);
        }
        if expected_or_mask != 0 {
            prost::encoding::uint64::encode(8, &expected_or_mask, &mut buf);
        }
        if observed_or_csr != 0 {
            prost::encoding::uint64::encode(9, &observed_or_csr, &mut buf);
        }
        if !subsystem.is_empty() {
            prost::encoding::string::encode(10, &subsystem, &mut buf);
        }
        if !context_label.is_empty() {
            prost::encoding::string::encode(11, &context_label, &mut buf);
        }
        if !reason.is_empty() {
            prost::encoding::string::encode(13, &String::from(reason), &mut buf);
        }
        Some(buf)
    }
}
