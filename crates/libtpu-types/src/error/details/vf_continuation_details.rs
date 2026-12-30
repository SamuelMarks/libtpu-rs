//! Boxed diagnostic payloads for SR-IOV VF `FirmwareQueue`, `asic_fw::deepsea::queue`,
//! `ContinuationQueue` / `continuation_bootloader`, and `v4` (`Pufferfish`) BAR2 `UHI`
//! `SynchronousDriver` physical silicon execution.

use derive_more::{Display, Error};

/// Diagnostic payload for [`crate::error::LibTpuError::VfFirmwareQueueOpenError`]
/// keeping `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display(
    "VF FirmwareQueue open failed on device {device_id} ({generation}, bar0_base={bar0_queue_base:#x}, status={observed_status:#x}, expected={expected_status:#x}, timeout_ms={timeout_ms}): {reason}"
)]
pub struct VfFirmwareQueueOpenDetail {
    /// Logical device ordinal.
    pub device_id: u32,
    /// Short Cloud TPU generation name (`"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`).
    pub generation: &'static str,
    /// BAR0 `FirmwareQueue` base register offset (`0x10000` or `0x04080`).
    pub bar0_queue_base: u64,
    /// Last sampled `queue_status` CSR value.
    pub observed_status: u32,
    /// Target `queue_status` CSR mask (`0x04` = `OPEN`, `0x10` = `CLOSED`).
    pub expected_status: u32,
    /// Polling timeout window in milliseconds.
    pub timeout_ms: u64,
    /// Detailed queue transition or IOMMU ring mapping failure explanation.
    pub reason: String,
}

/// Diagnostic payload for [`crate::error::LibTpuError::VfFirmwareCommandFailed`]
/// keeping `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display(
    "VF FirmwareQueue command failed on device {device_id} (opcode={command_opcode}, tag={command_tag}, fw_status={firmware_status_code:#x}, head={queue_head}, tail={queue_tail}): {reason}"
)]
pub struct VfFirmwareCommandDetail {
    /// Logical device ordinal.
    pub device_id: u32,
    /// `asic_fw::deepsea::queue` `command_type` discriminant (`1..=28`).
    pub command_opcode: u16,
    /// Monotonic `32`-bit command sequence identifier (`command_id`).
    pub command_tag: u32,
    /// Packed `(status_domain << 16) | status_code` word from `ResponseQueueEntry`.
    pub firmware_status_code: u32,
    /// Command ring consumer head index reported by the state page.
    pub queue_head: u32,
    /// Command ring producer tail doorbell index.
    pub queue_tail: u32,
    /// Detailed firmware command rejection or completion timeout diagnostic.
    pub reason: String,
}

/// Diagnostic payload for [`crate::error::LibTpuError::ContinuationBootloaderLaunchError`]
/// keeping `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display(
    "Continuation bootloader launch failed on device {device_id} core {core_index} ('{bootloader_toc_name}', run_status={observed_run_status:#x}): {reason}"
)]
pub struct ContinuationBootloaderDetail {
    /// Logical device ordinal.
    pub device_id: u32,
    /// Zero-based core ordinal (`TC0 = 0`, `TC1 = 1`, `SC0..3 = 2..5`).
    pub core_index: u8,
    /// Embedded `filewrapper_toc` bootloader archive name.
    pub bootloader_toc_name: String,
    /// Observed hardware `RunStatus` word after start command.
    pub observed_run_status: u64,
    /// Detailed `ReservedSmem`, `IMEM` upload, or core start failure reason.
    pub reason: String,
}

/// Diagnostic payload for [`crate::error::LibTpuError::ContinuationQueueDispatchError`]
/// keeping `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display(
    "ContinuationQueue dispatch failed on device {device_id} core {core_index} (fp={program_fingerprint:#018x}, sync_flag={sync_flag_id}, expected={expected_sync_count}, observed={observed_sync_count}): {reason}"
)]
pub struct ContinuationQueueDispatchDetail {
    /// Logical device ordinal.
    pub device_id: u32,
    /// Zero-based core ordinal (`0` or `1` for `TensorCore`, `2..5` for `SparseCore`).
    pub core_index: u8,
    /// `64`-bit `HighwayHash64` / `Blake3` fingerprint of the dispatched program.
    pub program_fingerprint: u64,
    /// Completion `SyncFlag` word offset monitored for this launch.
    pub sync_flag_id: u32,
    /// Expected `RUN_ID_LOW` / completion `SyncFlag` counter value.
    pub expected_sync_count: u64,
    /// Observed completion `SyncFlag` counter or error word.
    pub observed_sync_count: u64,
    /// Detailed continuation ring, completion timeout, or `ReservedSmem` trap diagnostic.
    pub reason: String,
}

/// Diagnostic payload for [`crate::error::LibTpuError::UhiSynchronousDriverError`]
/// keeping `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display(
    "PXC BAR2 UHI driver error on device {device_id} at offset {uhi_offset:#x} (status={status_word:#x}): {reason}"
)]
pub struct UhiSynchronousDriverDetail {
    /// Logical device ordinal.
    pub device_id: u32,
    /// BAR2 `HostQueue` or `UhiSyncFlag` byte offset (`0x0008_0000..0x01BB_0000`).
    pub uhi_offset: u64,
    /// Observed BAR2 queue/interrupt status word.
    pub status_word: u64,
    /// Detailed `DirectWriteQueue`, `MagicQueue`, `UhiSyncFlag`, or core-start failure reason.
    pub reason: String,
}
