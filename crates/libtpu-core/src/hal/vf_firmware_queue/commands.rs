//! Typed `128`-byte `CommandQueueEntry` encoders and `32`-byte `ResponseQueueEntry` decoders
//! for `asic_fw::deepsea::queue` (`v5e`, `v5p`, `v6e`, `v7x`).

use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{DeepseaFwCommandOpcode, DeepseaFwCoreType, FirmwareCommandTag};

/// Byte width of each slot in the VF `FirmwareQueue` Command Ring (`128` B).
pub const FW_COMMAND_ENTRY_BYTES: usize = 128;

/// Byte width of each slot in the VF `FirmwareQueue` Response Ring (`32` B).
pub const FW_RESPONSE_ENTRY_BYTES: usize = 32;

/// Non-zero 4 KiB-aligned IOMMU IOVA of the `256 × 128`-B Command Ring (`0x0001_0000`).
pub const FW_COMMAND_RING_IOVA: u64 = 0x0001_0000;

/// Non-zero 4 KiB-aligned IOMMU IOVA of the `256 × 32`-B Response Ring (`0x0001_8000`).
pub const FW_RESPONSE_RING_IOVA: u64 = 0x0001_8000;

/// Non-zero 4 KiB-aligned IOMMU IOVA of the `4,096`-B Head/Tail State Page (`0x0001_A000`).
pub const FW_STATE_PAGE_IOVA: u64 = 0x0001_A000;

/// State-page fault bit (`0x02`) inside `status_flags` (`offset + 8`).
pub const FW_STATE_PAGE_FAULT_BIT: u32 = 0x02;

/// Reads a little-endian `u16` from `slice` at `offset` (`0` if out of bounds).
///
/// # Arguments
///
/// * `slice` - Source byte slice.
/// * `offset` - Byte offset into `slice`.
#[must_use]
pub fn read_le_u16(slice: &[u8], offset: usize) -> u16 {
    slice
        .get(offset..offset.saturating_add(2))
        .and_then(|s| <[u8; 2]>::try_from(s).ok())
        .map_or(0, u16::from_le_bytes)
}

/// Reads a little-endian `u32` from `slice` at `offset` (`0` if out of bounds).
///
/// # Arguments
///
/// * `slice` - Source byte slice.
/// * `offset` - Byte offset into `slice`.
#[must_use]
pub fn read_le_u32(slice: &[u8], offset: usize) -> u32 {
    slice
        .get(offset..offset.saturating_add(4))
        .and_then(|s| <[u8; 4]>::try_from(s).ok())
        .map_or(0, u32::from_le_bytes)
}

/// Reads a little-endian `u64` from `slice` at `offset` (`0` if out of bounds).
///
/// # Arguments
///
/// * `slice` - Source byte slice.
/// * `offset` - Byte offset into `slice`.
#[must_use]
pub fn read_le_u64(slice: &[u8], offset: usize) -> u64 {
    slice
        .get(offset..offset.saturating_add(8))
        .and_then(|s| <[u8; 8]>::try_from(s).ok())
        .map_or(0, u64::from_le_bytes)
}

/// Writes a little-endian `u32` into `slice` at `offset` when in bounds.
///
/// # Arguments
///
/// * `slice` - Destination mutable byte slice.
/// * `offset` - Byte offset into `slice`.
/// * `val` - `32`-bit value to store.
pub fn write_le_u32(slice: &mut [u8], offset: usize, val: u32) {
    if let Some(dst) = slice.get_mut(offset..offset.saturating_add(4)) {
        dst.copy_from_slice(&val.to_le_bytes());
    }
}

/// Writes a little-endian `u64` into `slice` at `offset` when in bounds.
///
/// # Arguments
///
/// * `slice` - Destination mutable byte slice.
/// * `offset` - Byte offset into `slice`.
/// * `val` - `64`-bit value to store.
pub fn write_le_u64(slice: &mut [u8], offset: usize, val: u64) {
    if let Some(dst) = slice.get_mut(offset..offset.saturating_add(8)) {
        dst.copy_from_slice(&val.to_le_bytes());
    }
}

/// Exact `128`-byte `CommandQueueEntry` submitted to the VF `FirmwareQueue` Command Ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommandQueueEntry {
    /// Raw `128`-byte little-endian descriptor wire representation.
    pub raw: [u8; FW_COMMAND_ENTRY_BYTES],
}

impl CommandQueueEntry {
    /// Creates a zeroed `CommandQueueEntry` initialized with `opcode`.
    ///
    /// # Arguments
    ///
    /// * `opcode` - [`DeepseaFwCommandOpcode`] stored at byte offset `4..8`.
    #[must_use]
    pub fn new(opcode: DeepseaFwCommandOpcode) -> Self {
        let mut raw = [0_u8; FW_COMMAND_ENTRY_BYTES];
        write_le_u32(&mut raw, 4, u32::from(u16::from(opcode)));
        Self { raw }
    }

    /// Parses a `128`-byte slice into a [`CommandQueueEntry`].
    ///
    /// # Arguments
    ///
    /// * `bytes` - Source byte slice (`len == 128`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `bytes.len() != 128`.
    pub fn from_slice(bytes: &[u8]) -> LibTpuResult<Self> {
        let raw: [u8; FW_COMMAND_ENTRY_BYTES] =
            bytes.try_into().map_err(|_| LibTpuError::InvalidArgument {
                parameter: "bytes",
                reason: format!("CommandQueueEntry requires 128 bytes, got {}", bytes.len()),
            })?;
        Ok(Self { raw })
    }

    /// Sets the `32`-bit monotonic `command_id` tag at offset `0..4`.
    ///
    /// # Arguments
    ///
    /// * `tag` - Assigned [`FirmwareCommandTag`].
    pub fn set_command_tag(&mut self, tag: FirmwareCommandTag) {
        write_le_u32(&mut self.raw, 0, tag.0);
    }

    /// Reads the `32`-bit `command_id` tag from offset `0..4`.
    #[must_use]
    pub fn command_tag(&self) -> FirmwareCommandTag {
        FirmwareCommandTag(read_le_u32(&self.raw, 0))
    }

    /// Reads the raw `16`-bit `command_type` opcode from offset `4..8`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn raw_opcode(&self) -> u16 {
        read_le_u32(&self.raw, 4) as u16
    }

    /// Decodes the typed [`DeepseaFwCommandOpcode`] from offset `4..8`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidOpcode`] if the raw opcode is unknown.
    pub fn opcode(&self) -> LibTpuResult<DeepseaFwCommandOpcode> {
        let raw = self.raw_opcode();
        DeepseaFwCommandOpcode::try_from(raw).map_err(|_| LibTpuError::InvalidOpcode {
            raw_opcode: raw,
        })
    }

    /// Sets the indirect DMA buffer `(host_iova, byte_len)` fields at offsets `20..32`.
    ///
    /// # Arguments
    ///
    /// * `host_iova` - IOMMU-mapped host buffer IOVA (`offset 24..32`).
    /// * `byte_len` - Transfer length in bytes (`offset 20..24`).
    pub fn set_indirect_buffer(&mut self, host_iova: u64, byte_len: u32) {
        write_le_u32(&mut self.raw, 20, byte_len);
        write_le_u64(&mut self.raw, 24, host_iova);
    }

    /// Returns `(indirect_host_iova, indirect_byte_len)` from offsets `20..32`.
    #[must_use]
    pub fn indirect_buffer(&self) -> (u64, u32) {
        (read_le_u64(&self.raw, 24), read_le_u32(&self.raw, 20))
    }

    /// Reads `u64` inline payload word `qword_idx` (`0..12`, byte offset `32 + qword_idx * 8`).
    ///
    /// # Arguments
    ///
    /// * `qword_idx` - Inline payload qword index (`0..12`).
    #[must_use]
    pub fn payload_u64(&self, qword_idx: usize) -> u64 {
        read_le_u64(&self.raw, 32_usize.saturating_add(qword_idx.saturating_mul(8)))
    }

    /// Writes `u64` inline payload word `qword_idx` (`0..12`, byte offset `32 + qword_idx * 8`).
    ///
    /// # Arguments
    ///
    /// * `qword_idx` - Inline payload qword index (`0..12`).
    /// * `val` - `64`-bit value to encode.
    pub fn set_payload_u64(&mut self, qword_idx: usize, val: u64) {
        write_le_u64(
            &mut self.raw,
            32_usize.saturating_add(qword_idx.saturating_mul(8)),
            val,
        );
    }
}

/// Exact `32`-byte `ResponseQueueEntry` written by firmware into the VF Response Ring (`IOVA 0x8000`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResponseQueueEntry {
    /// Echoed `command_id` matching the originating [`CommandQueueEntry`].
    pub command_tag: FirmwareCommandTag,
    /// Firmware status domain (`0` = OK).
    pub status_domain: u16,
    /// Firmware status code (`0` = OK).
    pub status_code: u16,
    /// Monotonic on-chip firmware tick timestamp (`offset 8..16`).
    pub firmware_ticks: u64,
    /// Command-specific `16`-byte inline completion payload (`offset 16..32`).
    pub inline_data: [u8; 16],
}

impl ResponseQueueEntry {
    /// Encodes this [`ResponseQueueEntry`] into its `32`-byte wire layout.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; FW_RESPONSE_ENTRY_BYTES] {
        let mut out = [0_u8; FW_RESPONSE_ENTRY_BYTES];
        write_le_u32(&mut out, 0, self.command_tag.0);
        if let Some(dom) = out.get_mut(4..6) {
            dom.copy_from_slice(&self.status_domain.to_le_bytes());
        }
        if let Some(code) = out.get_mut(6..8) {
            code.copy_from_slice(&self.status_code.to_le_bytes());
        }
        write_le_u64(&mut out, 8, self.firmware_ticks);
        if let Some(inl) = out.get_mut(16..32) {
            inl.copy_from_slice(&self.inline_data);
        }
        out
    }

    /// Decodes a `32`-byte Response Ring slot into a [`ResponseQueueEntry`].
    ///
    /// # Arguments
    ///
    /// * `bytes` - Source `32`-byte response slot slice.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `bytes.len() != 32`.
    pub fn from_slice(bytes: &[u8]) -> LibTpuResult<Self> {
        if bytes.len() != FW_RESPONSE_ENTRY_BYTES {
            return Err(LibTpuError::InvalidArgument {
                parameter: "bytes",
                reason: format!("ResponseQueueEntry requires 32 bytes, got {}", bytes.len()),
            });
        }
        let mut inline_data = [0_u8; 16];
        if let Some(src) = bytes.get(16..32) {
            inline_data.copy_from_slice(src);
        }
        Ok(Self {
            command_tag: FirmwareCommandTag(read_le_u32(bytes, 0)),
            status_domain: read_le_u16(bytes, 4),
            status_code: read_le_u16(bytes, 6),
            firmware_ticks: read_le_u64(bytes, 8),
            inline_data,
        })
    }

    /// Returns `true` when firmware completed the command with `OK` status (`domain == 0 && code == 0`).
    #[must_use]
    pub const fn is_ok(&self) -> bool {
        self.status_domain == 0 && self.status_code == 0
    }

    /// Packs `(status_domain << 16) | status_code` into a single `32`-bit diagnostic word.
    #[must_use]
    pub const fn packed_status(&self) -> u32 {
        ((self.status_domain as u32) << 16) | (self.status_code as u32)
    }

    /// Reads the lower `64`-bit word (`inline_data[0..8]`) from the inline completion payload.
    #[must_use]
    pub fn inline_u64_lo(&self) -> u64 {
        read_le_u64(&self.inline_data, 0)
    }

    /// Reads the upper `64`-bit word (`inline_data[8..16]`) from the inline completion payload.
    #[must_use]
    pub fn inline_u64_hi(&self) -> u64 {
        read_le_u64(&self.inline_data, 8)
    }
}

/// Sub-queries supported by `FirmwareVfAttributesCommand` (`opcode = 19`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VfAttributesQueryKind {
    /// Query `[start_sync_flag, count]` host sync-flag range (`0x11`).
    HostSyncFlagRange = 0x11,
    /// Query physical total HBM byte capacity (`0x21`).
    TotalHbmSize = 0x21,
    /// Query VF-adjusted usable HBM byte capacity (`0x31`).
    AdjustedHbmSize = 0x31,
}

/// Discovered SR-IOV VF capability attributes returned by the `FirmwareQueue` handshake.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiscoveredVfAttributes {
    /// Slice configuration mode returned by `FirmwareSystemAttributeCommand` (`0x11`).
    pub slice_configuration_mode: u32,
    /// First VF-assigned host `SyncFlag` index.
    pub host_sync_flag_start: u32,
    /// Number of VF-assigned host `SyncFlag`s (`>= 32`).
    pub host_sync_flag_count: u32,
    /// Physical total HBM capacity in bytes.
    pub total_hbm_bytes: u64,
    /// Usable VF-adjusted HBM capacity in bytes.
    pub adjusted_hbm_bytes: u64,
    /// Firmware-reported global chip identifier (`GLOBAL_CHIP_ID`).
    pub global_chip_id: u32,
    /// Firmware-reported VF context health bitmask.
    pub context_status: u64,
    /// Active power/clock duty-cycle percentage (`100` after `SetThrottle(100)`).
    pub active_duty_cycle_percent: u32,
}

/// Sequencer run-control actions encoded into `FirmwareRunControlCommand` (`opcode = 3`).
///
/// Lifted from `FirmwareRunControlCommand::Create` (`0x13158490`), `AsyncCore::IssueRunCommand`
/// (`0x13151600`), and `AsyncCore::SetProgramCounter` (`0x13150360`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FwRunControlAction {
    /// Halt sequencer execution (`control_value = 1` -> `0x11`).
    Halt = 1,
    /// Start or resume sequencer execution (`control_value = 2` -> `0x21`).
    Run = 2,
    /// Execute `steps` VLIW bundles then halt (`control_value = 3` -> `0x31`, `qword1 = steps`).
    SingleStep = 3,
    /// Assert architectural core reset (`control_value = 4` -> `0x41`).
    Reset = 4,
    /// Set sequencer program counter (`control_value = 6` -> `0x61`, `qword1 = pc`).
    SetProgramCounter = 6,
}

/// Architectural state resources addressed by `FirmwareIndirectStateCommand` (`opcode = 5`).
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FwArchitecturalResource {
    /// Sequencer `PC` (`1`).
    ProgramCounter = 1,
    /// `PROGRAM_LOCATION` HBM base register (`2`).
    ProgramLocation = 2,
    /// On-core Instruction Memory (`IMEM`, `3`).
    Imem = 3,
    /// On-core Scalar Memory (`SMEM`, `4`).
    Smem = 4,
    /// Architectural `CoreState` latch (`5`).
    CoreState = 5,
}

/// Lifted `ConvertMemory` (`@ 0x0481dc08`) memory IDs for `DmaCommand` (`opcode = 4`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FwDmaMemoryKind {
    /// Physical on-package HBM (`1`).
    Hbm = 1,
    /// `TensorCore` Instruction Memory (`IMEM`, `3`).
    Imem = 3,
    /// `TensorCore` Scalar Memory (`SMEM`, `4`).
    Smem = 4,
    /// `TensorCore` Vector Memory (`VMEM`, `5`).
    Vmem = 5,
    /// IOMMU-pinned Host `PCIe` IOVA memory (`6`).
    HostMemory = 6,
    /// `SparseCore` Tile Instruction Memory (`TIMEM`, `7`).
    Timem = 7,
    /// `SparseCore` Scratchpad Memory (`SPMEM`, `8`).
    Spmem = 8,
}

impl FwDmaMemoryKind {
    /// Converts a raw `4`-bit `DmaCommand` memory nibble back to [`FwDmaMemoryKind`].
    ///
    /// # Arguments
    ///
    /// * `nibble` - Raw `4`-bit memory identifier (`1..=8`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `nibble` is not a valid `ConvertMemory` code.
    pub fn from_nibble(nibble: u8) -> LibTpuResult<Self> {
        match nibble {
            1 => Ok(Self::Hbm),
            3 => Ok(Self::Imem),
            4 => Ok(Self::Smem),
            5 => Ok(Self::Vmem),
            6 => Ok(Self::HostMemory),
            7 => Ok(Self::Timem),
            8 => Ok(Self::Spmem),
            _ => Err(LibTpuError::InvalidArgument {
                parameter: "memory_nibble",
                reason: format!("Unknown DmaCommand memory nibble {nibble}"),
            }),
        }
    }
}

/// DMA completion notification trigger (`qword0` bits `[53..54]`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FwDmaCompletionMode {
    /// Complete once source reads finish (`1`).
    SourceComplete = 1,
    /// Complete once destination writes and `SyncFlag` updates settle (`2`).
    DestinationComplete = 2,
}

/// `SyncFlag` counter increment granularity on `DmaCommand` (`qword0` bits `[57..58]`,
/// `DmaCommand::EncodeSyncFlagUpdateMode` @ `0x1316ea00`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FwDmaSyncUpdateMode {
    /// Increment `SyncFlag` by transferred 4-byte words/granules (`0 << 57`).
    CountWords = 0,
    /// Increment `SyncFlag` by `1` on descriptor completion (`1 << 57` = `0x0200_0000_0000_0000`).
    CountDones = 1,
}

/// Endpoint descriptor (source or destination) inside [`FwDmaDescriptorRequest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FwDmaEndpoint {
    /// Hardware `ConvertCore` ID (`1` = `TensorCore`, `2` = `SparseCore`, `4` = `Host/NonCore`).
    pub hw_core_type: u8,
    /// Zero-based core index (`0..4`).
    pub hw_core_index: u8,
    /// Target memory space ([`FwDmaMemoryKind`]).
    pub memory: FwDmaMemoryKind,
    /// Byte address (64-bit host IOVA or 40-bit on-chip byte address).
    pub byte_address: u64,
    /// Optional `(sync_flag_core, sync_flag_core_idx, sync_flag_word_offset)` updated by DMA.
    pub sync_flag: Option<(u8, u8, u16)>,
}

impl FwDmaEndpoint {
    /// Constructs a host IOMMU IOVA DMA endpoint (`hw_core_type = 4`, `HostMemory`).
    ///
    /// # Arguments
    ///
    /// * `iova` - IOMMU-mapped host virtual IOVA.
    #[must_use]
    pub const fn host_iova(iova: u64) -> Self {
        Self {
            hw_core_type: 4,
            hw_core_index: 0,
            memory: FwDmaMemoryKind::HostMemory,
            byte_address: iova,
            sync_flag: None,
        }
    }

    /// Constructs a physical on-package HBM DMA endpoint (`hw_core_type = 4`, `Hbm`).
    ///
    /// # Arguments
    ///
    /// * `hbm_byte_offset` - Physical HBM byte offset (`< 1 TiB`).
    #[must_use]
    pub const fn physical_hbm(hbm_byte_offset: u64) -> Self {
        Self {
            hw_core_type: 4,
            hw_core_index: 0,
            memory: FwDmaMemoryKind::Hbm,
            byte_address: hbm_byte_offset,
            sync_flag: None,
        }
    }

    /// Constructs an on-core (`SMEM`, `IMEM`, `VMEM`, `SPMEM`, `TIMEM`) DMA endpoint.
    ///
    /// # Arguments
    ///
    /// * `core` - Target [`DeepseaFwCoreType`].
    /// * `memory` - Target on-core [`FwDmaMemoryKind`].
    /// * `byte_offset` - Byte offset inside `memory`.
    #[must_use]
    pub const fn core_memory(
        core: DeepseaFwCoreType,
        memory: FwDmaMemoryKind,
        byte_offset: u64,
    ) -> Self {
        let (hw_core_type, hw_core_index) = core.to_hw_type_and_index();
        Self {
            hw_core_type,
            hw_core_index,
            memory,
            byte_address: byte_offset,
            sync_flag: None,
        }
    }

    /// Attaches a `SyncFlag` update (`ConvertSyncFlagCore`: `1=TC`, `2=SC`, `4=Host`) to this endpoint.
    ///
    /// # Arguments
    ///
    /// * `sflag_core` - `ConvertSyncFlagCore` target (`1`, `2`, or `4`).
    /// * `sflag_core_idx` - Core index (`0..4`).
    /// * `word_offset` - `16`-bit `SyncFlag` word offset.
    #[must_use]
    pub const fn with_sync_flag(
        mut self,
        sflag_core: u8,
        sflag_core_idx: u8,
        word_offset: u16,
    ) -> Self {
        self.sync_flag = Some((sflag_core, sflag_core_idx, word_offset));
        self
    }
}

/// Complete typed hardware DMA request encoded into `DmaCommand` (`opcode = 4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FwDmaDescriptorRequest {
    /// Source memory endpoint.
    pub source: FwDmaEndpoint,
    /// Destination memory endpoint.
    pub destination: FwDmaEndpoint,
    /// Transfer byte length (`1 .. (1 << 40)`).
    pub byte_len: u64,
    /// Completion trigger mode (`DestinationComplete` by default).
    pub completion: FwDmaCompletionMode,
    /// `SyncFlag` update granularity (`CountWords` or `CountDones`).
    pub sync_update_mode: FwDmaSyncUpdateMode,
}

/// Operations supported by `SyncFlagCommand` (`opcode = 6`, `SyncFlagCommand::Set*` @ `0x13160110..0x13160c30`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FwSyncFlagOp {
    /// Read current `32`-bit `SyncFlag` counter (`operation_value = 1`).
    Read = 1,
    /// Overwrite `SyncFlag` counter value (`operation_value = 2`).
    Write = 2,
    /// Read `SyncFlag` `done` bit (`operation_value = 3`).
    GetDone = 3,
    /// Update `SyncFlag` `done` bit (`operation_value = 4`).
    SetDone = 4,
    /// Read VF public access permission (`operation_value = 5`).
    GetPublicAccess = 5,
    /// Configure VF public access permission (`operation_value = 6`).
    SetPublicAccess = 6,
    /// Atomically add `value` to `SyncFlag` counter (`operation_value = 7`).
    Increment = 7,
}

/// Encodes a `Nop` ping command (`opcode = 1`).
#[must_use]
pub fn encode_nop_command() -> CommandQueueEntry {
    CommandQueueEntry::new(DeepseaFwCommandOpcode::Nop)
}

/// Encodes `FirmwareSystemAttributeCommand` (`opcode = 28`, `[0x11]` = `SliceConfigurationMode`).
#[must_use]
pub fn encode_system_attribute_slice_mode() -> CommandQueueEntry {
    let mut cmd = CommandQueueEntry::new(DeepseaFwCommandOpcode::SystemAttribute);
    cmd.set_payload_u64(0, 0x11);
    cmd
}

/// Encodes `FirmwareVfAttributesCommand` (`opcode = 19`) for `query`.
///
/// # Arguments
///
/// * `query` - Requested [`VfAttributesQueryKind`].
#[must_use]
pub fn encode_vf_attributes_command(query: VfAttributesQueryKind) -> CommandQueueEntry {
    let mut cmd = CommandQueueEntry::new(DeepseaFwCommandOpcode::VfAttributes);
    cmd.set_payload_u64(0, u64::from(query as u8));
    cmd
}

/// Encodes a `FirmwareGlobalChipIdCommand` (`opcode = 20`) read request (`0x11`).
#[must_use]
pub fn encode_global_chip_id_read() -> CommandQueueEntry {
    let mut cmd = CommandQueueEntry::new(DeepseaFwCommandOpcode::GlobalChipId);
    cmd.set_payload_u64(0, 0x11);
    cmd
}

/// Encodes a `FirmwareGlobalChipIdCommand` (`opcode = 20`) write request (`(chip_id << 8) | 0x21`).
///
/// # Arguments
///
/// * `chip_id` - Global chip identifier to program.
#[must_use]
pub fn encode_global_chip_id_write(chip_id: u32) -> CommandQueueEntry {
    let mut cmd = CommandQueueEntry::new(DeepseaFwCommandOpcode::GlobalChipId);
    cmd.set_payload_u64(0, (u64::from(chip_id) << 8) | 0x21);
    cmd
}

/// Encodes `FirmwareContextStatusCommand` (`opcode = 7`).
#[must_use]
pub fn encode_context_status_command() -> CommandQueueEntry {
    let mut cmd = CommandQueueEntry::new(DeepseaFwCommandOpcode::ContextStatus);
    cmd.set_payload_u64(0, 0x01);
    cmd
}

/// Encodes `FirmwareErrorControlCommand` (`opcode = 18`) setting the error reporting `mask`.
/// Encodes `FirmwareErrorControlCommand` (`opcode = 18`) setting the error reporting `mask`.
///
/// Matches `FirmwareErrorControlCommand::CreateMaskCommand` (`0x13171fb0`, `(mask << 8) | 0x11`).
///
/// # Arguments
///
/// * `mask` - Error reporting enable bitmask.
#[must_use]
pub fn encode_error_control_command(mask: u64) -> CommandQueueEntry {
    let mut cmd = CommandQueueEntry::new(DeepseaFwCommandOpcode::ErrorControl);
    cmd.set_payload_u64(0, (mask << 8) | 0x11);
    cmd.set_payload_u64(1, mask >> 56);
    cmd
}

/// Encodes `FirmwareGetThrottleCommand` (`opcode = 17`, `TensorCore0` query).
#[must_use]
pub fn encode_get_throttle_command() -> CommandQueueEntry {
    let mut cmd = CommandQueueEntry::new(DeepseaFwCommandOpcode::GetThrottle);
    cmd.set_payload_u64(0, 0x01_u64 | (1_u64 << 8));
    cmd
}

/// Encodes `FirmwareSetThrottleCommand` (`GetCommandType() == 17` @ `0x13165d10`, `Update` @ `0x13165970`)
/// targeting `duty_percent` (`1..=100`) across `TensorCore` (`1 << 1`) and `SparseCore` (`1 << 2`).
///
/// Both `FirmwareGetThrottleCommand` and `FirmwareSetThrottleCommand` share wire `command_type = 17`,
/// distinguished by the `0x11` update tag in `qword0`.
///
/// # Arguments
///
/// * `duty_percent` - Desired `TensorCore`/`MXU` power & clock duty cycle (`100` = unthrottled peak).
#[must_use]
pub fn encode_set_throttle_command(duty_percent: u32) -> CommandQueueEntry {
    let clamped = u64::from(duty_percent.clamp(1, 100));
    let core_type_mask: u64 = (1_u64 << 1) | (1_u64 << 2);
    let q0 = 0x0000_0001_0000_0011_u64 | (clamped << 8) | (core_type_mask << 48);
    let mut cmd = CommandQueueEntry::new(DeepseaFwCommandOpcode::GetThrottle);
    cmd.set_payload_u64(0, q0);
    cmd
}

/// Encodes `FirmwareRunControlCommand` (`opcode = 3`, `FirmwareRunControlCommand::Create` @ `0x13158490`):
/// `qword0 = 0x01 | ((action & 0xF) << 4) | (core_type << 8) | (core_idx << 16)`, `qword1 = steps_or_pc`.
///
/// # Arguments
///
/// * `core` - Target [`DeepseaFwCoreType`].
/// * `action` - [`FwRunControlAction`] (`Halt`, `Run`, `SingleStep`, `Reset`, `SetProgramCounter`).
/// * `_clear_error` - Reserved compatibility flag (cleared via `Reset`/`Halt` in `FirmwareRunControlCommand::Create`).
/// * `steps` - Single-step bundle count (`SingleStep`) or `32`-bit PC word (`SetProgramCounter`).
#[must_use]
pub fn encode_run_control_command(
    core: DeepseaFwCoreType,
    action: FwRunControlAction,
    _clear_error: bool,
    steps: u32,
) -> CommandQueueEntry {
    encode_run_control_command_u64(core, action, u64::from(steps))
}

/// Encodes `FirmwareRunControlCommand` (`opcode = 3`) with a full `64`-bit `arg` (`pc` or `step_count`).
///
/// # Arguments
///
/// * `core` - Target [`DeepseaFwCoreType`].
/// * `action` - [`FwRunControlAction`].
/// * `arg` - `64`-bit `pc` (`SetProgramCounter`) or `step_count` (`SingleStep`).
#[must_use]
pub fn encode_run_control_command_u64(
    core: DeepseaFwCoreType,
    action: FwRunControlAction,
    arg: u64,
) -> CommandQueueEntry {
    let (hw_type, hw_idx) = core.to_hw_type_and_index();
    let word0 = 0x01_u64
        | (u64::from(action as u8 & 0x0F) << 4)
        | (u64::from(hw_type) << 8)
        | (u64::from(hw_idx) << 16);
    let mut cmd = CommandQueueEntry::new(DeepseaFwCommandOpcode::RunControl);
    cmd.set_payload_u64(0, word0);
    cmd.set_payload_u64(1, arg);
    cmd
}

/// Encodes `FirmwareRunStatusCommand` (`opcode = 11`) for `core`.
///
/// # Arguments
///
/// * `core` - Target [`DeepseaFwCoreType`].
#[must_use]
pub fn encode_run_status_command(core: DeepseaFwCoreType) -> CommandQueueEntry {
    let (hw_type, hw_idx) = core.to_hw_type_and_index();
    let mut cmd = CommandQueueEntry::new(DeepseaFwCommandOpcode::RunStatus);
    cmd.set_payload_u64(
        0,
        0x01_u64 | (u64::from(hw_type) << 8) | (u64::from(hw_idx) << 16),
    );
    cmd
}

/// Encodes `FirmwareBreakpointCommand` (`opcode = 9`) using the lifted layout:
/// `0x01 | (cmd_val << 4) | (core_type << 8) | (core_idx << 16) | ((bp_idx & 0xf) << 26)`.
///
/// # Arguments
///
/// * `core` - Target [`DeepseaFwCoreType`].
/// * `bp_index` - Hardware breakpoint slot (`0..16`).
/// * `enable` - `true` to arm breakpoint at `target_pc`, `false` to clear.
/// * `target_pc` - Bundle PC address stored in payload qword `1`.
#[must_use]
pub fn encode_breakpoint_command(
    core: DeepseaFwCoreType,
    bp_index: u8,
    enable: bool,
    target_pc: u64,
) -> CommandQueueEntry {
    let (hw_type, hw_idx) = core.to_hw_type_and_index();
    let cmd_val = if enable { 1_u64 } else { 2_u64 };
    let word0 = 0x01_u64
        | (cmd_val << 4)
        | (u64::from(hw_type) << 8)
        | (u64::from(hw_idx) << 16)
        | (u64::from(bp_index & 0x0F) << 26);
    let mut cmd = CommandQueueEntry::new(DeepseaFwCommandOpcode::Breakpoint);
    cmd.set_payload_u64(0, word0);
    cmd.set_payload_u64(1, target_pc);
    cmd
}

/// Encodes `FirmwareIndirectStateCommand` (`opcode = 5`) reading or writing an architectural
/// resource via an IOMMU-mapped `DmaBuffer` (`host_iova`, `byte_len`).
///
/// # Arguments
///
/// * `core` - Target [`DeepseaFwCoreType`].
/// * `resource` - Target [`FwArchitecturalResource`].
/// * `is_write` - `true` to write from `host_iova` into core state, `false` to read into `host_iova`.
/// * `device_word_offset` - Starting 4-byte word offset within `resource`.
/// * `host_iova` - IOMMU-mapped staging buffer IOVA.
/// * `byte_len` - Transfer size in bytes (`>= 4`).
#[must_use]
pub fn encode_indirect_state_command(
    core: DeepseaFwCoreType,
    resource: FwArchitecturalResource,
    is_write: bool,
    device_word_offset: u64,
    host_iova: u64,
    byte_len: u32,
) -> CommandQueueEntry {
    let (hw_type, hw_idx) = core.to_hw_type_and_index();
    let mut cmd = CommandQueueEntry::new(DeepseaFwCommandOpcode::IndirectState);
    cmd.set_indirect_buffer(host_iova, byte_len);
    let hdr = 0x01_u64
        | (u64::from(u8::from(is_write)) << 4)
        | (u64::from(hw_type) << 8)
        | (u64::from(hw_idx) << 16)
        | (u64::from(resource as u16) << 32);
    cmd.set_payload_u64(0, hdr);
    cmd.set_payload_u64(1, device_word_offset);
    cmd
}

/// Encodes `SyncFlagCommand` (`opcode = 6`) using the exact lifted 2-qword wire format.
///
/// Matches `SyncFlagCommand::SpecifyTarget` (`0x1315fd70`), `SetOperation` (`0x131602e0`),
/// `SetDone` (`0x131605d0`), and `SetPublicAccess` (`0x13160780`).
///
/// # Arguments
///
/// * `sflag_core_id` - `ConvertSyncFlagCore` target (`1` = `TC`, `2` = `SC`, `3`/`4` = `Host`).
/// * `core_index` - Zero-based core ordinal (`0..4`).
/// * `word_offset` - `16`-bit `SyncFlag` word offset.
/// * `op` - [`FwSyncFlagOp`] operation code (`1..=7`).
/// * `value` - `32`-bit write or increment value.
/// * `done_bit` - `done` flag state (`SetDone`: `true -> 0x10`, `false -> 0x20`; `SetPublicAccess`: `0x40`).
#[must_use]
pub fn encode_sync_flag_command(
    sflag_core_id: u8,
    core_index: u8,
    word_offset: u16,
    op: FwSyncFlagOp,
    value: u32,
    done_bit: bool,
) -> CommandQueueEntry {
    let mut q0: u64 = 0x0007_FFC1_u64 | (u64::from(value) << 32);
    if op == FwSyncFlagOp::SetDone {
        q0 = (q0 & !0x30_u64) | if done_bit { 0x10_u64 } else { 0x20_u64 };
    } else if op == FwSyncFlagOp::SetPublicAccess {
        let pub_en = done_bit || value != 0;
        q0 = (q0 & !0x40_u64) | if pub_en { 0x40_u64 } else { 0_u64 };
    }
    let q1 = u64::from(word_offset)
        | (u64::from(op as u8) << 16)
        | (u64::from(sflag_core_id) << 24)
        | (u64::from(core_index & 0x0F) << 32);
    let mut cmd = CommandQueueEntry::new(DeepseaFwCommandOpcode::SyncFlag);
    cmd.set_payload_u64(0, q0);
    cmd.set_payload_u64(1, q1);
    cmd
}

/// Mask for `40`-bit byte lengths and `40`-bit low byte offsets inside `DmaCommand`.
const MASK_40_BIT: u64 = (1_u64 << 40) - 1;

/// Lifted `kDefaultDmaStrides` (`@ .rodata 0x046e5034`) for `DmaDescriptor` payload dwords `3..=14`.
///
/// Encoded by `DmaCommand::EncodeStrideLevel` (`0x1316e4c0`) as `src_stride[0..4] = [0x10, 1, 1, 1]`,
/// `dst_stride[0..4] = [0x10, 1, 1, 1]`, and `steps_per_stride[0..4] = [1, 1, 1, 0x10]`
/// (`16` x `32`-B AXI beats = `512`-B HBM burst).
pub const DEFAULT_DMA_STRIDE_DWORDS: [u32; 12] = [0x10, 1, 1, 1, 0x10, 1, 1, 1, 1, 1, 1, 0x10];

/// Encodes `DmaCommand` (`opcode = 4`) matching the exact `asic_sw::deepsea::dma::Descriptor`
/// bitfields and `.rodata` stride template lifted from `libtpu.so` (`0x1316d530`..`0x1316f060`).
///
/// # Arguments
///
/// * `req` - Validated [`FwDmaDescriptorRequest`].
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `req.byte_len == 0` or `req.byte_len > MASK_40_BIT`.
pub fn encode_dma_command(req: &FwDmaDescriptorRequest) -> LibTpuResult<CommandQueueEntry> {
    if req.byte_len == 0 || req.byte_len > MASK_40_BIT {
        return Err(LibTpuError::InvalidArgument {
            parameter: "byte_len",
            reason: format!(
                "DmaCommand byte_len ({}) must lie in 1..={MASK_40_BIT:#x}",
                req.byte_len
            ),
        });
    }
    let mut cmd = CommandQueueEntry::new(DeepseaFwCommandOpcode::Dma);
    let is_host_pcie_dma = req.source.memory == FwDmaMemoryKind::HostMemory
        || req.destination.memory == FwDmaMemoryKind::HostMemory;
    let host_pcie_flag = if is_host_pcie_dma {
        1_u64 << 12
    } else {
        0_u64
    };
    let is_smem_word_write =
        req.byte_len == 4 && req.destination.memory == FwDmaMemoryKind::Smem;

    let q0 = 1_u64
        | host_pcie_flag
        | ((req.byte_len & MASK_40_BIT) << 13)
        | (u64::from(req.completion as u8 & 0x3) << 53)
        | (u64::from(req.sync_update_mode as u8 & 0x3) << 57);
    cmd.set_payload_u64(0, q0);

    // Exact `.rodata` init (`0x3c2e5a0` + `0x3c36600`) followed by `EncodeStrideLevel` (`0x1316e4c0`)
    // over `kDefaultDmaStrides` (`0x046e5034`) for granule transfers (`WriteToMemoryViaDma` @ `0x11ae2818`,
    // `ReadFromMemoryViaDma` @ `0x11ae6532`, `OnChipTransfer` @ `0x11ae83b1`):
    // payload +0x08 (`dword 2`) = `host_iova >> 32` (for whichever endpoint is `HostMemory`),
    // payload +0x0C..+0x3B (`dwords 3..=14`, 12 dwords) = `DEFAULT_DMA_STRIDE_DWORDS` (or `[1; 12]` for 4-B SMEM word write),
    // payload +0x3C (`dword 15`) = `0`.
    let host_hi = if req.source.memory == FwDmaMemoryKind::HostMemory {
        req.source.byte_address >> 32
    } else if req.destination.memory == FwDmaMemoryKind::HostMemory {
        req.destination.byte_address >> 32
    } else {
        0
    };
    write_le_u32(&mut cmd.raw, 32 + 8, (host_hi & 0xFFFF_FFFF) as u32);
    let stride_dwords = if is_smem_word_write {
        [1_u32; 12]
    } else {
        DEFAULT_DMA_STRIDE_DWORDS
    };
    for (idx, &val) in stride_dwords.iter().enumerate() {
        write_le_u32(&mut cmd.raw, 32 + (3 + idx) * 4, val);
    }
    write_le_u32(&mut cmd.raw, 32 + 15 * 4, 0);

    let src_lo = if req.source.memory == FwDmaMemoryKind::HostMemory {
        req.source.byte_address & 0xFFFF_FFFF
    } else {
        req.source.byte_address & MASK_40_BIT
    };
    let dst_lo = if req.destination.memory == FwDmaMemoryKind::HostMemory {
        req.destination.byte_address & 0xFFFF_FFFF
    } else {
        req.destination.byte_address & MASK_40_BIT
    };

    // 4-byte SMEM write flag (`EncodeLength` @ `0x1316e454`: `q9 |= 1 << 56` when `byte_len == 4 && dst == Smem`)
    let smem_word_flag = if is_smem_word_write {
        1_u64 << 56
    } else {
        0_u64
    };

    let q8 = src_lo
        | (u64::from(req.source.hw_core_type & 0xF) << 44)
        | (u64::from(req.source.hw_core_index & 0xF) << 48)
        | (u64::from(req.source.memory as u8 & 0xF) << 52);
    let q9 = dst_lo | smem_word_flag | (u64::from(req.destination.hw_core_type & 0xF) << 60);

    let (dst_sf_core, dst_sf_idx, dst_sf_off) = req.destination.sync_flag.unwrap_or((0, 0, 0));
    let (src_sf_core, src_sf_idx, src_sf_off) = req.source.sync_flag.unwrap_or((0, 0, 0));

    let q10 = u64::from(req.destination.hw_core_index & 0xF)
        | (u64::from(req.destination.memory as u8 & 0xF) << 4)
        | (u64::from(dst_sf_off) << 8)
        | (u64::from(src_sf_off) << 40)
        | (u64::from(dst_sf_core & 0xF) << 56);
    let q11 = u64::from(src_sf_core & 0xF)
        | (u64::from(dst_sf_idx & 0xF) << 4)
        | (u64::from(src_sf_idx & 0xF) << 12);

    cmd.set_payload_u64(8, q8);
    cmd.set_payload_u64(9, q9);
    cmd.set_payload_u64(10, q10);
    cmd.set_payload_u64(11, q11);
    Ok(cmd)
}

/// Decodes a `DmaCommand` (`opcode = 4`) [`CommandQueueEntry`] back into [`FwDmaDescriptorRequest`].
///
/// # Arguments
///
/// * `cmd` - Candidate `128`-byte [`CommandQueueEntry`].
///
/// # Errors
///
/// Returns [`LibTpuError`] if `cmd.opcode() != DeepseaFwCommandOpcode::Dma` or any memory nibble is invalid.
#[allow(clippy::cast_possible_truncation)]
pub fn decode_dma_command(cmd: &CommandQueueEntry) -> LibTpuResult<FwDmaDescriptorRequest> {
    if cmd.opcode()? != DeepseaFwCommandOpcode::Dma {
        return Err(LibTpuError::InvalidArgument {
            parameter: "cmd",
            reason: String::from("Expected DeepseaFwCommandOpcode::Dma"),
        });
    }
    let q0 = cmd.payload_u64(0);
    let q1 = cmd.payload_u64(1);
    let q8 = cmd.payload_u64(8);
    let q9 = cmd.payload_u64(9);
    let q10 = cmd.payload_u64(10);
    let q11 = cmd.payload_u64(11);

    let byte_len = (q0 >> 13) & MASK_40_BIT;
    let completion = if ((q0 >> 53) & 0x3) == 1 {
        FwDmaCompletionMode::SourceComplete
    } else {
        FwDmaCompletionMode::DestinationComplete
    };
    let sync_update_mode = if ((q0 >> 57) & 0x3) != 0 {
        FwDmaSyncUpdateMode::CountDones
    } else {
        FwDmaSyncUpdateMode::CountWords
    };

    let src_mem = FwDmaMemoryKind::from_nibble(((q8 >> 52) & 0xF) as u8)?;
    let dst_mem = FwDmaMemoryKind::from_nibble(((q10 >> 4) & 0xF) as u8)?;

    let host_hi = (q1 & 0xFFFF_FFFF) << 32;
    let src_addr = if src_mem == FwDmaMemoryKind::HostMemory {
        (q8 & 0xFFFF_FFFF) | host_hi
    } else {
        q8 & MASK_40_BIT
    };
    let dst_addr = if dst_mem == FwDmaMemoryKind::HostMemory {
        (q9 & 0xFFFF_FFFF) | host_hi
    } else {
        q9 & MASK_40_BIT
    };

    let dst_sf_core = ((q10 >> 56) & 0xF) as u8;
    let dst_sf_off = ((q10 >> 8) & 0xFFFF) as u16;
    let dst_sf_idx = ((q11 >> 4) & 0xF) as u8;
    let dst_sflag = if dst_sf_core != 0 {
        Some((dst_sf_core, dst_sf_idx, dst_sf_off))
    } else {
        None
    };

    let src_sf_core = (q11 & 0xF) as u8;
    let src_sf_off = ((q10 >> 40) & 0xFFFF) as u16;
    let src_sf_idx = ((q11 >> 12) & 0xF) as u8;
    let src_sflag = if src_sf_core != 0 {
        Some((src_sf_core, src_sf_idx, src_sf_off))
    } else {
        None
    };

    Ok(FwDmaDescriptorRequest {
        source: FwDmaEndpoint {
            hw_core_type: ((q8 >> 44) & 0xF) as u8,
            hw_core_index: ((q8 >> 48) & 0xF) as u8,
            memory: src_mem,
            byte_address: src_addr,
            sync_flag: src_sflag,
        },
        destination: FwDmaEndpoint {
            hw_core_type: ((q9 >> 60) & 0xF) as u8,
            hw_core_index: (q10 & 0xF) as u8,
            memory: dst_mem,
            byte_address: dst_addr,
            sync_flag: dst_sflag,
        },
        byte_len,
        completion,
        sync_update_mode,
    })
}
