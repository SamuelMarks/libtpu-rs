//! Strongly-typed SR-IOV VF `FirmwareQueue`, `asic_fw::deepsea::queue`, `ContinuationQueue`,
//! `ReservedSmem`, and systolic `MXU` macro-tiling domain primitives.

use bitflags::bitflags;
use derive_more::{Display, From, Into};
use num_enum::{IntoPrimitive, TryFromPrimitive};

use crate::error::{LibTpuError, LibTpuResult};
use crate::types::TpuGeneration;

/// Strongly-typed BAR0 base offset for SR-IOV VF `FirmwareQueue` (`VfFirmwareQueueBaseOffset`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0:#010x}")]
pub struct VfFirmwareQueueBaseOffset(pub u64);

impl VfFirmwareQueueBaseOffset {
    /// `BAR0 + 0x10000` (`65,536`) on `v5e` (`vlc`) and `v5p` (`vfc`).
    pub const VLC_VFC_BASE: Self = Self(0x0001_0000);
    /// `BAR0 + 0x04080` (`16,512`) on `v6e` (`glc` Trillium) and `v7x` (`gfc` Ironwood).
    pub const GLC_GFC_BASE: Self = Self(0x0000_4080);

    /// Resolves the SR-IOV VF `FirmwareQueue` BAR0 base offset for `generation`, or `None` on PF/UHI generations (`V2..=V4Lite`).
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub const fn for_generation(generation: TpuGeneration) -> Option<Self> {
        match generation {
            TpuGeneration::V5e | TpuGeneration::V5p => Some(Self::VLC_VFC_BASE),
            TpuGeneration::V6e | TpuGeneration::V7x => Some(Self::GLC_GFC_BASE),
            TpuGeneration::V2
            | TpuGeneration::V3
            | TpuGeneration::V4
            | TpuGeneration::V4Lite => None,
        }
    }
}

/// Strongly-typed BAR0 byte offset for an SR-IOV VF `SyncFlag` interrupt or doorbell node (`VfSyncFlagDoorbellOffset`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0:#010x}")]
pub struct VfSyncFlagDoorbellOffset(pub u64);

impl VfSyncFlagDoorbellOffset {
    /// Computes the `v5e`/`v5p` (`vlc`/`vfc`) user-space VF doorbell CSR (`0x11F08 + index * 0x10`) for `index < 4`.
    ///
    /// # Arguments
    ///
    /// * `index` - Doorbell slot index (`0..4`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `index >= 4`.
    pub fn vxc_doorbell(index: u32) -> LibTpuResult<Self> {
        if index >= 4 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "index",
                reason: format!("VXC VF doorbell index {index} exceeds 0..4 range"),
            });
        }
        Ok(Self(0x0001_1F08 + u64::from(index) * 0x10))
    }

    /// Computes the `VfSyncFlag` interrupt control base offset for `(generation, item_index)` (`0..32`).
    ///
    /// # Arguments
    ///
    /// * `generation` - Target VF [`TpuGeneration`] (`V5e..=V7x`).
    /// * `item_index` - Zero-based `VfSyncFlag` interrupt slot (`0..32`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `generation` is not VF-based or `item_index >= 32`.
    pub fn sync_flag_irq_base(generation: TpuGeneration, item_index: u32) -> LibTpuResult<Self> {
        if item_index >= 32 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "item_index",
                reason: format!("VF SyncFlag interrupt index {item_index} exceeds 0..32"),
            });
        }
        match generation {
            TpuGeneration::V5e | TpuGeneration::V5p => {
                Ok(Self(0x0001_0110 + u64::from(item_index) * 0x10))
            }
            TpuGeneration::V6e | TpuGeneration::V7x => {
                Ok(Self(0x0000_4318 + u64::from(item_index) * 0x0C))
            }
            TpuGeneration::V2
            | TpuGeneration::V3
            | TpuGeneration::V4
            | TpuGeneration::V4Lite => Err(LibTpuError::InvalidArgument {
                parameter: "generation",
                reason: format!("{generation} uses Gasket/UHI rather than VF FirmwareQueue"),
            }),
        }
    }
}

/// Checked power-of-two capacity (`1..=1024`, default `256`) of a VF `FirmwareQueue` (`FirmwareQueueCapacity`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, Into)]
#[display("{_0}")]
pub struct FirmwareQueueCapacity(pub u32);

impl FirmwareQueueCapacity {
    /// Canonical `256`-slot ring depth programmed by `FirmwareQueue::Open(256)` in `libtpu.so`.
    pub const DEFAULT: Self = Self(256);
    /// Maximum hardware-supported `FirmwareQueue` ring capacity (`1024` entries).
    pub const MAX: Self = Self(1024);

    /// Validates that `capacity` is a non-zero power of two in `1..=1024`.
    ///
    /// # Arguments
    ///
    /// * `capacity` - Requested ring slot count.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `capacity == 0`, `capacity > 1024`, or `!capacity.is_power_of_two()`.
    pub fn new(capacity: u32) -> LibTpuResult<Self> {
        if capacity == 0 || capacity > Self::MAX.0 || !capacity.is_power_of_two() {
            return Err(LibTpuError::InvalidArgument {
                parameter: "capacity",
                reason: format!(
                    "FirmwareQueueCapacity must be a power of two in 1..=1024, got {capacity}"
                ),
            });
        }
        Ok(Self(capacity))
    }

    /// Returns the bitmask (`capacity - 1`) used for circular slot wrapping.
    #[must_use]
    pub const fn wrap_mask(self) -> u32 {
        self.0.saturating_sub(1)
    }

    /// Wraps an unbounded monotonic head/tail counter into a [`FirmwareCommandSlotIndex`].
    ///
    /// # Arguments
    ///
    /// * `counter` - Monotonic producer/consumer ring counter.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn slot_for_counter(self, counter: u32) -> FirmwareCommandSlotIndex {
        FirmwareCommandSlotIndex((counter & self.wrap_mask()) as u16)
    }
}

impl Default for FirmwareQueueCapacity {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Zero-based ring slot index (`0..capacity`) inside a VF `FirmwareQueue` (`FirmwareCommandSlotIndex`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("fw_slot_{_0}")]
pub struct FirmwareCommandSlotIndex(pub u16);

/// Monotonic `32`-bit command sequence identifier (`CommandQueueEntry.command_id`) (`FirmwareCommandTag`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("fw_tag_{_0}")]
pub struct FirmwareCommandTag(pub u32);

/// Hardware `queue_control` (`+0x00`) state-transition command mode (`FirmwareQueueControlMode`).
#[repr(u32)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, IntoPrimitive, TryFromPrimitive,
)]
pub enum FirmwareQueueControlMode {
    /// Disable/close the VF `FirmwareQueue` (`0`), clearing bit `0` (`OPEN` = `0x01`) in `queue_status`.
    #[display("CLOSE")]
    Close = 0,
    /// Enable/open the VF `FirmwareQueue` (`1`), setting bit `0` (`OPEN` = `0x01`) in `queue_status`.
    #[display("OPEN")]
    Open = 1,
    /// Reset the VF `FirmwareQueue` state machine (`2`).
    #[display("RESET")]
    Reset = 2,
}

bitflags! {
    /// Hardware `queue_status` (`+0x04`) bitmask flags on SR-IOV VF `FirmwareQueue` (`FirmwareQueueStateFlags`),
    /// lifted from `FirmwareQueue::Open` (`0x1311aa07`) and `ChangeQueueStatusWithTimeout` (`0x1311b040`).
    #[repr(transparent)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct FirmwareQueueStateFlags: u32 {
        /// Queue is enabled/open and accepting `CommandQueueEntry` doorbells (`bit 0` = `0x01`).
        const OPEN = 0x01;
        /// Queue command consumer idle/ready indicator (`bit 2` = `0x04`).
        const IDLE = 0x04;
        /// Legacy closed/disabled sentinel (`0x00` when `OPEN` bit `0x01` is clear).
        const CLOSED = 0x00;
        /// Hardware or firmware reported a fatal queue error (`0x20`).
        const ERROR = 0x20;
    }
}

/// Lifted `asic_fw::deepsea::queue` `CommandQueueEntry.command_type` opcodes (`DeepseaFwCommandOpcode`).
#[repr(u16)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, IntoPrimitive, TryFromPrimitive,
)]
pub enum DeepseaFwCommandOpcode {
    /// No-operation ping command (`1`).
    #[display("NOP")]
    Nop = 1,
    /// Core run/halt/reset/single-step control (`FirmwareRunControlCommand`, `3`).
    #[display("RUN_CONTROL")]
    RunControl = 3,
    /// Hardware HDE/HIB DMA transfer (`DmaCommand` `Descriptor` / `DescriptorV2`, `4`).
    #[display("DMA")]
    Dma = 4,
    /// Architectural state indirect read/write (`FirmwareIndirectStateCommand`, `5`).
    #[display("INDIRECT_STATE")]
    IndirectState = 5,
    /// Host/core `SyncFlag` read/write/increment/done (`SyncFlagCommand`, `6`).
    #[display("SYNC_FLAG")]
    SyncFlag = 6,
    /// VF context status query (`FirmwareContextStatusCommand`, `7`).
    #[display("CONTEXT_STATUS")]
    ContextStatus = 7,
    /// Hardware breakpoint control (`FirmwareBreakpointCommand`, `9`).
    #[display("BREAKPOINT")]
    Breakpoint = 9,
    /// Core execution status inspection (`FirmwareRunStatusCommand`, `11`).
    #[display("RUN_STATUS")]
    RunStatus = 11,
    /// Post-trap hardware coredump capture (`14`).
    #[display("CORE_DUMP")]
    CoreDump = 14,
    /// Power/clock domain management (`16`).
    #[display("POWER_MANAGEMENT")]
    PowerManagement = 16,
    /// Thermal/power throttle query (`FirmwareGetThrottleCommand`, `17`).
    #[display("GET_THROTTLE")]
    GetThrottle = 17,
    /// Error interrupt & reporting mask control (`FirmwareErrorControlCommand`, `18`).
    #[display("ERROR_CONTROL")]
    ErrorControl = 18,
    /// Assigned VF `HostSyncFlag` range & HBM size query (`FirmwareVfAttributesCommand`, `19`).
    #[display("VF_ATTRIBUTES")]
    VfAttributes = 19,
    /// Global chip ID & 3D ICI coordinate read/write (`FirmwareGlobalChipIdCommand`, `20`).
    #[display("GLOBAL_CHIP_ID")]
    GlobalChipId = 20,
    /// Thermal/power duty-cycle target write (`FirmwareSetThrottleCommand`, `21`).
    #[display("SET_THROTTLE")]
    SetThrottle = 21,
    /// System slice configuration query (`FirmwareSystemAttributeCommand`, `28`).
    #[display("SYSTEM_ATTRIBUTE")]
    SystemAttribute = 28,
}

/// Addressable sequencer core targets in `asic_fw::deepsea::queue` commands (`DeepseaFwCoreType`).
#[repr(u8)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, IntoPrimitive, TryFromPrimitive,
)]
pub enum DeepseaFwCoreType {
    /// Primary `TensorCore` (`TC0`, `core_type = 1, core_idx = 0`).
    #[display("TC0")]
    TensorCore0 = 0,
    /// Secondary Megacore `TensorCore` (`TC1`, `core_type = 1, core_idx = 1`).
    #[display("TC1")]
    TensorCore1 = 1,
    /// `SparseCore` subcore 0 (`SC0`, `core_type = 2, core_idx = 0`).
    #[display("SC0")]
    SparseCore0 = 2,
    /// `SparseCore` subcore 1 (`SC1`, `core_type = 2, core_idx = 1`).
    #[display("SC1")]
    SparseCore1 = 3,
    /// `SparseCore` subcore 2 (`SC2`, `core_type = 2, core_idx = 2`).
    #[display("SC2")]
    SparseCore2 = 4,
    /// `SparseCore` subcore 3 (`SC3`, `core_type = 2, core_idx = 3`).
    #[display("SC3")]
    SparseCore3 = 5,
}

impl DeepseaFwCoreType {
    /// Maps this logical core enum to the `(hw_core_type, hw_core_index)` pair encoded into
    /// `asic_fw::deepsea::queue` `RunControl`, `RunStatus`, `IndirectState`, and `DmaCommand` payloads.
    #[must_use]
    pub const fn to_hw_type_and_index(self) -> (u8, u8) {
        match self {
            Self::TensorCore0 => (1, 0),
            Self::TensorCore1 => (1, 1),
            Self::SparseCore0 => (2, 0),
            Self::SparseCore1 => (2, 1),
            Self::SparseCore2 => (2, 2),
            Self::SparseCore3 => (2, 3),
        }
    }
}

/// Circular slot index inside a device-HBM `ContinuationQueue` ring (`ContinuationSlotIndex`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("cq_slot_{_0}")]
pub struct ContinuationSlotIndex(pub u32);

/// Byte offset inside `TensorCore` `SMEM` (`1 MiB = 262,144` words) for `ReservedSmem` and kernel
/// parameter slots (`ReservedSmemByteOffset`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0:#08x}")]
pub struct ReservedSmemByteOffset(pub u64);

impl ReservedSmemByteOffset {
    /// Total `32`-bit words in `TensorCore` `SMEM` (`262,144` words = `1,048,576` B).
    pub const TENSORCORE_SMEM_TOTAL_WORDS: u32 = 262_144;
    /// End of `USER` `SMEM` region (`262,117` words) where `27`-word `ReservedSmem` begins across `v4..=v7x`.
    pub const TENSORCORE_USER_END_WORD: u32 = 262_117;

    /// Converts a `32`-bit `SMEM` word index (`0..262_144`) into its checked byte offset (`word * 4`).
    ///
    /// # Arguments
    ///
    /// * `word_index` - `32`-bit `SMEM` word index.
    #[must_use]
    pub const fn from_word_index(word_index: u32) -> Self {
        Self(word_index as u64 * 4)
    }

    /// Computes the `SMEM` byte offset (`SMEM[user_end - 1 - param_index]`) holding `0`-based kernel parameter `param_index`.
    ///
    /// # Arguments
    ///
    /// * `param_index` - Zero-based kernel parameter index.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `param_index` underflows the `USER` `SMEM` region (`word < 21`).
    pub fn for_kernel_parameter(param_index: u32) -> LibTpuResult<Self> {
        let base_word = Self::TENSORCORE_USER_END_WORD - 1;
        let Some(target_word) = base_word.checked_sub(param_index) else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "param_index",
                reason: format!("Kernel parameter index {param_index} exceeds TensorCore SMEM"),
            });
        };
        if target_word < 21 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "param_index",
                reason: format!(
                    "Kernel parameter index {param_index} overlaps low SMEM system words (< 21)"
                ),
            });
        }
        Ok(Self::from_word_index(target_word))
    }
}

/// Relocated HBM word or `IMEM` bundle entry `PC` for continuation tail-calls (`ContinuationEntryPc`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0:#010x}")]
pub struct ContinuationEntryPc(pub u64);

/// Generation-optimal `VMEM` macro-tile and async `TensorCoreDma` pipeline configuration (`MxuMacroTileConfig`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MxuMacroTileConfig {
    /// Output macro-tile row extent (`M`) per `TensorCore` in `VMEM`.
    pub tile_m: u32,
    /// Output macro-tile column extent (`N`) per `TensorCore` in `VMEM`.
    pub tile_n: u32,
    /// Contracting `K`-panel extent prefetched per `TensorCoreDma` stage.
    pub tile_k: u32,
    /// Number of asynchronous `VMEM` `TensorCoreDma` prefetch stages (`2` = double, `3` = triple).
    pub pipeline_stages: u8,
    /// Whether `M` is spatially partitioned (`M / 2`) across dual Megacore `TC0` + `TC1`.
    pub megacore_split_m: bool,
}

impl MxuMacroTileConfig {
    /// Selects the roofline-optimal `VMEM` macro-tile configuration for `generation` (`185.7–724.9 TFLOP/s`).
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU generation.
    #[must_use]
    pub const fn optimal_for_generation(generation: TpuGeneration) -> Self {
        match generation {
            TpuGeneration::V2 | TpuGeneration::V3 => Self {
                tile_m: 256,
                tile_n: 256,
                tile_k: 256,
                pipeline_stages: 2,
                megacore_split_m: false,
            },
            TpuGeneration::V4 => Self {
                tile_m: 512,
                tile_n: 512,
                tile_k: 512,
                pipeline_stages: 3,
                megacore_split_m: true,
            },
            TpuGeneration::V4Lite | TpuGeneration::V5e => Self {
                tile_m: 512,
                tile_n: 512,
                tile_k: 512,
                pipeline_stages: 3,
                megacore_split_m: false,
            },
            TpuGeneration::V5p => Self {
                tile_m: 512,
                tile_n: 1024,
                tile_k: 512,
                pipeline_stages: 3,
                megacore_split_m: true,
            },
            TpuGeneration::V6e | TpuGeneration::V7x => Self {
                tile_m: 1024,
                tile_n: 1024,
                tile_k: 512,
                pipeline_stages: 3,
                megacore_split_m: false,
            },
        }
    }

    /// Computes the HBM arithmetic intensity (`2 * tile_m * tile_n * tile_k / bytes_transferred`) in FLOP/byte for `BF16` inputs/outputs.
    #[must_use]
    pub fn bf16_arithmetic_intensity_flops_per_byte(self) -> f64 {
        let m = f64::from(self.tile_m);
        let n = f64::from(self.tile_n);
        let k = f64::from(self.tile_k);
        let flops = 2.0 * m * n * k;
        let pairs = f64::mul_add(m, n, f64::mul_add(k, n, m * k));
        let bytes = 2.0 * pairs;
        if bytes <= 0.0 { 0.0 } else { flops / bytes }
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit and 100% branch coverage tests for VF `FirmwareQueue`, `ContinuationQueue`, and `MXU` types.

    use super::*;

    /// Verifies `VfFirmwareQueueBaseOffset` and `VfSyncFlagDoorbellOffset` across all 8 generations and bounds.
    #[test]
    fn test_vf_offsets_and_doorbells() {
        assert_eq!(
            VfFirmwareQueueBaseOffset::for_generation(TpuGeneration::V2),
            None
        );
        assert_eq!(
            VfFirmwareQueueBaseOffset::for_generation(TpuGeneration::V3),
            None
        );
        assert_eq!(
            VfFirmwareQueueBaseOffset::for_generation(TpuGeneration::V4),
            None
        );
        assert_eq!(
            VfFirmwareQueueBaseOffset::for_generation(TpuGeneration::V4Lite),
            None
        );
        assert_eq!(
            VfFirmwareQueueBaseOffset::for_generation(TpuGeneration::V5e),
            Some(VfFirmwareQueueBaseOffset(0x10000))
        );
        assert_eq!(
            VfFirmwareQueueBaseOffset::for_generation(TpuGeneration::V5p),
            Some(VfFirmwareQueueBaseOffset(0x10000))
        );
        assert_eq!(
            VfFirmwareQueueBaseOffset::for_generation(TpuGeneration::V6e),
            Some(VfFirmwareQueueBaseOffset(0x04080))
        );
        assert_eq!(
            VfFirmwareQueueBaseOffset::for_generation(TpuGeneration::V7x),
            Some(VfFirmwareQueueBaseOffset(0x04080))
        );
        assert_eq!(
            VfFirmwareQueueBaseOffset::GLC_GFC_BASE.to_string(),
            "0x00004080"
        );

        assert_eq!(
            VfSyncFlagDoorbellOffset::vxc_doorbell(3),
            Ok(VfSyncFlagDoorbellOffset(0x0001_1F38))
        );
        assert!(VfSyncFlagDoorbellOffset::vxc_doorbell(4).is_err());

        assert_eq!(
            VfSyncFlagDoorbellOffset::sync_flag_irq_base(TpuGeneration::V5e, 2),
            Ok(VfSyncFlagDoorbellOffset(0x0001_0130))
        );
        assert_eq!(
            VfSyncFlagDoorbellOffset::sync_flag_irq_base(TpuGeneration::V6e, 2),
            Ok(VfSyncFlagDoorbellOffset(0x0000_4330))
        );
        assert!(VfSyncFlagDoorbellOffset::sync_flag_irq_base(TpuGeneration::V6e, 32).is_err());
        assert!(VfSyncFlagDoorbellOffset::sync_flag_irq_base(TpuGeneration::V4, 0).is_err());
    }

    /// Verifies `FirmwareQueueCapacity`, `FirmwareQueueControlMode`, `FirmwareQueueStateFlags`, opcodes, and core mappings.
    #[test]
    fn test_queue_capacity_control_flags_opcodes_and_cores() {
        assert_eq!(FirmwareQueueCapacity::default().0, 256);
        let cap = FirmwareQueueCapacity::new(256).unwrap_or_default();
        assert_eq!(cap.wrap_mask(), 255);
        assert_eq!(cap.slot_for_counter(259), FirmwareCommandSlotIndex(3));
        assert_eq!(FirmwareCommandTag(7).to_string(), "fw_tag_7");
        assert!(FirmwareQueueCapacity::new(0).is_err());
        assert!(FirmwareQueueCapacity::new(300).is_err());
        assert!(FirmwareQueueCapacity::new(2048).is_err());

        assert_eq!(
            FirmwareQueueControlMode::try_from(1_u32),
            Ok(FirmwareQueueControlMode::Open)
        );
        assert!(FirmwareQueueControlMode::try_from(9_u32).is_err());
        let flags = FirmwareQueueStateFlags::OPEN | FirmwareQueueStateFlags::IDLE;
        assert!(flags.contains(FirmwareQueueStateFlags::OPEN));
        assert!(!flags.contains(FirmwareQueueStateFlags::ERROR));

        assert_eq!(
            DeepseaFwCommandOpcode::try_from(4_u16),
            Ok(DeepseaFwCommandOpcode::Dma)
        );
        assert_eq!(
            DeepseaFwCommandOpcode::try_from(28_u16),
            Ok(DeepseaFwCommandOpcode::SystemAttribute)
        );
        assert!(DeepseaFwCommandOpcode::try_from(99_u16).is_err());

        let expected_cores = [
            (DeepseaFwCoreType::TensorCore0, (1, 0)),
            (DeepseaFwCoreType::TensorCore1, (1, 1)),
            (DeepseaFwCoreType::SparseCore0, (2, 0)),
            (DeepseaFwCoreType::SparseCore1, (2, 1)),
            (DeepseaFwCoreType::SparseCore2, (2, 2)),
            (DeepseaFwCoreType::SparseCore3, (2, 3)),
        ];
        for (core, hw) in expected_cores {
            assert_eq!(core.to_hw_type_and_index(), hw);
            assert_ne!(core.to_string(), "");
        }
    }

    /// Verifies `ReservedSmemByteOffset`, `ContinuationSlotIndex`, `ContinuationEntryPc`, and `MxuMacroTileConfig`.
    #[test]
    fn test_smem_parameter_offsets_and_mxu_macro_tiles() {
        assert_eq!(ContinuationSlotIndex(4).to_string(), "cq_slot_4");
        assert_eq!(ContinuationEntryPc(0x40).to_string(), "0x00000040");
        assert_eq!(
            ReservedSmemByteOffset::for_kernel_parameter(0),
            Ok(ReservedSmemByteOffset(262_116 * 4))
        );
        assert_eq!(
            ReservedSmemByteOffset::for_kernel_parameter(1),
            Ok(ReservedSmemByteOffset(262_115 * 4))
        );
        assert!(ReservedSmemByteOffset::for_kernel_parameter(262_100).is_err());
        assert!(ReservedSmemByteOffset::for_kernel_parameter(u32::MAX).is_err());

        for target_gen in [
            TpuGeneration::V2,
            TpuGeneration::V3,
            TpuGeneration::V4,
            TpuGeneration::V4Lite,
            TpuGeneration::V5e,
            TpuGeneration::V5p,
            TpuGeneration::V6e,
            TpuGeneration::V7x,
        ] {
            let cfg = MxuMacroTileConfig::optimal_for_generation(target_gen);
            assert!(cfg.bf16_arithmetic_intensity_flops_per_byte() > 80.0);
        }
        let zero_cfg = MxuMacroTileConfig {
            tile_m: 0,
            tile_n: 0,
            tile_k: 0,
            pipeline_stages: 1,
            megacore_split_m: false,
        };
        assert!(zero_cfg.bf16_arithmetic_intensity_flops_per_byte().abs() < f64::EPSILON);
    }
}
