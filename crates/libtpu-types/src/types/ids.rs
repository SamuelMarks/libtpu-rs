//! Strongly-typed identifier newtypes for TPU topology, PJRT runtime handles, and `TensorCore` registers.
//!
//! All domain identifiers use strongly-typed `derive_more` newtypes (`Add`, `Display`, `From`,
//! `Into`, `Sub`) to prevent accidental mixing of distinct identifier spaces.
#![allow(unused_imports)]

use crate::error::{LibTpuError, LibTpuResult};
use crate::types::hardware::TpuGeneration;
use derive_more::{Add, Display, From, Into, Sub};

/// Macro implementing checked addition and subtraction returning [`LibTpuResult`] for ID newtypes.
macro_rules! impl_checked_id_arith {
    ($($ty:ident),+ $(,)?) => {
        $(
            impl $ty {
                /// Checked addition returning [`LibTpuError::NumericOverflow`] on overflow.
                ///
                /// # Arguments
                ///
                /// * `rhs` - Right-hand operand to add.
                ///
                /// # Errors
                ///
                /// Returns [`LibTpuError::NumericOverflow`] if `self.0 + rhs.0` overflows.
                pub const fn checked_add(self, rhs: Self) -> LibTpuResult<Self> {
                    match self.0.checked_add(rhs.0) {
                        Some(v) => Ok(Self(v)),
                        None => Err(LibTpuError::NumericOverflow {
                            context: stringify!($ty),
                        }),
                    }
                }

                /// Checked subtraction returning [`LibTpuError::NumericOverflow`] on underflow.
                ///
                /// # Arguments
                ///
                /// * `rhs` - Right-hand operand to subtract.
                ///
                /// # Errors
                ///
                /// Returns [`LibTpuError::NumericOverflow`] if `self.0 - rhs.0` underflows.
                pub const fn checked_sub(self, rhs: Self) -> LibTpuResult<Self> {
                    match self.0.checked_sub(rhs.0) {
                        Some(v) => Ok(Self(v)),
                        None => Err(LibTpuError::NumericOverflow {
                            context: stringify!($ty),
                        }),
                    }
                }
            }
        )+
    };
}

/// Unique identifier for a logical TPU device (`PJRT_Device_Id`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct DeviceId(pub u32);

/// Unique identifier for a physical TPU chip (`ChipId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct ChipId(pub u32);

/// Unique identifier for a `TensorCore` or `SparseCore` on a chip (`CoreId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct CoreId(pub u32);

/// Zero-based index of a core on a single physical TPU chip (`CoreIndex`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct CoreIndex(pub u8);

/// Dedicated identifier for a `SparseCore` or sub-core tile sequencer (`SparseCoreId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct SparseCoreId(pub u32);

/// Unique identifier for a host machine in a TPU pod slice (`HostId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct HostId(pub u32);

/// Process index of a PJRT client in a multi-host TPU pod (`ProcessIndex`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct ProcessIndex(pub i32);

/// Distributed `CoordinationService` / `MegaScale` worker task identifier (`TaskId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct TaskId(pub i32);

/// Identifier for a TPU pod slice in a multi-slice Megascale workload (`SliceId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct SliceId(pub u32);

/// Replica identifier in a data-parallel computation (`ReplicaId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct ReplicaId(pub u32);

/// Partition identifier in an SPMD model-parallel computation (`PartitionId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct PartitionId(pub u32);

/// Execution launch identifier used for collective barriers and poisoning (`LaunchId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct LaunchId(pub i32);

/// Local hardware ordinal on the current host (`LocalHardwareId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct LocalHardwareId(pub i32);

/// Unique identifier for a PJRT memory space (`MemorySpaceId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct MemorySpaceId(pub i32);

/// Architectural hardware synchronization flag counter value (`SyncFlagValue`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct SyncFlagValue(pub u32);

/// Hardware or Mosaic DMA/collective semaphore identifier (`SemaphoreId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct SemaphoreId(pub u32);

/// Architectural hardware synchronization flag identifier (`SyncFlagId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct SyncFlagId(pub u32);

/// Compact 16-bit architectural hardware synchronization flag identifier (`SflagId`, `0..512`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("sf{_0}")]
pub struct SflagId(pub u16);

/// Instruction Memory (`IMEM`) or `SparseCore` overlay identifier (`OverlayId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct OverlayId(pub u32);

/// Host command continuation queue sequence identifier (`ContinuationId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct ContinuationId(pub u64);

/// Unique execution run identifier for a `PJRT_LoadedExecutable_Execute` invocation (`RunId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct RunId(pub u64);

/// Context identifier for `XSpace` `TraceMe` profiler scopes (`TraceMeContextId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct TraceMeContextId(pub i64);

/// Monotonic runtime or executable ABI version number (`AbiVersionNumber`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct AbiVersionNumber(pub u64);

/// Zero-based entry computation parameter slot index (`ParameterSlotIndex`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("param_{_0}")]
pub struct ParameterSlotIndex(pub u32);

impl ParameterSlotIndex {
    /// Returns the parameter slot index widened to `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Zero-based entry computation output result slot index (`OutputSlotIndex`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("out_{_0}")]
pub struct OutputSlotIndex(pub u32);

impl OutputSlotIndex {
    /// Returns the output slot index widened to `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Parameter-to-output zero-copy HBM buffer donation descriptor (`BufferDonationPair`) parsed from `StableHLO` `tf.aliasing_output` / `jax.buffer_donor` or XLA
///
/// `HloInputOutputAliasConfigProto`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Display)]
#[display("{param} -> {output} (must_alias={must_alias})")]
pub struct BufferDonationPair {
    /// Donated entry parameter slot index.
    pub param: ParameterSlotIndex,
    /// Aliased output result slot index receiving the donated storage in place.
    pub output: OutputSlotIndex,
    /// Whether the alias is mandatory (`kMustAlias`) vs. opportunistic (`kMayAlias`).
    pub must_alias: bool,
}

impl BufferDonationPair {
    /// Constructs a new [`BufferDonationPair`] linking `param` to `output`.
    ///
    /// # Arguments
    ///
    /// * `param` - Donated input [`ParameterSlotIndex`].
    /// * `output` - Target [`OutputSlotIndex`].
    /// * `must_alias` - `true` for mandatory XLA `MUST_ALIAS`, `false` for `MAY_ALIAS`.
    #[must_use]
    pub const fn new(param: ParameterSlotIndex, output: OutputSlotIndex, must_alias: bool) -> Self {
        Self {
            param,
            output,
            must_alias,
        }
    }
}

/// Monotonically advancing sense-reversing barrier epoch for lock-free SPMD device teams (`CollectiveBarrierEpoch`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("epoch_{_0}")]
pub struct CollectiveBarrierEpoch(pub u64);

impl CollectiveBarrierEpoch {
    /// Advances to the next barrier epoch (`self.0.wrapping_add(1)`).
    #[must_use]
    pub const fn next_wrapping(self) -> Self {
        Self(self.0.wrapping_add(1))
    }
}

impl_checked_id_arith!(ParameterSlotIndex, OutputSlotIndex, CollectiveBarrierEpoch);

/// Unique identifier for a device buffer allocation (`BufferId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct BufferId(pub u64);

/// Unique identifier for a compiled or loaded executable (`ExecutableId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct ExecutableId(pub u64);

/// Unique identifier for an asynchronous synchronization event (`EventId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct EventId(pub u64);

/// Unique identifier for a PJRT execution context (`ContextId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct ContextId(pub u64);

/// Unique identifier for a host-to-device copy stream (`StreamId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct StreamId(pub u64);

/// Unique identifier for an asynchronous host-to-device transfer manager (`TransferManagerId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct TransferManagerId(pub u64);

/// Unique identifier for a registered host or debug callback (`CallbackId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct CallbackId(pub u64);

/// Unique identifier for a collective communicator (`CommunicatorId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct CommunicatorId(pub u64);

/// Unique identifier for a phased compiler instance (`CompilerId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct CompilerId(pub u64);

/// Unique identifier for a registered XLA transform pass (`TransformId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct TransformId(pub u64);

/// Request identifier used by `TfTpuOrdinalSelector` (`RequestId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct RequestId(pub i64);

/// Seed value used by `TfTpuOrdinalSelector` (`OrdinalSeed`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct OrdinalSeed(pub u64);

/// Unique identifier for a cross-host or collective communication channel (`ChannelId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct ChannelId(pub i64);

/// Unique identifier for an HBM DMA or Megascale collective window (`WindowId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct WindowId(pub u32);

/// Unique incarnation identifier for a distributed PJRT task (`IncarnationId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct IncarnationId(pub i64);

/// Globally unique 64-bit TPU chip identifier across a multi-slice pod (`GlobalChipId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct GlobalChipId(pub u64);

/// Unique identifier for a Megascale or multi-slice synchronization barrier (`BarrierId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct BarrierId(pub u64);

/// `TensorCore` Scalar Register index (`SregIndex`, `0..32`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("s{_0}")]
pub struct SregIndex(pub u8);

/// Type alias for [`SregIndex`] (`SregId`, `0..32`).
pub type SregId = SregIndex;

/// Type alias for [`SregIndex`] representing a physical scalar register ID (`PhysicalSregId`).
pub type PhysicalSregId = SregIndex;

/// `TensorCore` Vector Register index (`VregIndex`, `0..64`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("v{_0}")]
pub struct VregIndex(pub u8);

/// Type alias for [`VregIndex`] (`VregId`, `0..64`).
pub type VregId = VregIndex;

/// Type alias for [`VregIndex`] representing a physical vector register ID (`PhysicalVregId`).
pub type PhysicalVregId = VregIndex;

/// `TensorCore` Scalar Predicate Register index (`PregIndex`, `0..16`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("p{_0}")]
pub struct PregIndex(pub u8);

/// Type alias for [`PregIndex`] (`PregId`, `0..16`).
pub type PregId = PregIndex;

/// `TensorCore` Vector Mask Register index (`VmregIndex`, `0..8`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("vm{_0}")]
pub struct VmregIndex(pub u8);

/// Type alias for [`VmregIndex`] (`VmaskIndex`, `0..8`).
pub type VmaskIndex = VmregIndex;

/// Type alias for [`VmaskIndex`] representing a physical predicate register ID (`PhysicalPregId`).
pub type PhysicalPregId = VmaskIndex;

/// `TensorCore` Matrix Multiply Unit (MXU) accumulator register index (`MatmulAccIndex`, `0..4`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("acc{_0}")]
pub struct MatmulAccIndex(pub u8);

/// Type alias for [`MatmulAccIndex`] (`GmrIndex`, `0..4`).
pub type GmrIndex = MatmulAccIndex;

/// Type alias for [`MatmulAccIndex`] representing a physical MXU accumulator register ID (`GmrAccumId`).
pub type GmrAccumId = MatmulAccIndex;

/// Type alias for [`MatmulAccIndex`] representing a physical matrix register ID (`PhysicalMregId`).
pub type PhysicalMregId = MatmulAccIndex;

/// Type alias for [`MatmulAccIndex`] representing an MXU accumulator register index (`MregIndex`).
pub type MregIndex = MatmulAccIndex;

/// Type alias for [`PregIndex`] representing a scalar predicate register index (`PredRegIndex`).
pub type PredRegIndex = PregIndex;

impl_checked_id_arith!(
    CoreId,
    ChipId,
    HostId,
    SliceId,
    TaskId,
    CommunicatorId,
    ChannelId,
    SyncFlagId,
    SregIndex,
    VregIndex,
    PregIndex,
    MatmulAccIndex,
);

impl SregIndex {
    /// Constructs a checked [`SregIndex`] (`0..32`) for the given register index.
    ///
    /// # Arguments
    ///
    /// * `index` - Requested physical scalar register index.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::RegisterIndexOverflow`] if `index >= 32`.
    pub const fn new_checked(index: usize) -> LibTpuResult<Self> {
        if index >= 32 {
            return Err(LibTpuError::RegisterIndexOverflow {
                slot_index: index,
                max_registers: 31,
            });
        }
        #[allow(clippy::cast_possible_truncation)]
        Ok(Self(index as u8))
    }
}

impl VregIndex {
    /// Constructs a checked [`VregIndex`] bounded by the target [`TpuGeneration`]'s physical vector register count (`32` on `V2`..`V5e`, `64` on `V5p`/`V6e`/`V7x`).
    ///
    /// # Arguments
    ///
    /// * `index` - Requested physical vector register index.
    /// * `generation` - Target [`TpuGeneration`] hardware architecture.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::RegisterIndexOverflow`] if `index` exceeds the generation's `VREG` capacity.
    pub const fn new_for_generation(index: usize, generation: TpuGeneration) -> LibTpuResult<Self> {
        let cap: usize = match generation {
            TpuGeneration::V2
            | TpuGeneration::V3
            | TpuGeneration::V4
            | TpuGeneration::V4Lite
            | TpuGeneration::V5e => 32,
            TpuGeneration::V5p | TpuGeneration::V6e | TpuGeneration::V7x => 64,
        };
        if index >= cap {
            return Err(LibTpuError::RegisterIndexOverflow {
                slot_index: index,
                max_registers: cap.saturating_sub(1),
            });
        }
        #[allow(clippy::cast_possible_truncation)]
        Ok(Self(index as u8))
    }
}

impl PregIndex {
    /// Constructs a checked [`PregIndex`] (`0..16`).
    ///
    /// # Arguments
    ///
    /// * `index` - Requested scalar predicate register index.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::RegisterIndexOverflow`] if `index >= 16`.
    pub const fn new_checked(index: usize) -> LibTpuResult<Self> {
        if index >= 16 {
            return Err(LibTpuError::RegisterIndexOverflow {
                slot_index: index,
                max_registers: 15,
            });
        }
        #[allow(clippy::cast_possible_truncation)]
        Ok(Self(index as u8))
    }
}

impl VmregIndex {
    /// Constructs a checked [`VmregIndex`] (`0..8`).
    ///
    /// # Arguments
    ///
    /// * `index` - Requested vector mask register index.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::RegisterIndexOverflow`] if `index >= 8`.
    pub const fn new_checked(index: usize) -> LibTpuResult<Self> {
        if index >= 8 {
            return Err(LibTpuError::RegisterIndexOverflow {
                slot_index: index,
                max_registers: 7,
            });
        }
        #[allow(clippy::cast_possible_truncation)]
        Ok(Self(index as u8))
    }
}

impl MatmulAccIndex {
    /// Constructs a checked [`MatmulAccIndex`] (`0..4`).
    ///
    /// # Arguments
    ///
    /// * `index` - Requested MXU accumulator register index.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::RegisterIndexOverflow`] if `index >= 4`.
    pub const fn new_checked(index: usize) -> LibTpuResult<Self> {
        if index >= 4 {
            return Err(LibTpuError::RegisterIndexOverflow {
                slot_index: index,
                max_registers: 3,
            });
        }
        #[allow(clippy::cast_possible_truncation)]
        Ok(Self(index as u8))
    }
}

/// Logical SSA register slot index in `CompiledProgram` (`LogicalSlotId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("slot#{_0}")]
pub struct LogicalSlotId(pub usize);

/// Type alias for [`LogicalSlotId`] representing a virtual SSA slot identifier (`VirtualSlotId`).
pub type VirtualSlotId = LogicalSlotId;

/// Type alias for [`LogicalSlotId`] representing a virtual SSA register identifier (`VirtualRegId`).
pub type VirtualRegId = LogicalSlotId;

/// Hardware BAR2 DMA command descriptor ring entry index (`DmaRingIndex`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("ring[{_0}]")]
pub struct DmaRingIndex(pub u32);

/// On-chip Instruction Memory (`IMEM`) byte offset newtype (`ImemOffset`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0:#x}")]
pub struct ImemOffset(pub u32);

/// Hardware `SyncFlag` synchronization counter register index (`SyncFlagIndex`, `0..4096`).
pub type SyncFlagIndex = SyncFlagId;

/// `TensorCore` 8-bit Vector Mask register bitmask (`VmaskBits`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0:#04x}")]
pub struct VmaskBits(pub u8);

/// MLIR / `StableHLO` / HLO SSA value identifier (`SsaValueId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("%{_0}")]
pub struct SsaValueId(pub u32);

/// MLIR / `StableHLO` basic block identifier inside a region (`BlockId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("^bb{_0}")]
pub struct BlockId(pub u32);

/// MLIR / `StableHLO` nested region identifier inside an operation (`RegionId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("region#{_0}")]
pub struct RegionId(pub u32);

/// Feature key identifier inside `current_tpu_runtime_abi.binarypb` (`TpuRuntimeAbiFeatureId`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0:#x}")]
pub struct TpuRuntimeAbiFeatureId(pub u32);

/// Feature revision value inside `current_tpu_runtime_abi.binarypb` (`TpuRuntimeAbiFeatureVersion`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}")]
pub struct TpuRuntimeAbiFeatureVersion(pub u32);

/// `PjrtApiVersion`, `LibTpuReleaseVersion`, ICI ring epochs, AMX tile indices, and pod tokens.
///
mod version_pod_tokens;
pub use self::version_pod_tokens::*;

/// Unit tests for strongly-typed hardware, compiler, ABI version, and pod identifier newtypes.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
