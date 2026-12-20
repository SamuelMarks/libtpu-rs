//! Strongly-typed identifier newtypes for TPU topology, PJRT runtime handles, and `TensorCore` registers.
//!
//! All domain identifiers use strongly-typed `derive_more` newtypes (`Add`, `Display`, `From`,
//! `Into`, `Sub`) to prevent accidental mixing of distinct identifier spaces.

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

/// Parameter-to-output zero-copy HBM buffer donation descriptor (`BufferDonationPair`) parsed from
/// `StableHLO` `tf.aliasing_output` / `jax.buffer_donor` or XLA `HloInputOutputAliasConfigProto`.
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

/// Strongly-typed `OpenXLA` `PJRT_Api_Version` `(major, minor)` pair (`PjrtApiVersion`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display)]
#[display("{major}.{minor}")]
pub struct PjrtApiVersion {
    /// Major `PJRT_Api` version (`0` in `libtpu==0.0.54`).
    pub major: u32,
    /// Minor `PJRT_Api` version (`119` in `libtpu==0.0.54`).
    pub minor: u32,
}

impl PjrtApiVersion {
    /// Canonical `PJRT_Api` version exported by Google `libtpu==0.0.53.1` and `0.0.53.2` (`0.117`).
    pub const V0_117: Self = Self {
        major: 0,
        minor: 117,
    };

    /// Canonical `PJRT_Api` version exported by Google `libtpu==0.0.54` (`0.119`).
    pub const V0_119: Self = Self {
        major: 0,
        minor: 119,
    };

    /// Creates a new [`PjrtApiVersion`] from `(major, minor)` components.
    ///
    /// # Arguments
    ///
    /// * `major` - Major `PJRT_Api` version number.
    /// * `minor` - Minor `PJRT_Api` version number.
    #[must_use]
    pub const fn new(major: u32, minor: u32) -> Self {
        Self { major, minor }
    }

    /// Parses a `"<major>.<minor>"` string (e.g., `"0.119"`) into a [`PjrtApiVersion`].
    ///
    /// # Arguments
    ///
    /// * `text` - Dotted two-component `PJRT_Api` version string.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `text` is not a valid `<u32>.<u32>` pair.
    pub fn parse(text: &str) -> LibTpuResult<Self> {
        let trimmed = text.trim();
        let Some((maj_s, min_s)) = trimmed.split_once('.') else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "pjrt_api_version",
                reason: format!("expected '<major>.<minor>', got '{trimmed}'"),
            });
        };
        let major = maj_s
            .parse::<u32>()
            .map_err(|_| LibTpuError::InvalidArgument {
                parameter: "pjrt_api_version",
                reason: format!("invalid PJRT major version in '{trimmed}'"),
            })?;
        let minor = min_s
            .parse::<u32>()
            .map_err(|_| LibTpuError::InvalidArgument {
                parameter: "pjrt_api_version",
                reason: format!("invalid PJRT minor version in '{trimmed}'"),
            })?;
        Ok(Self { major, minor })
    }

    /// Checks whether a plugin exporting `self` can service a host framework requesting `requested`.
    ///
    /// # Arguments
    ///
    /// * `requested` - Host framework `PJRT_Api` version (`v0.54..=self.minor` when `major == 0`).
    #[must_use]
    pub const fn is_compatible_with_host(self, requested: Self) -> bool {
        self.major == requested.major && requested.minor >= 54 && requested.minor <= self.minor
    }
}

/// Strongly-typed `libtpu` semantic release version (`major.minor.patch[.subpatch]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LibTpuReleaseVersion {
    /// Major release component (`0`).
    pub major: u16,
    /// Minor release component (`0`).
    pub minor: u16,
    /// Patch release component (`54` for `0.0.54`).
    pub patch: u16,
    /// Optional 4th subpatch component (e.g., `Some(2)` for `0.0.53.2`, `None` for `0.0.54`).
    pub subpatch: Option<u16>,
}

impl std::fmt::Display for LibTpuReleaseVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(sub) = self.subpatch {
            write!(f, "{}.{}.{}.{sub}", self.major, self.minor, self.patch)
        } else {
            write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
        }
    }
}

impl LibTpuReleaseVersion {
    /// Official Google `libtpu==0.0.53.1` release constant.
    pub const V0_0_53_1: Self = Self {
        major: 0,
        minor: 0,
        patch: 53,
        subpatch: Some(1),
    };

    /// Official Google `libtpu==0.0.53.2` release constant.
    pub const V0_0_53_2: Self = Self {
        major: 0,
        minor: 0,
        patch: 53,
        subpatch: Some(2),
    };

    /// Official Google `libtpu==0.0.54` release constant.
    pub const V0_0_54: Self = Self {
        major: 0,
        minor: 0,
        patch: 54,
        subpatch: None,
    };

    /// Parses a 3-part (`"0.0.54"`) or 4-part (`"0.0.53.2"`) release string.
    ///
    /// # Arguments
    ///
    /// * `text` - Dotted 3- or 4-part numeric version string.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `text` does not contain 3 or 4 valid `u16` components.
    pub fn parse(text: &str) -> LibTpuResult<Self> {
        let trimmed = text.trim();
        let mut parts = trimmed.split('.');
        let parse_seg = |opt: Option<&str>| -> LibTpuResult<u16> {
            let Some(seg) = opt else {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "libtpu_version",
                    reason: format!("expected 3 or 4 version segments, got '{trimmed}'"),
                });
            };
            seg.parse::<u16>()
                .map_err(|_| LibTpuError::InvalidArgument {
                    parameter: "libtpu_version",
                    reason: format!("invalid numeric segment '{seg}' in '{trimmed}'"),
                })
        };
        let major = parse_seg(parts.next())?;
        let minor = parse_seg(parts.next())?;
        let patch = parse_seg(parts.next())?;
        let subpatch = match parts.next() {
            Some(fourth) => Some(parse_seg(Some(fourth))?),
            None => None,
        };
        if parts.next().is_some() {
            return Err(LibTpuError::InvalidArgument {
                parameter: "libtpu_version",
                reason: format!("too many version segments in '{trimmed}'"),
            });
        }
        Ok(Self {
            major,
            minor,
            patch,
            subpatch,
        })
    }
}

/// Monotonic hardware Inter-Chip Interconnect (`ICI`) collective ring execution epoch (`IciRingEpochId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("ici_epoch_{_0}")]
pub struct IciRingEpochId(pub u64);

impl IciRingEpochId {
    /// Checked increment returning the next sequential [`IciRingEpochId`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::NumericOverflow`] if `self.0 == u64::MAX`.
    pub const fn checked_next(self) -> LibTpuResult<Self> {
        match self.0.checked_add(1) {
            Some(next) => Ok(Self(next)),
            None => Err(LibTpuError::NumericOverflow {
                context: "IciRingEpochId",
            }),
        }
    }
}

/// Strongly-typed remote hardware `SyncFlag` increment target on an ICI peer chip (`RemoteSyncFlagTarget`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display)]
#[display("chip_{peer_chip}:sflag_{flag}")]
pub struct RemoteSyncFlagTarget {
    /// Target remote peer [`ChipId`] on the ICI torus ring.
    pub peer_chip: ChipId,
    /// Target architectural [`SyncFlagIndex`] incremented upon remote DMA arrival.
    pub flag: SyncFlagIndex,
}

impl RemoteSyncFlagTarget {
    /// Creates a new [`RemoteSyncFlagTarget`] addressing `flag` on `peer_chip`.
    ///
    /// # Arguments
    ///
    /// * `peer_chip` - Target remote peer [`ChipId`].
    /// * `flag` - Target architectural [`SyncFlagIndex`].
    #[must_use]
    pub const fn new(peer_chip: ChipId, flag: SyncFlagIndex) -> Self {
        Self { peer_chip, flag }
    }
}

/// 64-bit authentication session token returned by BAR0 HIB management-controller mailbox handshake (`HibMailboxAuthToken`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("hib_auth_{_0:#018x}")]
pub struct HibMailboxAuthToken(pub u64);

impl HibMailboxAuthToken {
    /// Returns the raw 64-bit HIB authentication token.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Checked Intel `AMX` matrix tile register index (`0..=7` for `tmm0..tmm7`, `AmxTileRegIndex`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("tmm{_0}")]
pub struct AmxTileRegIndex(pub u8);

impl AmxTileRegIndex {
    /// Validates an Intel `AMX` tile register index (`0..=7`).
    ///
    /// # Arguments
    ///
    /// * `reg` - Candidate `tmm` register index.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AmxTileConfigurationError`] if `reg > 7`.
    pub fn new(reg: u8) -> LibTpuResult<Self> {
        if reg > 7 {
            return Err(LibTpuError::amx_tile_configuration_error(
                0,
                1,
                reg,
                16,
                64,
                None,
                format!("AMX tile register tmm{reg} exceeds tmm0..tmm7"),
            ));
        }
        Ok(Self(reg))
    }

    /// Returns the raw 8-bit `tmm` register index.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self.0
    }
}

/// Hardware `SyncFlag` producer/consumer pair coordinating asynchronous `TC0`/`TC1` <-> `SC0..SC3` `SPMEM` overlap (`TcScOverlapSemaphorePair`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display)]
#[display("tc_ready={tc_ready_flag}->sc_done={sc_done_flag}")]
pub struct TcScOverlapSemaphorePair {
    /// `SyncFlag` signaled by `TensorCore` when input indices/gradients are staged in HBM/`SPMEM`.
    pub tc_ready_flag: SyncFlagIndex,
    /// `SyncFlag` signaled by `SparseCore` (`SC0..SC3`) when scatter-update writes retire.
    pub sc_done_flag: SyncFlagIndex,
}

impl TcScOverlapSemaphorePair {
    /// Validates a distinct `(tc_ready_flag, sc_done_flag)` hardware semaphore pair.
    ///
    /// # Arguments
    ///
    /// * `tc_ready_flag` - Producer `TensorCore` readiness [`SyncFlagIndex`].
    /// * `sc_done_flag` - Consumer `SparseCore` completion [`SyncFlagIndex`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SparseCoreSpmemOverlapError`] if both endpoints alias the same `SyncFlagIndex`.
    pub fn new(tc_ready_flag: SyncFlagIndex, sc_done_flag: SyncFlagIndex) -> LibTpuResult<Self> {
        if tc_ready_flag == sc_done_flag {
            return Err(LibTpuError::sparse_core_spmem_overlap_error(
                0,
                0x0f,
                0,
                tc_ready_flag.0,
                sc_done_flag.0,
                0,
                format!(
                    "TC/SC overlap SyncFlags must be distinct (both were sflag_{})",
                    tc_ready_flag.0
                ),
            ));
        }
        Ok(Self {
            tc_ready_flag,
            sc_done_flag,
        })
    }
}

/// Full multi-host pod address tuple `(SliceId, HostId, ChipCoordinates)` for optical ICI & `MegaScale` (`MultiSlicePodCoordinate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Display)]
#[display("slice_{slice_id}:host_{host_id}:{torus_xyz}")]
pub struct MultiSlicePodCoordinate {
    /// Logical `MegaScale` pod [`SliceId`].
    pub slice_id: SliceId,
    /// Worker [`HostId`] within the pod slice.
    pub host_id: HostId,
    /// Physical 3D torus [`crate::types::ChipCoordinates`] `(x, y, z)`.
    pub torus_xyz: crate::types::ChipCoordinates,
}

impl MultiSlicePodCoordinate {
    /// Constructs a new [`MultiSlicePodCoordinate`].
    ///
    /// # Arguments
    ///
    /// * `slice_id` - Logical `MegaScale` pod [`SliceId`].
    /// * `host_id` - Worker [`HostId`] within the slice.
    /// * `torus_xyz` - Physical 3D torus [`crate::types::ChipCoordinates`].
    #[must_use]
    pub const fn new(
        slice_id: SliceId,
        host_id: HostId,
        torus_xyz: crate::types::ChipCoordinates,
    ) -> Self {
        Self {
            slice_id,
            host_id,
            torus_xyz,
        }
    }
}

/// Bare-metal BAR0 HIB management-controller command-ring consumer head pointer (`HibCommandQueueHead`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("hib_head_{_0}")]
pub struct HibCommandQueueHead(pub u32);

impl HibCommandQueueHead {
    /// Returns the raw 32-bit BAR0 HIB command-ring head index.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// Bare-metal BAR0 HIB management-controller command-ring producer tail pointer (`HibCommandQueueTail`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("hib_tail_{_0}")]
pub struct HibCommandQueueTail(pub u32);

impl HibCommandQueueTail {
    /// Returns the raw 32-bit BAR0 HIB command-ring tail index.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// Monotonically increasing BAR0 HIB MSI-X completion doorbell epoch (`HibDoorbellEpoch`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("hib_epoch_{_0}")]
pub struct HibDoorbellEpoch(pub u64);

impl HibDoorbellEpoch {
    /// Returns the raw 64-bit HIB completion doorbell epoch.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Zero-based worker host rank within a multi-host optical OCS pod slice (`PodSliceHostRank`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("pod_host_rank_{_0}")]
pub struct PodSliceHostRank(pub u32);

impl PodSliceHostRank {
    /// Returns the raw zero-based 32-bit pod host rank.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// Byte payload length of a multi-host optical OCS pod collective tensor (`PodCollectivePayloadBytes`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}_pod_bytes")]
pub struct PodCollectivePayloadBytes(pub u64);

impl PodCollectivePayloadBytes {
    /// Returns the raw 64-bit collective payload length in bytes.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

#[cfg(test)]
#[allow(clippy::cognitive_complexity, clippy::too_many_lines)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn test_identifier_newtypes() {
        let dev = DeviceId::from(3_u32) + DeviceId(1) - DeviceId(1);
        assert_eq!(u32::from(dev), 3);
        assert_eq!(dev.to_string(), "3");

        let chip = ChipId::from(1_u32) + ChipId(1) - ChipId(1);
        assert_eq!(u32::from(chip), 1);
        assert_eq!(chip.to_string(), "1");

        let core = CoreId::from(0_u32) + CoreId(1) - CoreId(1);
        assert_eq!(u32::from(core), 0);
        assert_eq!(core.to_string(), "0");

        let core_idx = CoreIndex::from(1_u8) + CoreIndex(1) - CoreIndex(1);
        assert_eq!(u8::from(core_idx), 1);
        assert_eq!(core_idx.to_string(), "1");

        let sc_id = SparseCoreId::from(2_u32) + SparseCoreId(1) - SparseCoreId(1);
        assert_eq!(u32::from(sc_id), 2);
        assert_eq!(sc_id.to_string(), "2");

        let host = HostId::from(2_u32) + HostId(1) - HostId(1);
        assert_eq!(u32::from(host), 2);
        assert_eq!(host.to_string(), "2");

        let proc_idx = ProcessIndex::from(0_i32) + ProcessIndex(1) - ProcessIndex(1);
        assert_eq!(i32::from(proc_idx), 0);
        assert_eq!(proc_idx.to_string(), "0");

        let slice_id = SliceId::from(0_u32) + SliceId(1) - SliceId(1);
        assert_eq!(u32::from(slice_id), 0);
        assert_eq!(slice_id.to_string(), "0");

        let rep = ReplicaId::from(0_u32) + ReplicaId(1) - ReplicaId(1);
        assert_eq!(u32::from(rep), 0);
        assert_eq!(rep.to_string(), "0");

        let part = PartitionId::from(1_u32) + PartitionId(1) - PartitionId(1);
        assert_eq!(u32::from(part), 1);
        assert_eq!(part.to_string(), "1");

        let launch_id = LaunchId::from(7_i32) + LaunchId(1) - LaunchId(1);
        assert_eq!(i32::from(launch_id), 7);
        assert_eq!(launch_id.to_string(), "7");

        let hw_id = LocalHardwareId::from(1_i32) + LocalHardwareId(1) - LocalHardwareId(1);
        assert_eq!(i32::from(hw_id), 1);
        assert_eq!(hw_id.to_string(), "1");

        let mem_id = MemorySpaceId::from(4_i32) + MemorySpaceId(1) - MemorySpaceId(1);
        assert_eq!(i32::from(mem_id), 4);
        assert_eq!(mem_id.to_string(), "4");

        let sf_val = SyncFlagValue::from(15_u32) + SyncFlagValue(1) - SyncFlagValue(1);
        assert_eq!(u32::from(sf_val), 15);
        assert_eq!(sf_val.to_string(), "15");

        let sem_id = SemaphoreId::from(6_u32) + SemaphoreId(1) - SemaphoreId(1);
        assert_eq!(u32::from(sem_id), 6);
        assert_eq!(sem_id.to_string(), "6");

        let sflag = SyncFlagId::from(7_u32) + SyncFlagId(1) - SyncFlagId(1);
        assert_eq!(u32::from(sflag), 7);
        assert_eq!(sflag.to_string(), "7");

        let sf16 = SflagId::from(12_u16) + SflagId(1) - SflagId(1);
        assert_eq!(u16::from(sf16), 12);
        assert_eq!(sf16.to_string(), "sf12");

        let ov_id = OverlayId::from(5_u32) + OverlayId(1) - OverlayId(1);
        assert_eq!(u32::from(ov_id), 5);
        assert_eq!(ov_id.to_string(), "5");

        let cont_id = ContinuationId::from(99_u64) + ContinuationId(1) - ContinuationId(1);
        assert_eq!(u64::from(cont_id), 99);
        assert_eq!(cont_id.to_string(), "99");

        let run_id = RunId::from(1001_u64) + RunId(1) - RunId(1);
        assert_eq!(u64::from(run_id), 1001);
        assert_eq!(run_id.to_string(), "1001");

        let traceme_id = TraceMeContextId::from(77_i64) + TraceMeContextId(1) - TraceMeContextId(1);
        assert_eq!(i64::from(traceme_id), 77);
        assert_eq!(traceme_id.to_string(), "77");

        let abi_ver = AbiVersionNumber::from(163_u64) + AbiVersionNumber(1) - AbiVersionNumber(1);
        assert_eq!(u64::from(abi_ver), 163);
        assert_eq!(abi_ver.to_string(), "163");

        let buf_id = BufferId::from(10_u64) + BufferId(1) - BufferId(1);
        assert_eq!(u64::from(buf_id), 10);
        assert_eq!(buf_id.to_string(), "10");

        let exec_id = ExecutableId::from(11_u64) + ExecutableId(1) - ExecutableId(1);
        assert_eq!(u64::from(exec_id), 11);
        assert_eq!(exec_id.to_string(), "11");

        let ev_id = EventId::from(12_u64) + EventId(1) - EventId(1);
        assert_eq!(u64::from(ev_id), 12);
        assert_eq!(ev_id.to_string(), "12");

        let ctx_id = ContextId::from(13_u64) + ContextId(1) - ContextId(1);
        assert_eq!(u64::from(ctx_id), 13);
        assert_eq!(ctx_id.to_string(), "13");

        let stream_id = StreamId::from(14_u64) + StreamId(1) - StreamId(1);
        assert_eq!(u64::from(stream_id), 14);
        assert_eq!(stream_id.to_string(), "14");

        let tm_id = TransferManagerId::from(15_u64) + TransferManagerId(1) - TransferManagerId(1);
        assert_eq!(u64::from(tm_id), 15);
        assert_eq!(tm_id.to_string(), "15");

        let cb_id = CallbackId::from(16_u64) + CallbackId(1) - CallbackId(1);
        assert_eq!(u64::from(cb_id), 16);
        assert_eq!(cb_id.to_string(), "16");

        let communicator_id = CommunicatorId::from(17_u64) + CommunicatorId(1) - CommunicatorId(1);
        assert_eq!(u64::from(communicator_id), 17);
        assert_eq!(communicator_id.to_string(), "17");

        let compiler_id = CompilerId::from(18_u64) + CompilerId(1) - CompilerId(1);
        assert_eq!(u64::from(compiler_id), 18);
        assert_eq!(compiler_id.to_string(), "18");

        let xform_id = TransformId::from(19_u64) + TransformId(1) - TransformId(1);
        assert_eq!(u64::from(xform_id), 19);
        assert_eq!(xform_id.to_string(), "19");

        let req_id = RequestId::from(20_i64) + RequestId(1) - RequestId(1);
        assert_eq!(i64::from(req_id), 20);
        assert_eq!(req_id.to_string(), "20");

        let seed = OrdinalSeed::from(21_u64) + OrdinalSeed(1) - OrdinalSeed(1);
        assert_eq!(u64::from(seed), 21);
        assert_eq!(seed.to_string(), "21");

        let chan_id = ChannelId::from(5_i64) + ChannelId(1) - ChannelId(1);
        assert_eq!(i64::from(chan_id), 5);
        assert_eq!(chan_id.to_string(), "5");

        let win_id = WindowId::from(9_u32) + WindowId(1) - WindowId(1);
        assert_eq!(u32::from(win_id), 9);
        assert_eq!(win_id.to_string(), "9");

        let inc_id = IncarnationId::from(42_i64) + IncarnationId(1) - IncarnationId(1);
        assert_eq!(i64::from(inc_id), 42);
        assert_eq!(inc_id.to_string(), "42");

        let gchip = GlobalChipId::from(100_u64) + GlobalChipId(1) - GlobalChipId(1);
        assert_eq!(u64::from(gchip), 100);
        assert_eq!(gchip.to_string(), "100");

        let bar_id = BarrierId::from(200_u64) + BarrierId(1) - BarrierId(1);
        assert_eq!(u64::from(bar_id), 200);
        assert_eq!(bar_id.to_string(), "200");

        let sreg = SregIndex::from(2_u8) + SregIndex(1) - SregIndex(1);
        assert_eq!(u8::from(sreg), 2);
        assert_eq!(sreg.to_string(), "s2");

        let vreg = VregIndex::from(4_u8) + VregIndex(1) - VregIndex(1);
        assert_eq!(u8::from(vreg), 4);
        assert_eq!(vreg.to_string(), "v4");

        let preg = PregIndex::from(1_u8) + PregIndex(1) - PregIndex(1);
        assert_eq!(u8::from(preg), 1);
        assert_eq!(preg.to_string(), "p1");

        let mask_reg_idx: VmaskIndex = VmregIndex::from(3_u8) + VmregIndex(1) - VmregIndex(1);
        assert_eq!(u8::from(mask_reg_idx), 3);
        assert_eq!(mask_reg_idx.to_string(), "vm3");

        let acc_reg = MatmulAccIndex::from(2_u8) + MatmulAccIndex(1) - MatmulAccIndex(1);
        assert_eq!(u8::from(acc_reg), 2);
        assert_eq!(acc_reg.to_string(), "acc2");

        let vmask = VmaskBits::from(0xff_u8);
        assert_eq!(u8::from(vmask), 0xff);
        assert_eq!(vmask.to_string(), "0xff");

        let ssa_id = SsaValueId::from(5_u32) + SsaValueId(1) - SsaValueId(1);
        assert_eq!(u32::from(ssa_id), 5);
        assert_eq!(ssa_id.to_string(), "%5");

        let blk_id = BlockId::from(0_u32) + BlockId(1) - BlockId(1);
        assert_eq!(u32::from(blk_id), 0);
        assert_eq!(blk_id.to_string(), "^bb0");

        let region_ident = RegionId::from(2_u32) + RegionId(1) - RegionId(1);
        assert_eq!(u32::from(region_ident), 2);
        assert_eq!(region_ident.to_string(), "region#2");

        let slot_id = LogicalSlotId::from(5_usize) + LogicalSlotId(1) - LogicalSlotId(1);
        assert_eq!(usize::from(slot_id), 5);
        assert_eq!(slot_id.to_string(), "slot#5");
        let pv: PhysicalVregId = VregIndex(3);
        let ps: PhysicalSregId = SregIndex(2);
        let pp: PhysicalPregId = VmregIndex(1);
        let gm: GmrAccumId = MatmulAccIndex(0);
        let pm: PhysicalMregId = MatmulAccIndex(1);
        let sf: SyncFlagIndex = SyncFlagId(7);
        assert_eq!((pv.0, ps.0, pp.0, gm.0, pm.0, sf.0), (3, 2, 1, 0, 1, 7));

        let vs: VirtualSlotId = LogicalSlotId(9);
        let vr: VirtualRegId = LogicalSlotId(10);
        assert_eq!((vs.0, vr.0), (9, 10));

        let ring_idx = DmaRingIndex::from(3_u32) + DmaRingIndex(1) - DmaRingIndex(1);
        assert_eq!(u32::from(ring_idx), 3);
        assert_eq!(ring_idx.to_string(), "ring[3]");

        let imem_off = ImemOffset::from(64_u32) + ImemOffset(64) - ImemOffset(64);
        assert_eq!(u32::from(imem_off), 64);
        assert_eq!(imem_off.to_string(), "0x40");

        assert_eq!(SregIndex::new_checked(31), Ok(SregIndex(31)));
        assert!(SregIndex::new_checked(32).is_err());

        assert_eq!(
            VregIndex::new_for_generation(31, TpuGeneration::V4),
            Ok(VregIndex(31))
        );
        assert!(VregIndex::new_for_generation(32, TpuGeneration::V4).is_err());
        assert_eq!(
            VregIndex::new_for_generation(63, TpuGeneration::V6e),
            Ok(VregIndex(63))
        );
        assert!(VregIndex::new_for_generation(64, TpuGeneration::V6e).is_err());

        assert_eq!(PregIndex::new_checked(15), Ok(PregIndex(15)));
        assert!(PregIndex::new_checked(16).is_err());

        assert_eq!(VmregIndex::new_checked(7), Ok(VmregIndex(7)));
        assert!(VmregIndex::new_checked(8).is_err());

        assert_eq!(MatmulAccIndex::new_checked(3), Ok(MatmulAccIndex(3)));
        assert!(MatmulAccIndex::new_checked(4).is_err());

        let tid = TaskId::from(3_i32) + TaskId(1) - TaskId(1);
        assert_eq!(i32::from(tid), 3);
        assert_eq!(tid.to_string(), "3");
        let mreg: MregIndex = MatmulAccIndex(2);
        let pred_reg: PredRegIndex = PregIndex(4);
        assert_eq!((mreg.0, pred_reg.0), (2, 4));

        assert_eq!(CoreId(1).checked_add(CoreId(2)), Ok(CoreId(3)));
        assert!(CoreId(u32::MAX).checked_add(CoreId(1)).is_err());
        assert_eq!(CoreId(3).checked_sub(CoreId(2)), Ok(CoreId(1)));
        assert!(CoreId(0).checked_sub(CoreId(1)).is_err());

        assert_eq!(ChipId(1).checked_add(ChipId(2)), Ok(ChipId(3)));
        assert!(ChipId(u32::MAX).checked_add(ChipId(1)).is_err());
        assert_eq!(ChipId(3).checked_sub(ChipId(2)), Ok(ChipId(1)));
        assert!(ChipId(0).checked_sub(ChipId(1)).is_err());

        assert_eq!(HostId(1).checked_add(HostId(2)), Ok(HostId(3)));
        assert!(HostId(u32::MAX).checked_add(HostId(1)).is_err());
        assert_eq!(HostId(3).checked_sub(HostId(2)), Ok(HostId(1)));
        assert!(HostId(0).checked_sub(HostId(1)).is_err());

        assert_eq!(SliceId(1).checked_add(SliceId(2)), Ok(SliceId(3)));
        assert!(SliceId(u32::MAX).checked_add(SliceId(1)).is_err());
        assert_eq!(SliceId(3).checked_sub(SliceId(2)), Ok(SliceId(1)));
        assert!(SliceId(0).checked_sub(SliceId(1)).is_err());

        assert_eq!(TaskId(1).checked_add(TaskId(2)), Ok(TaskId(3)));
        assert!(TaskId(i32::MAX).checked_add(TaskId(1)).is_err());
        assert_eq!(TaskId(3).checked_sub(TaskId(2)), Ok(TaskId(1)));
        assert!(TaskId(i32::MIN).checked_sub(TaskId(1)).is_err());

        assert_eq!(
            CommunicatorId(1).checked_add(CommunicatorId(2)),
            Ok(CommunicatorId(3))
        );
        assert!(
            CommunicatorId(u64::MAX)
                .checked_add(CommunicatorId(1))
                .is_err()
        );
        assert_eq!(
            CommunicatorId(3).checked_sub(CommunicatorId(2)),
            Ok(CommunicatorId(1))
        );
        assert!(CommunicatorId(0).checked_sub(CommunicatorId(1)).is_err());

        assert_eq!(ChannelId(1).checked_add(ChannelId(2)), Ok(ChannelId(3)));
        assert!(ChannelId(i64::MAX).checked_add(ChannelId(1)).is_err());
        assert_eq!(ChannelId(3).checked_sub(ChannelId(2)), Ok(ChannelId(1)));
        assert!(ChannelId(i64::MIN).checked_sub(ChannelId(1)).is_err());

        assert_eq!(SyncFlagId(1).checked_add(SyncFlagId(2)), Ok(SyncFlagId(3)));
        assert!(SyncFlagId(u32::MAX).checked_add(SyncFlagId(1)).is_err());
        assert_eq!(SyncFlagId(3).checked_sub(SyncFlagId(2)), Ok(SyncFlagId(1)));
        assert!(SyncFlagId(0).checked_sub(SyncFlagId(1)).is_err());

        assert_eq!(SregIndex(1).checked_add(SregIndex(2)), Ok(SregIndex(3)));
        assert!(SregIndex(u8::MAX).checked_add(SregIndex(1)).is_err());
        assert_eq!(SregIndex(3).checked_sub(SregIndex(2)), Ok(SregIndex(1)));
        assert!(SregIndex(0).checked_sub(SregIndex(1)).is_err());

        assert_eq!(VregIndex(1).checked_add(VregIndex(2)), Ok(VregIndex(3)));
        assert!(VregIndex(u8::MAX).checked_add(VregIndex(1)).is_err());
        assert_eq!(VregIndex(3).checked_sub(VregIndex(2)), Ok(VregIndex(1)));
        assert!(VregIndex(0).checked_sub(VregIndex(1)).is_err());

        assert_eq!(PregIndex(1).checked_add(PregIndex(2)), Ok(PregIndex(3)));
        assert!(PregIndex(u8::MAX).checked_add(PregIndex(1)).is_err());
        assert_eq!(PregIndex(3).checked_sub(PregIndex(2)), Ok(PregIndex(1)));
        assert!(PregIndex(0).checked_sub(PregIndex(1)).is_err());

        assert_eq!(
            MatmulAccIndex(1).checked_add(MatmulAccIndex(2)),
            Ok(MatmulAccIndex(3))
        );
        assert!(
            MatmulAccIndex(u8::MAX)
                .checked_add(MatmulAccIndex(1))
                .is_err()
        );
        assert_eq!(
            MatmulAccIndex(3).checked_sub(MatmulAccIndex(2)),
            Ok(MatmulAccIndex(1))
        );
        assert!(MatmulAccIndex(0).checked_sub(MatmulAccIndex(1)).is_err());

        let feat_id = TpuRuntimeAbiFeatureId::from(0x10_u32);
        let feat_ver = TpuRuntimeAbiFeatureVersion::from(131_077_u32);
        assert_eq!(u32::from(feat_id), 0x10);
        assert_eq!(u32::from(feat_ver), 131_077);
        assert_eq!(feat_id.to_string(), "0x10");
        assert_eq!(feat_ver.to_string(), "131077");
        assert_ne!(format!("{feat_id:?}:{feat_ver:?}"), "");

        let pjrt_v = PjrtApiVersion::new(0, 119);
        assert_eq!(pjrt_v, PjrtApiVersion::V0_119);
        assert_eq!(pjrt_v.to_string(), "0.119");
        assert_eq!(PjrtApiVersion::parse(" 0.119 "), Ok(PjrtApiVersion::V0_119));
        assert!(PjrtApiVersion::parse("119").is_err());
        assert!(PjrtApiVersion::parse("x.119").is_err());
        assert!(PjrtApiVersion::parse("0.y").is_err());
        assert!(PjrtApiVersion::V0_119.is_compatible_with_host(PjrtApiVersion::V0_117));
        assert!(PjrtApiVersion::V0_119.is_compatible_with_host(PjrtApiVersion::V0_119));
        assert!(!PjrtApiVersion::V0_119.is_compatible_with_host(PjrtApiVersion::new(0, 53)));
        assert!(!PjrtApiVersion::V0_119.is_compatible_with_host(PjrtApiVersion::new(0, 120)));
        assert!(!PjrtApiVersion::V0_119.is_compatible_with_host(PjrtApiVersion::new(1, 119)));

        assert_eq!(LibTpuReleaseVersion::V0_0_53_1.to_string(), "0.0.53.1");
        assert_eq!(LibTpuReleaseVersion::V0_0_53_2.to_string(), "0.0.53.2");
        assert_eq!(LibTpuReleaseVersion::V0_0_54.to_string(), "0.0.54");
        assert!(LibTpuReleaseVersion::V0_0_54 > LibTpuReleaseVersion::V0_0_53_2);
        assert_eq!(
            LibTpuReleaseVersion::parse("0.0.53.2"),
            Ok(LibTpuReleaseVersion::V0_0_53_2)
        );
        assert_eq!(
            LibTpuReleaseVersion::parse("0.0.54"),
            Ok(LibTpuReleaseVersion::V0_0_54)
        );
        assert!(LibTpuReleaseVersion::parse("0.0").is_err());
        assert!(LibTpuReleaseVersion::parse("0.0.x").is_err());
        assert!(LibTpuReleaseVersion::parse("0.0.53.x").is_err());
        assert!(LibTpuReleaseVersion::parse("0.0.54.1.2").is_err());
        assert_ne!(
            format!(
                "{:?}:{:?}",
                PjrtApiVersion::V0_119,
                LibTpuReleaseVersion::V0_0_54
            ),
            ""
        );

        let p_idx = ParameterSlotIndex::from(2_u32);
        let o_idx = OutputSlotIndex::from(1_u32);
        assert_eq!(p_idx.as_usize(), 2);
        assert_eq!(o_idx.as_usize(), 1);
        assert_eq!(u32::from(p_idx), 2);
        assert_eq!(u32::from(o_idx), 1);
        assert_eq!(
            p_idx.checked_add(ParameterSlotIndex(1)),
            Ok(ParameterSlotIndex(3))
        );
        assert!(
            ParameterSlotIndex(u32::MAX)
                .checked_add(ParameterSlotIndex(1))
                .is_err()
        );
        assert_eq!(
            p_idx.checked_sub(ParameterSlotIndex(1)),
            Ok(ParameterSlotIndex(1))
        );
        assert!(
            ParameterSlotIndex(0)
                .checked_sub(ParameterSlotIndex(1))
                .is_err()
        );
        assert_eq!(
            o_idx.checked_add(OutputSlotIndex(2)),
            Ok(OutputSlotIndex(3))
        );
        assert!(
            OutputSlotIndex(u32::MAX)
                .checked_add(OutputSlotIndex(1))
                .is_err()
        );
        assert_eq!(
            o_idx.checked_sub(OutputSlotIndex(1)),
            Ok(OutputSlotIndex(0))
        );
        assert!(OutputSlotIndex(0).checked_sub(OutputSlotIndex(1)).is_err());

        let pair = BufferDonationPair::new(p_idx, o_idx, true);
        assert!(pair.must_alias);
        assert_eq!(pair.to_string(), "param_2 -> out_1 (must_alias=true)");
        assert_ne!(format!("{pair:?}"), "");

        let epoch = CollectiveBarrierEpoch::from(9_u64);
        assert_eq!(u64::from(epoch.next_wrapping()), 10);
        assert_eq!(
            epoch.checked_add(CollectiveBarrierEpoch(1)),
            Ok(CollectiveBarrierEpoch(10))
        );
        assert!(
            CollectiveBarrierEpoch(u64::MAX)
                .checked_add(CollectiveBarrierEpoch(1))
                .is_err()
        );
        assert_eq!(
            epoch.checked_sub(CollectiveBarrierEpoch(4)),
            Ok(CollectiveBarrierEpoch(5))
        );
        assert!(
            CollectiveBarrierEpoch(0)
                .checked_sub(CollectiveBarrierEpoch(1))
                .is_err()
        );
        assert_eq!(epoch.to_string(), "epoch_9");

        let ici_ep = IciRingEpochId::from(41_u64);
        assert_eq!(ici_ep.checked_next(), Ok(IciRingEpochId(42)));
        assert!(IciRingEpochId(u64::MAX).checked_next().is_err());
        assert_eq!(u64::from(ici_ep), 41);
        assert_eq!(IciRingEpochId(5) + IciRingEpochId(2), IciRingEpochId(7));
        assert_eq!(IciRingEpochId(5) - IciRingEpochId(2), IciRingEpochId(3));
        assert_eq!(ici_ep.to_string(), "ici_epoch_41");

        let r_target = RemoteSyncFlagTarget::new(ChipId(2), SyncFlagId(7));
        assert_eq!(r_target.peer_chip, ChipId(2));
        assert_eq!(r_target.flag, SyncFlagId(7));
        assert_eq!(r_target.to_string(), "chip_2:sflag_7");
        assert_ne!(format!("{r_target:?}"), "");

        let htok = HibMailboxAuthToken::from(0xCAFE_BABE_u64);
        assert_eq!(htok.as_u64(), 0xCAFE_BABE);
        assert_eq!(u64::from(htok), 0xCAFE_BABE);
        assert_ne!(htok.to_string(), "");

        assert!(AmxTileRegIndex::new(8).is_err());
        let treg = AmxTileRegIndex::new(7).unwrap_or(AmxTileRegIndex(0));
        assert_eq!(treg.as_u8(), 7);
        assert_eq!(u8::from(treg), 7);
        assert_eq!(AmxTileRegIndex::from(7_u8), treg);
        assert_eq!(treg.to_string(), "tmm7");

        assert!(TcScOverlapSemaphorePair::new(SyncFlagId(3), SyncFlagId(3)).is_err());
        let sem = TcScOverlapSemaphorePair::new(SyncFlagId(2), SyncFlagId(5)).unwrap_or(
            TcScOverlapSemaphorePair {
                tc_ready_flag: SyncFlagId(0),
                sc_done_flag: SyncFlagId(1),
            },
        );
        assert_eq!(sem.tc_ready_flag, SyncFlagId(2));
        assert_eq!(sem.sc_done_flag, SyncFlagId(5));
        assert_ne!(sem.to_string(), "");

        let pod_coord = MultiSlicePodCoordinate::new(
            SliceId(1),
            HostId(4),
            crate::types::ChipCoordinates::new(2, 3, 1),
        );
        assert_eq!(pod_coord.slice_id, SliceId(1));
        assert_eq!(pod_coord.host_id, HostId(4));
        assert_eq!(pod_coord.to_string(), "slice_1:host_4:(2, 3, 1)");

        let q_head =
            HibCommandQueueHead::from(4_u32) + HibCommandQueueHead(2) - HibCommandQueueHead(1);
        let q_tail =
            HibCommandQueueTail::from(8_u32) + HibCommandQueueTail(1) - HibCommandQueueTail(1);
        let db_epoch = HibDoorbellEpoch::from(100_u64) + HibDoorbellEpoch(5) - HibDoorbellEpoch(5);
        assert_eq!(q_head.as_u32(), 5);
        assert_eq!(u32::from(q_head), 5);
        assert_eq!(q_head.to_string(), "hib_head_5");
        assert_eq!(q_tail.as_u32(), 8);
        assert_eq!(u32::from(q_tail), 8);
        assert_eq!(q_tail.to_string(), "hib_tail_8");
        assert_eq!(db_epoch.as_u64(), 100);
        assert_eq!(u64::from(db_epoch), 100);
        assert_eq!(db_epoch.to_string(), "hib_epoch_100");

        let h_rank = PodSliceHostRank::from(3_u32) + PodSliceHostRank(1) - PodSliceHostRank(1);
        assert_eq!(h_rank.as_u32(), 3);
        assert_eq!(u32::from(h_rank), 3);
        assert_eq!(PodSliceHostRank::default().as_u32(), 0);
        assert_eq!(h_rank.to_string(), "pod_host_rank_3");

        let p_bytes = PodCollectivePayloadBytes::from(16_777_216_u64)
            + PodCollectivePayloadBytes(64)
            - PodCollectivePayloadBytes(64);
        assert_eq!(p_bytes.as_u64(), 16_777_216);
        assert_eq!(u64::from(p_bytes), 16_777_216);
        assert_eq!(PodCollectivePayloadBytes::default().as_u64(), 0);
        assert_eq!(p_bytes.to_string(), "16777216_pod_bytes");
    }
}
