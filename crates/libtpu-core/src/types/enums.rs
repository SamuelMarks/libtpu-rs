//! Runtime, PJRT, DMA, collective, routing, compilation, and memory space enumerations.
//!
//! Defines strongly-typed enumerations for host commands ([`HostCommandOpcode`]), DMA directions
//! ([`DmaDirection`]), tiling specs ([`TilingKind`]), collective reductions and operations
//! ([`CollectiveReductionOp`], [`CollectiveOpKind`]), ICI routing ([`RoutingStrategy`]),
//! Megascale transports ([`MegascaleTransportType`]), compilation stages ([`CompilationPhase`]),
//! PJRT extensions/values/semantics ([`PjrtExtensionType`], [`PjrtValueType`], [`HostBufferSemantics`]),
//! lifecycle states ([`BufferState`], [`ExecutableState`], [`ProfilerState`], [`EmbeddingEnginePhase`]),
//! and device memory spaces ([`MemoryKind`]).

use crate::error::{LibTpuError, LibTpuResult};
use crate::types::element::ElementType;
use derive_more::{Add, Display, From, Into, Sub};
use num_enum::{IntoPrimitive, TryFromPrimitive};

/// Hardware-to-host command opcode (`tpu.HostCommandOpcodeProto` / `TN_QUEUE_CONTINUATION`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Display, IntoPrimitive, TryFromPrimitive)]
pub enum HostCommandOpcode {
    /// Unspecified / no-op host command (`0`).
    #[display("HOST_COMMAND_UNSPECIFIED")]
    Unspecified = 0,
    /// Invoke a registered Python or C++ host callback (`1`).
    #[display("HOST_CALLBACK")]
    HostCallback = 1,
    /// Dequeue next tensor batch from host infeed queue (`2`).
    #[display("INFEED_DEQUEUE")]
    InfeedDequeue = 2,
    /// Enqueue device tensor payload into host outfeed queue (`3`).
    #[display("OUTFEED_ENQUEUE")]
    OutfeedEnqueue = 3,
    /// Emit a device-side `tpu.trace` or debug print message (`4`).
    #[display("DEVICE_PRINT")]
    DevicePrint = 4,
    /// Signal a device-side assertion trap (`5`).
    #[display("DEVICE_ASSERT")]
    DeviceAssert = 5,
    /// Execute a cross-host barrier synchronization (`6`).
    #[display("RENDEZVOUS_BARRIER")]
    RendezvousBarrier = 6,
    /// Resolve dynamic slice / dynamic update slice offsets on host (`7`).
    #[display("DYNAMIC_SLICE_RESOLVE")]
    DynamicSliceResolve = 7,
    /// Resume `TN_QUEUE_CONTINUATION` after host offloading completion (`8`).
    #[display("QUEUE_CONTINUATION")]
    QueueContinuation = 8,
}

/// Hardware DMA transfer direction (`DmaDirection`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Display, IntoPrimitive, TryFromPrimitive)]
pub enum DmaDirection {
    /// Host RAM to Device HBM/VMEM (`0`).
    #[display("HostToDevice")]
    HostToDevice = 0,
    /// Device HBM/VMEM to Host RAM (`1`).
    #[display("DeviceToHost")]
    DeviceToHost = 1,
    /// Intra-chip Device-to-Device HBM/VMEM copy (`2`).
    #[display("DeviceToDevice")]
    DeviceToDevice = 2,
    /// Cross-chip Inter-Chip Interconnect (ICI) remote DMA (`3`).
    #[display("IciRemote")]
    IciRemote = 3,
}

/// Hardware tiling layout classification (`TilingKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display)]
pub enum TilingKind {
    /// Linear untiled layout (`Linear`).
    #[display("Linear")]
    Linear,
    /// Standard 2D TPU `(8, 128)` tile (`Tile8x128`).
    #[display("Tile8x128")]
    Tile8x128,
    /// Sub-byte 3D TPU `(2, 4, 128)` tile (`Tile2x4x128`).
    #[display("Tile2x4x128")]
    Tile2x4x128,
    /// User-specified custom tile (`CustomTile`).
    #[display("CustomTile")]
    CustomTile,
}

/// Type alias for [`TilingKind`] (`TilingSpec`).
pub type TilingSpec = TilingKind;

/// Collective reduction operation kind (`CollectiveReductionOp`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Display)]
pub enum CollectiveReductionOp {
    /// Elementwise sum reduction (`0`).
    #[default]
    #[display("SUM")]
    Sum = 0,
    /// Elementwise product reduction (`1`).
    #[display("PRODUCT")]
    Product = 1,
    /// Elementwise minimum reduction (`2`).
    #[display("MIN")]
    Min = 2,
    /// Elementwise maximum reduction (`3`).
    #[display("MAX")]
    Max = 3,
}

/// Type alias for [`CollectiveReductionOp`] (`ReductionKind`).
pub type ReductionKind = CollectiveReductionOp;

impl CollectiveReductionOp {
    /// Converts a raw integer code into a [`CollectiveReductionOp`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw integer discriminant (`0..=3`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidReductionOp`] if `raw` is outside `0..=3`.
    pub const fn from_raw(raw: i32) -> LibTpuResult<Self> {
        match raw {
            0 => Ok(Self::Sum),
            1 => Ok(Self::Product),
            2 => Ok(Self::Min),
            3 => Ok(Self::Max),
            _ => Err(LibTpuError::InvalidReductionOp { raw_op: raw }),
        }
    }

    /// Returns the raw integer discriminant of this [`CollectiveReductionOp`].
    #[must_use]
    pub const fn as_raw(self) -> i32 {
        self as i32
    }
}

/// Memory layout discriminant (`PJRT_Buffer_MemoryLayout_Type`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display)]
pub enum MemoryLayoutType {
    /// Tiled layout (`0`).
    #[display("Tiled")]
    Tiled = 0,
    /// Strides layout (`1`).
    #[display("Strides")]
    Strides = 1,
}

/// Host buffer ownership semantics (`PJRT_HostBufferSemantics`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display)]
pub enum HostBufferSemantics {
    /// Host buffer is valid only during the `PJRT_Client_BufferFromHostBuffer` call (`0`).
    #[display("ImmutableOnlyDuringCall")]
    ImmutableOnlyDuringCall = 0,
    /// Host buffer remains valid until `done_with_host_buffer` event completes (`1`).
    #[display("ImmutableUntilTransferCompletes")]
    ImmutableUntilTransferCompletes = 1,
    /// Zero-copy immutable host buffer (`2`).
    #[display("ImmutableZeroCopy")]
    ImmutableZeroCopy = 2,
    /// Mutable zero-copy buffer (`3`).
    #[display("MutableZeroCopy")]
    MutableZeroCopy = 3,
}

impl HostBufferSemantics {
    /// Converts a raw `PJRT_HostBufferSemantics` discriminant (`0..=3`) into [`HostBufferSemantics`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw `i32` semantics discriminant from `PJRT_Client_BufferFromHostBuffer_Args`.
    #[must_use]
    pub const fn from_raw(raw: i32) -> Self {
        match raw {
            1 => Self::ImmutableUntilTransferCompletes,
            2 => Self::ImmutableZeroCopy,
            3 => Self::MutableZeroCopy,
            _ => Self::ImmutableOnlyDuringCall,
        }
    }

    /// Selects the [`crate::types::HostBufferPinMode`] for an H2D transfer of `byte_len` bytes.
    ///
    /// # Arguments
    ///
    /// * `byte_len` - Unpadded tensor byte size.
    /// * `is_contiguous_page_aligned` - Whether the host buffer is compact row-major and `4 KiB`-aligned.
    #[must_use]
    pub const fn select_pin_mode(
        self,
        byte_len: usize,
        is_contiguous_page_aligned: bool,
    ) -> crate::types::HostBufferPinMode {
        match self {
            Self::ImmutableZeroCopy | Self::MutableZeroCopy if is_contiguous_page_aligned => {
                crate::types::HostBufferPinMode::ZeroCopyBorrowed
            }
            _ if byte_len >= 16_777_216 => crate::types::HostBufferPinMode::ParallelHugepagePinned,
            _ => crate::types::HostBufferPinMode::BounceSlabStaged,
        }
    }
}

/// PJRT extension type discriminant (`PJRT_Extension_Type`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display)]
pub enum PjrtExtensionType {
    /// `PJRT_Profiler_Extension` (`1`).
    #[display("Profiler")]
    Profiler = 1,
    /// `PJRT_Layouts_Extension` (`6`).
    #[display("Layouts")]
    Layouts = 6,
    /// `PJRT_MemoryDescriptions_Extension` (`7`).
    #[display("MemoryDescriptions")]
    MemoryDescriptions = 7,
    /// `PJRT_RawBuffer_Extension` (`8`).
    #[display("RawBuffer")]
    RawBuffer = 8,
    /// `PJRT_PhaseCompile_Extension` (`9`).
    #[display("PhaseCompile")]
    PhaseCompile = 9,
    /// `PJRT_ExecutableMetadata_Extension` (`11`).
    #[display("ExecutableMetadata")]
    ExecutableMetadata = 11,
    /// `PJRT_CrossHostTransfers_Extension` (`12`).
    #[display("CrossHostTransfers")]
    CrossHostTransfers = 12,
    /// `PJRT_Callback_Extension` (`14`).
    #[display("Callback")]
    Callback = 14,
    /// `PJRT_TpuTopology_Extension` (`16`).
    #[display("TpuTopology")]
    TpuTopology = 16,
    /// `PJRT_TpuExecutable_Extension` (`17`).
    #[display("TpuExecutable")]
    TpuExecutable = 17,
    /// `PJRT_Megascale_Extension` (`18`).
    #[display("Megascale")]
    Megascale = 18,
    /// `PJRT_Shardings_Extension` (`19`).
    #[display("Shardings")]
    Shardings = 19,
    /// `PJRT_AbiVersion_Extension` (`20`).
    #[display("AbiVersion")]
    AbiVersion = 20,
    /// `PJRT_Collectives_Extension` (`25`).
    #[display("Collectives")]
    Collectives = 25,
    /// `PJRT_MultiSlice_Extension` (`26`).
    #[display("MultiSlice")]
    MultiSlice = 26,
    /// `PJRT_HostMemoryAllocator_Extension` (`28`).
    #[display("HostMemoryAllocator")]
    HostMemoryAllocator = 28,
    /// `PJRT_XlaTransform_Extension` (`29`).
    #[display("XlaTransform")]
    XlaTransform = 29,
}

/// PJRT named attribute value type (`PJRT_NamedValue_Type`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display)]
pub enum PjrtValueType {
    /// UTF-8 string value (`0`).
    #[display("String")]
    String = 0,
    /// 64-bit signed integer (`1`).
    #[display("Int64")]
    Int64 = 1,
    /// 64-bit signed integer array (`2`).
    #[display("Int64List")]
    Int64List = 2,
    /// 32-bit IEEE float (`3`).
    #[display("Float")]
    Float = 3,
    /// Boolean flag (`4`).
    #[display("Bool")]
    Bool = 4,
}

/// Multi-device collective operation classification (`CollectiveOpKind`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display)]
pub enum CollectiveOpKind {
    /// `AllReduce` across replicas/partitions (`0`).
    #[display("AllReduce")]
    AllReduce = 0,
    /// `ReduceScatter` across replicas/partitions (`1`).
    #[display("ReduceScatter")]
    ReduceScatter = 1,
    /// `AllGather` across replicas/partitions (`2`).
    #[display("AllGather")]
    AllGather = 2,
    /// `CollectivePermute` point-to-point permutation (`3`).
    #[display("CollectivePermute")]
    CollectivePermute = 3,
    /// `AllToAll` transpose exchange (`4`).
    #[display("AllToAll")]
    AllToAll = 4,
}

/// ICI torus routing strategy (`RoutingStrategy`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display)]
pub enum RoutingStrategy {
    /// Deterministic dimension-ordered X-Y-Z routing (`0`).
    #[display("DimensionOrder")]
    DimensionOrder = 0,
    /// Congestion-aware adaptive routing (`1`).
    #[display("Adaptive")]
    Adaptive = 1,
    /// Minimal hop routing (`2`).
    #[display("Minimal")]
    Minimal = 2,
}

/// Type alias for [`RoutingStrategy`] (`IciRoutingStrategy`).
pub type IciRoutingStrategy = RoutingStrategy;

/// Megascale multi-slice transport layer (`MegascaleTransportType`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display)]
pub enum MegascaleTransportType {
    /// Data Center Network TCP/IP (`0`).
    #[display("DcnTcp")]
    DcnTcp = 0,
    /// RDMA over Converged Ethernet v2 (`1`).
    #[display("RoceV2")]
    RoceV2 = 1,
    /// Direct Optical Inter-Chip Interconnect (`2`).
    #[display("IciOptical")]
    IciOptical = 2,
}

/// Phased compilation stage (`CompilationPhase`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display)]
pub enum CompilationPhase {
    /// Stage 0: HLO verification (`0`).
    #[display("hlo_verification")]
    HloVerification = 0,
    /// Stage 1: TPU tile layout assignment (`1`).
    #[display("tpu_layout_assignment")]
    TpuLayoutAssignment = 1,
    /// Stage 2: HBM/VMEM memory planning (`2`).
    #[display("tpu_memory_planning")]
    TpuMemoryPlanning = 2,
    /// Stage 3: VLIW instruction bundle emission (`3`).
    #[display("vliw_bundle_emission")]
    VliwBundleEmission = 3,
    /// Stage 4: Binary executable serialization (`4`).
    #[display("binary_serialization")]
    BinarySerialization = 4,
}

/// Lifecycle state of a PJRT buffer (`BufferState`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display)]
pub enum BufferState {
    /// Active HBM buffer allocation (`0`).
    #[display("Allocated")]
    Allocated = 0,
    /// Unfulfilled alias placeholder (`1`).
    #[display("AliasPending")]
    AliasPending = 1,
    /// Deleted or donated buffer (`2`).
    #[display("Deleted")]
    Deleted = 2,
}

/// Lifecycle state of a PJRT loaded executable (`ExecutableState`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display)]
pub enum ExecutableState {
    /// Loaded and ready to execute (`0`).
    #[display("Loaded")]
    Loaded = 0,
    /// Deleted from device memory (`1`).
    #[display("Deleted")]
    Deleted = 1,
}

/// Lifecycle state of a TPU profiler session (`ProfilerState`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display)]
pub enum ProfilerState {
    /// Inactive profiler (`0`).
    #[display("Idle")]
    Idle = 0,
    /// Actively recording trace events (`1`).
    #[display("Recording")]
    Recording = 1,
}

/// Lifecycle phase of the `SparseCore` TPU embedding engine (`EmbeddingEnginePhase`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display)]
pub enum EmbeddingEnginePhase {
    /// Uninitialized engine (`0`).
    #[display("Uninitialized")]
    Uninitialized = 0,
    /// Partitioner executed (`1`).
    #[display("Partitioned")]
    Partitioned = 1,
    /// HBM memory configured and collated (`2`).
    #[display("MemoryConfigured")]
    MemoryConfigured = 2,
    /// Hosts connected and engine finalized (`3`).
    #[display("Finalized")]
    Finalized = 3,
}

/// TPU memory space classification (`PJRT_Memory_Kind`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display, TryFromPrimitive, IntoPrimitive)]
pub enum MemoryKind {
    /// High-Bandwidth Memory (`"device"`, ID `0`).
    #[display("device")]
    DeviceHbm = 0,
    /// DMA-pinned host memory (`"pinned_host"`, ID `1`).
    #[display("pinned_host")]
    PinnedHost = 1,
    /// Unpinned host system memory (`"unpinned_host"`, ID `2`).
    #[display("unpinned_host")]
    UnpinnedHost = 2,
    /// On-chip Vector Memory (`"vmem"`, ID `3`).
    #[display("vmem")]
    Vmem = 3,
    /// On-chip Scalar Memory (`"smem"`, ID `4`).
    #[display("smem")]
    Smem = 4,
    /// On-chip Collective Memory (`"cmem"`, ID `5`).
    #[display("cmem")]
    Cmem = 5,
}

/// Type alias for [`MemoryKind`] (`MemorySpaceKind`).
pub type MemorySpaceKind = MemoryKind;

impl MemoryKind {
    /// Returns the static string identifier expected by PJRT (`PJRT_Memory_Kind`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DeviceHbm => "device",
            Self::PinnedHost => "pinned_host",
            Self::UnpinnedHost => "unpinned_host",
            Self::Vmem => "vmem",
            Self::Smem => "smem",
            Self::Cmem => "cmem",
        }
    }

    /// Returns the numeric kind ID (`PJRT_Memory_Kind_Id`).
    #[must_use]
    pub const fn kind_id(self) -> i32 {
        self as i32
    }
}

/// Matrix Multiply Unit (`MXU`) operand precision mode (`MxuPrecisionMode`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum MxuPrecisionMode {
    /// Standard 16-bit Brain Float (`BF16`, `0`).
    #[default]
    #[display("bf16")]
    Bf16 = 0,
    /// Multi-pass IEEE-754 32-bit float (`F32`, `1`).
    #[display("f32")]
    F32 = 1,
    /// 8-bit signed integer (`INT8`, `2`).
    #[display("int8")]
    Int8 = 2,
    /// 8-bit float `E4M3FN` (`FP8_E4M3FN`, `3`).
    #[display("fp8_e4m3fn")]
    Fp8E4M3Fn = 3,
    /// 8-bit float `E5M2` (`FP8_E5M2`, `4`).
    #[display("fp8_e5m2")]
    Fp8E5M2 = 4,
    /// 4-bit signed integer (`INT4`, `5`).
    #[display("int4")]
    Int4 = 5,
    /// 4-bit float `E2M1FN` (`FP4_E2M1FN`, `6`).
    #[display("fp4_e2m1fn")]
    Fp4E2M1Fn = 6,
}

impl MxuPrecisionMode {
    /// Converts a raw 8-bit precision discriminant into [`MxuPrecisionMode`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw precision code (`0..=6`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::Bf16,
            1 => Self::F32,
            2 => Self::Int8,
            3 => Self::Fp8E4M3Fn,
            4 => Self::Fp8E5M2,
            5 => Self::Int4,
            _ => Self::Fp4E2M1Fn,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`MxuPrecisionMode`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Asynchronous DMA and ICI collective slot opcode (`DmaOpcode`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum DmaOpcode {
    /// No-op DMA slot (`0`).
    #[default]
    #[display("noop")]
    Noop = 0,
    /// Asynchronous HBM-to-VMEM prefetch transfer (`1`).
    #[display("hbm_to_vmem")]
    HbmToVmem = 1,
    /// Asynchronous VMEM-to-HBM writeback transfer (`2`).
    #[display("vmem_to_hbm")]
    VmemToHbm = 2,
    /// On-chip VMEM-to-VMEM scratchpad copy (`3`).
    #[display("vmem_to_vmem")]
    VmemToVmem = 3,
    /// Asynchronous HBM-to-SMEM scalar table load (`4`).
    #[display("hbm_to_smem")]
    HbmToSmem = 4,
    /// Inter-Chip Interconnect (`ICI`) remote DMA send (`5`).
    #[display("ici_remote_send")]
    IciRemoteSend = 5,
    /// Inter-Chip Interconnect (`ICI`) remote DMA receive (`6`).
    #[display("ici_remote_recv")]
    IciRemoteRecv = 6,
    /// Hardware `AllReduce` collective (`7`).
    #[display("all_reduce")]
    AllReduce = 7,
    /// Hardware `AllGather` collective (`8`).
    #[display("all_gather")]
    AllGather = 8,
    /// Hardware `ReduceScatter` collective (`9`).
    #[display("reduce_scatter")]
    ReduceScatter = 9,
    /// Hardware `AllToAll` collective (`10`).
    #[display("all_to_all")]
    AllToAll = 10,
    /// Hardware `CollectivePermute` point-to-point exchange (`11`).
    #[display("collective_permute")]
    CollectivePermute = 11,
}

impl DmaOpcode {
    /// Converts a raw 8-bit DMA opcode into [`DmaOpcode`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw DMA opcode byte (`0..=11`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::Noop,
            1 => Self::HbmToVmem,
            2 => Self::VmemToHbm,
            3 => Self::VmemToVmem,
            4 => Self::HbmToSmem,
            5 => Self::IciRemoteSend,
            6 => Self::IciRemoteRecv,
            7 => Self::AllReduce,
            8 => Self::AllGather,
            9 => Self::ReduceScatter,
            10 => Self::AllToAll,
            _ => Self::CollectivePermute,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`DmaOpcode`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// XLA `MemorySpaceAssignment` memory space color (`MemorySpaceColor`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum MemorySpaceColor {
    /// Default High-Bandwidth Memory (`HBM`, color `0`).
    #[default]
    #[display("HBM")]
    Hbm = 0,
    /// Alternate on-chip Vector Memory (`VMEM`, color `1`).
    #[display("VMEM")]
    Vmem = 1,
    /// On-chip Scalar Memory (`SMEM`, color `2`).
    #[display("SMEM")]
    Smem = 2,
    /// On-chip Collective Memory (`CMEM`, color `3`).
    #[display("CMEM")]
    Cmem = 3,
    /// Pinned host memory for host-offloading (`HOST_PINNED`, color `4`).
    #[display("HOST_PINNED")]
    HostPinned = 4,
}

impl MemorySpaceColor {
    /// Converts a raw 8-bit memory space color into [`MemorySpaceColor`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw memory space color (`0..=4`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::Hbm,
            1 => Self::Vmem,
            2 => Self::Smem,
            3 => Self::Cmem,
            _ => Self::HostPinned,
        }
    }

    /// Returns the raw 8-bit color index of this [`MemorySpaceColor`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// `TensorCore` Scalar ALU (`S0` / `S1`) instruction opcode (`ScalarAluOpcode`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum ScalarAluOpcode {
    /// Scalar no-op (`0`).
    #[default]
    #[display("s.nop")]
    Noop = 0,
    /// Move 32-bit immediate into scalar register (`1`).
    #[display("s.mov_imm")]
    MovImm = 1,
    /// 64-bit unsigned integer addition (`2`).
    #[display("s.add_u64")]
    AddU64 = 2,
    /// 64-bit unsigned integer subtraction (`3`).
    #[display("s.sub_u64")]
    SubU64 = 3,
    /// 64-bit unsigned integer multiplication (`4`).
    #[display("s.mul_u64")]
    MulU64 = 4,
    /// Unsigned less-than comparison setting predicate register (`5`).
    #[display("s.cmp_lt")]
    CmpLt = 5,
    /// PC-relative conditional branch on predicate register (`6`).
    #[display("s.branch_cond")]
    BranchCond = 6,
    /// Program halt (`7`).
    #[display("s.halt")]
    Halt = 7,
    /// Wait on hardware `SyncFlag` threshold (`8`).
    #[display("s.wait_sync_flag")]
    WaitSyncFlag = 8,
    /// Fused scalar iota/concatenate address arithmetic (`9`).
    #[display("s.add_iota_concat")]
    AddIotaConcat = 9,
}

impl ScalarAluOpcode {
    /// Converts a raw 8-bit scalar ALU opcode into [`ScalarAluOpcode`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw scalar ALU opcode (`0..=9`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::Noop,
            1 => Self::MovImm,
            2 => Self::AddU64,
            3 => Self::SubU64,
            4 => Self::MulU64,
            5 => Self::CmpLt,
            6 => Self::BranchCond,
            7 => Self::Halt,
            8 => Self::WaitSyncFlag,
            _ => Self::AddIotaConcat,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`ScalarAluOpcode`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Distributed `tensorflow.CoordinationService` RPC method identifier (`CoordinationOpcode`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum CoordinationOpcode {
    /// `RegisterTask` (`1`).
    #[default]
    #[display("RegisterTask")]
    RegisterTask = 1,
    /// `Heartbeat` (`2`).
    #[display("Heartbeat")]
    Heartbeat = 2,
    /// `WaitForAllTasks` (`3`).
    #[display("WaitForAllTasks")]
    WaitForAllTasks = 3,
    /// `ShutdownTask` (`4`).
    #[display("ShutdownTask")]
    ShutdownTask = 4,
    /// `ResetTask` (`5`).
    #[display("ResetTask")]
    ResetTask = 5,
    /// `ReportErrorToTask` (`6`).
    #[display("ReportErrorToTask")]
    ReportErrorToTask = 6,
    /// `ReportErrorToService` (`7`).
    #[display("ReportErrorToService")]
    ReportErrorToService = 7,
    /// `GetTaskState` (`8`).
    #[display("GetTaskState")]
    GetTaskState = 8,
    /// `InsertKeyValue` (`9`).
    #[display("InsertKeyValue")]
    InsertKeyValue = 9,
    /// `GetKeyValue` (`10`).
    #[display("GetKeyValue")]
    GetKeyValue = 10,
    /// `TryGetKeyValue` (`11`).
    #[display("TryGetKeyValue")]
    TryGetKeyValue = 11,
    /// `GetKeyValueDir` (`12`).
    #[display("GetKeyValueDir")]
    GetKeyValueDir = 12,
    /// `IncrementKeyValue` (`13`).
    #[display("IncrementKeyValue")]
    IncrementKeyValue = 13,
    /// `DeleteKeyValue` (`14`).
    #[display("DeleteKeyValue")]
    DeleteKeyValue = 14,
    /// `Barrier` (`15`).
    #[display("Barrier")]
    Barrier = 15,
    /// `CancelBarrier` (`16`).
    #[display("CancelBarrier")]
    CancelBarrier = 16,
    /// `GetAliveTasks` (`17`).
    #[display("GetAliveTasks")]
    GetAliveTasks = 17,
    /// `PollForError` (`18`).
    #[display("PollForError")]
    PollForError = 18,
}

/// Type alias for [`CoordinationOpcode`] (`CoordinationMethodId`).
pub type CoordinationMethodId = CoordinationOpcode;

/// Floating-point contraction rounding and accumulation mode (`PrecisionMode`) mapped 1:1 from
/// `OpenXLA` `xla::PrecisionConfig::Precision` (`0..=2`) and `#stablehlo<precision ...>` attributes.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum PrecisionMode {
    /// `OpenXLA` `DEFAULT` (`0`): rounds `F32` inputs to IEEE-754 round-to-nearest-even `BF16`
    /// prior to `F32` systolic accumulation (exact Cloud TPU MXU default hardware behavior).
    #[default]
    #[display("DEFAULT")]
    DefaultBf16 = 0,
    /// `OpenXLA` `HIGH` (`1`): decomposes `F32` operands into `hi_bf16 + lo_bf16` (`3`-pass / `6`-pass
    /// BF16 systolic FMA algorithm) with `F32` accumulation.
    #[display("HIGH")]
    HighBf16ThreePass = 1,
    /// `OpenXLA` `HIGHEST` (`2`): full IEEE-754 `F32` FMA accumulation (`jax.lax.Precision.HIGHEST`).
    #[display("HIGHEST")]
    HighestF32 = 2,
    /// Full IEEE-754 `F64` double-precision contraction (`ExactF64`).
    #[display("EXACT_F64")]
    ExactF64 = 3,
}

impl PrecisionMode {
    /// Maps an `OpenXLA` `xla::PrecisionConfig::Precision` protobuf integer (`0` = `DEFAULT`,
    /// `1` = `HIGH`, `2` = `HIGHEST`) and operand [`ElementType`] to a [`PrecisionMode`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw `xla::PrecisionConfig::Precision` discriminant (`0..=2`).
    /// * `elem_type` - Operand [`ElementType`] (`F64` promotes to [`Self::ExactF64`]).
    #[must_use]
    pub const fn from_xla_precision_proto(raw: i32, elem_type: ElementType) -> Self {
        if matches!(elem_type, ElementType::F64 | ElementType::C128) {
            return Self::ExactF64;
        }
        match raw {
            0 => Self::DefaultBf16,
            1 => Self::HighBf16ThreePass,
            _ => Self::HighestF32,
        }
    }

    /// Parses a textual `StableHLO` `#stablehlo<precision ...>` attribute token into [`PrecisionMode`].
    ///
    /// # Arguments
    ///
    /// * `token` - Case-insensitive precision token (`"DEFAULT"`, `"HIGH"`, `"HIGHEST"`, `"EXACT_F64"`).
    /// * `elem_type` - Operand [`ElementType`] (`F64` promotes to [`Self::ExactF64`]).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `token` is not a recognized precision level.
    pub fn from_stablehlo_attr(token: &str, elem_type: ElementType) -> LibTpuResult<Self> {
        if matches!(elem_type, ElementType::F64 | ElementType::C128) {
            return Ok(Self::ExactF64);
        }
        match token.trim().to_ascii_uppercase().as_str() {
            "DEFAULT" => Ok(Self::DefaultBf16),
            "HIGH" => Ok(Self::HighBf16ThreePass),
            "HIGHEST" => Ok(Self::HighestF32),
            "EXACT_F64" | "F64" => Ok(Self::ExactF64),
            other => Err(LibTpuError::InvalidArgument {
                parameter: "precision_config",
                reason: format!("unrecognized StableHLO precision token '{other}'"),
            }),
        }
    }

    /// Returns the raw 8-bit discriminant of this [`PrecisionMode`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }

    /// Resolves an `OpenXLA` `PrecisionConfig` protobuf (`operand_precision` list and `algorithm`
    /// enum) and operand [`ElementType`] into a [`PrecisionMode`].
    ///
    /// # Arguments
    ///
    /// * `operand_precision` - Slice of `xla::PrecisionConfig::Precision` discriminants (`0..=2`).
    /// * `algorithm` - Raw `xla::PrecisionConfig::Algorithm` discriminant (`0..=15`).
    /// * `elem_type` - Operand [`ElementType`] (`F64` / `C128` promotes to [`Self::ExactF64`]).
    #[must_use]
    pub fn from_xla_precision_config(
        operand_precision: &[i32],
        algorithm: i32,
        elem_type: ElementType,
    ) -> Self {
        if matches!(elem_type, ElementType::F64 | ElementType::C128) {
            return Self::ExactF64;
        }
        match algorithm {
            5 | 6 => Self::DefaultBf16,
            7..=9 => Self::HighBf16ThreePass,
            10 | 11 | 13 => Self::HighestF32,
            12 => Self::ExactF64,
            _ => {
                let max_prec = operand_precision.iter().copied().max().unwrap_or(0);
                Self::from_xla_precision_proto(max_prec, elem_type)
            }
        }
    }
}

/// Compiler kernel-fusion region classification (`FusionKind`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum FusionKind {
    /// Elementwise unary/binary/ternary DAG loop fusion (`kLoop`).
    #[default]
    #[display("kLoop")]
    LoopElementwise = 0,
    /// Producer prologue + reduction + epilogue tile fusion (`kInput`).
    #[display("kInput")]
    InputReduction = 1,
    /// `DotGeneral` / `Convolution` contraction + bias/activation epilogue fusion (`kOutput`).
    #[display("kOutput")]
    OutputDotEpilogue = 2,
    /// Counter-based Threefry `2x32` / Philox round-chain + distribution fusion (`kThreefryPrng`).
    #[display("kThreefryPrng")]
    ThreefryPrngRoundChain = 3,
    /// `CHLO` minimax rational / Chebyshev polynomial evaluation fusion (`kChloPolynomial`).
    #[display("kChloPolynomial")]
    ChloChebyshevPolynomial = 4,
    /// Multi-output sibling consumer fusion sharing common producers (`kMultiOutput`).
    #[display("kMultiOutput")]
    MultiOutputSibling = 5,
}

impl FusionKind {
    /// Converts a raw 8-bit fusion discriminant into [`FusionKind`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw fusion discriminant (`0..=5`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::LoopElementwise,
            1 => Self::InputReduction,
            2 => Self::OutputDotEpilogue,
            3 => Self::ThreefryPrngRoundChain,
            4 => Self::ChloChebyshevPolynomial,
            _ => Self::MultiOutputSibling,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`FusionKind`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Strongly-typed compiler fusion region identifier (`FusionRegionId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("fusion_{_0}")]
pub struct FusionRegionId(pub u32);

impl FusionRegionId {
    /// Checked increment returning the next sequential [`FusionRegionId`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::NumericOverflow`] if `self.0 == u32::MAX`.
    pub const fn checked_next(self) -> LibTpuResult<Self> {
        match self.0.checked_add(1) {
            Some(next) => Ok(Self(next)),
            None => Err(LibTpuError::NumericOverflow {
                context: "FusionRegionId",
            }),
        }
    }
}

/// Strongly-typed `0.0.54` `libtpu.sdk.debug` diagnostic callback event classification (`DebugCallbackEventKind`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Display)]
pub enum DebugCallbackEventKind {
    /// Out-of-bounds memory access check failure (`is_bounds_check_fail`).
    #[default]
    #[display("is_bounds_check_fail")]
    BoundsCheckFail = 0,
    /// ASIC `CoreDump` capture event (`is_core_dump`).
    #[display("is_core_dump")]
    CoreDump = 1,
    /// `FusionDebugCallbackAttributes` kernel fusion trace event (`is_fusion`).
    #[display("is_fusion")]
    Fusion = 2,
    /// Inter-Chip Interconnect silent data corruption mismatch (`is_ici_sdc_mismatch`).
    #[display("is_ici_sdc_mismatch")]
    IciSdcMismatch = 3,
    /// Inter-Chip Interconnect SDC self-test diagnostic log (`is_ici_sdc_test_log`).
    #[display("is_ici_sdc_test_log")]
    IciSdcTestLog = 4,
    /// Inter-Chip Interconnect SDC timeout fault (`is_ici_sdc_timeout`).
    #[display("is_ici_sdc_timeout")]
    IciSdcTimeout = 5,
    /// `0.0.54` dense `MegascaleErrorDigestEvent` slice/network hang digest (`is_megascale_error_digest`).
    #[display("is_megascale_error_digest")]
    MegascaleErrorDigest = 6,
    /// `0.0.54` sparse `MegascaleErrorDigestEvent` worker-culprit digest (`is_megascale_error_digest_sparse`).
    #[display("is_megascale_error_digest_sparse")]
    MegascaleErrorDigestSparse = 7,
    /// `SparseCore` silent data corruption mismatch (`is_sc_mismatch`).
    #[display("is_sc_mismatch")]
    ScMismatch = 8,
    /// `TensorCore` silent data corruption mismatch (`is_sdc_mismatch`).
    #[display("is_sdc_mismatch")]
    SdcMismatch = 9,
    /// `TensorCore` `NaN`/`Inf` silent data corruption alert (`is_sdc_nan_inf`).
    #[display("is_sdc_nan_inf")]
    SdcNanInf = 10,
    /// Hardware `SyncFlag` timeout event (`is_sflag_timeout`).
    #[display("is_sflag_timeout")]
    SflagTimeout = 11,
    /// Sequencer stall `AllCoreStateSummaries` event (`is_tpu_stall`).
    #[display("is_tpu_stall")]
    TpuStall = 12,
    /// Malformed stall artifact diagnostic event (`is_tpu_stall_malformed_artifact`).
    #[display("is_tpu_stall_malformed_artifact")]
    TpuStallMalformedArtifact = 13,
}

impl DebugCallbackEventKind {
    /// Complete ordered list of all 14 `0.0.54` `libtpu.sdk.debug` callback event kinds.
    pub const ALL: [Self; 14] = [
        Self::BoundsCheckFail,
        Self::CoreDump,
        Self::Fusion,
        Self::IciSdcMismatch,
        Self::IciSdcTestLog,
        Self::IciSdcTimeout,
        Self::MegascaleErrorDigest,
        Self::MegascaleErrorDigestSparse,
        Self::ScMismatch,
        Self::SdcMismatch,
        Self::SdcNanInf,
        Self::SflagTimeout,
        Self::TpuStall,
        Self::TpuStallMalformedArtifact,
    ];

    /// Returns the Python `_trigger_debug_callback_for_test` keyword flag name for `self`.
    #[must_use]
    pub const fn flag_name(self) -> &'static str {
        match self {
            Self::BoundsCheckFail => "is_bounds_check_fail",
            Self::CoreDump => "is_core_dump",
            Self::Fusion => "is_fusion",
            Self::IciSdcMismatch => "is_ici_sdc_mismatch",
            Self::IciSdcTestLog => "is_ici_sdc_test_log",
            Self::IciSdcTimeout => "is_ici_sdc_timeout",
            Self::MegascaleErrorDigest => "is_megascale_error_digest",
            Self::MegascaleErrorDigestSparse => "is_megascale_error_digest_sparse",
            Self::ScMismatch => "is_sc_mismatch",
            Self::SdcMismatch => "is_sdc_mismatch",
            Self::SdcNanInf => "is_sdc_nan_inf",
            Self::SflagTimeout => "is_sflag_timeout",
            Self::TpuStall => "is_tpu_stall",
            Self::TpuStallMalformedArtifact => "is_tpu_stall_malformed_artifact",
        }
    }

    /// Parses a `libtpu.sdk.debug._trigger_debug_callback_for_test` keyword flag name into [`Self`].
    ///
    /// # Arguments
    ///
    /// * `flag` - Exact `is_*` keyword flag name.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `flag` is not one of the 14 `0.0.54` debug event flags.
    pub fn from_flag_name(flag: &str) -> LibTpuResult<Self> {
        for kind in Self::ALL {
            if kind.flag_name() == flag {
                return Ok(kind);
            }
        }
        Err(LibTpuError::InvalidArgument {
            parameter: "debug_event_flag",
            reason: format!("unrecognized libtpu.sdk.debug event flag '{flag}'"),
        })
    }
}

/// Masking topology applied to fused `FlashAttention` / Scaled Dot-Product Attention score tiles (`AttentionMaskKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum AttentionMaskKind {
    /// Bidirectional unmasked full attention (`Unmasked`).
    #[default]
    #[display("unmasked")]
    Unmasked,
    /// Autoregressive causal lower-triangular mask (`q_idx >= k_idx`) (`CausalLowerTriangular`).
    #[display("causal_lower_triangular")]
    CausalLowerTriangular,
    /// Local sliding-window causal attention with `window_size` tokens (`SlidingWindow`).
    #[display("sliding_window({window_size})")]
    SlidingWindow {
        /// Maximum backward token distance (`q_idx - k_idx < window_size`).
        window_size: u32,
    },
    /// User-supplied explicit boolean or additive bias mask tensor (`ExplicitBooleanMask`).
    #[display("explicit_boolean_mask")]
    ExplicitBooleanMask,
}

/// Validated Grouped-Query Attention (`GQA`) query-to-KV head ratio (`GqaHeadRatio`, `H_q / H_kv`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}:1")]
pub struct GqaHeadRatio(pub u16);

impl GqaHeadRatio {
    /// Validates and computes `num_q_heads / num_kv_heads`.
    ///
    /// # Arguments
    ///
    /// * `num_q_heads` - Number of query heads (`>= 1`).
    /// * `num_kv_heads` - Number of key/value heads (`>= 1`, must divide `num_q_heads` evenly).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::FlashAttentionTilingError`] if `num_kv_heads == 0`,
    /// `num_q_heads % num_kv_heads != 0`, or the ratio exceeds `u16::MAX`.
    pub fn new(num_q_heads: usize, num_kv_heads: usize) -> LibTpuResult<Self> {
        if num_kv_heads == 0 || num_q_heads == 0 || (num_q_heads % num_kv_heads) != 0 {
            return Err(LibTpuError::flash_attention_tiling_error(
                String::from("gqa_head_ratio"),
                num_q_heads,
                num_kv_heads,
                0,
                String::from("num_q_heads must be a positive multiple of num_kv_heads"),
            ));
        }
        let ratio = num_q_heads / num_kv_heads;
        let ratio_u16 = u16::try_from(ratio).map_err(|_| {
            LibTpuError::flash_attention_tiling_error(
                String::from("gqa_head_ratio"),
                num_q_heads,
                num_kv_heads,
                0,
                format!("GQA ratio {ratio} exceeds u16::MAX"),
            )
        })?;
        Ok(Self(ratio_u16))
    }

    /// Returns the GQA head ratio widened to `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// 8-bit floating-point representation classification for `MXU` and SIMD contractions (`Fp8FormatKind`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Display)]
pub enum Fp8FormatKind {
    /// `F8E4M3FN` (4 exponent bits, 3 mantissa bits, finite-only, NaN = `0x7F`/`0xFF`).
    #[display("f8e4m3fn")]
    E4M3Fn = 0,
    /// `F8E5M2` (5 exponent bits, 2 mantissa bits, IEEE-like Inf/NaN).
    #[display("f8e5m2")]
    E5M2 = 1,
    /// `F8E4M3FNUZ` (4 exponent bits, 3 mantissa bits, unsigned zero).
    #[display("f8e4m3fnuz")]
    E4M3FnUz = 2,
    /// `F8E5M2FNUZ` (5 exponent bits, 2 mantissa bits, unsigned zero).
    #[display("f8e5m2fnuz")]
    E5M2FnUz = 3,
    /// `F8E4M3B11FNUZ` (bias-11 unsigned-zero TPU/Graphcore FP8 variant).
    #[display("f8e4m3b11fnuz")]
    E4M3B11FnUz = 4,
}

impl Fp8FormatKind {
    /// Classifies an [`ElementType`] into [`Fp8FormatKind`] if it is an 8-bit float format.
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Candidate tensor [`ElementType`].
    #[must_use]
    pub const fn from_element_type(elem_type: ElementType) -> Option<Self> {
        match elem_type {
            ElementType::F8E4M3Fn => Some(Self::E4M3Fn),
            ElementType::F8E5M2 => Some(Self::E5M2),
            ElementType::F8E4M3Fnuz => Some(Self::E4M3FnUz),
            ElementType::F8E5M2Fnuz => Some(Self::E5M2FnUz),
            ElementType::F8E4M3B11Fnuz => Some(Self::E4M3B11FnUz),
            _ => None,
        }
    }

    /// Converts this [`Fp8FormatKind`] back to its canonical [`ElementType`].
    #[must_use]
    pub const fn to_element_type(self) -> ElementType {
        match self {
            Self::E4M3Fn => ElementType::F8E4M3Fn,
            Self::E5M2 => ElementType::F8E5M2,
            Self::E4M3FnUz => ElementType::F8E4M3Fnuz,
            Self::E5M2FnUz => ElementType::F8E5M2Fnuz,
            Self::E4M3B11FnUz => ElementType::F8E4M3B11Fnuz,
        }
    }
}

/// `K`-dimension inner-product reduction tree topology for systolic `MXU` numerical parity (`AccumulationTreeOrder`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum AccumulationTreeOrder {
    /// Single sequential accumulator across all `K` elements (`LinearSequential`).
    #[display("linear_sequential")]
    LinearSequential = 0,
    /// `128`-deep systolic `MXU` tile sub-accumulators (`v2`–`v5p` `128x128` systolic array) (`SystolicTile128`).
    #[default]
    #[display("systolic_tile_128")]
    SystolicTile128 = 1,
    /// `256`-deep systolic `MXU` tile sub-accumulators (`v6e`/`v7x` `256x256` systolic array) (`SystolicTile256`).
    #[display("systolic_tile_256")]
    SystolicTile256 = 2,
}

impl AccumulationTreeOrder {
    /// Returns the systolic `K`-chunk reduction width (`Some(128)` or `Some(256)`), or `None` for sequential accumulation.
    #[must_use]
    pub const fn tile_width(self) -> Option<usize> {
        match self {
            Self::LinearSequential => None,
            Self::SystolicTile128 => Some(128),
            Self::SystolicTile256 => Some(256),
        }
    }
}

/// Maximum supported Megatron-LM tensor-parallel mesh shard degree (`256`).
pub const MAX_MEGATRON_TP_SHARD_DEGREE: u16 = 256;

/// Validated power-of-two Megatron-LM tensor-parallel shard degree (`MegatronTpShardDegree`, `1..=256`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("tp_{_0}")]
pub struct MegatronTpShardDegree(pub u16);

impl MegatronTpShardDegree {
    /// Validates a power-of-two tensor-parallel shard degree in `1..=MAX_MEGATRON_TP_SHARD_DEGREE`.
    ///
    /// # Arguments
    ///
    /// * `degree` - Tensor-parallel mesh shard degree (`1`, `2`, `4`, `8`, ..., `256`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MegatronTpFusionError`] if `degree == 0`, `degree > 256`, or is not a power of two.
    pub fn new(degree: u16) -> LibTpuResult<Self> {
        if degree == 0 || degree > MAX_MEGATRON_TP_SHARD_DEGREE || !degree.is_power_of_two() {
            return Err(LibTpuError::megatron_tp_fusion_error(
                String::from("megatron_tp_shard_degree"),
                degree,
                0,
                0,
                format!("Megatron TP degree {degree} must be a power of two in 1..=256"),
            ));
        }
        Ok(Self(degree))
    }

    /// Returns the shard degree widened to `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Weight layout classification for fused `SwiGLU` (`silu(x @ W_gate) * (x @ W_up)`) FFN projections (`SwiGluGateLayout`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum SwiGluGateLayout {
    /// Separate `W_gate` and `W_up` contraction operands (`SplitGateUp`).
    #[default]
    #[display("split_gate_up")]
    SplitGateUp = 0,
    /// Pre-concatenated `[W_gate | W_up]` weight matrix along the output feature axis (`ConcatenatedGateUp`).
    #[display("concatenated_gate_up")]
    ConcatenatedGateUp = 1,
}

impl SwiGluGateLayout {
    /// Converts a raw 8-bit discriminant into [`SwiGluGateLayout`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw layout discriminant (`0..=1`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::SplitGateUp,
            _ => Self::ConcatenatedGateUp,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`SwiGluGateLayout`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Sanctioned dynamic-symbol export namespace category for `libtpu.so` / `libtpu.dylib` / `tpu.dll` (`ExportedSymbolCategory`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Display)]
pub enum ExportedSymbolCategory {
    /// Core `OpenXLA` PJRT entrypoint (`GetPjrtApi`).
    #[display("google_pjrt_core")]
    GooglePjrtCore = 0,
    /// Official `LibtpuSdk` & `PyInit_sdk` telemetry entrypoint (`GetLibtpuSdkApi`, `PyInit_sdk`).
    #[display("google_libtpu_sdk")]
    GoogleLibtpuSdk = 1,
    /// Official TensorFlow `NextPluggableDevice` / `TfTpu_*` / `TpuTopology_*` / `TpuEmbedding*` C ABI symbol.
    #[display("google_legacy_tf")]
    GoogleLegacyTf = 2,
    /// Official `TpuDriver_*` C ABI symbol (`TpuDriver_Initialize`, `TpuDriver_Open`, `TpuDriver_Close`).
    #[display("google_tpu_driver")]
    GoogleTpuDriver = 3,
    /// Strongly-typed `libtpu-rs` C11 ergonomic SDK extension (`libtpu_rs_*`).
    #[display("libtpu_rs_c11_extension")]
    LibtpuRsC11Extension = 4,
}

impl ExportedSymbolCategory {
    /// Classifies a dynamic symbol name (stripping an optional Mach-O leading `'_'`) into its
    /// sanctioned [`ExportedSymbolCategory`], or returns `None` if unsanctioned.
    ///
    /// # Arguments
    ///
    /// * `symbol` - Exported dynamic symbol name from `nm` / `objdump` / version script.
    #[must_use]
    pub fn classify_symbol(symbol: &str) -> Option<Self> {
        let normalized = symbol.strip_prefix('_').unwrap_or(symbol);
        if normalized == "GetPjrtApi"
            || normalized.starts_with("PJRT_")
            || normalized.starts_with("pjrt_")
        {
            return Some(Self::GooglePjrtCore);
        }
        if normalized == "GetLibtpuSdkApi"
            || normalized.starts_with("LibtpuSdk_")
            || normalized.starts_with("PyInit_")
        {
            return Some(Self::GoogleLibtpuSdk);
        }
        if normalized.starts_with("TpuDriver_") {
            return Some(Self::GoogleTpuDriver);
        }
        if normalized.starts_with("libtpu_rs_") || normalized.starts_with("libtpu_") {
            return Some(Self::LibtpuRsC11Extension);
        }
        if normalized.starts_with("TfTpu")
            || normalized.starts_with("TF_")
            || normalized.starts_with("TFNPD_")
            || normalized.starts_with("Tpu")
            || normalized.starts_with("PLUGIN_")
            || normalized.contains("DistributedTpu")
            || normalized == "InitializeCreateMeshGlobalState"
            || normalized == "SetGlobalTPUArrayOp_DoWork"
            || normalized == "SparseCore_GetMaxIdsAndUniques"
        {
            return Some(Self::GoogleLegacyTf);
        }
        None
    }
}

/// Pipelining granularity for overlapping `MXU` contractions with Inter-Chip Interconnect (`ICI`) collectives (`ComputeCollectiveOverlapGranularity`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum ComputeCollectiveOverlapGranularity {
    /// Complete full contraction before launching collective ring (`FullTensorBarrier`).
    #[default]
    #[display("full_tensor_barrier")]
    FullTensorBarrier = 0,
    /// Stream N-panel contraction chunks into software/SPMD ring reduction (`TilePanelPipelined`).
    #[display("tile_panel_pipelined")]
    TilePanelPipelined = 1,
    /// Trigger BAR2 `AsyncDmaSlot` HBM-to-HBM ICI ring chunks per `MXU` panel (`HardwareAsyncDmaRing`).
    #[display("hardware_async_dma_ring")]
    HardwareAsyncDmaRing = 2,
}

impl ComputeCollectiveOverlapGranularity {
    /// Converts a raw 8-bit discriminant into [`ComputeCollectiveOverlapGranularity`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw overlap granularity discriminant (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::FullTensorBarrier,
            1 => Self::TilePanelPipelined,
            _ => Self::HardwareAsyncDmaRing,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`ComputeCollectiveOverlapGranularity`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Fused in-place multi-tensor parameter update schedule (`FusedOptimizerKind`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum FusedOptimizerKind {
    /// Stochastic Gradient Descent with optional Nesterov momentum (`SgdMomentum`).
    #[display("sgd_momentum")]
    SgdMomentum = 0,
    /// Diagonal `Adagrad` accumulator update (`Adagrad`).
    #[display("adagrad")]
    Adagrad = 1,
    /// L2-coupled `Adam` moment update (`Adam`).
    #[display("adam")]
    Adam = 2,
    /// Decoupled weight-decay `AdamW` update (`AdamW`).
    #[default]
    #[display("adamw")]
    AdamW = 3,
    /// Sign-momentum `Lion` update (`Lion`).
    #[display("lion")]
    Lion = 4,
    /// Factored second-moment `Adafactor` update (`Adafactor`).
    #[display("adafactor")]
    Adafactor = 5,
}

impl FusedOptimizerKind {
    /// Converts a raw 8-bit discriminant into [`FusedOptimizerKind`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw optimizer discriminant (`0..=5`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::SgdMomentum,
            1 => Self::Adagrad,
            2 => Self::Adam,
            3 => Self::AdamW,
            4 => Self::Lion,
            _ => Self::Adafactor,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`FusedOptimizerKind`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Fused shared-operand dual/triple backward contraction schedule kind (`DualGemmBackwardKind`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum DualGemmBackwardKind {
    /// Simultaneous `dX = dY @ W^T` and `dW = X^T @ dY` sharing a single L2/VMEM `dY` panel pack (`0`).
    #[default]
    #[display("input_and_weight_grad_shared_dy")]
    InputAndWeightGradSharedDy = 0,
    /// Simultaneous `dW_q`, `dW_k`, and `dW_v` weight gradients sharing packed normalized `NormX` (`1`).
    #[display("qkv_triple_grad_shared_norm_x")]
    QkvTripleGradSharedNormX = 1,
    /// Simultaneous `SwiGLU` `dW_gate` and `dW_up` contractions sharing post-attention `NormX` (`2`).
    #[display("swiglu_gate_up_dual_grad")]
    SwiGluGateUpDualGrad = 2,
}

impl DualGemmBackwardKind {
    /// Decodes a raw 8-bit discriminant into [`DualGemmBackwardKind`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw discriminant (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            1 => Self::QkvTripleGradSharedNormX,
            2 => Self::SwiGluGateUpDualGrad,
            _ => Self::InputAndWeightGradSharedDy,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`DualGemmBackwardKind`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Forward-to-backward activation checkpointing and rematerialization policy (`ActivationRematPolicyKind`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum ActivationRematPolicyKind {
    /// Retain all forward intermediate tensors in HBM (`0`).
    #[display("materialize_all")]
    MaterializeAll = 0,
    /// Elide `[B, H, Q, K]` attention scores and retain only compact `[B, H, Q]` `f32` `LSE` (`1`).
    #[default]
    #[display("save_on_chip_lse_only")]
    SaveOnChipLseOnly = 1,
    /// Recompute `RMSNorm` and `SiLU`/`GELU` elementwise activations on-chip during backward (`2`).
    #[display("remat_norm_and_activation")]
    RematNormAndActivation = 2,
}

impl ActivationRematPolicyKind {
    /// Decodes a raw 8-bit policy discriminant into [`ActivationRematPolicyKind`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw policy discriminant (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::MaterializeAll,
            2 => Self::RematNormAndActivation,
            _ => Self::SaveOnChipLseOnly,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`ActivationRematPolicyKind`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Whole-step `(forward + backward + AllReduce + AdamW)` compiler fusion schedule classification (`WholeStepFusionScheduleKind`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum WholeStepFusionScheduleKind {
    /// `JAX 0.12.1+` `shard_map` + `value_and_grad` + donated `AdamW` whole-step schedule (`0`).
    #[default]
    #[display("jax_shard_map_value_and_grad_adamw")]
    JaxShardMapValueAndGradAdamW = 0,
    /// `PyTorch / TorchTPU` `TorchDynamo` `AOTAutograd` + fused `FP32`-master `AdamW` schedule (`1`).
    #[display("torchdynamo_aot_autograd_adamw")]
    TorchDynamoAotAutogradAdamW = 1,
    /// `TensorFlow 2.22+` `XLA_TPU_JIT` `CrossReplicaSum` + `ResourceApplyAdam` schedule (`2`).
    #[display("tf_xla_jit_cross_replica_adamw")]
    TfXlaJitCrossReplicaAdamW = 2,
}

impl WholeStepFusionScheduleKind {
    /// Decodes a raw 8-bit discriminant into [`WholeStepFusionScheduleKind`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw schedule discriminant (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            1 => Self::TorchDynamoAotAutogradAdamW,
            2 => Self::TfXlaJitCrossReplicaAdamW,
            _ => Self::JaxShardMapValueAndGradAdamW,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`WholeStepFusionScheduleKind`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Master-parameter precision and cast-fusion policy for large-LLM optimizer updates (`MasterWeightPrecisionPolicy`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum MasterWeightPrecisionPolicy {
    /// Mutate `BF16` weights in-place with Kahan/stochastic error compensation (`0`).
    #[display("bf16_in_place_with_kahan_comp")]
    Bf16InPlaceWithKahanComp = 0,
    /// Maintain `FP32` master weights and fuse `FP32 -> BF16` RNE conversion directly into panel reads (`1`).
    #[default]
    #[display("fp32_master_fused_cast_into_pack")]
    Fp32MasterFusedCastIntoPack = 1,
}

impl MasterWeightPrecisionPolicy {
    /// Decodes a raw 8-bit discriminant into [`MasterWeightPrecisionPolicy`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw policy discriminant (`0..=1`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::Bf16InPlaceWithKahanComp,
            _ => Self::Fp32MasterFusedCastIntoPack,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`MasterWeightPrecisionPolicy`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Fused backward weight-gradient (`dW = X^T @ dY`) and `AdamW` optimizer update strategy (`FusedBackwardUpdateKind`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum FusedBackwardUpdateKind {
    /// Materialize intermediate `[K, N]` `dW` buffer before running `AdamW` (`0`).
    #[display("separate_grad_and_adamw")]
    SeparateGradAndAdamW = 0,
    /// Stream `64x64` rank-`B` outer-product `dW` tiles directly into `FP32`-master `(W, M, V)` `AdamW` (`1`).
    #[default]
    #[display("streaming_outer_product_into_fp32_master_adamw")]
    StreamingOuterProductIntoFp32MasterAdamW = 1,
    /// Stream `64x64` rank-`B` outer-product `dW` tiles directly into `BF16` Kahan-compensated `AdamW` (`2`).
    #[display("streaming_outer_product_into_bf16_kahan_adamw")]
    StreamingOuterProductIntoBf16KahanAdamW = 2,
}

impl FusedBackwardUpdateKind {
    /// Decodes a raw 8-bit discriminant into [`FusedBackwardUpdateKind`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw update kind discriminant (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::SeparateGradAndAdamW,
            2 => Self::StreamingOuterProductIntoBf16KahanAdamW,
            _ => Self::StreamingOuterProductIntoFp32MasterAdamW,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`FusedBackwardUpdateKind`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Strongly-typed scalar hyperparameter packet for fused streaming `AdamW` tile updates (`AdamWHyperparamPacket`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamWHyperparamPacket {
    /// Effective step learning rate (`lr`).
    pub lr: f32,
    /// Exponential decay rate for the first moment (`beta1`, e.g. `0.9`).
    pub beta1: f32,
    /// Exponential decay rate for the second moment (`beta2`, e.g. `0.999`).
    pub beta2: f32,
    /// Numerical stability epsilon (`eps`, e.g. `1e-8` or `1e-12`).
    pub eps: f32,
    /// Decoupled weight decay multiplier (`weight_decay`, e.g. `1e-2` or `1e-4`).
    pub weight_decay: f32,
    /// Precomputed inverse bias-correction factor `1.0 / (1.0 - beta1^t)`.
    pub b1_inv: f32,
    /// Precomputed inverse bias-correction factor `1.0 / (1.0 - beta2^t)`.
    pub b2_inv: f32,
}

impl AdamWHyperparamPacket {
    /// Constructs a canonical step-`t` [`AdamWHyperparamPacket`] with checked positive step index.
    ///
    /// # Arguments
    ///
    /// * `lr` - Step learning rate.
    /// * `beta1` - First-moment decay (`0.0..1.0`).
    /// * `beta2` - Second-moment decay (`0.0..1.0`).
    /// * `eps` - Denominator stability epsilon (`> 0.0`).
    /// * `weight_decay` - Decoupled weight decay coefficient (`>= 0.0`).
    /// * `step_t` - 1-based optimizer step index (`>= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::FusedBackwardAdamWTileError`] if `step_t == 0` or hyperparameters are non-finite / out of range.
    pub fn for_step(
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        step_t: u32,
    ) -> LibTpuResult<Self> {
        if step_t == 0
            || !lr.is_finite()
            || !(0.0..1.0).contains(&beta1)
            || !(0.0..1.0).contains(&beta2)
            || !eps.is_finite()
            || eps <= 0.0
            || !weight_decay.is_finite()
            || weight_decay < 0.0
        {
            return Err(LibTpuError::fused_backward_adamw_tile_error(
                "adamw_hyperparam_packet",
                0,
                0,
                0,
                "f32",
                format!(
                    "Invalid AdamW hyperparameters (step={step_t}, lr={lr}, beta1={beta1}, beta2={beta2}, eps={eps}, wd={weight_decay})"
                ),
            ));
        }
        let step_i32 = i32::try_from(step_t).unwrap_or(i32::MAX);
        let b1_denom = (1.0_f32 - beta1.powi(step_i32)).max(f32::MIN_POSITIVE);
        let b2_denom = (1.0_f32 - beta2.powi(step_i32)).max(f32::MIN_POSITIVE);
        Ok(Self {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            b1_inv: 1.0_f32 / b1_denom,
            b2_inv: 1.0_f32 / b2_denom,
        })
    }

    /// Returns the per-step multiplicative parameter decay factor `1.0 - lr * weight_decay`.
    #[must_use]
    pub fn weight_decay_multiplier(self) -> f32 {
        self.lr.mul_add(-self.weight_decay, 1.0_f32)
    }
}

#[cfg(test)]
#[allow(clippy::cognitive_complexity, clippy::too_many_lines)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn test_runtime_and_memory_enums() {
        assert_eq!(ReductionKind::Sum.as_raw(), 0);
        assert_eq!(TilingSpec::Tile8x128, TilingKind::Tile8x128);
        assert_eq!(
            IciRoutingStrategy::DimensionOrder,
            RoutingStrategy::DimensionOrder
        );

        for tk in [
            TilingKind::Linear,
            TilingKind::Tile8x128,
            TilingKind::Tile2x4x128,
            TilingKind::CustomTile,
        ] {
            let tk_copy = tk;
            assert_eq!(tk, tk_copy);
            assert_ne!(tk.to_string(), "");
            assert_ne!(format!("{tk:?}"), "");
        }

        for raw in 0..=3 {
            let op = CollectiveReductionOp::from_raw(raw);
            assert!(op.is_ok());
            if let Ok(o) = op {
                assert_eq!(o.as_raw(), raw);
                assert_ne!(o.to_string(), "");
                assert_ne!(format!("{o:?}"), "");
            }
        }
        assert!(CollectiveReductionOp::from_raw(9).is_err());

        for hcmd_raw in 0..=8_i32 {
            let parsed = HostCommandOpcode::try_from(hcmd_raw);
            assert!(parsed.is_ok());
            if let Ok(op) = parsed {
                assert_eq!(i32::from(op), hcmd_raw);
                assert_ne!(op.to_string(), "");
                assert_ne!(format!("{op:?}"), "");
            }
        }
        assert!(HostCommandOpcode::try_from(999_i32).is_err());

        for raw_dir in 0..=3_u32 {
            let dir = DmaDirection::try_from(raw_dir);
            assert!(dir.is_ok());
            if let Ok(d) = dir {
                assert_eq!(u32::from(d), raw_dir);
                assert_ne!(d.to_string(), "");
                assert_ne!(format!("{d:?}"), "");
            }
        }
        assert!(DmaDirection::try_from(99_u32).is_err());

        let kinds = [
            (MemoryKind::DeviceHbm, "device", 0),
            (MemoryKind::PinnedHost, "pinned_host", 1),
            (MemoryKind::UnpinnedHost, "unpinned_host", 2),
            (MemoryKind::Vmem, "vmem", 3),
            (MemoryKind::Smem, "smem", 4),
            (MemoryKind::Cmem, "cmem", 5),
        ];
        for (k, s, id) in kinds {
            let alias_kind: MemorySpaceKind = k;
            assert_eq!(alias_kind.as_str(), s);
            assert_eq!(k.kind_id(), id);
            assert_eq!(i32::from(k), id);
            assert_eq!(MemoryKind::try_from(id).ok(), Some(k));
            assert_eq!(k.to_string(), s);
            assert_ne!(format!("{k:?}"), "");
        }

        let misc_enums = format!(
            "{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}",
            MemoryLayoutType::Tiled,
            MemoryLayoutType::Strides,
            HostBufferSemantics::ImmutableOnlyDuringCall,
            PjrtExtensionType::Profiler,
            PjrtValueType::String,
            CollectiveOpKind::AllReduce,
            RoutingStrategy::DimensionOrder,
            MegascaleTransportType::DcnTcp,
            CompilationPhase::HloVerification,
            BufferState::Allocated,
            ExecutableState::Loaded,
            ProfilerState::Idle,
            EmbeddingEnginePhase::Finalized,
            MemoryLayoutType::Tiled,
            HostBufferSemantics::MutableZeroCopy,
            PjrtExtensionType::XlaTransform,
            PjrtValueType::Bool,
            CollectiveOpKind::AllToAll,
            RoutingStrategy::Adaptive,
            MegascaleTransportType::IciOptical,
            CompilationPhase::BinarySerialization,
            BufferState::Deleted,
            ExecutableState::Deleted,
            ProfilerState::Recording,
        );
        assert_ne!(misc_enums, "");

        for raw in 0_u8..=7 {
            let mode = MxuPrecisionMode::from_raw(raw);
            assert!(mode.as_raw() <= 6);
            assert_ne!(mode.to_string(), "");
            assert_ne!(format!("{mode:?}"), "");
        }
        assert_eq!(MxuPrecisionMode::default(), MxuPrecisionMode::Bf16);

        for raw in 0_u8..=12 {
            let op = DmaOpcode::from_raw(raw);
            assert!(op.as_raw() <= 11);
            assert_ne!(op.to_string(), "");
            assert_ne!(format!("{op:?}"), "");
        }
        assert_eq!(DmaOpcode::default(), DmaOpcode::Noop);

        for raw in 0_u8..=5 {
            let color = MemorySpaceColor::from_raw(raw);
            assert!(color.as_raw() <= 4);
            assert_ne!(color.to_string(), "");
            assert_ne!(format!("{color:?}"), "");
        }
        assert_eq!(MemorySpaceColor::default(), MemorySpaceColor::Hbm);

        for raw in 0_u8..=10 {
            let sop = ScalarAluOpcode::from_raw(raw);
            assert!(sop.as_raw() <= 9);
            assert_ne!(sop.to_string(), "");
            assert_ne!(format!("{sop:?}"), "");
        }
        assert_eq!(ScalarAluOpcode::default(), ScalarAluOpcode::Noop);

        for cop in [
            CoordinationOpcode::default(),
            CoordinationOpcode::Heartbeat,
            CoordinationOpcode::WaitForAllTasks,
            CoordinationOpcode::ShutdownTask,
            CoordinationOpcode::ResetTask,
            CoordinationOpcode::ReportErrorToTask,
            CoordinationOpcode::ReportErrorToService,
            CoordinationOpcode::GetTaskState,
            CoordinationOpcode::InsertKeyValue,
            CoordinationOpcode::GetKeyValue,
            CoordinationOpcode::TryGetKeyValue,
            CoordinationOpcode::GetKeyValueDir,
            CoordinationOpcode::IncrementKeyValue,
            CoordinationOpcode::DeleteKeyValue,
            CoordinationOpcode::Barrier,
            CoordinationOpcode::CancelBarrier,
            CoordinationOpcode::GetAliveTasks,
            CoordinationOpcode::PollForError,
        ] {
            let alias: CoordinationMethodId = cop;
            assert_eq!(alias, cop);
            assert_ne!(cop.to_string(), "");
            assert_ne!(format!("{cop:?}"), "");
        }

        assert_eq!(PrecisionMode::default(), PrecisionMode::DefaultBf16);
        assert_eq!(
            PrecisionMode::from_xla_precision_proto(0, ElementType::F32),
            PrecisionMode::DefaultBf16
        );
        assert_eq!(
            PrecisionMode::from_xla_precision_proto(1, ElementType::F32),
            PrecisionMode::HighBf16ThreePass
        );
        assert_eq!(
            PrecisionMode::from_xla_precision_proto(2, ElementType::F32),
            PrecisionMode::HighestF32
        );
        assert_eq!(
            PrecisionMode::from_xla_precision_proto(0, ElementType::F64),
            PrecisionMode::ExactF64
        );
        assert_eq!(
            PrecisionMode::from_xla_precision_proto(0, ElementType::C128),
            PrecisionMode::ExactF64
        );
        assert_eq!(
            PrecisionMode::from_stablehlo_attr("DEFAULT", ElementType::F32).ok(),
            Some(PrecisionMode::DefaultBf16)
        );
        assert_eq!(
            PrecisionMode::from_stablehlo_attr("high", ElementType::F32).ok(),
            Some(PrecisionMode::HighBf16ThreePass)
        );
        assert_eq!(
            PrecisionMode::from_stablehlo_attr("HIGHEST", ElementType::F32).ok(),
            Some(PrecisionMode::HighestF32)
        );
        assert_eq!(
            PrecisionMode::from_stablehlo_attr("EXACT_F64", ElementType::F32).ok(),
            Some(PrecisionMode::ExactF64)
        );
        assert_eq!(
            PrecisionMode::from_stablehlo_attr("DEFAULT", ElementType::F64).ok(),
            Some(PrecisionMode::ExactF64)
        );
        assert!(PrecisionMode::from_stablehlo_attr("BOGUS", ElementType::F32).is_err());
        assert_eq!(
            PrecisionMode::from_xla_precision_config(&[], 0, ElementType::F64),
            PrecisionMode::ExactF64
        );
        assert_eq!(
            PrecisionMode::from_xla_precision_config(&[2], 6, ElementType::F32),
            PrecisionMode::DefaultBf16
        );
        assert_eq!(
            PrecisionMode::from_xla_precision_config(&[0], 7, ElementType::F32),
            PrecisionMode::HighBf16ThreePass
        );
        assert_eq!(
            PrecisionMode::from_xla_precision_config(&[0], 11, ElementType::F32),
            PrecisionMode::HighestF32
        );
        assert_eq!(
            PrecisionMode::from_xla_precision_config(&[0], 12, ElementType::F32),
            PrecisionMode::ExactF64
        );
        assert_eq!(
            PrecisionMode::from_xla_precision_config(&[0, 1], 0, ElementType::F32),
            PrecisionMode::HighBf16ThreePass
        );
        for pm in [
            PrecisionMode::DefaultBf16,
            PrecisionMode::HighBf16ThreePass,
            PrecisionMode::HighestF32,
            PrecisionMode::ExactF64,
        ] {
            assert!(pm.as_raw() <= 3);
            assert_ne!(pm.to_string(), "");
            assert_ne!(format!("{pm:?}"), "");
        }

        assert_eq!(FusionKind::default(), FusionKind::LoopElementwise);
        for raw_fk in 0_u8..=6 {
            let fk = FusionKind::from_raw(raw_fk);
            assert!(fk.as_raw() <= 5);
            assert_ne!(fk.to_string(), "");
            assert_ne!(format!("{fk:?}"), "");
        }

        let fid = FusionRegionId::from(0_u32);
        let fid_next = fid.checked_next();
        assert_eq!(fid_next.ok(), Some(FusionRegionId(1)));
        assert_eq!(u32::from(FusionRegionId(7)), 7);
        assert_eq!(FusionRegionId(2) + FusionRegionId(3), FusionRegionId(5));
        assert_eq!(FusionRegionId(5) - FusionRegionId(2), FusionRegionId(3));
        assert_eq!(fid.to_string(), "fusion_0");
        assert_ne!(format!("{fid:?}"), "");
        assert!(FusionRegionId(u32::MAX).checked_next().is_err());

        assert_eq!(DebugCallbackEventKind::ALL.len(), 14);
        assert_eq!(
            DebugCallbackEventKind::default(),
            DebugCallbackEventKind::BoundsCheckFail
        );
        for kind in DebugCallbackEventKind::ALL {
            let flag = kind.flag_name();
            assert_eq!(DebugCallbackEventKind::from_flag_name(flag), Ok(kind));
            assert_eq!(kind.to_string(), flag);
            assert_ne!(format!("{kind:?}"), "");
        }
        assert!(DebugCallbackEventKind::from_flag_name("is_unknown_event").is_err());

        assert_eq!(AttentionMaskKind::default(), AttentionMaskKind::Unmasked);
        for mask in [
            AttentionMaskKind::Unmasked,
            AttentionMaskKind::CausalLowerTriangular,
            AttentionMaskKind::SlidingWindow { window_size: 128 },
            AttentionMaskKind::ExplicitBooleanMask,
        ] {
            assert_ne!(mask.to_string(), "");
            assert_ne!(format!("{mask:?}"), "");
        }

        assert!(GqaHeadRatio::new(0, 2).is_err());
        assert!(GqaHeadRatio::new(8, 0).is_err());
        assert!(GqaHeadRatio::new(8, 3).is_err());
        assert!(GqaHeadRatio::new(usize::from(u16::MAX) + 2, 1).is_err());
        let gqa = GqaHeadRatio::new(8, 2).unwrap_or(GqaHeadRatio(1));
        assert_eq!(gqa.as_usize(), 4);
        assert_eq!(u16::from(gqa), 4);
        assert_eq!(GqaHeadRatio::from(4_u16), gqa);
        assert_eq!(gqa.to_string(), "4:1");

        for (fp8_kind, et) in [
            (Fp8FormatKind::E4M3Fn, ElementType::F8E4M3Fn),
            (Fp8FormatKind::E5M2, ElementType::F8E5M2),
            (Fp8FormatKind::E4M3FnUz, ElementType::F8E4M3Fnuz),
            (Fp8FormatKind::E5M2FnUz, ElementType::F8E5M2Fnuz),
            (Fp8FormatKind::E4M3B11FnUz, ElementType::F8E4M3B11Fnuz),
        ] {
            assert_eq!(Fp8FormatKind::from_element_type(et), Some(fp8_kind));
            assert_eq!(fp8_kind.to_element_type(), et);
            assert_ne!(fp8_kind.to_string(), "");
            assert_ne!(format!("{fp8_kind:?}"), "");
        }
        assert_eq!(Fp8FormatKind::from_element_type(ElementType::F32), None);

        assert_eq!(
            AccumulationTreeOrder::default(),
            AccumulationTreeOrder::SystolicTile128
        );
        assert_eq!(AccumulationTreeOrder::LinearSequential.tile_width(), None);
        assert_eq!(
            AccumulationTreeOrder::SystolicTile128.tile_width(),
            Some(128)
        );
        assert_eq!(
            AccumulationTreeOrder::SystolicTile256.tile_width(),
            Some(256)
        );
        for order in [
            AccumulationTreeOrder::LinearSequential,
            AccumulationTreeOrder::SystolicTile128,
            AccumulationTreeOrder::SystolicTile256,
        ] {
            assert_ne!(order.to_string(), "");
            assert_ne!(format!("{order:?}"), "");
        }

        assert!(MegatronTpShardDegree::new(0).is_err());
        assert!(MegatronTpShardDegree::new(3).is_err());
        assert!(MegatronTpShardDegree::new(512).is_err());
        let tp = MegatronTpShardDegree::new(4).unwrap_or(MegatronTpShardDegree(1));
        assert_eq!(tp.as_usize(), 4);
        assert_eq!(u16::from(tp), 4);
        assert_eq!(MegatronTpShardDegree::from(4_u16), tp);
        assert_eq!(tp.to_string(), "tp_4");

        assert_eq!(SwiGluGateLayout::default(), SwiGluGateLayout::SplitGateUp);
        for raw_sw in 0_u8..=2 {
            let sw = SwiGluGateLayout::from_raw(raw_sw);
            assert!(sw.as_raw() <= 1);
            assert_ne!(sw.to_string(), "");
            assert_ne!(format!("{sw:?}"), "");
        }

        for (sym, expected_cat) in [
            ("GetPjrtApi", Some(ExportedSymbolCategory::GooglePjrtCore)),
            ("_GetPjrtApi", Some(ExportedSymbolCategory::GooglePjrtCore)),
            (
                "GetLibtpuSdkApi",
                Some(ExportedSymbolCategory::GoogleLibtpuSdk),
            ),
            ("PyInit_sdk", Some(ExportedSymbolCategory::GoogleLibtpuSdk)),
            (
                "TpuDriver_Open",
                Some(ExportedSymbolCategory::GoogleTpuDriver),
            ),
            (
                "TFNPD_InitPlugin",
                Some(ExportedSymbolCategory::GoogleLegacyTf),
            ),
            (
                "TF_InitKernel",
                Some(ExportedSymbolCategory::GoogleLegacyTf),
            ),
            (
                "TfTpu_Initialize",
                Some(ExportedSymbolCategory::GoogleLegacyTf),
            ),
            (
                "TpuStatus_New",
                Some(ExportedSymbolCategory::GoogleLegacyTf),
            ),
            (
                "SetGlobalTPUArrayOp_DoWork",
                Some(ExportedSymbolCategory::GoogleLegacyTf),
            ),
            (
                "SparseCore_GetMaxIdsAndUniques",
                Some(ExportedSymbolCategory::GoogleLegacyTf),
            ),
            (
                "PJRT_Client_Create",
                Some(ExportedSymbolCategory::GooglePjrtCore),
            ),
            (
                "pjrt_tpu_Topology_Create",
                Some(ExportedSymbolCategory::GooglePjrtCore),
            ),
            (
                "LibtpuSdk_Client_Create",
                Some(ExportedSymbolCategory::GoogleLibtpuSdk),
            ),
            (
                "PLUGIN_Profiler_Create",
                Some(ExportedSymbolCategory::GoogleLegacyTf),
            ),
            (
                "ConfigureDistributedTpuOp_DoWork",
                Some(ExportedSymbolCategory::GoogleLegacyTf),
            ),
            (
                "InitializeCreateMeshGlobalState",
                Some(ExportedSymbolCategory::GoogleLegacyTf),
            ),
            (
                "libtpu_rs_get_version",
                Some(ExportedSymbolCategory::LibtpuRsC11Extension),
            ),
            (
                "libtpu_get_version",
                Some(ExportedSymbolCategory::LibtpuRsC11Extension),
            ),
            ("_ZN6libtpu8internal4leakE", None),
        ] {
            let cat = ExportedSymbolCategory::classify_symbol(sym);
            assert_eq!(cat, expected_cat);
            if let Some(c) = cat {
                assert_ne!(c.to_string(), "");
                assert_ne!(format!("{c:?}"), "");
            }
        }

        assert_eq!(
            HostBufferSemantics::from_raw(0),
            HostBufferSemantics::ImmutableOnlyDuringCall
        );
        assert_eq!(
            HostBufferSemantics::from_raw(1),
            HostBufferSemantics::ImmutableUntilTransferCompletes
        );
        assert_eq!(
            HostBufferSemantics::from_raw(2),
            HostBufferSemantics::ImmutableZeroCopy
        );
        assert_eq!(
            HostBufferSemantics::from_raw(3),
            HostBufferSemantics::MutableZeroCopy
        );
        assert_eq!(
            HostBufferSemantics::ImmutableZeroCopy.select_pin_mode(4096, true),
            crate::types::HostBufferPinMode::ZeroCopyBorrowed
        );
        assert_eq!(
            HostBufferSemantics::MutableZeroCopy.select_pin_mode(4096, true),
            crate::types::HostBufferPinMode::ZeroCopyBorrowed
        );
        assert_eq!(
            HostBufferSemantics::ImmutableZeroCopy.select_pin_mode(4096, false),
            crate::types::HostBufferPinMode::BounceSlabStaged
        );
        assert_eq!(
            HostBufferSemantics::MutableZeroCopy.select_pin_mode(4096, false),
            crate::types::HostBufferPinMode::BounceSlabStaged
        );
        assert_eq!(
            HostBufferSemantics::ImmutableOnlyDuringCall.select_pin_mode(16_777_216, true),
            crate::types::HostBufferPinMode::ParallelHugepagePinned
        );

        assert_eq!(
            ComputeCollectiveOverlapGranularity::default(),
            ComputeCollectiveOverlapGranularity::FullTensorBarrier
        );
        for raw_ov in 0_u8..=3 {
            let ov = ComputeCollectiveOverlapGranularity::from_raw(raw_ov);
            assert!(ov.as_raw() <= 2);
            assert_ne!(ov.to_string(), "");
            assert_ne!(format!("{ov:?}"), "");
        }

        assert_eq!(FusedOptimizerKind::default(), FusedOptimizerKind::AdamW);
        for raw_opt in 0_u8..=6 {
            let opt = FusedOptimizerKind::from_raw(raw_opt);
            assert!(opt.as_raw() <= 5);
            assert_ne!(opt.to_string(), "");
            assert_ne!(format!("{opt:?}"), "");
        }

        assert_eq!(
            DualGemmBackwardKind::default(),
            DualGemmBackwardKind::InputAndWeightGradSharedDy
        );
        for raw_dg in 0_u8..=3 {
            let dg = DualGemmBackwardKind::from_raw(raw_dg);
            assert!(dg.as_raw() <= 2);
            assert_ne!(dg.to_string(), "");
            assert_ne!(format!("{dg:?}"), "");
        }

        assert_eq!(
            ActivationRematPolicyKind::default(),
            ActivationRematPolicyKind::SaveOnChipLseOnly
        );
        for raw_rm in 0_u8..=3 {
            let rm = ActivationRematPolicyKind::from_raw(raw_rm);
            assert!(rm.as_raw() <= 2);
            assert_ne!(rm.to_string(), "");
            assert_ne!(format!("{rm:?}"), "");
        }

        assert_eq!(
            WholeStepFusionScheduleKind::default(),
            WholeStepFusionScheduleKind::JaxShardMapValueAndGradAdamW
        );
        for raw_ws in 0_u8..=3 {
            let ws = WholeStepFusionScheduleKind::from_raw(raw_ws);
            assert!(ws.as_raw() <= 2);
            assert_ne!(ws.to_string(), "");
        }

        assert_eq!(
            MasterWeightPrecisionPolicy::default(),
            MasterWeightPrecisionPolicy::Fp32MasterFusedCastIntoPack
        );
        for raw_mw in 0_u8..=2 {
            let mw = MasterWeightPrecisionPolicy::from_raw(raw_mw);
            assert!(mw.as_raw() <= 1);
            assert_ne!(mw.to_string(), "");
        }

        assert_eq!(
            FusedBackwardUpdateKind::default(),
            FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW
        );
        for raw_fb in 0_u8..=3 {
            let fb = FusedBackwardUpdateKind::from_raw(raw_fb);
            assert!(fb.as_raw() <= 2);
            assert_ne!(fb.to_string(), "");
        }

        assert!(AdamWHyperparamPacket::for_step(1e-3, 0.9, 0.999, 1e-8, 1e-2, 0).is_err());
        assert!(AdamWHyperparamPacket::for_step(f32::NAN, 0.9, 0.999, 1e-8, 1e-2, 1).is_err());
        assert!(AdamWHyperparamPacket::for_step(1e-3, 1.0, 0.999, 1e-8, 1e-2, 1).is_err());
        assert!(AdamWHyperparamPacket::for_step(1e-3, 0.9, -0.1, 1e-8, 1e-2, 1).is_err());
        assert!(AdamWHyperparamPacket::for_step(1e-3, 0.9, 0.999, f32::NAN, 1e-2, 1).is_err());
        assert!(AdamWHyperparamPacket::for_step(1e-3, 0.9, 0.999, 0.0, 1e-2, 1).is_err());
        assert!(AdamWHyperparamPacket::for_step(1e-3, 0.9, 0.999, 1e-8, f32::NAN, 1).is_err());
        assert!(AdamWHyperparamPacket::for_step(1e-3, 0.9, 0.999, 1e-8, -0.1, 1).is_err());
        let pkt = AdamWHyperparamPacket::for_step(1e-3, 0.9, 0.999, 1e-8, 1e-2, 1).unwrap_or(
            AdamWHyperparamPacket {
                lr: 0.0,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.0,
                b1_inv: 1.0,
                b2_inv: 1.0,
            },
        );
        assert!((pkt.b1_inv - 10.0).abs() < 1e-4);
        assert!((pkt.weight_decay_multiplier() - 0.999_99).abs() < 1e-6);
        assert_eq!(pkt, pkt.clone());
        assert_ne!(format!("{pkt:?}"), "");
    }
}
