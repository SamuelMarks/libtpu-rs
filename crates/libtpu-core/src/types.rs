//! Strongly-typed domain primitives for TPU devices, memory layouts, shapes, and topologies.
//!
//! All domain identifiers and sizes use strongly-typed newtypes powered by `derive_more`
//! (`Add`, `Display`, `From`, `Into`, `Sub`) to eliminate primitive obsession.
//!
//! Organized into focused semantic submodules:
//! - [`ids`]: Topology, runtime handle, collective, and `TensorCore` register identifiers.
//! - [`address`]: Memory addresses, offsets, byte/granule sizes, alignments, and `PCIe` / kernel primitives.
//! - [`hardware`]: [`TpuGeneration`], [`TpuCoreTypeEnum`], and 3D torus [`ChipCoordinates`].
//! - [`element`]: [`ElementType`] (`PJRT_Buffer_Type`) and low-precision (`f16`, `bf16`, `f8`, complex, sub-byte) scalar codecs.
//! - [`enums`]: Runtime, PJRT, DMA, collective, routing, compilation phase, and memory space enumerations.
//! - [`shape`]: [`MemoryLayout`], [`Shape`] (`TensorShape`) with TPU tile linearization, and [`TypedDeviceBuffer`].

pub mod address;
pub mod element;
pub mod enums;
pub mod hardware;
pub mod ids;
pub mod shape;

pub use self::address::{
    Alignment, AlignmentBytes, BAR2_HUGEPAGE_ALIGNMENT_BYTES, Bar2PinnedApertureOffset, BarIndex,
    BarOffset, BdfAddress, BitWidth, BundlePc, ByteSize, CheckpointShardPlacementSpec,
    CheckpointTensorByteSpan, CmemAddress, CmemByteOffset, CmemOffset, CsrAddress, DeviceAddress,
    DimensionIndex, DimensionSize, DmaBufFd, DmaBufPeerAttachmentFlags, EventFdHandle,
    ExternalPjrtLibraryPath, FileDescriptor, GranuleSize, HbmAddress, HbmByteOffset, HbmOffset,
    HostBufferPinMode, HostVirtualAddress, HugepageSizeKind, ImemAddress, ImemBundleIndex,
    ImemBundlePc, ImemPc, InterruptVector, IoUringFixedBufferSlot, IoUringPollMode,
    IoUringQueueDepth, IoctlCommand, IommuGroupId, IovaAddr, IovaAddress, LaneCount,
    MIN_STAGING_STRIPE_BYTES, MmioOffset, NVME_DIRECT_BLOCK_ALIGN_BYTES, NumaMemoryPolicyKind,
    NumaNodeMask, NvmeCmbBarOffset, NvmeDirectBlockOffset, PageTableIndex, PciBdfAddress,
    PciBdfSlot, PciDeviceId, PciRevisionId, PciVendorId, PcieAcsCapabilityFlags, PcieDeviceId,
    PcieDomainBusDevFn, PcieP2pDistanceClass, PcieVendorId, SafetensorsHeaderByteLen, SmOffset,
    SmemAddress, SmemByteOffset, SmemOffset, SpMemAddress, SpmemAddress, StagingStripeBytes,
    StructSize, SublaneCount, SublaneMask, VfioDmaMapFlags, VmOffset, VmemAddress, VmemByteOffset,
    VmemOffset,
};
pub use self::element::{
    Bf16Scalar, DefaultIronwoodMxBlockScaler, E8m0BlockExponent, ElementType, F16Scalar,
    Fp4E2m1PairByte, IronwoodMxBlockScalePort, MxScalingBlockSize, QuantizedMxTensorSlab,
};
pub use self::enums::{
    AccumulationTreeOrder, ActivationRematPolicyKind, AttentionMaskKind, BufferState,
    CollectiveOpKind, CollectiveReductionOp, CompilationPhase, ComputeCollectiveOverlapGranularity,
    CoordinationMethodId, CoordinationOpcode, DebugCallbackEventKind, DmaDirection, DmaOpcode,
    DualGemmBackwardKind, EmbeddingEnginePhase, ExecutableState, ExportedSymbolCategory,
    Fp8FormatKind, FusedOptimizerKind, FusionKind, FusionRegionId, GqaHeadRatio,
    HostBufferSemantics, HostCommandOpcode, IciRoutingStrategy, MAX_MEGATRON_TP_SHARD_DEGREE,
    MasterWeightPrecisionPolicy, MegascaleTransportType, MegatronTpShardDegree, MemoryKind,
    MemoryLayoutType, MemorySpaceColor, MemorySpaceKind, MxuPrecisionMode, PjrtExtensionType,
    PjrtValueType, PrecisionMode, ProfilerState, ReductionKind, RoutingStrategy, ScalarAluOpcode,
    SwiGluGateLayout, TilingKind, TilingSpec, WholeStepFusionScheduleKind,
};
pub use self::hardware::{
    AmxOuterTileGeometry, AmxTilePaletteId, AmxTileRowBytes, AmxTileRowCount,
    BasisPointsUtilization, BfmmlaRegisterQuadShape, ChipCoordinates, ClockIslandMask,
    CooDedupBucketCount, CoreType, DmaQueueIndex, EmbeddingMutationResidency,
    FirmwareBlobSourceKind, H2dChannelCount, HibFirmwareSlotId, HibRevisionId,
    HibSiliconSecurityState, IciCreditBackpressureCycles, IciPortId, L2CacheBytes, L3CacheBytes,
    MAX_AMX_TILE_PALETTE_ID, MAX_AMX_TILE_REG_INDEX, MAX_AMX_TILE_ROW_BYTES, MAX_AMX_TILE_ROWS,
    MAX_BASIS_POINTS_UTILIZATION, MAX_H2D_CHANNEL_COUNT, MAX_HIB_FIRMWARE_SLOTS,
    MAX_ICI_VIRTUAL_CHANNELS, MAX_PCIE_COMPLETION_TIMEOUT_US, MAX_PLL_FREQUENCY_KHZ,
    MAX_SPARSECORE_DMA_QUEUES, MIN_COO_DEDUP_BUCKETS, MIN_L2_CACHE_BYTES, MIN_L3_CACHE_BYTES,
    MIN_PCIE_COMPLETION_TIMEOUT_US, MIN_PLL_FREQUENCY_KHZ, MicrocodeDigestBlake3,
    MicrocodeImageVersion, NumaNodeId, OcsCircuitSwitchId, OcsGlobalSyncEpoch,
    PcieCompletionTimeoutUs, PhysicalCoreCount, PllFrequencyKhz, PmuClockScaleDenominator,
    PmuClockScaleNumerator, PmuCounterDomain, PmuCycleCount, PmuRingWatermarkSlots, PodHostCount,
    PtpClockOffsetNs, PtpMaxSkewBudgetNs, PxcClockIslandMask, ResetOnOpenPolicy,
    SequencerGraduationPolicy, SerdesLaneRateGbps, SignedHibCertificateDigest,
    SparseCoreDmaQueueId, SparseCoreSubcoreMask, SpmemByteOffset, TensorCoreSpatialSplitMode,
    TileShape, TpuCoreType, TpuCoreTypeEnum, TpuGeneration, TpuVersionEnum, UlpErrorBound,
    VfioFlrResetState, VirtualChannelId, VmemBankConflictStalls, VpuDenormalFlushMode,
    WorkerThreadCount, XfeatureTilePermissionFlags,
};
pub use self::ids::{
    AbiVersionNumber, AmxTileRegIndex, BarrierId, BlockId, BufferDonationPair, BufferId,
    CallbackId, ChannelId, ChipId, CollectiveBarrierEpoch, CommunicatorId, CompilerId, ContextId,
    ContinuationId, CoreId, CoreIndex, DeviceId, DmaRingIndex, EventId, ExecutableId, GlobalChipId,
    GmrAccumId, GmrIndex, HibCommandQueueHead, HibCommandQueueTail, HibDoorbellEpoch,
    HibMailboxAuthToken, HostId, IciRingEpochId, ImemOffset, IncarnationId, LaunchId,
    LibTpuReleaseVersion, LocalHardwareId, LogicalSlotId, MatmulAccIndex, MemorySpaceId, MregIndex,
    MultiSlicePodCoordinate, OrdinalSeed, OutputSlotIndex, OverlayId, ParameterSlotIndex,
    PartitionId, PhysicalMregId, PhysicalPregId, PhysicalSregId, PhysicalVregId, PjrtApiVersion,
    PredRegIndex, PregId, PregIndex, ProcessIndex, RegionId, RemoteSyncFlagTarget, ReplicaId,
    RequestId, RunId, SemaphoreId, SflagId, SliceId, SparseCoreId, SregId, SregIndex, SsaValueId,
    StreamId, SyncFlagId, SyncFlagIndex, SyncFlagValue, TaskId, TcScOverlapSemaphorePair,
    TpuRuntimeAbiFeatureId, TpuRuntimeAbiFeatureVersion, TraceMeContextId, TransferManagerId,
    TransformId, VirtualRegId, VirtualSlotId, VmaskBits, VmaskIndex, VmregIndex, VregId, VregIndex,
    WindowId,
};
pub use self::shape::{
    Allocated, AttentionSequenceLength, DenseResourceAlignment, DenseResourceBlobOffset, DimVec,
    DynamicDimVec, LlmHiddenDimension, LogSumExpScratchSlot, MemoryLayout, ParallelHashChunkBytes,
    Shape, TensorShape, TypedDeviceBuffer, Unallocated,
};
pub use crate::error::LibtpuSdkErrorCode;
pub use crate::hal::emulator::SimdIsaLevel;

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn test_sdk_error_code_reexport() {
        for sdk_code_raw in [0_i32, 3, 5, 9, 13, 14] {
            let sdk_status = LibtpuSdkErrorCode::from(sdk_code_raw);
            assert_eq!(sdk_status.as_raw(), sdk_code_raw);
            assert_ne!(sdk_status.to_string(), "");
            assert_ne!(format!("{sdk_status:?}"), "");
        }
    }
}
