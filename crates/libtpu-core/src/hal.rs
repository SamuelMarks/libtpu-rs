//! Hardware Abstraction Layer (`TpuHal`) for simulated and Linux VFIO/Gasket TPU devices.
//!
//! Implements both an in-memory deterministic [`SimulatedTpuHal`] and a kernel-ioctl + `PCIe` BAR MMIO
//! backed [`LinuxDeviceHal`] supporting the reverse-engineered Gasket (`0xdc`) and VFIO (`0x3b`)
//! device protocols.

/// `filewrapper_toc` continuation bootloader & Brotli GCSR-defaults staging (§7.3).
///
pub mod bootloader_staging;
/// Authentic `TpuChipConfigProto` and 8-generation `GenerationGcsrLayout` loader.
///
pub mod chip_config;
/// `ReservedSmem`, `continuation_bootloader` staging, `TpuProgramCache`, and `ContinuationQueue` engine.
///
pub mod continuation_engine;
/// Cycle-accurate architectural Cloud TPU `PCIe`/`VFIO`/`Gasket` emulator (`VirtualVfioGasketDevice`).
///
pub mod emulator;
/// Tensor operation evaluation routines (`MXU`, `VALU`, `EUP`, and ICI collectives).
///
pub mod eval;
/// Multi-threaded SIMD host <-> `DeepSea` `(8, 128)` / `(16, 256)` HBM layout tiler and sub-lane packer.
///
pub mod hbm_layout_tiler;
/// `VFIO` (`0x3B`), `Gasket` (`0xDC`), buddy/slab HBM allocator, hugepage DMA staging, and `dma-buf` IOMMU layer.
///
pub mod iommu;
/// Linux VFIO and Gasket hardware device HAL ([`LinuxDeviceHal`]) and backend selector.
///
pub mod linux;
/// HBM/VMEM region allocation, BAR MMIO apertures, and device memory statistics.
///
pub mod memory;
/// Linux `sysfs` `PCIe` hardware discovery and TPU topology descriptors.
///
pub mod pci;
/// `sysfs` `PCIe` (`0x1ae0`) enumerator & `csr_register_map.json` BAR0 hardware CSR prober.
///
pub mod pcie;
/// Fixed-arena physical on-package HBM `DmaCommand` (`v5e`–`v7x` VF) and `UHI` (`v4`) transport session.
///
pub mod physical_chip_dma;
/// Wire-exact `TpuExecutableProto` loader, physical GCSR doorbell dispatcher, and Coroner fault recovery.
///
pub mod physical_dispatcher;
/// Physical generation-specific `PMU`, HBM trace-ring `D2H` `XSpace` harvester, and BAR0/GCSR sensors.
///
pub mod physical_pmu;
/// `Gasket` / `UHI` `SynchronousDriver` and `TpuPxcDriver` BAR2 `HostQueue` backend (`v4` / `v4lite`).
///
pub mod pxc_uhi_driver;
/// Gasket/VFIO `ioctl` constants, `DeepSea` BAR0 register maps, and CSR bitflags.
///
pub mod registers;
/// Anti-emulation physical Cloud TPU silicon proof auditor (`Proofs 1..=5`, `REAL_TODO_PLAN.md` §13.1).
///
pub mod silicon_proof;
/// Deterministic in-memory TPU hardware simulator ([`SimulatedTpuHal`]).
///
pub mod simulated;
/// Kernel driver `ioctl` and BAR0 MMIO traits and backend implementations.
///
pub mod syscall;
/// SR-IOV Virtual Function (`VF`) `FirmwareQueue` ring driver (`v5e`–`v7x`) and typed command engine.
///
pub mod vf_firmware_queue;
/// Architectural `TensorCore` VLIW execution state machine ([`TpuCoreVmState`]).
///
pub mod vm;
/// Calibrated Cloud TPU VPU Extended Unary Pipeline (`EUP`) hardware polynomial ROM models.
///
pub mod vpu_eup_rom;
/// Pure-Rust structured `WGSL` compute shader lowerer and `@workgroup_size(128, 1, 1)` raw VLIW/SparseCore VM.
///
pub mod wgsl;

#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod phase7_tests;

pub use self::bootloader_staging::{
    ContinuationBootloaderEntry, ContinuationBootloaderKind, StagedContinuationBootloaderPlan,
    load_embedded_filetoc_bootloader_catalog, parse_filetoc_bootloader_catalog_json,
    plan_continuation_bootloader_from_entries, plan_continuation_bootloader_staging,
    stage_continuation_bootloader_over_mmio,
};
pub use self::chip_config::{
    ChipArchiveEntry, DecodedHbmReservationEntry, GenerationGcsrLayout, HbmChannelInterleaveSpec,
    OFFICIAL_TPU_RUNTIME_BASE_ABI_VERSION, PhysicalHbmAddressingMode, PhysicalHbmCorePartition,
    PhysicalHbmPartitionMap, PhysicalHbmRegionKind, PhysicalHbmRegionSpan, SparseCoreGcsrWindow,
    TensorCoreGcsrWindow, canonical_chip_config_archive_name, canonical_chip_parts_archive_name,
    canonical_continuation_bootloader_archive_name, decode_chip_config_bytes,
    decode_chip_parts_bytes, decode_continuation_bootloader_bytes, decode_runtime_abi_bytes,
    embedded_chip_config_archives, embedded_chip_parts_archives,
    embedded_continuation_bootloader_archives, hbm_word_and_dma_granule_bytes,
    load_chip_config_by_archive_name, load_chip_config_for_generation,
    load_chip_parts_by_archive_name, load_chip_parts_for_generation,
    load_continuation_bootloader_by_archive_name, load_continuation_bootloader_for_generation,
    load_embedded_tpu_runtime_abi,
};
pub use self::continuation_engine::{
    CachedPhysicalProgramEntry, ContinuationBootloaderLaunchConfig, ContinuationBootloaderLoader,
    ContinuationBootloaderReport, ContinuationDescriptorRequest, ContinuationDispatchReceipt,
    ContinuationEngine, ContinuationQueueEngine, CoreContinuationRingSpec,
    DEFAULT_CONTINUATION_HBM_STACK_BYTES, EncodedContinuationDescriptor, FIRST_PARAMETER_SMEM_WORD,
    FIRST_XLA_BUFFER_SMEM_WORD, QueueFamilySpec, RESERVED_SMEM_WORDS, TENSORCORE_SMEM_TOTAL_WORDS,
    TENSORCORE_SMEM_USER_END_WORD, TpuProgramCache, XLA_USER_RESERVED_TOP_SMEM_WORDS,
    default_xla_user_reserved_top_smem_blocks, encode_continuation_descriptor,
    extract_core_program_code_and_data,
};
pub use self::emulator::{
    ArchitecturalBitStreamEngine, BitstreamExecutionSummary, CacheBlockingParams,
    DEFAULT_IMEM_PROGRAM_CACHE_CAPACITY, DEFAULT_PACKED_PANEL_CACHE_CAPACITY,
    DecodedImemCacheEntry, DecodedImemCacheKey, DecodedImemProgramCache, GEMM_KC, GEMM_MC, GEMM_NC,
    GemmWorkDescriptor, GemmWorkerPool, HBM_CMEM_RODATA_BASE, HBM_IMEM_SPARSECORE_BASE,
    HBM_IMEM_TENSORCORE_BASE, HBM_SLAB_MIN_BYTES, HBM_XPLANE_TRACE_RING_BASE,
    HardwareTraceRingRecord, LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES, PackedPanelCache,
    PackedPanelCacheKey, SimdIsaLevel, SparseHbmStore, SpmdWorkerSubteamScope,
    VirtualIciTorusFabric, VirtualVfioGasketDevice, active_gemm_worker_pool,
    global_gemm_worker_pool, global_host_gemm_invocations, global_packed_panel_cache,
    lookup_immutable_hbm_slab_token, pack_panel_a, pack_panel_a_bytes, pack_panel_b,
    pack_panel_b_bytes, record_host_gemm_invocation, recycle_large_hbm_slab,
    spmd_subteam_gemm_worker_pool, take_large_hbm_slab_for_overwrite,
};
pub use self::eval::{
    CustomCallHandlerFn, FUSED_DAG_STRIP_ELEMS, FusedExtInputView, MAX_WHILE_ITERATIONS,
    SpmdCollectiveRendezvousEngine, StridedReductionKind, StridedReductionPlan,
    invoke_custom_call_handler, register_custom_call_handler, unregister_custom_call_handler,
};
pub use self::iommu::{
    BAR0_HIB_DMA_RING_STATUS_OFFSET, BAR0_HIB_DMA_RING_TAIL_DOORBELL_OFFSET,
    BAR2_HUGEPAGE_ALIGNMENT_BYTES, BAR2_PIPELINED_WINDOW_MAX_BYTES,
    BAR2_PIPELINED_WINDOW_MIN_BYTES, BuddySlabHbmAllocator, DEFAULT_MULTI_QUEUE_URING_DEPTH,
    DIRECT_BAR2_P2P_THRESHOLD_BYTES, DmaBufPeerRecord, DmaBufPeerRegistry,
    EncodedHibDmaHardwareDescriptor, GasketIommuSession, HIB_DMA_STATUS_FAULT_MASK,
    HibDmaHostLayoutPolicy, HibDmaStagingConfig, HibDmaTransferDirection,
    HibPinnedStagingPartition, HugepageStagingPool, IO_URING_P2P_STRIPE_BYTES,
    LibibverbsDmaBufProvider, MAX_ORBAX_OCDBT_MANIFEST_BYTES, MAX_PINNED_BAR_VMAS_PER_CHIP,
    MultiQueueIoUringConfig, MultiQueueIoUringReport, ORBAX_OCDBT_MAGIC, OrbaxOcdbtArrayEntry,
    OrbaxOcdbtCheckpointManifest, OrbaxOcdbtHeaderParser, OrbaxOcdbtP2pLoaderPort,
    P2pDmaBufStreamPort, P2pFileStreamRequest, P2pTransferReport, PhysicalHibDmaEngine,
    PhysicalHibDmaTransferReport, PinnedDmaBuffer, RdmaDmaBufMemoryRegion, RdmaNicDmaBufPort,
    SafetensorsCheckpointManifest, SafetensorsHeaderParser, SafetensorsP2pLoaderPort,
    SafetensorsShardSlicePlan, SafetensorsTensorEntry, VfioBar2ApertureRegistry,
    VfioBar2PinnedWindow, VfioBar2PinningStats, VfioChipAttachSpec, VfioChipSession, VfioIommuMode,
    VfioIommuSession, VfioMsixQueueKind, VfioMultiChipDriver, VfioP2pDmaPort,
    encode_orbax_ocdbt_checkpoint_bytes, encode_safetensors_checkpoint_bytes,
    p2p_distance_class_label, stream_file_multi_queue_numa_io_uring, tile_row_major_to_16x256,
    untile_16x256_to_row_major,
};
pub use self::linux::{
    AsicTeardownSummary, AuthenticatedBareMetalLeaseGraduationReport,
    BAR0_CSR_ERROR_COLLECTOR_SOURCES, Bar2ApertureStatus,
    GASKET_LARGE_WEIGHT_TENSOR_THRESHOLD_BYTES, GasketChipAttachSpec, GasketChipSession,
    GasketMultiChipDriver, GasketPageTableEntry, GasketPageTableMode, GasketTwoLevelPageTable,
    HalBackend, HardwareDmaCommandDescriptor, HardwareDoorbellRing, HardwareReadinessReport,
    IciFaultDiagnosisReport, IndexedSparseCoreAdagradRequest, IndexedSparseCoreSgDmaPort,
    IndexedSparseCoreSgDmaReport, LinuxDeviceHal, MsiXInterruptReactor, PhysicalChipHandle,
    PhysicalPosixHardwareBackend, PhysicalSiliconDriverSession, create_default_hal,
    create_default_hal_with_sysfs, discover_pcie_tpu_devices_from_sysfs,
    parse_gasket_sysfs_bar_map, try_create_default_hal, try_create_default_hal_with_sysfs,
};
pub use self::memory::{
    DeviceMemoryStats, EPHEMERAL_SMALL_HBM_MAX_BYTES, EphemeralSmallHbmPool, HbmRegionAllocator,
    MappedBarAperture, MmioAperture, VmemRegionAllocator, ephemeral_small_hbm_bucket,
};
pub use self::pci::{
    DeviceSpec, DiscoveredPciTpuDevice, KernelDriverMode, PciDeviceEnumerator, PciSysfsScanner,
    PcieAcsBridgeHop, PcieAcsP2pTopologyReport, TopologySpec, scan_sysfs_pci_tpu_devices,
};
pub use self::pcie::{
    AsicSequencerBringUpConfig, AsicSequencerBringUpMachine, AsicSequencerBringUpReport,
    AuthenticatedHibAttachPort, AuthenticatedHibGraduationReport, BAR0_CSR_PMU_HBM_READ_BYTES,
    BAR0_CSR_PMU_HBM_WRITE_BYTES, BAR0_CSR_PMU_ICI_CREDIT_STALLS, BAR0_CSR_PMU_ICI_FEC_CORRECTED,
    BAR0_CSR_PMU_ICI_RX_BYTES, BAR0_CSR_PMU_ICI_TX_BYTES, BAR0_CSR_PMU_MXU_BUSY_CYCLES,
    BAR0_CSR_PMU_SC_COALESCED_UPDATES, BAR0_CSR_PMU_SC_SPMEM_DMA_CYCLES,
    BAR0_CSR_PMU_SC_UNIQUE_IDS, BAR0_CSR_PMU_TOTAL_STEP_CYCLES, BAR0_CSR_PMU_VMEM_CONFLICT_STALLS,
    BAR0_CSR_PMU_VMEM_PEAK_BYTES, BAR0_CSR_PMU_VPU_BUSY_CYCLES, Bar0CsrReader,
    Bar0PmuCounterSampler, GoldenCsrTraceStep, GoldenCsrTraceStepKind, HardwareCsrProber,
    HibCommandRingCompletion, HibInterruptCompletionPort, IciPortHardwareStatus,
    MicrocodeUploadPort, PCIE_DEVSTA_FATAL_ERR, PCIE_DEVSTA_UNSUPP_REQ, PcieBarResource,
    PhysicalBringUpHostMode, PhysicalChipBringUpConfig, PhysicalChipBringUpReport,
    PhysicalChipBringUpSequencer, PmuCounterReaderPort, PostFlrMicrocodeHandshakeReport,
    PreUngatedSiliconLeasePort, PreUngatedSiliconLeaseReport, ProbedChipCsrIdentity,
    SequencerBringUpPort, SiliconLeaseCoordinator, SysfsPcieEnumerator, SysfsTpuPcieFunction,
    configure_sysfs_reset_on_open_policy, golden_csr_trace_fixture, read_sysfs_accel_flag,
    read_sysfs_pcie_device_status, restore_sysfs_reset_on_open, verify_sysfs_devices_unowned,
};
pub use self::physical_dispatcher::{
    CapturedCoronerDiagnosticBundle, IFRT_SERIALIZED_EXECUTABLE_MAGIC, PhysicalExecutionDispatcher,
    PhysicalExecutionReport, PhysicalHostCommandHandler, PhysicalHostCommandRequest,
    PhysicalLinuxSiliconExecutionPort, PhysicalMsixWakeReason, PhysicalPjrtHostCallbackBridge,
    PhysicalProgramLoader, PhysicalSiliconExecutionPort, PhysicalTrapAndCoronerEngine,
    SampledHardwareTrapCsrs, StagedPhysicalExecutable, ZSTD_SEGMENT_ENVELOPE_MAGIC,
    build_code_segment_region_proto, build_llo_debug_source_map_proto,
    build_wire_exact_tpu_executable_proto, decode_memory_segment_payload,
    deserialize_wire_exact_tpu_executable, encode_memory_segment_payload,
    export_riegeli_compiler_metadata_blob, resolve_faulting_pc_to_hlo_op,
    serialize_wire_exact_riegeli_executable,
};
pub use self::pxc_uhi_driver::{
    MockPxcUhiBar2Responder, PXC_BAR2_DIRECT_WRITE_QUEUE_BASE, PXC_BAR2_HOST_QUEUE_BASE,
    PXC_BAR2_HOST_QUEUE_COUNT, PXC_BAR2_HOST_QUEUE_STRIDE, PXC_BAR2_MAGIC_QUEUE_0_BASE,
    PXC_BAR2_OUTFEED_QUEUE_0_BASE, PXC_BAR2_UHI_SYNC_FLAG_BASE, PXC_BAR2_UHI_SYNC_FLAG_IRQ_BASE,
    PxcCoreId, PxcDmaMemoryId, PxcHostQueueOffsets, PxcUhiDriver,
};
pub use self::vf_firmware_queue::{
    CommandQueueEntry, DiscoveredVfAttributes, FW_COMMAND_ENTRY_BYTES, FW_COMMAND_RING_IOVA,
    FW_RESPONSE_ENTRY_BYTES, FW_RESPONSE_RING_IOVA, FW_STATE_PAGE_FAULT_BIT, FW_STATE_PAGE_IOVA,
    FwArchitecturalResource, FwDmaCompletionMode, FwDmaDescriptorRequest, FwDmaEndpoint,
    FwDmaMemoryKind, FwDmaSyncUpdateMode, FwRunControlAction, FwSyncFlagOp,
    MockVfFirmwareQueueResponder, MockVfioIommuSyscalls, ResponseQueueEntry, VfAttributesQueryKind,
    VfFirmwareQueue, VfFirmwareQueueConfig, decode_dma_command, encode_breakpoint_command,
    encode_context_status_command, encode_dma_command, encode_error_control_command,
    encode_get_throttle_command, encode_global_chip_id_read, encode_global_chip_id_write,
    encode_indirect_state_command, encode_nop_command, encode_run_control_command,
    encode_run_status_command, encode_set_throttle_command, encode_sync_flag_command,
    encode_system_attribute_slice_mode, encode_vf_attributes_command,
};
pub use self::hbm_layout_tiler::{
    HbmTileGeometry, HostMatrixOrder, PARALLEL_HBM_TILER_THRESHOLD_BYTES,
    element_bytes_and_pack_factor, select_hbm_tiler_isa, should_use_hardware_tiled_8x128_hbm,
    tile_host_matrix_to_hbm, tiled_hbm_footprint_bytes, untile_hbm_to_host_matrix,
};
pub use self::physical_chip_dma::{
    DEFAULT_PHYSICAL_DMA_BOUNCE_BYTES, PHYSICAL_DMA_BOUNCE_IOVA, PhysicalChipDmaSession,
    PhysicalChipQueueDriver,
};
pub use self::physical_pmu::{
    ActivePhysicalTraceRingSession, BAR0_CSR_PMU_COUNTER_SET_MASK_HI,
    BAR0_CSR_PMU_COUNTER_SET_MASK_LO, BAR0_CSR_TRACE_RING_CAPACITY_BYTES,
    BAR0_CSR_TRACE_RING_ENABLE, BAR0_CSR_TRACE_RING_HBM_BASE_HI, BAR0_CSR_TRACE_RING_HBM_BASE_LO,
    BAR2_GCSR_PMU_HBM_READ_BYTES, BAR2_GCSR_PMU_HBM_WRITE_BYTES, BAR2_GCSR_PMU_ICI_CREDIT_STALLS,
    BAR2_GCSR_PMU_ICI_RX_BYTES, BAR2_GCSR_PMU_ICI_TX_BYTES, BAR2_GCSR_PMU_MXU_BUSY_CYCLES,
    BAR2_GCSR_PMU_SC_DMA_CYCLES, BAR2_GCSR_PMU_SC_UNIQUE_IDS, BAR2_GCSR_PMU_VMEM_BANK_STALLS,
    BAR2_GCSR_PMU_VPU_BUSY_CYCLES, GenerationHardwareTraceEntries, HarvestedPhysicalXSpaceReport,
    LibTpuHardwareSensorTelemetry, LibTpuHostSimdCapabilities, PhysicalHardwarePmuProfiler,
    query_global_hardware_sensor_telemetry, query_global_host_simd_capabilities,
    record_global_hardware_sensor_telemetry,
};
pub use self::registers::{
    AuthenticatedHibFirmwareDescriptor, BAR0_CSR_DUTY_CYCLE_PERCENT, BAR0_CSR_HBM_DMA_RING_HEAD,
    BAR0_CSR_HBM_DMA_RING_TAIL, BAR0_CSR_ICI_PORT_HEALTH_BASE, BAR0_CSR_ICI_PORT_HEALTH_STRIDE,
    BAR0_CSR_ICI_ROUTER_LINK_STATE, BAR0_CSR_ICI_ROUTING_TABLE_CTRL,
    BAR0_CSR_PMU_RING_OVERFLOW_COUNT, BAR0_CSR_PMU_RING_WATERMARK, BAR0_CSR_POWER_MILLIWATTS,
    BAR0_CSR_SPARSECORE_RUN_CONTROL, BAR0_CSR_SPARSECORE_SPMEM_WINDOW_BASE,
    BAR0_CSR_SPARSECORE_SPMEM_WINDOW_STRIDE, BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE,
    BAR0_CSR_SYNC_FLAG_BASE, BAR0_CSR_TENSORCORE_PC, BAR0_CSR_TENSORCORE_RUN_CONTROL,
    BAR0_CSR_TENSORCORE_STATUS, BAR0_CSR_TENSORCORE_SYNC_FLAG, BAR0_CSR_THERMAL_MILLICELSIUS,
    BAR2_ICI_SWITCH_UNICAST_TABLE_OFFSET, ChipRegisterMap, ClockIslandPowerFlags,
    CsrAccessPermission, CsrBitfieldSpec, CsrCatalogEntry, CsrRegisterDescriptor,
    DEFAULT_PMU_RING_CAPACITY_SLOTS, DmaRingDescriptor, EMBEDDED_CSR_REGISTER_MAP_BROTLI,
    GASKET_IOCTL_CLEAR_EVENTFD, GASKET_IOCTL_CLEAR_INTERRUPT_COUNTS, GASKET_IOCTL_MAP_BUFFER,
    GASKET_IOCTL_MAP_DMABUF, GASKET_IOCTL_NUMBER_PAGE_TABLES, GASKET_IOCTL_PAGE_TABLE_SIZE,
    GASKET_IOCTL_PARTITION_PAGE_TABLE, GASKET_IOCTL_REGISTER_INTERRUPT, GASKET_IOCTL_RESET,
    GASKET_IOCTL_SET_EVENTFD, GASKET_IOCTL_SIMPLE_PAGE_TABLE_SIZE, GASKET_IOCTL_UNMAP_BUFFER,
    GASKET_IOCTL_UNREGISTER_INTERRUPT, GasketInterruptEventFd, GasketInterruptMappingIoctl,
    GasketPageTableDmaBuf, GasketPageTableIoctl, HIB_AUTH_STATUS_READY_MASK, HbmDmaRingDescriptor,
    HibInitControlFlags, IciLinkHealthFlags, IciLinkStateFlags, OpticalPcsLockFlags,
    PCI_ACS_CTRL_REQ_REDIRECT, PCI_ACS_CTRL_UPSTREAM_FWD, PCI_CONFIG_COMMAND_OFFSET,
    PCI_EXT_CAP_ID_ACS, PllLockStatusFlags, PmuRingCalibrationPort, PmuRingCalibrationSnapshot,
    PostFlrMicrocodeDescriptor, SimulatedPmuRingCalibrationPort, TensorCoreControlFlags,
    TensorCoreStatusFlags, VFIO_CHECK_EXTENSION, VFIO_DEVICE_FEATURE_DMA_BUF,
    VFIO_DEVICE_FEATURE_GET, VFIO_DEVICE_FEATURE_IOCTL, VFIO_DEVICE_FEATURE_PROBE,
    VFIO_DEVICE_FEATURE_SET, VFIO_DEVICE_FLAGS_PCI, VFIO_DEVICE_FLAGS_RESET, VFIO_DEVICE_GET_INFO,
    VFIO_DEVICE_GET_IRQ_INFO, VFIO_DEVICE_GET_REGION_INFO, VFIO_DEVICE_RESET, VFIO_DEVICE_SET_IRQS,
    VfFirmwareQueueOffsets, VfInterruptControlTriplet,
    VFIO_DEVICE_SET_IRQS_IOCTL, VFIO_GET_API_VERSION, VFIO_GROUP_FLAGS_CONTAINER_SET,
    VFIO_GROUP_FLAGS_VIABLE, VFIO_GROUP_GET_DEVICE_FD, VFIO_GROUP_GET_STATUS,
    VFIO_GROUP_SET_CONTAINER, VFIO_GROUP_UNSET_CONTAINER, VFIO_IOMMU_MAP_DMA,
    VFIO_IOMMU_MAP_DMA_IOCTL, VFIO_IOMMU_UNMAP_DMA, VFIO_IOMMU_UNMAP_DMA_IOCTL,
    VFIO_IRQ_SET_ACTION_TRIGGER, VFIO_IRQ_SET_DATA_EVENTFD, VFIO_IRQ_SET_DATA_NONE,
    VFIO_PCI_MSIX_IRQ_INDEX, VFIO_REGION_INFO_FLAG_MMAP, VFIO_REGION_INFO_FLAG_READ,
    VFIO_REGION_INFO_FLAG_WRITE, VFIO_SET_IOMMU, VFIO_TYPE1_IOMMU, VFIO_TYPE1v2_IOMMU,
    VfioDeviceFeatureDmaBufIoctl, VfioDeviceInfoIoctl, VfioDmaMapFlags, VfioDmaMapIoctl,
    VfioDmaUnmapIoctl, VfioGroupStatusIoctl, VfioIrqInfoIoctl, VfioIrqSetFlags, VfioIrqSetIoctl,
    VfioRegionInfoIoctl, embedded_csr_register_map_json, global_csr_register_catalog,
};
pub use self::silicon_proof::{
    RealSiliconProofReport, RealSiliconProofSuite, SiliconGate6Proof1ZeroHostCpu,
    SiliconGate6Proof2Chained8x8192Mxu, SiliconGate6Proof3LowHostCpuRusage,
    SiliconGate6Proof4WrittenMultiGibHbm, SiliconGate6Proof5VolatileBarCsr,
    SiliconGate6Proof6FreshInputParity, SiliconProof1Observation, SiliconProof2Observation,
    SiliconProof3Observation, SiliconProof4GcsrSnapshot, SiliconProof5Observation,
    Uncheatable6ProofVerdict,
};
pub use self::simulated::SimulatedTpuHal;
pub use self::syscall::{
    AmxTileLifecyclePort, DiscoveredPciDevice, EmulatedKernelDriverBackend, GoldenMmioStep,
    GoldenMmioStepKind, GoldenTraceReplayMmioTransport, HostAmxTileLifecycle, IoctlPayload,
    KernelDriverOps, LINUX_ARCH_GET_XCOMP_PERM, LINUX_ARCH_REQ_XCOMP_PERM,
    LINUX_XFEATURE_XTILEDATA_BIT, MockKernelSyscalls, POSIX_ERRNO_EACCES, POSIX_ERRNO_EINVAL,
    POSIX_ERRNO_EPERM, POSIX_FIOCLEX_IOCTL, PhysicalMmioTransport, PosixKernelDriverBackend,
    RealLinuxSyscalls, SiliconMmioTransport, SimulatedKernelDriverBackend, SyscallProvider,
    VirtualTpuKernelDevice, classify_sysfs_pci_p2p_distance, discover_sysfs_tpu_pci_devices,
    evaluate_amx_xtiledata_grant, pcie_config_has_acs_p2p_redirect,
    resolve_io_uring_poll_mode_with_probe,
};
pub use self::vm::{
    DeepSeaVm, ExecutionScratchPool, ImemAttributeEntry, MultiCoreChipVmState, SparseCoreOptimizer,
    SparseCoreSubcoreState, SparseCoreVmState, TpuCoreVmState, TypedRegisterSlot,
    VmExecutionReport, VregTile2D, global_host_vm_bundle_executions,
    record_host_vm_bundle_executions,
};
pub use self::vpu_eup_rom::{
    PallasVpuSubnormalProfile, ScopedVpuDenormalFlushMode, ScopedVpuTranscendentalProfile,
    VpuSubnormalCharacterizationReport, VpuTranscendentalProfile, active_vpu_denormal_flush_mode,
    active_vpu_transcendental_profile, characterize_pallas_vpu_subnormals_for_generation,
    eval_pallas_vpu_div_f32, eval_pallas_vpu_exp2_f32, eval_pallas_vpu_mul_f32,
    eval_pallas_vpu_rcp_f32, eval_pallas_vpu_rsqrt_f32, flush_vpu_subnormal_bf16, ulp_distance_f32,
};
pub use crate::runtime_state::{SharedTpuRuntimeState, global_shared_runtime_state};

use crate::compiler::CompiledProgram;
use crate::error::LibTpuResult;
use crate::types::{ByteSize, DeviceAddress, DeviceId, MemoryKind};

/// Stack-inline (`<= 16` outputs) optional host-resident output byte buffers returned by
/// [`TpuHal::execute_program_with_cached_outputs`].
pub type CachedProgramOutputs = smallvec::SmallVec<[Option<Vec<u8>>; 16]>;

/// Hardware Abstraction Layer trait for TPU device discovery, HBM allocation, DMA transfers,
/// and program execution.
pub trait TpuHal: Send + Sync + std::fmt::Debug {
    /// Discovers the TPU topology for this backend.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError`] if hardware discovery fails.
    fn discover_topology(&self) -> LibTpuResult<TopologySpec>;

    /// Allocates a region of device memory on `device_id`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    /// * `memory_kind` - Target memory space kind.
    /// * `size` - Number of bytes to allocate.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::DeviceNotFound`] or [`crate::error::LibTpuError::OutOfMemory`] on failure.
    fn allocate_device_memory(
        &self,
        device_id: DeviceId,
        memory_kind: MemoryKind,
        size: ByteSize,
    ) -> LibTpuResult<DeviceAddress>;

    /// Frees a previously allocated device memory region.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    /// * `address` - Device address returned by [`TpuHal::allocate_device_memory`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError`] if the device or allocation does not exist.
    fn deallocate_device_memory(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
    ) -> LibTpuResult<()>;

    /// Writes host bytes into an allocated device memory buffer (Host-to-Device DMA).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    /// * `address` - Destination device address.
    /// * `data` - Source host byte slice.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::TransferFailed`] if the address or bounds are invalid.
    fn write_device_memory(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
        data: &[u8],
    ) -> LibTpuResult<()>;

    /// Reads device memory bytes into a host buffer (Device-to-Host DMA).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Source logical TPU device.
    /// * `address` - Source device address.
    /// * `out` - Destination host mutable byte slice.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::TransferFailed`] if the address or bounds are invalid.
    fn read_device_memory(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
        out: &mut [u8],
    ) -> LibTpuResult<()>;

    /// Copies bytes between two device memory buffers (Device-to-Device ICI / HBM copy).
    ///
    /// # Arguments
    ///
    /// * `src_device` - Source logical TPU device.
    /// * `src_addr` - Source device address.
    /// * `dst_device` - Destination logical TPU device.
    /// * `dst_addr` - Destination device address.
    /// * `size` - Number of bytes to copy.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::TransferFailed`] if either buffer is invalid or too small.
    fn copy_device_to_device(
        &self,
        src_device: DeviceId,
        src_addr: DeviceAddress,
        dst_device: DeviceId,
        dst_addr: DeviceAddress,
        size: ByteSize,
    ) -> LibTpuResult<()>;

    /// Executes a [`CompiledProgram`] on `device_id` reading from `inputs` and writing to `outputs`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    /// * `program` - Lowered TPU program.
    /// * `inputs` - Slice of input buffer [`DeviceAddress`] handles.
    /// * `outputs` - Slice of output buffer [`DeviceAddress`] handles.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::ExecutionFailed`] if the device is poisoned or buffers are invalid.
    fn execute_program(
        &self,
        device_id: DeviceId,
        program: &CompiledProgram,
        inputs: &[DeviceAddress],
        outputs: &[DeviceAddress],
    ) -> LibTpuResult<()>;

    /// Executes `program` on `device_id` and optionally returns host-resident output byte slabs (`<= max_cached_bytes` per output) so [`crate::pjrt::PjrtCoreBuffer`] can
    ///
    /// populate its lock-free pooled `AlignedTensorSlab` readout cache without a second D2H round-trip.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    /// * `program` - Lowered TPU program.
    /// * `inputs` - Slice of input buffer [`DeviceAddress`] handles.
    /// * `outputs` - Slice of output buffer [`DeviceAddress`] handles.
    /// * `max_cached_bytes` - Maximum byte length per output eligible for inline/pooled slab caching.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::ExecutionFailed`] if the device is poisoned or buffers are invalid.
    fn execute_program_with_cached_outputs(
        &self,
        device_id: DeviceId,
        program: &CompiledProgram,
        inputs: &[DeviceAddress],
        outputs: &[DeviceAddress],
        max_cached_bytes: usize,
    ) -> LibTpuResult<Option<CachedProgramOutputs>> {
        let _ = max_cached_bytes;
        self.execute_program(device_id, program, inputs, outputs)?;
        Ok(None)
    }

    /// Queries HBM memory allocation statistics for `device_id`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::DeviceNotFound`] if `device_id` is invalid.
    fn memory_stats(&self, device_id: DeviceId) -> LibTpuResult<DeviceMemoryStats>;

    /// Clears peak HBM memory statistics for `device_id` (`PJRT_Device_ClearMemoryStats`).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::DeviceNotFound`] if `device_id` is invalid.
    fn clear_memory_stats(&self, device_id: DeviceId) -> LibTpuResult<()>;

    /// Poisons execution on `device_id` with a specific status payload (`PJRT_Device_PoisonExecution`).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    /// * `reason` - Poison error description.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::DeviceNotFound`] if `device_id` is invalid.
    fn poison_device(&self, device_id: DeviceId, reason: String) -> LibTpuResult<()>;

    /// Releases any underlying OS kernel device file descriptors and MMIO mappings held by this HAL
    /// upon explicit client teardown (`PJRT_Client_Destroy`).
    fn release_hardware_resources(&self) {}

    /// Checks out a transient small (`<= 64 KiB`) HBM [`DeviceAddress`] on `device_id`,
    ///
    /// returning `(address, Some(bucket))` when backed by a per-HAL recycled slot pool or `(address, None)` when freshly allocated without pooling.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    /// * `size` - Requested on-device byte size.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError`] if `device_id` is invalid or allocation fails.
    fn checkout_ephemeral_small_hbm(
        &self,
        device_id: DeviceId,
        size: ByteSize,
    ) -> LibTpuResult<(DeviceAddress, Option<u8>)> {
        self.allocate_device_memory(device_id, MemoryKind::DeviceHbm, size)
            .map(|addr| (addr, None))
    }

    /// Returns a pooled transient small HBM [`DeviceAddress`] checked out via [`TpuHal::checkout_ephemeral_small_hbm`],
    ///
    /// falling back to [`TpuHal::deallocate_device_memory`] when the bucket is full or unpooled.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Owning logical TPU device.
    /// * `address` - Device address returned by [`TpuHal::checkout_ephemeral_small_hbm`].
    /// * `bucket` - Size-class bucket index returned at checkout.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError`] if fallback deallocation fails.
    fn recycle_ephemeral_small_hbm(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
        bucket: u8,
    ) -> LibTpuResult<()> {
        let _ = bucket;
        self.deallocate_device_memory(device_id, address)
    }

    /// Returns the hardware [`VpuTranscendentalProfile`] modeled by this HAL during program execution.
    fn hardware_vpu_transcendental_profile(&self) -> VpuTranscendentalProfile {
        VpuTranscendentalProfile::Ieee754Full
    }

    /// Reports whether this HAL instance is bound directly to physical Cloud TPU silicon ([`crate::config::ExecutionBackendProvenance::PhysicalTpuSilicon`]) or to the offline
    ///
    /// software emulator ([`crate::config::ExecutionBackendProvenance::VirtualEmulator`]).
    fn execution_backend_provenance(&self) -> crate::config::ExecutionBackendProvenance {
        crate::config::ExecutionBackendProvenance::VirtualEmulator
    }

    /// Reports the physical Linux `PCIe` character-device attachment state of this HAL
    /// ([`crate::types::PciDeviceAttachmentKind`]), orthogonal to where tensor compute runs.
    fn pci_device_attachment(&self) -> crate::types::PciDeviceAttachmentKind {
        crate::types::PciDeviceAttachmentKind::OfflineUnattached
    }

    /// Reports where tensor operations (`dot_general`, elementwise, reductions, collectives)
    /// actually execute for `device_id` ([`crate::types::ComputeExecutionProvenance`]).
    ///
    /// # Arguments
    ///
    /// * `_device_id` - Target logical TPU [`DeviceId`].
    fn compute_execution_provenance(
        &self,
        _device_id: DeviceId,
    ) -> crate::types::ComputeExecutionProvenance {
        crate::types::ComputeExecutionProvenance::HostCpuSimdRuntime
    }

    /// Reports the configured [`crate::config::TpuExecutionTargetMode`] for this HAL instance.
    fn execution_target_mode(&self) -> crate::config::TpuExecutionTargetMode {
        crate::config::TpuExecutionTargetMode::VirtualEmulatorOnly
    }

    /// Reports the configured [`crate::types::OutputMemoizationPolicy`] for this HAL instance.
    fn output_memoization_policy(&self) -> crate::types::OutputMemoizationPolicy {
        crate::types::OutputMemoizationPolicy::Disabled
    }

    /// Returns `true` when bare-metal `BAR2` `TensorCore` hardware dispatch drives `device_id`.
    ///
    /// When active, multi-device `PJRT` collectives execute directly over physical `ICI` links
    /// without host-side collective rendezvous.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU [`DeviceId`].
    fn uses_bare_metal_physical_ici(&self, _device_id: DeviceId) -> bool {
        false
    }

    /// Samples a live volatile hardware queue / `SyncFlag` / firmware-tick telemetry snapshot
    /// ([`SiliconProof4GcsrSnapshot`]) on `device_id` for anti-emulation Proof 5 auditing.
    ///
    /// # Arguments
    ///
    /// * `_device_id` - Target logical TPU [`DeviceId`].
    fn sample_volatile_silicon_gcsr_snapshot(
        &self,
        _device_id: DeviceId,
    ) -> SiliconProof4GcsrSnapshot {
        SiliconProof4GcsrSnapshot::default()
    }

    /// Replays a raw captured `.imem.bin` kernel binary directly through physical
    /// `VfFirmwareQueue` / `PxcUhiDriver` + `ContinuationQueue` on `device_id` (`Canary 1`, §8.2).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU [`DeviceId`].
    /// * `_raw_imem_bin` - Raw `DeepSea` `.imem.bin` binary bytes.
    /// * `_outputs` - Ordered output buffer [`DeviceAddress`] handles (`SMEM[262108 - j]`).
    /// * `_inputs` - Ordered input buffer [`DeviceAddress`] handles (`SMEM[262108 - num_outputs - i]`).
    /// * `_timeout_ms` - Maximum completion wait duration in milliseconds.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError`] if physical continuation execution is unavailable or faults.
    fn replay_raw_imem_binary(
        &self,
        device_id: DeviceId,
        _raw_imem_bin: &[u8],
        _outputs: &[DeviceAddress],
        _inputs: &[DeviceAddress],
        _timeout_ms: u64,
    ) -> LibTpuResult<ContinuationDispatchReceipt> {
        Err(crate::error::LibTpuError::real_hardware_compute_unavailable(
            device_id.0,
            "unknown",
            self.pci_device_attachment().as_str(),
            "OfflineEmulator",
            self.execution_target_mode().as_str(),
            String::from("replay_raw_imem_binary requires an attached physical ContinuationEngine"),
        ))
    }

    /// Streams `[file_offset_bytes .. +byte_len)` from a Safetensors / Orbax checkpoint `file_path` into `dst_address` on `device_id` using zero-copy `dma-buf` + `io_uring`
    ///
    /// `O_DIRECT` BAR2 P2P (or chip-local NUMA `HugepageStagingPool` fallback when `strict_p2p` is `false`).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU [`DeviceId`].
    /// * `dst_address` - Allocated HBM [`DeviceAddress`].
    /// * `file_path` - Source checkpoint filesystem path.
    /// * `file_offset_bytes` - Byte offset inside `file_path`.
    /// * `byte_len` - Number of bytes to load into `dst_address`.
    /// * `strict_p2p` - Whether to reject non-P2P topologies/filesystems with [`crate::error::LibTpuError::P2pDmaBufTransferError`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError`] if reading `file_path`, strict P2P validation, or HBM transfer fails.
    fn load_file_slice_to_device_p2p(
        &self,
        device_id: DeviceId,
        dst_address: DeviceAddress,
        file_path: &std::path::Path,
        file_offset_bytes: u64,
        byte_len: usize,
        strict_p2p: bool,
    ) -> LibTpuResult<P2pTransferReport> {
        let mut reg = VfioBar2ApertureRegistry::new();
        let mut pool = HugepageStagingPool::new();
        let mut peers = DmaBufPeerRegistry::new();
        let sys = MockKernelSyscalls::new(65_536);
        let req = P2pFileStreamRequest {
            device_id,
            file_path,
            file_offset_bytes,
            transfer_bytes: byte_len,
            sysfs_root: std::path::Path::new("/sys"),
            peer_bdf: "0000:00:00.0",
            tpu_bdf: "0000:00:04.0",
            numa_node: 0,
            fixed_buffer_slot: crate::types::IoUringFixedBufferSlot(0),
            strict_p2p,
        };
        let (bytes, rep) = reg.stream_nvme_file_slice_to_bar2(&sys, &mut pool, &mut peers, &req)?;
        if !bytes.is_empty() {
            self.write_device_memory(device_id, dst_address, &bytes)?;
        }
        Ok(rep)
    }
}

/// Hardware Abstraction Layer unit test suite.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[allow(clippy::cognitive_complexity)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
