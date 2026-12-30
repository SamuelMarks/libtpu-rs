//! Status-code, category, retriability, gRPC, and strongly-typed ID projections for [`LibTpuError`].

use super::{AbseilStatusCode, LibTpuError, LibtpuSdkErrorCode, PjrtErrorCode};

impl LibTpuError {
    /// Maps this [`LibTpuError`] to its corresponding [`PjrtErrorCode`].
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub const fn error_code(&self) -> PjrtErrorCode {
        match self {
            Self::NullPointer { .. }
            | Self::InvalidStructSize { .. }
            | Self::StructSizeMismatch { .. }
            | Self::InvalidArgument { .. }
            | Self::InvalidElementType { .. }
            | Self::InvalidDimension { .. }
            | Self::InvalidMemoryKind { .. }
            | Self::DmaAlignmentError { .. }
            | Self::EnvironmentParseError { .. }
            | Self::InvalidShape { .. }
            | Self::UnsupportedElementType { .. }
            | Self::ProtobufDecodeError { .. }
            | Self::ProstDecodeFailed(_)
            | Self::ProstReflectDescriptorFailed(_)
            | Self::GoblinParseFailed(_)
            | Self::LexoptParseFailed(_)
            | Self::ObjectParseFailed(_)
            | Self::GimliParseFailed(_)
            | Self::CppDemangleFailed(_)
            | Self::BinaryFormatError { .. }
            | Self::HloParseError { .. }
            | Self::InvalidCompilationPhase { .. }
            | Self::InvalidUtf8Argument { .. }
            | Self::StableHloParseError { .. }
            | Self::UnsupportedGeneration { .. }
            | Self::BufferShapeMismatch { .. }
            | Self::InvalidDeviceAddress { .. }
            | Self::MlirParseError { .. }
            | Self::MlirBytecodeDecodeError { .. }
            | Self::HloVerificationError { .. }
            | Self::LayoutAssignmentError { .. }
            | Self::ElfInspectionError { .. }
            | Self::DwarfCfiParseError { .. }
            | Self::BrotliDecompressionError { .. }
            | Self::Utf8ConversionFailed(_)
            | Self::Utf8ConversionError { .. }
            | Self::InvalidDimensionCount { .. }
            | Self::BufferSizeMismatch { .. }
            | Self::UnknownCompilationPhase { .. }
            | Self::InvalidTransportType { .. }
            | Self::WinnowParseFailed(_)
            | Self::HloLexerError { .. }
            | Self::UnexpectedToken { .. }
            | Self::UnexpectedEof { .. }
            | Self::UndefinedSsaValue { .. }
            | Self::UndefinedAlias { .. }
            | Self::DialectVerificationError { .. }
            | Self::ShapeInferenceError { .. }
            | Self::InvalidOpcode { .. }
            | Self::InvalidReductionOp { .. }
            | Self::InvalidExecutableFormat { .. }
            | Self::JsonSerializationError { .. }
            | Self::JsonSerializationFailed(_)
            | Self::TocPayloadChecksumMismatch { .. }
            | Self::InvalidMlirBytecodeGrouping { .. }
            | Self::VliwIsaCodecError { .. }
            | Self::SparseCoreCodecError { .. }
            | Self::SimdKernelShapeMismatch { .. }
            | Self::MegascaleDigestDecodeError { .. }
            | Self::StepwatchConfigError { .. }
            | Self::FrameworkInteropError { .. }
            | Self::FlashAttentionTilingError(_)
            | Self::NumaWorkerTopologyError(_)
            | Self::MegatronTpFusionError(_)
            | Self::AutodiffBackwardFusionError(_)
            | Self::AmxTileConfigurationError(_)
            | Self::MlirDenseResourceBorrowError(_)
            | Self::SafetensorsCheckpointFormatError(_)
            | Self::OrbaxOcdbtCheckpointFormatError(_)
            | Self::FusedBackwardAdamWTileError(_)
            | Self::StreamingMlirParameterIngestError(_)
            | Self::IronwoodMxBlockScaleError(_)
            | Self::DeepseaHardwareIsaEncodeError(_)
            | Self::ExecutableRelocationSegmentError(_)
            | Self::VirtualMeshThreadBudgetError(_)
            | Self::PipelinedLargeCollectiveChunkError(_)
            | Self::WgslShaderLoweringError(_)
            | Self::WgslVliwBitstreamTrap(_)
            | Self::DotGeneralDimensionContractMismatch(_)
            | Self::StridedGatherPlanInvalid(_)
            | Self::RelocatableLinkerFixupFailed(_) => PjrtErrorCode::InvalidArgument,
            Self::UnsupportedApiVersion { .. }
            | Self::UnimplementedOperation { .. }
            | Self::AbiVersionMismatch(_)
            | Self::WasmRuntimeUnsupported(_)
            | Self::MosaicDialectVersionUnsupported(_) => PjrtErrorCode::Unimplemented,
            Self::DeviceNotFound { .. }
            | Self::ChipNotFound { .. }
            | Self::HostNotFound { .. }
            | Self::MemorySpaceNotFound { .. }
            | Self::DmaMappingNotFound { .. }
            | Self::EmbeddingTableNotFound { .. }
            | Self::MetricNotFound { .. }
            | Self::CallbackNotFound { .. }
            | Self::InvalidCallbackId { .. }
            | Self::TransformNotFound { .. }
            | Self::ExtensionNotFound { .. }
            | Self::ProtoDescriptorNotFound { .. } => PjrtErrorCode::NotFound,
            Self::DeviceNotAddressable { .. }
            | Self::BufferDeleted { .. }
            | Self::ExecutableDeleted { .. }
            | Self::AliasAlreadyFulfilled { .. }
            | Self::AliasBufferAlreadyFulfilled { .. }
            | Self::ProfilerStateError { .. }
            | Self::ProfilerNotActive
            | Self::EmbeddingEngineNotInitialized
            | Self::BufferDonationAliasConflict(_)
            | Self::PcieAcsP2pTopologyError(_)
            | Self::PreUngatedSiliconLeaseError(_)
            | Self::WholeStepTrainingDonationError(_)
            | Self::AuthenticatedHibMicrocodeGraduationError(_)
            | Self::HostSimdPermissionActivationError(_)
            | Self::ZeroCopyDonatedHostAliasError(_) => PjrtErrorCode::FailedPrecondition,
            Self::ProfilerAlreadyActive => PjrtErrorCode::AlreadyExists,
            Self::OutOfMemory { .. }
            | Self::OutOfDeviceMemory { .. }
            | Self::RegisterAllocationFailed { .. }
            | Self::RegisterIndexOverflow { .. }
            | Self::VmemHeapAllocationFailed { .. }
            | Self::MemorySpaceAssignmentOom { .. }
            | Self::DmaMappingFailed { .. }
            | Self::HugepageH2dStagingError(_)
            | Self::SparseCoreCooDmaQueueError(_)
            | Self::VfioBar2P2pPinningError(_)
            | Self::SparseCoreSpmemOverlapError(_)
            | Self::EmulatedHbmQuotaExceededError(_)
            | Self::DeviceResidentWholeStepScheduleError(_) => PjrtErrorCode::ResourceExhausted,
            Self::NumericOverflow { .. }
            | Self::IntegerOverflow { .. }
            | Self::StreamOverflow { .. }
            | Self::MmioOutOfBounds { .. }
            | Self::EmbeddingScatterBoundsError(_)
            | Self::VpuSubnormalCharacterizationError(_)
            | Self::IronwoodHardwareSiliconParityError(_)
            | Self::MultiSlicePtpClockSyncError(_)
            | Self::MultiHostXSpaceMergeError(_)
            | Self::MultiRackPtpXSpaceMergeError(_)
            | Self::PagedKvCacheBlockTableError(_) => PjrtErrorCode::OutOfRange,
            Self::MegascaleBarrierTimeout { .. }
            | Self::SyncFlagTimeout { .. }
            | Self::HardwareRingTimeout { .. }
            | Self::HardwareTimeout { .. }
            | Self::ClockIslandUngateTimeout { .. }
            | Self::OpticalSerdesTrainingTimeout(_)
            | Self::SparseCoreSiliconQueueTimeout(_)
            | Self::SparseCoreAsyncOverlapSyncError(_)
            | Self::MultiHostPodCollectiveRendezvousError(_) => PjrtErrorCode::DeadlineExceeded,
            Self::EccUncorrectableFault { .. } => PjrtErrorCode::DataLoss,
            Self::CoordinationServiceError { status_code, .. } => {
                PjrtErrorCode::from_raw(*status_code)
            }
            Self::MegascaleRuntimeFault { error_type, .. } => match *error_type {
                1 => PjrtErrorCode::DeadlineExceeded,
                3 => PjrtErrorCode::Cancelled,
                _ => PjrtErrorCode::Internal,
            },
            Self::DevicePoisoned { .. }
            | Self::HardwareFault { .. }
            | Self::ProtobufEncodeError { .. }
            | Self::ProtoSchemaDriftError { .. }
            | Self::ProstEncodeFailed(_)
            | Self::CompilationFailed { .. }
            | Self::PhaseCompilationFailed { .. }
            | Self::SerializationFailed { .. }
            | Self::DeserializationFailed { .. }
            | Self::ExecutionFailed { .. }
            | Self::TransferFailed { .. }
            | Self::AsyncTransferError { .. }
            | Self::CollectiveError { .. }
            | Self::HostCommandError { .. }
            | Self::FfiBoundaryPanic { .. }
            | Self::InternalError { .. }
            | Self::EventError { .. }
            | Self::EventFailed { .. }
            | Self::LloSchedulingError { .. }
            | Self::LockPoisoned { .. }
            | Self::DmaRingSubmissionError { .. }
            | Self::PatternFusionError { .. }
            | Self::SparseCoreDispatchFailed { .. }
            | Self::AutotuneFailure { .. }
            | Self::SymbolExportManifestError(_)
            | Self::HardwareAsicTrapError(_)
            | Self::SiliconAntiEmulationGateFailed(_)
            | Self::ContinuationQueueDispatchError(_) => PjrtErrorCode::Internal,
            Self::HardwareIoError { .. }
            | Self::EventFdError { .. }
            | Self::SysfsDiscoveryFailed { .. }
            | Self::IoctlFailed { .. }
            | Self::VfioIommuError { .. }
            | Self::IciRoutingError { .. }
            | Self::HibSequencerHandshakeFailed { .. }
            | Self::FirmwareTraceReplayMismatch(_)
            | Self::PostFlrMicrocodeHandshakeFailed(_)
            | Self::MicrocodeFirmwareDiscoveryError(_)
            | Self::IciOpticalLinkError { .. }
            | Self::IciHardwareRingCollectiveError(_)
            | Self::OpticalRdmaPodCollectiveError(_)
            | Self::OpticalOcsTopologyReconfigError(_)
            | Self::HardwarePmuTelemetryError(_)
            | Self::PmuSiliconRingCalibrationError(_)
            | Self::AuthenticatedHibFirmwareError(_)
            | Self::HibCommandRingInterruptError(_)
            | Self::SparseCoreHardwareDoorbellError(_)
            | Self::P2pDmaBufTransferError(_)
            | Self::RdmaNicDmaBufRegistrationError(_)
            | Self::ExternalPjrtProxyLoadFailed(_)
            | Self::VfioContainerAttachError(_)
            | Self::VfioRegionMapError(_)
            | Self::PhysicalHibBringUpError(_)
            | Self::PhysicalHbmDmaEngineError(_)
            | Self::PhysicalIciFabricError(_)
            | Self::BareMetalPcieSwitchP2pError(_)
            | Self::IndexedSparseCoreSgDmaError(_)
            | Self::HierarchicalMultiRackOcsRoutingError(_)
            | Self::IronwoodPhysicalSiliconBringUpError(_)
            | Self::WebGpuAdapterUnavailable(_)
            | Self::WebGpuDeviceExecutionError(_)
            | Self::RealHardwareComputeUnavailable(_)
            | Self::VfFirmwareQueueOpenError(_)
            | Self::VfFirmwareCommandFailed(_)
            | Self::ContinuationBootloaderLaunchError(_)
            | Self::UhiSynchronousDriverError(_)
            | Self::IoError { .. }
            | Self::IoFailed(_) => PjrtErrorCode::Unavailable,
        }
    }

    /// Maps this [`LibTpuError`] to its corresponding [`PjrtErrorCode`].
    #[must_use]
    pub const fn pjrt_code(&self) -> PjrtErrorCode {
        self.error_code()
    }

    /// Maps this [`LibTpuError`] to its corresponding [`PjrtErrorCode`].
    #[must_use]
    pub const fn pjrt_error_code(&self) -> PjrtErrorCode {
        self.error_code()
    }

    /// Maps this [`LibTpuError`] to its corresponding [`AbseilStatusCode`].
    #[must_use]
    pub const fn abseil_code(&self) -> AbseilStatusCode {
        self.error_code()
    }

    /// Maps this [`LibTpuError`] to its corresponding [`AbseilStatusCode`].
    #[must_use]
    pub const fn abseil_status_code(&self) -> AbseilStatusCode {
        self.error_code()
    }

    /// Maps this [`LibTpuError`] to its corresponding [`LibtpuSdkErrorCode`].
    #[must_use]
    pub const fn sdk_code(&self) -> LibtpuSdkErrorCode {
        self.sdk_error_code()
    }

    /// Maps this [`LibTpuError`] to its corresponding [`LibtpuSdkErrorCode`].
    #[must_use]
    pub const fn sdk_error_code(&self) -> LibtpuSdkErrorCode {
        LibtpuSdkErrorCode::from_pjrt_code(self.error_code())
    }

    /// Returns the raw 32-bit signed C status code (`PJRT_Error_Code` / `TpuStatus` discriminant).
    #[must_use]
    pub const fn to_c_status_code(&self) -> i32 {
        self.error_code().as_raw()
    }

    /// Maps this [`LibTpuError`] to its corresponding `tensorflow::error::Code` (`0..=16`).
    #[must_use]
    pub const fn tensorflow_error_code(&self) -> i32 {
        self.error_code().as_raw()
    }

    /// Maps this [`LibTpuError`] to its corresponding `xla::megascale::runtime::external::MegaScaleRuntimeError` hang/fault category (`0` = None, `1` = Timeout,
    ///
    /// `2` = `NoProgress` / Collective Fault, `3` = Hardware / Transport Fault).
    #[must_use]
    pub const fn megascale_error_type(&self) -> i32 {
        match self {
            Self::MegascaleBarrierTimeout { .. }
            | Self::SyncFlagTimeout { .. }
            | Self::HardwareRingTimeout { .. }
            | Self::HardwareTimeout { .. }
            | Self::ClockIslandUngateTimeout { .. }
            | Self::OpticalSerdesTrainingTimeout(_)
            | Self::SparseCoreSiliconQueueTimeout(_)
            | Self::SparseCoreAsyncOverlapSyncError(_)
            | Self::MultiHostPodCollectiveRendezvousError(_) => 1,
            Self::MegascaleRuntimeFault { error_type, .. } => *error_type,
            Self::CollectiveError { .. }
            | Self::DevicePoisoned { .. }
            | Self::MegascaleDigestDecodeError { .. }
            | Self::IciRoutingError { .. }
            | Self::IciHardwareRingCollectiveError(_)
            | Self::OpticalRdmaPodCollectiveError(_)
            | Self::OpticalOcsTopologyReconfigError(_)
            | Self::PhysicalIciFabricError(_)
            | Self::HierarchicalMultiRackOcsRoutingError(_)
            | Self::PipelinedLargeCollectiveChunkError(_) => 2,
            Self::HardwareFault { .. }
            | Self::EccUncorrectableFault { .. }
            | Self::HardwareIoError { .. }
            | Self::IoctlFailed { .. }
            | Self::VfioIommuError { .. }
            | Self::HibSequencerHandshakeFailed { .. }
            | Self::FirmwareTraceReplayMismatch(_)
            | Self::PostFlrMicrocodeHandshakeFailed(_)
            | Self::MicrocodeFirmwareDiscoveryError(_)
            | Self::AuthenticatedHibFirmwareError(_)
            | Self::PreUngatedSiliconLeaseError(_)
            | Self::HugepageH2dStagingError(_)
            | Self::VfioBar2P2pPinningError(_)
            | Self::P2pDmaBufTransferError(_)
            | Self::RdmaNicDmaBufRegistrationError(_)
            | Self::DmaRingSubmissionError { .. }
            | Self::IciOpticalLinkError { .. }
            | Self::SparseCoreDispatchFailed { .. }
            | Self::SparseCoreCooDmaQueueError(_)
            | Self::SparseCoreSpmemOverlapError(_)
            | Self::SparseCoreHardwareDoorbellError(_)
            | Self::HibCommandRingInterruptError(_)
            | Self::PcieAcsP2pTopologyError(_)
            | Self::HardwarePmuTelemetryError(_)
            | Self::PmuSiliconRingCalibrationError(_)
            | Self::MultiSlicePtpClockSyncError(_)
            | Self::MultiHostXSpaceMergeError(_)
            | Self::VfioContainerAttachError(_)
            | Self::VfioRegionMapError(_)
            | Self::PhysicalHibBringUpError(_)
            | Self::PhysicalHbmDmaEngineError(_)
            | Self::HardwareAsicTrapError(_)
            | Self::AuthenticatedHibMicrocodeGraduationError(_)
            | Self::BareMetalPcieSwitchP2pError(_)
            | Self::IndexedSparseCoreSgDmaError(_)
            | Self::IronwoodPhysicalSiliconBringUpError(_)
            | Self::MultiRackPtpXSpaceMergeError(_)
            | Self::WebGpuAdapterUnavailable(_)
            | Self::WebGpuDeviceExecutionError(_)
            | Self::RealHardwareComputeUnavailable(_)
            | Self::SiliconAntiEmulationGateFailed(_)
            | Self::VfFirmwareQueueOpenError(_)
            | Self::VfFirmwareCommandFailed(_)
            | Self::ContinuationBootloaderLaunchError(_)
            | Self::ContinuationQueueDispatchError(_)
            | Self::UhiSynchronousDriverError(_) => 3,
            _ => 0,
        }
    }

    /// Returns the high-level semantic subsystem category for this [`LibTpuError`].
    #[must_use]
    pub const fn category(&self) -> &'static str {
        match self.error_code() {
            PjrtErrorCode::InvalidArgument | PjrtErrorCode::OutOfRange => "validation",
            PjrtErrorCode::NotFound => "lookup",
            PjrtErrorCode::FailedPrecondition | PjrtErrorCode::AlreadyExists => "state",
            PjrtErrorCode::ResourceExhausted => "memory",
            PjrtErrorCode::DeadlineExceeded => "timeout",
            PjrtErrorCode::Unavailable => "io",
            PjrtErrorCode::Unimplemented => "abi",
            _ => "runtime",
        }
    }

    /// Returns `true` if the operation that produced this [`LibTpuError`] is transient and retriable.
    #[must_use]
    pub const fn is_retriable(&self) -> bool {
        matches!(
            self.error_code(),
            PjrtErrorCode::Unavailable | PjrtErrorCode::DeadlineExceeded
        )
    }

    /// Returns `true` if this error represents a predetermined device execution error
    /// (`PJRT_TpuExecutable_IsPredeterminedError`).
    #[must_use]
    pub const fn is_predetermined_error(&self) -> bool {
        matches!(
            self,
            Self::DevicePoisoned { .. }
                | Self::BufferDeleted { .. }
                | Self::ExecutableDeleted { .. }
        )
    }

    /// Returns `true` if this error represents a collective or transfer cancellation placeholder
    /// (`PJRT_TpuExecutable_IsCancellationPlaceholderError`).
    #[must_use]
    pub const fn is_cancellation_placeholder_error(&self) -> bool {
        matches!(
            self,
            Self::AsyncTransferError { .. } | Self::EventError { .. } | Self::EventFailed { .. }
        )
    }

    /// Constructs a [`LibTpuError::DeviceNotFound`] from a strongly-typed [`crate::types::DeviceId`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Strongly-typed missing device identifier.
    #[must_use]
    pub const fn device_not_found(device_id: crate::types::DeviceId) -> Self {
        Self::DeviceNotFound {
            device_id: device_id.0,
        }
    }

    /// Constructs a [`LibTpuError::MemorySpaceNotFound`] from a strongly-typed [`crate::types::MemorySpaceId`].
    ///
    /// # Arguments
    ///
    /// * `memory_id` - Strongly-typed missing memory space identifier.
    #[must_use]
    pub const fn memory_space_not_found(memory_id: crate::types::MemorySpaceId) -> Self {
        Self::MemorySpaceNotFound {
            memory_id: memory_id.0,
        }
    }

    /// Constructs a [`LibTpuError::InvalidDeviceAddress`] from a strongly-typed [`crate::types::DeviceAddress`].
    ///
    /// # Arguments
    ///
    /// * `address` - Strongly-typed invalid HBM device address.
    #[must_use]
    pub const fn invalid_device_address(address: crate::types::DeviceAddress) -> Self {
        Self::InvalidDeviceAddress { address: address.0 }
    }

    /// Constructs a [`LibTpuError::OutOfMemory`] from strongly-typed [`crate::types::ByteSize`] quantities.
    ///
    /// # Arguments
    ///
    /// * `requested` - Requested allocation byte size.
    /// * `available` - Available device memory byte size.
    #[must_use]
    pub const fn out_of_memory(
        requested: crate::types::ByteSize,
        available: crate::types::ByteSize,
    ) -> Self {
        Self::OutOfMemory {
            requested_bytes: requested.0,
            available_bytes: available.0,
        }
    }

    /// Constructs a [`LibTpuError::BufferDeleted`] from a strongly-typed [`crate::types::BufferId`].
    ///
    /// # Arguments
    ///
    /// * `buffer_id` - Strongly-typed deleted buffer identifier.
    #[must_use]
    pub const fn buffer_deleted(buffer_id: crate::types::BufferId) -> Self {
        Self::BufferDeleted {
            buffer_id: buffer_id.0,
        }
    }

    /// Constructs a [`LibTpuError::AliasAlreadyFulfilled`] from a strongly-typed [`crate::types::BufferId`].
    ///
    /// # Arguments
    ///
    /// * `buffer_id` - Strongly-typed alias buffer identifier.
    #[must_use]
    pub const fn alias_already_fulfilled(buffer_id: crate::types::BufferId) -> Self {
        Self::AliasAlreadyFulfilled {
            buffer_id: buffer_id.0,
        }
    }

    /// Constructs a [`LibTpuError::ExecutableDeleted`] from a strongly-typed [`crate::types::ExecutableId`].
    ///
    /// # Arguments
    ///
    /// * `executable_id` - Strongly-typed deleted executable identifier.
    #[must_use]
    pub const fn executable_deleted(executable_id: crate::types::ExecutableId) -> Self {
        Self::ExecutableDeleted {
            executable_id: executable_id.0,
        }
    }

    /// Constructs a [`LibTpuError::HostNotFound`] from a strongly-typed [`crate::types::HostId`].
    ///
    /// # Arguments
    ///
    /// * `host_id` - Strongly-typed missing host identifier.
    #[must_use]
    pub const fn host_not_found(host_id: crate::types::HostId) -> Self {
        Self::HostNotFound { host_id: host_id.0 }
    }

    /// Constructs a [`LibTpuError::EventError`] from a strongly-typed [`crate::types::EventId`].
    ///
    /// # Arguments
    ///
    /// * `event_id` - Strongly-typed failed event identifier.
    /// * `reason` - Failure reason message.
    #[must_use]
    pub const fn event_error(event_id: crate::types::EventId, reason: String) -> Self {
        Self::EventError {
            event_id: event_id.0,
            reason,
        }
    }

    /// Constructs a [`LibTpuError::CallbackNotFound`] from a strongly-typed [`crate::types::CallbackId`].
    ///
    /// # Arguments
    ///
    /// * `callback_id` - Strongly-typed missing callback identifier.
    #[must_use]
    pub const fn callback_not_found(callback_id: crate::types::CallbackId) -> Self {
        Self::CallbackNotFound {
            callback_id: callback_id.0,
        }
    }

    /// Constructs a [`LibTpuError::CollectiveError`] from a strongly-typed [`crate::types::CommunicatorId`].
    ///
    /// # Arguments
    ///
    /// * `communicator_id` - Strongly-typed collective communicator identifier.
    /// * `op_name` - Collective operation name.
    /// * `reason` - Failure diagnostic string.
    #[must_use]
    pub const fn collective_error(
        communicator_id: crate::types::CommunicatorId,
        op_name: &'static str,
        reason: String,
    ) -> Self {
        Self::CollectiveError {
            communicator_id: communicator_id.0,
            op_name,
            reason,
        }
    }

    /// Extracts the canonical gRPC `(status_code, grpc_message)` pair from this [`LibTpuError`].
    #[must_use]
    pub fn grpc_status_and_message(self) -> (i32, String) {
        match self {
            Self::CoordinationServiceError {
                status_code,
                message,
                ..
            } => (status_code, message),
            other => {
                let code = other.error_code().as_raw();
                (code, other.to_string())
            }
        }
    }
}
