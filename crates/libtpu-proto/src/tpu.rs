//! Cloud TPU compilation environment (`xla.jellyfish.TpuCompilationEnvironment`), topology,
//!
//! `SparseCore` / `TPUEmbedding`, `TF2XLA`, XDB `CompilerMetadata`, and coredump protobuf types.
//!
//! Re-exports `prost-build` generated structs from `platforms/xla/service/jellyfish/`,
//! `platforms/deepsea/jellyfish/xdb/`, `platforms/asic_sw/lib/common/`,
//! `learning/45eac/research/pjrt/extensions/tpu_topology/`, and
//! `third_party/tensorflow/core/protobuf/tpu/`.

use super::descriptor::ProtoSchemaMessage;
use std::collections::BTreeMap;

pub use super::descriptor::generated_prost_schemas::libtpu::ext::tpu::{
    ChainedGemmVerificationProto, ChipThermalThrottleSummaryProto, CollatedTpuEmbeddingMemoryProto,
    ComputeProvenanceReportProto, FrequencyScalingTelemetryProto, HloModuleFingerprintProto,
    MosaicBackendConfigProto, MosaicDmaDescriptorProto, MosaicScratchpadLayoutProto,
    TpuCompilationFingerprintProto, TpuCompilerEnvironmentFingerprintProto,
    TpuEmbeddingHostNetworkConfigProto, TpuEmbeddingMemoryConfigProto,
    TpuEmbeddingPartitionedConfigProto, TpuPowerStateProto, TpuzActiveHloExecutionTraceProto,
    TpuzCoreTelemetrySnapshotProto, TpuzLiveBufferAllocationProto, WebGpuAdapterTelemetryProto,
    WgslComputeStageProto, WgslExecutableBundleProto, WgslVliwVmExecutionSummaryProto,
};
pub use super::descriptor::generated_prost_schemas::asic_sw::{
    AnalyzerInfo as CoredumpAnalyzerInfoProto, CoreDump as CoreDumpProto,
    CpuState as CoredumpCpuStateProto, FlightRecorder as FlightRecorderProto,
    GeneralInfo as CoredumpGeneralInfoProto, Info as CoredumpInfoProto, PowerInfo as PowerInfoProto,
    Pstate as PstateProto, Results as CoredumpResultsProto,
};
pub use super::descriptor::generated_prost_schemas::pjrt::tpu_topology_extension::{
    SliceConfig as SliceConfigProto, TpuPlatformConfig as TpuPlatformConfigProto,
    TpuPlatformConfigs as TpuPlatformConfigsProto,
};
pub use super::descriptor::generated_prost_schemas::platforms_deepsea::jellyfish::xdb::tpu_telemetry::{
    AllCoreStateSummaries as AllCoreStateSummariesProto,
    CurrentCoreStateSummary as CoreStallSummaryProto,
    StallArtifactMetadata as StallArtifactMetadataProto,
    TpuCoreIdentifier as TelemetryCoreIdentifierProto,
};
pub use super::descriptor::generated_prost_schemas::platforms_deepsea::jellyfish::xdb::{
    AllocationMetadata as XdbAllocationMetadataProto, CompilerMetadata as CompilerMetadataProto,
    LinkerFixupOptions as LinkerFixupOptionsProto, SymbolTable as CompilerSymbolTableProto,
    linker_fixup_options,
};
pub use super::descriptor::generated_prost_schemas::tensorflow::tf2xla::{
    Config as Tf2XlaConfigProto, Feed as Tf2XlaFeedProto, Fetch as Tf2XlaFetchProto,
    HostComputeMetadata as HostComputeMetadataProto,
    HostTransferMetadata as HostTransferMetadataProto,
    TensorId as Tf2XlaTensorIdProto, TensorMetadata as HostTransferTensorMetadataProto,
    Variable as Tf2XlaVariableProto, XlaArgumentProto,
};
pub use super::descriptor::generated_prost_schemas::tensorflow::tpu::{
    AdadeltaParameters as AdadeltaParametersProto,
    AdagradMomentumParameters as AdagradMomentumParametersProto,
    AdagradParameters as AdagradParametersProto, AdamParameters as AdamParametersProto,
    AssignParameters as AssignParametersProto,
    BoundedAdagradParameters as BoundedAdagradParametersProto,
    CenteredRmsPropParameters as CenteredRmsPropParametersProto,
    ClippingLimits as ClippingLimitsProto, CompilationResultProto,
    FrequencyAwareAdagradParameters as FrequencyAwareAdagradParametersProto,
    FrequencyEstimatorParameters as FrequencyEstimatorParametersProto,
    FtrlParameters as FtrlParametersProto,
    GradientAccumulationStatus as GradientAccumulationStatusProto,
    HotIdReplicationConfiguration as HotIdReplicationConfigurationProto,
    LearningRate as LearningRateProto, LionParameters as LionParametersProto,
    LowDimensionalPackingStatus as LowDimensionalPackingStatusProto,
    MdlAdagradLightParameters as MdlAdagradLightParametersProto,
    MomentumParameters as MomentumParametersProto,
    OnlineYogiParameters as OnlineYogiParametersProto,
    OptimizationParameters as OptimizationParametersProto,
    OptimizerDynamicInput as OptimizerDynamicInputProto, PaddingMap as PaddingMapProto,
    ProximalAdagradParameters as ProximalAdagradParametersProto,
    ProximalYogiParameters as ProximalYogiParametersProto,
    RmsPropParameters as RmsPropParametersProto,
    SimulatedQuantization as SimulatedQuantizationProto,
    SparseCoreTableLayout as SparseCoreTableLayoutProto,
    SparseCoreTableLayouts as SparseCoreTableLayoutsProto,
    StateVariableSpecification as StateVariableSpecificationProto,
    StochasticGradientDescentParameters as StochasticGradientDescentParametersProto,
    TopologyProto, TpuCompileMetadataProto,
    TpuEmbeddingConfiguration as TpuEmbeddingConfigurationProto,
    TpuHardwareFeature as TpuHardwareFeatureProto,
    UserDefinedProgramParameters as UserDefinedProgramParametersProto,
};
pub use super::descriptor::generated_prost_schemas::tensorflow::{
    ResourceHandleProto, TensorProto, TensorShapeProto, VariantTensorDataProto,
};
pub use super::descriptor::generated_prost_schemas::tpu::TpuTopologyArgsProto;
pub use super::descriptor::generated_prost_schemas::tpu::runtime::debug::{
    CoreDumpEvent as DebugCoreDumpEventProto, DeviceDebugEvent as DeviceDebugEventProto,
    FusionDebugCallbackAttributes as FusionDebugCallbackAttributesProto,
    MegascaleErrorDigestEvent as MegascaleErrorDigestEventProto,
    MegascaleErrorDigestEventMetadata as MegascaleErrorDigestEventMetadataProto,
    MegascaleErrorDigestEventPayload as MegascaleErrorDigestEventPayloadProto,
    MegascaleWorkerInfo as MegascaleWorkerInfoProto, TpuStallEvent as DebugTpuStallEventProto,
    device_debug_event, megascale_error_digest_event_payload, megascale_worker_info,
};
pub use super::descriptor::generated_prost_schemas::xla::jellyfish::{
    AutoProto, CallingConventionConfig as CallingConventionConfigProto,
    DbQueryType as JellyfishDbQueryTypeProto,
    EmitterLearnedCostModelOptions as EmitterLearnedCostModelOptionsProto,
    InputMemorySpaceColorConfig as InputMemorySpaceColorConfigProto,
    LayoutProfileProto as JellyfishLayoutProfileProto,
    LearnedCostModelClientOptions as JellyfishLearnedCostModelClientOptionsProto,
    LearnedCostModelMode as JellyfishLearnedCostModelModeProto,
    LloPacchettoTrace as LloPacchettoTraceProto, MemorySpaceProto as JellyfishMemorySpaceProto,
    MlOutputValidationStrategy as JellyfishMlOutputValidationStrategyProto,
    OpLayoutProposedProto as JellyfishOpLayoutProposedProto,
    OutputMemorySpaceColorConfig as OutputMemorySpaceColorConfigProto,
    RelocatableCallConfig as RelocatableCallConfigProto,
    ScopedMemoryConfig as ScopedMemoryConfigProto, ShardyOptions as JellyfishShardyOptionsProto,
    TpuCompilationEnvironment as TpuCompilationEnvironmentProto, auto_proto, llo_pacchetto_trace,
};
pub use super::descriptor::generated_prost_schemas::xla::tools::stepwatch::{
    Distribution as StepwatchDistributionProto,
    MetricWindowDelta as StepwatchMetricWindowDeltaProto,
    ReportStepWatchRequest as ReportStepwatchRequestProto,
    ReportStepWatchResponse as ReportStepwatchResponseProto,
    StepWatchConfig as StepwatchConfigProto, StepWatchCulprit as StepwatchCulpritProto,
    StepWatchDiagnosis as StepwatchDiagnosisProto, distribution as stepwatch_distribution,
    metric_window_delta as stepwatch_metric_window_delta, step_watch_config,
};
pub use super::descriptor::generated_prost_schemas::xla::memory_space_assignment::{
    ExpandedScopedAlternateMemoryMode, HloOperandFilter as MsaHloOperandFilterProto,
    HloPositionMatcher as MsaHloPositionMatcherProto,
    KeepInDefaultMemoryAction as MsaKeepInDefaultMemoryActionProto,
    MemoryBoundLoopOptimizerOptions as MemoryBoundLoopOptimizerOptionsProto,
    MsaSortOrderOverride as MsaSortOrderOverrideProto,
    MsaSortOrderOverrideOptions as MsaSortOrderOverrideOptionsProto,
    MsaSortOrderOverrides as MsaSortOrderOverridesProto,
    MsaTensorOverride as MsaTensorOverrideProto, MsaTensorOverrides as MsaTensorOverridesProto,
    PinInAlternateMemoryAction as MsaPinInAlternateMemoryActionProto,
    PreferredPrefetchOverride as PreferredPrefetchOverrideProto,
    PreferredPrefetchOverrideOptions as PreferredPrefetchOverrideOptionsProto,
    PreferredPrefetchOverrides as PreferredPrefetchOverridesProto,
    SlicedPrefetchOptions as SlicedPrefetchOptionsProto,
    msa_sort_order_override_options, msa_tensor_override, preferred_prefetch_override_options,
};

/// Alias for `tensorflow.TensorShapeProto.Dim`.
pub type TensorShapeDimProto =
    super::descriptor::generated_prost_schemas::tensorflow::tensor_shape_proto::Dim;

/// Alias for `tensorflow.ResourceHandleProto.DtypeAndShape`.
pub type ResourceDtypeAndShapeProto =
    super::descriptor::generated_prost_schemas::tensorflow::resource_handle_proto::DtypeAndShape;

/// Alias for `tensorflow.tf2xla.XlaArgumentProto.Shape`.
pub type XlaArgumentShapeProto =
    super::descriptor::generated_prost_schemas::tensorflow::tf2xla::xla_argument_proto::Shape;

/// Alias for `tensorflow.tpu.TPUCompileMetadataProto.Arg`.
pub type TpuCompileMetadataArgProto =
    super::descriptor::generated_prost_schemas::tensorflow::tpu::tpu_compile_metadata_proto::Arg;

/// Alias for `tensorflow.tpu.TPUCompileMetadataProto.Retval`.
pub type TpuCompileMetadataRetvalProto =
    super::descriptor::generated_prost_schemas::tensorflow::tpu::tpu_compile_metadata_proto::Retval;

/// Alias for `tensorflow.tpu.TPUEmbeddingConfiguration.TableDescriptor`.
pub type EmbeddingTableDescriptorProto = super::descriptor::generated_prost_schemas::tensorflow::tpu::tpu_embedding_configuration::TableDescriptor;

/// Alias for `tensorflow.tpu.TPUEmbeddingConfiguration.FeatureDescriptor`.
pub type EmbeddingFeatureDescriptorProto = super::descriptor::generated_prost_schemas::tensorflow::tpu::tpu_embedding_configuration::FeatureDescriptor;

/// Alias for `tensorflow.tpu.TPUEmbeddingConfiguration.SpmdSharding`.
pub type EmbeddingSpmdShardingProto = super::descriptor::generated_prost_schemas::tensorflow::tpu::tpu_embedding_configuration::SpmdSharding;

/// Alias for `tensorflow.tpu.StateVariableSpecification.UserDefined`.
pub type StateVariableUserDefinedProto = super::descriptor::generated_prost_schemas::tensorflow::tpu::state_variable_specification::UserDefined;

/// Alias for `tensorflow.tpu.StateVariableSpecification.FillWithConstant`.
pub type StateVariableFillWithConstantProto = super::descriptor::generated_prost_schemas::tensorflow::tpu::state_variable_specification::FillWithConstant;

/// Static descriptor specification for a `TpuCompilationEnvironment` compiler flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JellyfishCompilationEnvFieldSpec {
    /// Protobuf field tag number.
    pub tag: u32,
    /// Canonical `--xla_tpu_*` flag name without leading dashes.
    pub name: &'static str,
    /// Protobuf scalar/enum wire type name (`"bool"`, `"int32"`, `"int64"`, `"double"`, `"string"`).
    pub wire_type: &'static str,
    /// Canonical default value literal string.
    pub default_value: &'static str,
}

/// Validated table of core `xla.jellyfish.TpuCompilationEnvironment` and runtime CLI flags.
pub static JELLYFISH_COMPILATION_ENV_FIELD_SPECS: [JellyfishCompilationEnvFieldSpec; 33] = [
    JellyfishCompilationEnvFieldSpec {
        tag: 2,
        name: "xla_tpu_sdc_checker_instrument_megacore_fusion",
        wire_type: "bool",
        default_value: "false",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 4,
        name: "xla_tpu_allocate_scoped_vmem_at_same_offset",
        wire_type: "bool",
        default_value: "true",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 14,
        name: "xla_tpu_max_cmem_used_by_memory_space_assignment",
        wire_type: "int64",
        default_value: "-1",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 81,
        name: "xla_tpu_autotune_windows",
        wire_type: "bool",
        default_value: "true",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 116,
        name: "xla_jf_use_rng_bit_generator_emitter",
        wire_type: "bool",
        default_value: "true",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 117,
        name: "xla_tpu_expand_rng_bit_generator",
        wire_type: "bool",
        default_value: "true",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 150,
        name: "xla_tpu_enable_latency_hiding_scheduler",
        wire_type: "bool",
        default_value: "true",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 153,
        name: "xla_tpu_spmd_auto_partitioning",
        wire_type: "bool",
        default_value: "true",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 241,
        name: "xla_jf_enable_pipelining",
        wire_type: "bool",
        default_value: "true",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 418,
        name: "xla_tpu_scoped_vmem_limit_kib",
        wire_type: "int64",
        default_value: "16384",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 629,
        name: "xla_tpu_msa_reduce_scoped_vmem_limit",
        wire_type: "bool",
        default_value: "false",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 10001,
        name: "xla_tpu_enable_megacore_fusion",
        wire_type: "bool",
        default_value: "true",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 10002,
        name: "xla_tpu_enable_async_collective_fusion",
        wire_type: "bool",
        default_value: "true",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 10003,
        name: "xla_tpu_spmd_rng_bit_generator_unsafe",
        wire_type: "bool",
        default_value: "false",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 10004,
        name: "xla_tpu_use_shardy_partitioner",
        wire_type: "bool",
        default_value: "true",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 10005,
        name: "xla_tpu_autotune_level",
        wire_type: "int32",
        default_value: "2",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 10006,
        name: "xla_tpu_xplane_trace_level",
        wire_type: "int32",
        default_value: "1",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 10007,
        name: "xla_tpu_enable_windowed_einsum",
        wire_type: "bool",
        default_value: "true",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 1382,
        name: "xla_tpu_enable_one_hot_dot_to_gather",
        wire_type: "auto_bool",
        default_value: "true",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 1383,
        name: "xla_tpu_one_hot_dot_to_gather_min_num_classes",
        wire_type: "auto_u32",
        default_value: "8",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 1384,
        name: "xla_tpu_enable_sc_tc_pipelining_debug_logs",
        wire_type: "auto_bool",
        default_value: "false",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 1385,
        name: "xla_tpu_enable_gather_subgraph_pipelining",
        wire_type: "auto_bool",
        default_value: "true",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 1386,
        name: "xla_sc_enable_dma_send_sync_flag_tracker",
        wire_type: "auto_bool",
        default_value: "true",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 1388,
        name: "xla_tpu_sparse_core_all_to_all_max_rdma_size_kib",
        wire_type: "auto_u64",
        default_value: "256",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 1389,
        name: "xla_tpu_sparse_core_all_to_all_max_concurrent_dmas",
        wire_type: "auto_u32",
        default_value: "8",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 1390,
        name: "xla_tpu_num_sparse_cores_for_copy_offloading",
        wire_type: "auto_u32",
        default_value: "0",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 1391,
        name: "xla_sc_use_agentic_copy_cost_model",
        wire_type: "auto_bool",
        default_value: "false",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 1393,
        name: "xla_tpu_enable_partial_group_all_reduce_scatter_fusion",
        wire_type: "auto_bool",
        default_value: "true",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 1394,
        name: "xla_sc_allow_id_dropping",
        wire_type: "auto_bool",
        default_value: "false",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 1397,
        name: "xla_tpu_buffer_assignment_non_sequential_algorithm",
        wire_type: "auto_enum",
        default_value: "DEFAULT",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 1398,
        name: "xla_tpu_enable_fp8xn_rewrite",
        wire_type: "auto_bool",
        default_value: "true",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 1399,
        name: "xla_tpu_llo_linter_track_strided_dmas",
        wire_type: "auto_bool",
        default_value: "true",
    },
    JellyfishCompilationEnvFieldSpec {
        tag: 1402,
        name: "xla_tpu_lhs_respect_sc_hbm_temporaries",
        wire_type: "auto_bool",
        default_value: "true",
    },
];

/// Extension helpers on [`TpuCompilationEnvironmentProto`] for dynamic descriptor reflection and CLI flag sync.
pub trait TpuCompilationEnvironmentProtoExt: Sized {
    /// Looks up a [`JellyfishCompilationEnvFieldSpec`] by flag name (with or without `--`) or numeric tag.
    ///
    /// # Arguments
    ///
    /// * `name_or_tag` - Flag name or numeric field tag string.
    #[must_use]
    fn lookup_jellyfish_field_spec(
        name_or_tag: &str,
    ) -> Option<&'static JellyfishCompilationEnvFieldSpec>;

    /// Returns all real field names defined on `xla.jellyfish.TpuCompilationEnvironment` in `libtpu.so`.
    #[must_use]
    fn list_jellyfish_schema_field_names() -> Vec<&'static str>;

    /// Resolves a [`prost_reflect::MessageDescriptor`] and [`prost_reflect::DynamicMessage`]
    /// for `full_name` using the wire encoding of `self`.
    ///
    /// # Arguments
    ///
    /// * `full_name` - Fully-qualified protobuf message name in the global descriptor pool.
    #[must_use]
    fn reflect_as_message_by_name(
        &self,
        full_name: &str,
    ) -> Option<(
        prost_reflect::MessageDescriptor,
        prost_reflect::DynamicMessage,
    )>;

    /// Reads any field on `xla.jellyfish.TpuCompilationEnvironment` (by name or numeric tag) as a string,
    ///
    /// falling back to [`Self::lookup_jellyfish_field_spec`] defaults or `"default"`.
    ///
    /// # Arguments
    ///
    /// * `field_name_or_tag` - Field name (with or without `--`) or decimal tag string.
    #[must_use]
    fn get_field_as_string(&self, field_name_or_tag: &str) -> String;

    /// Reads `field_name_or_tag` against `schema_name` in the global descriptor pool.
    ///
    /// # Arguments
    ///
    /// * `schema_name` - Fully-qualified protobuf message name.
    /// * `field_name_or_tag` - Field name or numeric tag string.
    #[must_use]
    fn get_field_as_string_in_schema(&self, schema_name: &str, field_name_or_tag: &str) -> String;

    /// Sets a field on `xla.jellyfish.TpuCompilationEnvironment` (by name or numeric tag) from a CLI string value,
    ///
    /// storing unrecognized custom key/value pairs in the sweep profile annotation.
    ///
    /// # Arguments
    ///
    /// * `field_name_or_tag` - Field name (with or without `--`) or decimal tag string.
    /// * `raw_value` - String value to parse and assign.
    fn set_field_from_str(&mut self, field_name_or_tag: &str, raw_value: &str);

    /// Sets `field_name_or_tag` against `schema_name` in the global descriptor pool.
    ///
    /// # Arguments
    ///
    /// * `schema_name` - Fully-qualified protobuf message name.
    /// * `field_name_or_tag` - Field name or numeric tag string.
    /// * `raw_value` - String value to parse and assign.
    fn set_field_from_str_in_schema(
        &mut self,
        schema_name: &str,
        field_name_or_tag: &str,
        raw_value: &str,
    );

    /// Parses a whitespace-delimited CLI flag string (`--xla_tpu_foo=bar --xla_tpu_bool`) into a
    /// [`TpuCompilationEnvironmentProto`].
    ///
    /// # Arguments
    ///
    /// * `cli_flags` - Whitespace-separated `--key=value` or `--bool_flag` arguments.
    #[must_use]
    fn from_cli_flags(cli_flags: &str) -> Self;

    /// Exports all explicitly set fields on this [`TpuCompilationEnvironmentProto`] into
    /// `(scoped_vmem_limit_kib, extra_flags)`.
    ///
    /// # Arguments
    ///
    /// * `scoped_vmem_limit_kib` - Mutable VMEM limit in KiB updated when positive.
    /// * `extra_flags` - Mutable flag key/value map receiving explicitly populated fields.
    fn apply_to_flag_map(
        &self,
        scoped_vmem_limit_kib: &mut u64,
        extra_flags: &mut BTreeMap<String, String>,
    );

    /// Exports set fields from `schema_name` on `self` into `(scoped_vmem_limit_kib, extra_flags)`.
    ///
    /// # Arguments
    ///
    /// * `schema_name` - Fully-qualified protobuf message name.
    /// * `scoped_vmem_limit_kib` - Mutable VMEM limit in KiB updated when positive.
    /// * `extra_flags` - Mutable flag key/value map receiving explicitly populated fields.
    fn apply_to_flag_map_in_schema(
        &self,
        schema_name: &str,
        scoped_vmem_limit_kib: &mut u64,
        extra_flags: &mut BTreeMap<String, String>,
    );
}

impl TpuCompilationEnvironmentProtoExt for TpuCompilationEnvironmentProto {
    fn lookup_jellyfish_field_spec(
        name_or_tag: &str,
    ) -> Option<&'static JellyfishCompilationEnvFieldSpec> {
        let key = name_or_tag.trim_start_matches('-');
        key.parse::<u32>().map_or_else(
            |_| {
                JELLYFISH_COMPILATION_ENV_FIELD_SPECS
                    .iter()
                    .find(|s| s.name == key)
            },
            |tag_num| {
                JELLYFISH_COMPILATION_ENV_FIELD_SPECS
                    .iter()
                    .find(|s| s.tag == tag_num)
            },
        )
    }

    fn list_jellyfish_schema_field_names() -> Vec<&'static str> {
        let pool = crate::descriptor::global_descriptor_pool();
        pool.get_message_by_name(Self::PROTO_FULL_NAME)
            .into_iter()
            .flat_map(|desc| {
                desc.fields()
                    .map(|fd| {
                        JELLYFISH_COMPILATION_ENV_FIELD_SPECS
                            .iter()
                            .find(|s| s.name == fd.name())
                            .map_or("xla_tpu_scoped_vmem_limit_kib", |s| s.name)
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    fn reflect_as_message_by_name(
        &self,
        full_name: &str,
    ) -> Option<(
        prost_reflect::MessageDescriptor,
        prost_reflect::DynamicMessage,
    )> {
        use prost::Message as _;
        let desc = crate::descriptor::global_descriptor_pool().get_message_by_name(full_name)?;
        let mut dyn_msg = prost_reflect::DynamicMessage::new(desc.clone());
        let _ = dyn_msg.merge(self.encode_proto().as_slice());
        Some((desc, dyn_msg))
    }

    fn get_field_as_string(&self, field_name_or_tag: &str) -> String {
        self.get_field_as_string_in_schema(Self::PROTO_FULL_NAME, field_name_or_tag)
    }

    fn get_field_as_string_in_schema(&self, schema_name: &str, field_name_or_tag: &str) -> String {
        use prost_reflect::{Kind, ReflectMessage as _, Value};
        let clean = field_name_or_tag.trim_start_matches('-');
        if let Some((desc, dyn_msg)) = self.reflect_as_message_by_name(schema_name) {
            let field_opt = clean
                .parse::<u32>()
                .ok()
                .and_then(|tag| desc.get_field(tag))
                .or_else(|| desc.get_field_by_name(clean));
            if let Some(field) = field_opt {
                if dyn_msg.has_field(&field) {
                    let val = dyn_msg.get_field(&field);
                    return match val.as_ref() {
                        Value::Bool(v) => v.to_string(),
                        Value::I32(v) | Value::EnumNumber(v) => v.to_string(),
                        Value::I64(v) => v.to_string(),
                        Value::U32(v) => v.to_string(),
                        Value::U64(v) => v.to_string(),
                        Value::F32(v) => v.to_string(),
                        Value::F64(v) => v.to_string(),
                        Value::String(s) => s.clone(),
                        Value::Message(sub)
                            if sub.descriptor().full_name() == "xla.jellyfish.AutoProto" =>
                        {
                            for af in sub.descriptor().fields() {
                                if sub.has_field(&af) {
                                    return match sub.get_field(&af).as_ref() {
                                        Value::Bool(v) => v.to_string(),
                                        Value::I64(v) => v.to_string(),
                                        Value::U64(v) => v.to_string(),
                                        Value::EnumNumber(v)
                                            if af.name()
                                                == "assignment_algorithm_for_computations_without_ordering" =>
                                        {
                                            String::from(if *v == 1 {
                                                "FAST_MERGE"
                                            } else {
                                                "SPATIAL"
                                            })
                                        }
                                        Value::I32(v) | Value::EnumNumber(v) => v.to_string(),
                                        Value::U32(v) => v.to_string(),
                                        Value::F64(v) => v.to_string(),
                                        Value::F32(v) => v.to_string(),
                                        Value::String(s) => s.clone(),
                                        _ => String::from("set"),
                                    };
                                }
                            }
                            String::from("auto")
                        }
                        _ => String::from("set"),
                    };
                }
                if field.kind() == Kind::Bool {
                    return String::from("false");
                }
            }
        }
        if let Some(custom_path) = &self.xla_tpu_scoped_vmem_limit_sweep_profile_path {
            for kv in custom_path.split(';') {
                if let Some((k, v)) = kv.split_once('=') {
                    if k == clean {
                        return String::from(v);
                    }
                }
            }
        }
        if let Some(spec) = Self::lookup_jellyfish_field_spec(clean) {
            return String::from(spec.default_value);
        }
        String::from("default")
    }

    fn set_field_from_str(&mut self, field_name_or_tag: &str, raw_value: &str) {
        self.set_field_from_str_in_schema(Self::PROTO_FULL_NAME, field_name_or_tag, raw_value);
    }

    #[allow(clippy::too_many_lines)]
    fn set_field_from_str_in_schema(
        &mut self,
        schema_name: &str,
        field_name_or_tag: &str,
        raw_value: &str,
    ) {
        use prost::Message as _;
        use prost_reflect::{DynamicMessage, Kind, Value};
        let clean = field_name_or_tag.trim_start_matches('-');
        if let Some((desc, mut dyn_msg)) = self.reflect_as_message_by_name(schema_name) {
            let field_opt = clean
                .parse::<u32>()
                .ok()
                .and_then(|tag| desc.get_field(tag))
                .or_else(|| desc.get_field_by_name(clean));
            if let Some(field) = field_opt {
                let parsed_val = match field.kind() {
                    Kind::Bool => Some(Value::Bool(matches!(
                        raw_value.trim(),
                        "true" | "1" | "yes" | "True" | "TRUE"
                    ))),
                    Kind::Int32 | Kind::Sint32 | Kind::Sfixed32 => {
                        raw_value.trim().parse::<i32>().ok().map(Value::I32)
                    }
                    Kind::Int64 | Kind::Sint64 | Kind::Sfixed64 => {
                        raw_value.trim().parse::<i64>().ok().map(Value::I64)
                    }
                    Kind::Uint32 | Kind::Fixed32 => {
                        raw_value.trim().parse::<u32>().ok().map(Value::U32)
                    }
                    Kind::Uint64 | Kind::Fixed64 => {
                        raw_value.trim().parse::<u64>().ok().map(Value::U64)
                    }
                    Kind::Float => raw_value.trim().parse::<f32>().ok().map(Value::F32),
                    Kind::Double => raw_value.trim().parse::<f64>().ok().map(Value::F64),
                    Kind::String => Some(Value::String(String::from(raw_value))),
                    Kind::Enum(en_desc) => raw_value
                        .trim()
                        .parse::<i32>()
                        .ok()
                        .or_else(|| {
                            en_desc
                                .get_value_by_name(raw_value.trim())
                                .map(|v| v.number())
                        })
                        .map(Value::EnumNumber),
                    Kind::Message(sub_desc)
                        if sub_desc.full_name() == "xla.jellyfish.AutoProto" =>
                    {
                        let mut auto_msg = DynamicMessage::new(sub_desc.clone());
                        let trimmed = raw_value.trim();
                        let is_auto_bool = Self::lookup_jellyfish_field_spec(clean)
                            .is_some_and(|s| s.wire_type == "auto_bool");
                        let target_opt = if trimmed.eq_ignore_ascii_case("auto") {
                            None
                        } else if matches!(trimmed, "true" | "false")
                            || (is_auto_bool && matches!(trimmed, "1" | "0"))
                        {
                            Some(("b", Value::Bool(matches!(trimmed, "true" | "1"))))
                        } else if clean == "xla_tpu_buffer_assignment_non_sequential_algorithm"
                            && matches!(trimmed, "SPATIAL" | "FAST_MERGE")
                        {
                            Some((
                                "assignment_algorithm_for_computations_without_ordering",
                                Value::EnumNumber(i32::from(trimmed == "FAST_MERGE")),
                            ))
                        } else if let Ok(iv) = trimmed.parse::<i64>() {
                            Some(("i64", Value::I64(iv)))
                        } else if let Ok(dv) = trimmed.parse::<f64>() {
                            Some(("d", Value::F64(dv)))
                        } else {
                            Some(("s", Value::String(String::from(trimmed))))
                        };
                        if let Some((target_name, target_val)) = target_opt {
                            for af in sub_desc.fields() {
                                if af.name() == target_name {
                                    auto_msg.set_field(&af, target_val.clone());
                                }
                            }
                        }
                        Some(Value::Message(auto_msg))
                    }
                    _ => None,
                };
                if let Some(val) = parsed_val {
                    dyn_msg.set_field(&field, val);
                    *self = Self::decode_proto(&dyn_msg.encode_to_vec()).unwrap_or_default();
                    return;
                }
            }
        }
        let entry = if clean == "custom_flags" {
            String::from(raw_value)
        } else {
            format!("{clean}={raw_value}")
        };
        let path = self
            .xla_tpu_scoped_vmem_limit_sweep_profile_path
            .get_or_insert_with(String::new);
        if !path.is_empty() {
            path.push(';');
        }
        path.push_str(&entry);
    }

    fn from_cli_flags(cli_flags: &str) -> Self {
        let mut env = Self::default();
        for token in cli_flags.split_whitespace() {
            let stripped = token.trim_start_matches('-');
            if stripped.is_empty() {
                continue;
            }
            if let Some((k, v)) = stripped.split_once('=') {
                env.set_field_from_str(k, v);
            } else {
                env.set_field_from_str(stripped, "true");
            }
        }
        env
    }

    fn apply_to_flag_map(
        &self,
        scoped_vmem_limit_kib: &mut u64,
        extra_flags: &mut BTreeMap<String, String>,
    ) {
        self.apply_to_flag_map_in_schema(Self::PROTO_FULL_NAME, scoped_vmem_limit_kib, extra_flags);
    }

    fn apply_to_flag_map_in_schema(
        &self,
        schema_name: &str,
        scoped_vmem_limit_kib: &mut u64,
        extra_flags: &mut BTreeMap<String, String>,
    ) {
        if let Some(vmem_kib) = self.xla_tpu_scoped_vmem_limit_kib.filter(|&v| v > 0) {
            let kib_u64 = u64::try_from(vmem_kib).unwrap_or(16384);
            *scoped_vmem_limit_kib = kib_u64;
            extra_flags.insert(
                String::from("xla_tpu_scoped_vmem_limit_kib"),
                kib_u64.to_string(),
            );
        }
        if let Some((desc, dyn_msg)) = self.reflect_as_message_by_name(schema_name) {
            for field in desc.fields() {
                if field.name() == "xla_tpu_scoped_vmem_limit_sweep_profile_path" {
                    continue;
                }
                if dyn_msg.has_field(&field) {
                    let val_str = self.get_field_as_string(field.name());
                    extra_flags.insert(String::from(field.name()), val_str);
                }
            }
        }
        if let Some(custom_kv) = &self.xla_tpu_scoped_vmem_limit_sweep_profile_path {
            for pair in custom_kv.split(';') {
                if let Some((k, v)) = pair.split_once('=') {
                    if k == "xla_tpu_scoped_vmem_limit_kib"
                        && let Ok(parsed) = v.parse::<u64>()
                    {
                        *scoped_vmem_limit_kib = parsed;
                    }
                    extra_flags.insert(String::from(k), String::from(v));
                }
            }
        }
    }
}

impl TpuEmbeddingPartitionedConfigProto {
    /// Serializes this [`TpuEmbeddingPartitionedConfigProto`] into Protobuf wire bytes.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        self.encode_proto()
    }

    /// Deserializes a [`TpuEmbeddingPartitionedConfigProto`] from Protobuf wire bytes.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Serialized `TpuEmbeddingPartitionedConfigProto` payload.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::ProtobufDecodeError`] if decoding fails.
    pub fn decode(bytes: &[u8]) -> crate::error::LibTpuResult<Self> {
        Self::decode_proto(bytes)
    }
}

impl TpuEmbeddingMemoryConfigProto {
    /// Serializes this [`TpuEmbeddingMemoryConfigProto`] into Protobuf wire bytes.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        self.encode_proto()
    }

    /// Deserializes a [`TpuEmbeddingMemoryConfigProto`] from Protobuf wire bytes.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Serialized `TpuEmbeddingMemoryConfigProto` payload.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::ProtobufDecodeError`] if decoding fails.
    pub fn decode(bytes: &[u8]) -> crate::error::LibTpuResult<Self> {
        Self::decode_proto(bytes)
    }
}

impl CollatedTpuEmbeddingMemoryProto {
    /// Serializes this [`CollatedTpuEmbeddingMemoryProto`] into Protobuf wire bytes.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        self.encode_proto()
    }

    /// Deserializes a [`CollatedTpuEmbeddingMemoryProto`] from Protobuf wire bytes.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Serialized `CollatedTpuEmbeddingMemoryProto` payload.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::ProtobufDecodeError`] if decoding fails.
    pub fn decode(bytes: &[u8]) -> crate::error::LibTpuResult<Self> {
        Self::decode_proto(bytes)
    }
}

impl TpuEmbeddingHostNetworkConfigProto {
    /// Serializes this [`TpuEmbeddingHostNetworkConfigProto`] into Protobuf wire bytes.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        self.encode_proto()
    }

    /// Deserializes a [`TpuEmbeddingHostNetworkConfigProto`] from Protobuf wire bytes.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Serialized `TpuEmbeddingHostNetworkConfigProto` payload.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::ProtobufDecodeError`] if decoding fails.
    pub fn decode(bytes: &[u8]) -> crate::error::LibTpuResult<Self> {
        Self::decode_proto(bytes)
    }
}
