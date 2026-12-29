//! PJRT `CompileOptions`, `ExecuteOptions`, topology description, ABI version, and distributed
//! runtime protobuf types.
//!
//! Re-exports `prost-build` generated structs from `third_party/tensorflow/compiler/xla/pjrt/proto/`,
//! `third_party/tensorflow/compiler/xla/service/`, `third_party/tensorflow/compiler/xla/stream_executor/`,
//! and `protos/libtpu_ext/pjrt_ext.proto`.

use super::descriptor::ProtoSchemaMessage as _;
use crate::error::LibTpuResult;

pub use super::descriptor::generated_prost_schemas::libtpu::ext::pjrt::{
    DictKeysProto, DistributedDeviceProto, GlobalTopologyProto, LocalTopologyProto,
    PyHostCallbackProto, PyTreeDefProto, PyTreeNodeDefProto, ShardyAxisRefProto,
    ShardyDimensionShardingProto, ShardyMeshAxisProto, ShardyMeshProto, ShardySubAxisInfoProto,
    ShardyTensorShardingProto, StableHloPortableArtifactMetadataProto, VhloDialectVersionProto,
    XlaFfiExecutionContextMetadataProto, XlaFfiTypeIdRegistrationProto,
};
pub use super::descriptor::generated_prost_schemas::stream_executor::dnn::{
    AlgorithmConfigProto as DnnAlgorithmConfigProto, AlgorithmProto as DnnAlgorithmProto,
    ConvolutionDescriptorProto as DnnConvolutionDescriptorProto,
    TensorDescriptorProto as DnnTensorDescriptorProto,
};
pub use super::descriptor::generated_prost_schemas::stream_executor::{
    CudaComputeCapabilityProto,
    ExecutableAbiVersionProto as StreamExecutorExecutableAbiVersionProto, GpuDeviceInfoProto,
    GpuTargetConfigProto, OneApiComputeCapabilityProto,
    RuntimeAbiVersionProto as StreamExecutorRuntimeAbiVersionProto,
};
pub use super::descriptor::generated_prost_schemas::xla::{
    AutotuneResult as AutotuneResultProto, AutotuneResults as AutotuneResultsProto,
    AutotuningLog as AutotuningLogProto, AutotuningLogs as AutotuningLogsProto,
    CompilationEnvironmentsProto, CompileOptionsProto, CompiledMemoryStatsProto,
    ComputeCapability as ComputeCapabilityProto, CudnnVersion as CudnnVersionProto,
    DebugOptions as DebugOptionsProto, ExecutableAndOptionsProto, ExecutableBuildOptionsProto,
    ExecuteOptionsProto, ExecutionModeProto, GpuTopologyProto, OptionOverrideProto,
    PjRtDeviceDimensionsProto, PjRtExecutableAbiVersionProto,
    PjRtExecutableMetadata as PjRtExecutableMetadataProto, PjRtPartialProgramProto,
    PjRtRuntimeAbiVersionProto, PjRtTopologyDescriptionProto, PjRtValueTypeProto,
    StridedGatherProto, TritonGemmConfigsProto, pj_rt_value_type_proto,
};

/// Alias for `PjRtRuntimeAbiVersionProto` generated from `pjrt_abi_version.proto`.
pub type RuntimeAbiVersionProto = PjRtRuntimeAbiVersionProto;

/// Alias for `PjRtExecutableAbiVersionProto` generated from `pjrt_abi_version.proto`.
pub type ExecutableAbiVersionProto = PjRtExecutableAbiVersionProto;

/// Alias for `stream_executor.ExecutableAbiVersionProto.CudaPlatformVersion`.
pub type CudaPlatformVersionProto = super::descriptor::generated_prost_schemas::stream_executor::executable_abi_version_proto::CudaPlatformVersion;

/// Alias for `xla.AutotuneResult.ConvKey`.
pub type AutotuneConvKeyProto =
    super::descriptor::generated_prost_schemas::xla::autotune_result::ConvKey;

/// Alias for `xla.AutotuneResult.GemmKey`.
pub type AutotuneGemmKeyProto =
    super::descriptor::generated_prost_schemas::xla::autotune_result::GemmKey;

/// Alias for `xla.AutotuneResult.CudaConvPlanKey`.
pub type AutotuneCudaConvPlanKeyProto =
    super::descriptor::generated_prost_schemas::xla::autotune_result::CudaConvPlanKey;

/// Alias for `xla.AutotuneResult.TritonGemmKey`.
pub type AutotuneTritonGemmKeyProto =
    super::descriptor::generated_prost_schemas::xla::autotune_result::TritonGemmKey;

/// Alias for `xla.AutotuneResult.CustomKernelFusionKey`.
pub type AutotuneCustomKernelFusionKeyProto =
    super::descriptor::generated_prost_schemas::xla::autotune_result::CustomKernelFusionKey;

/// Alias for `xla.AutotuneResult.BackendConfigKey`.
pub type AutotuneBackendConfigKeyProto =
    super::descriptor::generated_prost_schemas::xla::autotune_result::BackendConfigKey;

/// Alias for `xla.AutotuneResult.FailureResult`.
pub type AutotuneFailureResultProto =
    super::descriptor::generated_prost_schemas::xla::autotune_result::FailureResult;

/// Alias for `xla.AutotuneResults.Entry`.
pub type AutotuneResultsEntryProto =
    super::descriptor::generated_prost_schemas::xla::autotune_results::Entry;

/// Alias for `xla.PjRtValueTypeProto.IntVector`.
pub type PjRtValueIntVectorProto = pj_rt_value_type_proto::IntVector;

/// Extension helpers on [`CompileOptionsProto`] for empty-tolerant wire decoding.
pub trait CompileOptionsProtoExt: Sized {
    /// Decodes a [`CompileOptionsProto`] from `bytes`, returning [`CompileOptionsProto::default()`]
    /// if `bytes` is empty.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Raw serialized `CompileOptionsProto` byte slice.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::ProtobufDecodeError`] if `bytes` is non-empty and malformed.
    fn decode_or_empty(bytes: &[u8]) -> LibTpuResult<Self>;
}

impl CompileOptionsProtoExt for CompileOptionsProto {
    fn decode_or_empty(bytes: &[u8]) -> LibTpuResult<Self> {
        if bytes.is_empty() {
            Ok(Self::default())
        } else {
            Self::decode_proto(bytes)
        }
    }
}

impl LocalTopologyProto {
    /// Serializes this [`LocalTopologyProto`] into Protobuf wire bytes for KV exchange.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        self.encode_proto()
    }

    /// Deserializes a [`LocalTopologyProto`] from Protobuf wire bytes written to the coordination KV store.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Serialized `LocalTopologyProto` payload bytes.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::ProtobufDecodeError`] if `bytes` cannot be decoded.
    pub fn decode(bytes: &[u8]) -> LibTpuResult<Self> {
        Self::decode_proto(bytes)
    }
}

impl GlobalTopologyProto {
    /// Serializes this [`GlobalTopologyProto`] into Protobuf wire bytes for KV exchange.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        self.encode_proto()
    }

    /// Deserializes a [`GlobalTopologyProto`] from Protobuf wire bytes written to the coordination KV store.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Serialized `GlobalTopologyProto` payload bytes.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::ProtobufDecodeError`] if `bytes` cannot be decoded.
    pub fn decode(bytes: &[u8]) -> LibTpuResult<Self> {
        Self::decode_proto(bytes)
    }
}

/// Bidirectional `0.0.55` conversions between [`StridedGatherProto`] and [`crate::types::StridedGatherSpec`].
pub trait StridedGatherProtoExt: Sized {
    /// Encodes a validated [`crate::types::StridedGatherSpec`] into an `xla.StridedGatherProto`.
    ///
    /// # Arguments
    ///
    /// * `spec` - Validated strided host-buffer gather specification.
    #[must_use]
    fn from_gather_spec(spec: &crate::types::StridedGatherSpec) -> Self;

    /// Validates this [`StridedGatherProto`] against a host buffer of length `host_buffer_len`.
    ///
    /// # Arguments
    ///
    /// * `host_buffer_len` - Total accessible byte length of the source host buffer.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::StridedGatherPlanInvalid`] if any field is negative,
    /// overflows, or reaches outside `0..=host_buffer_len`.
    fn to_validated_gather_spec(
        &self,
        host_buffer_len: usize,
    ) -> LibTpuResult<crate::types::StridedGatherSpec>;
}

impl StridedGatherProtoExt for StridedGatherProto {
    fn from_gather_spec(spec: &crate::types::StridedGatherSpec) -> Self {
        Self {
            element_size: i64::try_from(spec.element_size.get()).unwrap_or(i64::MAX),
            counts: spec
                .counts
                .iter()
                .map(|&c| i64::try_from(c).unwrap_or(i64::MAX))
                .collect(),
            src_byte_offset: i64::try_from(spec.src_byte_offset).unwrap_or(0),
            src_byte_size: i64::try_from(spec.src_byte_size).unwrap_or(i64::MAX),
            src_byte_strides: spec
                .src_byte_strides
                .iter()
                .map(|&s| i64::try_from(s).unwrap_or(0))
                .collect(),
        }
    }

    fn to_validated_gather_spec(
        &self,
        host_buffer_len: usize,
    ) -> LibTpuResult<crate::types::StridedGatherSpec> {
        let elem_u64 = u64::try_from(self.element_size).unwrap_or(0);
        crate::types::StridedGatherSpec::validate_raw(
            elem_u64,
            &self.counts,
            self.src_byte_offset,
            self.src_byte_size,
            &self.src_byte_strides,
            host_buffer_len,
        )
    }
}
