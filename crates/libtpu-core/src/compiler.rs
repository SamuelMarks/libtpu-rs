//! HLO and `StableHLO` compiler, recursive-descent parser, and VLIW bundle emitter.
//!
//! Provides the DAG lowerer, fingerprint generator, cost analyzer, phased compiler, and
//! wire-compatible `TpuSerializedExecutableProto` serializer for `PJRT_Client_Compile`,
//! `PJRT_Compile`, `PJRT_Executable_Serialize`, `PJRT_Executable_DeserializeAndLoad`, and
//! `PJRT_PhaseCompile_Extension`.
//!
//! Organized into focused submodules:
//! - [`ast`]: Strongly-typed [`AstModule`], [`AstFunction`], [`AstRegion`], [`AstBlock`], [`AstOperation`], [`MlirType`], and [`MlirAttribute`].
//! - [`parser`]: Recursive-descent MLIR grammar parser (`TokenCursor`, `MlirModuleParser`) and CHLO legalizer.
//! - [`hlo_parser`]: Recursive-descent textual XLA HLO parser (`HloTextParser`), `HloModuleProto` bridge, and AST lowerer.
//! - [`opcode`]: [`TpuOpCode`], [`InstructionAttrs`], and [`TpuInstructionBundle`].
//! - [`llo`]: Strongly-typed [`LloIr`], [`LloBundle`], [`LloInstructionSelector`], [`SwingModuloPipeliner`], [`LloRegisterAllocator`], and [`LloVliwBundlePacker`].
//! - [`isa`]: Multi-generation binary VLIW encoders & disassemblers (`jfc`, `dfc`, `pfc`, `vfc`, `gfc`, `iwc`).
//! - [`sparsecore`]: `SparseCore` V2 & V3 binary codecs, SPMEM tiling, COO/CSR sorting, gather/dedup, and all 18+1 optimizers.
//! - [`vliw`]: Functional unit slot descriptors, [`VliwScoreboard`], [`PolyhedralTileSchedule`], and LLO assembly tools.
//! - [`mlir_bytecode`]: MLIR Bytecode (`ML\xefR`) container decoder, encoder, and `PrefixVarInt` codecs.
//! - [`lexer`]: `winnow`-backed [`HloLexer`], [`HloParser`], and [`MosaicTargetMetadata`] parser.
//! - [`passes`]: Compiler optimization passes, VMEM liveness intervals, cost analysis, and DAG scheduling.
//! - [`serialization`]: `LTPUEXEC` / Riegeli `HighwayHash64` binary format and `DeepSea` / `TpuExecutableProto` wire serialization.

pub mod ast;
pub mod autotuner;
pub mod chlo;
pub mod hlo_bridge;
pub mod hlo_parser;
pub mod isa;
pub mod lexer;
pub mod llo;
pub mod middle_end;
pub mod mlir_bytecode;
pub mod opcode;
pub mod parser;
pub mod passes;
pub mod serialization;
pub mod sparsecore;
pub mod transform_registry;
/// `libtpu==0.0.55` `ScaleSubdimensions`, Mosaic `v24`, and LLO DMA/routing lowering helpers.
pub mod v055_lowering;
pub mod vliw;

#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod phase4_tests;
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod phase5_tests;
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod phase6_tests;

use crate::proto::CompileOptionsProtoExt as _;
#[cfg(test)]
use crate::proto::{HloModuleProtoWithConfig, ProtoSchemaMessage as _};

pub use self::transform_registry::{
    XlaTransformEntry, XlaTransformHook, XlaTransformRegistry, global_xla_transform_registry,
};

pub use self::middle_end::{
    AlgebraicSimplifierPass, AsyncCollectiveFusionPass, AsyncCollectiveReport,
    BroadcastSimplifierPass, ConstantFoldingPass, ConvolutionLegalizerPass,
    ConvolutionLegalizerReport, DotDecomposerPass, DotDecomposerReport, FLASH_ATTN_BLOCK_KV,
    FLASH_ATTN_BLOCK_Q, FlashAttentionFusionReport, FlashAttentionPatternFusionPass,
    GlobalDecreasingSizeBestFitHeapSimulator, GspmdPartitionReport, GspmdPartitionerPass,
    HeapSimulationResult, HloCsePass, HloDcePass, HloRematerializationPass,
    LatencyHidingScheduleReport, LatencyHidingSchedulerPass, MSA_DOUBLE_BUFFER_SLOT_ATTR_KEY,
    MXU_TILE_SCHEDULE_ATTR_KEY, MemorySpaceAssignmentPass, MemorySpaceAssignmentReport,
    MiddleEndCostModelEvaluator, MiddleEndCostReport, MultiOutputFusionPass,
    MultiOutputFusionReport, MxuContractionSchedule, MxuTilingPass, MxuTilingReport, PHILOX4X32_M0,
    PHILOX4X32_M1, PrngAstAnalysis, PrngBitwiseFusionPass, PrngFusionReport,
    ProducerConsumerFusionReport, ReshapeMoverPass, SDY_SHARDING_ATTR_KEY,
    SPMD_HALO_SHIFT_ATTR_KEY, SPMD_RAGGED_RESHARD_ATTR_KEY, ShardyPropagationPass,
    ShardyPropagationReport, SlicedDiagonalDotPass, SlicedDiagonalDotReport, THREEFRY_ROT_EVEN,
    THREEFRY_ROT_ODD, TpuLayoutAssignmentPass, TpuLayoutAssignmentReport, TpuMsaMemorySpace,
    TpuProducerConsumerFusionPass, TransposeFoldingPass, TupleSimplifierPass,
    WhileLoopInvariantCodeMotionPass, XlaTpuMiddleEndArtifacts, XlaTpuMiddleEndPipeline,
    assign_shape_tpu_layout, build_replica_groups_for_axis, compute_peak_live_bytes,
    primitive_type_bit_width, sdy_to_op_sharding_proto, shape_bytes_256_aligned,
    validate_flash_attention_tiling,
};

pub use self::ast::{
    AffineMapExpr, AlignedTensorSlab, AstBlock, AstBlockArg, AstFunction, AstFunctionType,
    AstModule, AstOpKind, AstOpResult, AstOperand, AstOperation, AstRegion, AstResultType,
    ComparisonDirection, ComparisonType, ConvDimensionNumbersAttr, DenseElementsAttr, DialectKind,
    DimensionSize, DotDimensionNumbersAttr, FftKind, GatherDimensionNumbersAttr, HloComputationAst,
    HloInstructionAst, HloWindowSpec, MemRefLayoutAttr, MemRefType, MlirAttribute, MlirLocation,
    MlirType, MosaicDialectAttr, OPAQUE_WEIGHT_FOLD_SKIP_BYTES, PrecisionLevel,
    QuantizedElementType, RankedTensorType, RngAlgorithmKind, ScatterDimensionNumbersAttr,
    SdyDimensionSharding, SdyMeshAttr, SdyTensorShardingAttr, TensorEncodingAttr, TpuMemorySpace,
    TpuSemaphoreKind, TransposeMode, VectorType, Visibility, ZERO_COPY_DENSE_SLAB_MIN_BYTES,
};
pub use self::autotuner::{
    AUTOTUNE_MICRO_SWEEP_MIN_DIM, AutotuneCache, AutotuneCacheEntry, AutotuneLevel,
    AutotuneProblemKey, AutotuneScheduleCandidate, AutotuneScore, MxuTileScheduleKind,
    TpuScheduleAutotuner, global_autotune_cache, global_autotune_level, set_global_autotune_level,
};
pub use self::chlo::{
    VPU_DENORMAL_FLUSH_MODE_ATTR_KEY, decompose_chlo_module, decompose_chlo_module_for_generation,
    decompose_chlo_module_with_mode,
};
pub use self::hlo_bridge::{
    are_dimensions_compatible, are_tensor_shapes_compatible, hlo_module_proto_to_stablehlo,
    mlir_type_to_xla_shape_proto, stablehlo_to_hlo_module_proto,
    validate_dot_general_shape_contract, verify_operation_static_and_dynamic_types,
    xla_shape_proto_to_mlir_type,
};
pub use self::hlo_parser::{
    HloTextParser, hlo_ast_to_proto, hlo_proto_to_ast, lower_ast_module_to_parsed_hlo,
    parse_unified_ast_module, parse_unified_ast_module_with_slabs, verify_ast_module_semantics,
};
pub use self::isa::{
    DeepseaIsaFamily, DeepseaMxuPrecision, DeepseaProgramEnvelope, DeepseaScalarOp,
    DragonfishIsaCodec, GenerationIsaCodec, GhostfishIsaCodec, GoldenIsaParityReport,
    IronwoodIsaCodec, IronwoodMicroscalingDescriptor, JellyfishIsaCodec, PufferfishIsaCodec,
    PufferfishOpticalDmaDescriptor, ViperfishIsaCodec, ViperfishMxuMode,
    compute_bundle_highway_tag8, decode_bundle_for_generation, decode_canonical_64b_bundle,
    decode_hardware_or_legacy_imem_for_generation, decode_imem_to_deepsea_program,
    disassemble_deepsea_imem, disassemble_deepsea_program, encode_bundle_for_generation,
    encode_canonical_64b_bundle, encode_deepsea_program_to_imem, format_generation_bundle_line,
    generation_bundle_byte_width, lower_bundles_for_generation, lower_llo_ir_to_deepsea_program,
    lower_pipelined_dma_sync_sequence, lower_scalar_loop_and_branch_sequence,
    lower_systolic_mxu_and_megacore_pipeline, lower_vmem_vpu_eup_xlu_sequence,
    recover_llo_bundles_from_deepsea_program, verify_all_golden_isa_bitstreams,
};
pub use self::lexer::{
    HloAstModule, HloLexer, HloParser, HloToken, MosaicTargetMetadata, ParsedHloModule,
    SpannedToken, TokenSpan,
};
pub use self::llo::{
    BitwiseElementwiseFusionKernels, LloBankCapacities, LloBasicBlock, LloBundle,
    LloFunctionalUnit, LloInstructionSelector, LloIr, LloMicroOp, LloPackedProgram, LloRegClass,
    LloRegOperand, LloRegisterAllocator, LloVliwBundlePacker, SoftwarePipelinedLoop,
    SwingModuloPipeliner, THREEFRY2X32_PARITY, THREEFRY2X32_ROTATIONS, eval_threefry2x32_counter,
};
pub use self::mlir_bytecode::{
    BinaryAttrTypeEntry, BuiltinAttrCode, BuiltinCustomAttr, BuiltinCustomType,
    BuiltinDialectAttrTypeDecoder, BuiltinTypeCode, DialectBytecodeReader, DialectBytecodeWriter,
    MLIR_ALIGNMENT_BYTE, MLIR_BYTECODE_MAGIC, MLIR_MAX_BYTECODE_VERSION, MLIR_MIN_BYTECODE_VERSION,
    MlirBytecodeEncoder, MlirBytecodeHeader, MlirBytecodeOpNode, MlirBytecodeSection,
    MlirDialectDescriptor, MlirSectionId, OpEncodingMask, SdyAndMosaicAttrTypeDecoder, SdyAttrCode,
    SdyCustomAttr, TpuMosaicBytecodeCode, TpuMosaicCustomEntry, UpstreamMlirIrSectionReader,
    UpstreamMlirIrSectionWriter, VHLO_OP_SPECS, VhloAttrCode, VhloCustomAttr, VhloCustomType,
    VhloDialectAttrTypeDecoder, VhloOpSpec, VhloTypeCode, VhloVersion, decode_mlir_prefix_varint,
    deserialize_portable_vhlo_artifact, downgrade_stablehlo_to_vhlo, encode_mlir_prefix_varint,
    lookup_vhlo_op_by_name, select_vhlo_op_for_stablehlo, serialize_portable_vhlo_artifact,
    upgrade_vhlo_to_stablehlo,
};
pub use self::opcode::{
    FusedElementwiseDag, FusedExternalInputStride, FusedMicroInstruction, FusedOperandSource,
    InstructionAttrs, PrngKeyInputMode, RngDistributionFusionAttr, ThreefryStreamCombineMode,
    TpuInstructionBundle, TpuOpCode,
};
pub use self::parser::{
    MlirModuleParser, TokenCursor, classify_ast_operation, legalize_chlo_in_ast_module,
    parse_float_literal, parse_mlir_ast_module, parse_mlir_element_type,
    resolve_reduction_region_opcode, split_shaped_dims_and_dtype,
};
pub use self::passes::{
    AlternateMemoryBestFitHeap, AlternateMemoryHeapReport, CompiledMemoryStats, CostAnalysis,
    CseExpressionKey, HardwareRegisterFileConfig, HloDagAnalysisReport, LearnedCostModelEvaluator,
    LinearScanAllocationReport, LinearScanRegisterAllocator, ParsedShardingSpec,
    RegisterLivenessInterval, SpillAction, VmemRectanglePlacement, analyze_hlo_computation_dag,
};
pub use self::serialization::{
    DEEPSEA_COMPILER_HASH_0_0_54, DEEPSEA_COMPILER_HASH_0_0_55, DeepseaRelocatedArtifact,
    EM_DEEPSEA, EXECUTABLE_FORMAT_VERSION, EXECUTABLE_MAGIC, ExecutableBinaryHeader,
    LEGACY_DEEPSEA_COMPILER_HASH_0_0_53, R_DEEPSEA_HBM_ABS64, R_DEEPSEA_IMEM_REL32,
    R_DEEPSEA_SYNC_FLAG16, R_DEEPSEA_VMEM_OFF32, TPU_RUNTIME_ABI_FEATURE_MAP_0_0_54,
    TPU_RUNTIME_ABI_FEATURE_MAP_0_0_55, TPU_RUNTIME_BASE_ABI_VERSION_0_0_54,
    TPU_RUNTIME_BASE_ABI_VERSION_0_0_55, current_tpu_runtime_abi_proto_0_0_54,
    current_tpu_runtime_abi_proto_0_0_55, default_host_command_abi_versions_0_0_54,
    default_host_command_abi_versions_0_0_55, is_compatible_deepsea_compiler_hash,
};
pub use self::sparsecore::{
    CooCsrSorter, CooSparseEntry, CsrSparseBatch, EmbeddingCombiner, EmbeddingGatherDedupEngine,
    OverlappedSparseCoreStepSpec, RecordedSparseCoreSiliconPort, SparseCoreBackend,
    SparseCoreGradientOptimizer, SparseCoreHandshakeReport, SparseCoreOp,
    SparseCoreOptimizerConfig, SparseCoreSiliconExecutionReport, SparseCoreSiliconQueueExecutor,
    SparseCoreSiliconQueuePort, SparseCoreSpmemOverlapPort, SparseCoreSubcoreKind,
    SparseCoreTensorCoreSyncPipeline, SparseCoreV2Codec, SparseCoreV2Instruction,
    SparseCoreV3Codec, SparseCoreV3Instruction, SpmemScratchpadTiler, compute_sparsecore_tag8,
};
pub use self::v055_lowering::{
    apply_llo_dma_locality_and_routing_annotations, compute_lhs_hbm_temporary_budget_bytes,
    eval_dot_general_v3_with_scale_subdimensions, resolve_tensor_block_scale_subdimensions,
    should_apply_fp8xn_packed_gemm_rewrite, validate_mosaic_backend_config_version,
    validate_mosaic_dialect_version_blob,
};
pub use self::vliw::{
    AsyncDmaSlot, ExtendedUnarySlot, JfcV2V3BundleWord, LloVliwScheduler, MatrixMxuSlot,
    ModuloPipelinePlan, ModuloPipelineScheduler, ModuloPipelineStage, PfcV4BundleWord,
    PolyhedralTileSchedule, ScalarAluSlot, TpuInstructionBundleVliwExt, VectorAluSlot,
    VfcV5BundleWord, VfkV6V7BundleWord, VliwInstructionWord, VliwScoreboard, assemble_llo_bundle,
    disassemble_llo_bundle, extract_slot_bitfield, format_llo_assembly, pack_slot_bitfield,
    parse_llo_assembly, roundtrip_generation_bundle,
};

use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::{CompileOptionsProto, HloModuleProto};
use crate::types::{MemoryKind, Shape};

/// Strongly-typed program input format supported by [`CompiledProgram::compile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProgramFormat {
    /// `StableHLO` / Mosaic MLIR text or `ML\xefR` bytecode (`"mlir"`).
    Mlir,
    /// XLA `HloModuleProto` or textual HLO (`"hlo"`).
    Hlo,
    /// XLA `HloModuleProtoWithConfig` (`"hlo_with_config"`).
    HloWithConfig,
}

impl ProgramFormat {
    /// Parses a format string (`"mlir"`, `"hlo"`, or `"hlo_with_config"`) into a [`ProgramFormat`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Format string to parse.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::CompilationFailed`] if `raw` is not a recognized format.
    pub fn from_str_checked(raw: &str) -> LibTpuResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "mlir" => Ok(Self::Mlir),
            "hlo" => Ok(Self::Hlo),
            "hlo_with_config" => Ok(Self::HloWithConfig),
            _ => Err(LibTpuError::CompilationFailed {
                reason: format!("Unsupported program format '{raw}'"),
            }),
        }
    }

    /// Returns the canonical lowercase string representation of this [`ProgramFormat`].
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mlir => "mlir",
            Self::Hlo => "hlo",
            Self::HloWithConfig => "hlo_with_config",
        }
    }
}

/// Canonical ordered compilation phases supported by `PJRT_PhaseCompile_Extension`.
pub const COMPILATION_PHASE_NAMES: [&str; 5] = [
    "hlo_verification",
    "tpu_layout_assignment",
    "tpu_memory_planning",
    "vliw_bundle_emission",
    "binary_serialization",
];

/// Validated and lowered TPU executable representation.
#[derive(Debug, Clone)]
pub struct CompiledProgram {
    /// Module name extracted from the HLO or `StableHLO` program.
    pub name: String,
    /// Strongly-typed program format (`Mlir`, `Hlo`, or `HloWithConfig`).
    pub program_format: ProgramFormat,
    /// Canonical lowercase program format string (`"mlir"`, `"hlo"`, or `"hlo_with_config"`).
    pub format: String,
    /// Original program source or bytecode payload.
    pub source_bytes: Vec<u8>,
    /// Extracted JAX Mosaic / Pallas target metadata.
    pub mosaic_metadata: MosaicTargetMetadata,
    /// Number of data-parallel replicas.
    pub num_replicas: usize,
    /// Number of SPMD model-parallel partitions.
    pub num_partitions: usize,
    /// Primary lowered TPU operation opcode.
    pub opcode: TpuOpCode,
    /// Lowered VLIW instruction bundle sequence.
    pub instruction_bundles: Vec<TpuInstructionBundle>,
    /// Register slot indices corresponding to each output tensor in `output_shapes`.
    pub output_slots: Vec<usize>,
    /// Input parameter shapes.
    pub parameter_shapes: Vec<Shape>,
    /// Output tensor shapes.
    pub output_shapes: Vec<Shape>,
    /// Per-parameter SPMD sharding specifications (`xla.OpSharding`).
    pub parameter_shardings: Vec<crate::proto::OpShardingProto>,
    /// Per-output SPMD sharding specifications (`xla.OpSharding`).
    pub output_shardings: Vec<crate::proto::OpShardingProto>,
    /// Explicit per-parameter sharding annotations extracted from entry `func.func` arguments (`None` if unannotated module).
    pub explicit_parameter_shardings: Vec<Option<String>>,
    /// Explicit per-output sharding annotations extracted from entry `func.func` results (`None` if inferred).
    pub explicit_output_shardings: Vec<Option<String>>,
    /// Global unpartitioned input parameter shapes before GSPMD shard partitioning.
    pub global_parameter_shapes: Vec<Shape>,
    /// Global unpartitioned output tensor shapes before GSPMD shard partitioning.
    pub global_output_shapes: Vec<Shape>,
    /// Memory kinds for each input parameter.
    pub parameter_memory_kinds: Vec<MemoryKind>,
    /// Memory kinds for each output tensor.
    pub output_memory_kinds: Vec<MemoryKind>,
    /// Deterministic 32-character hexadecimal fingerprint.
    pub fingerprint: String,
    /// Serialized compile options bytes.
    pub compile_options_bytes: Vec<u8>,
    /// Cost analysis metrics.
    pub cost_analysis: CostAnalysis,
    /// Compiled memory statistics.
    pub memory_stats: CompiledMemoryStats,
    /// Retained post-optimization `xla.HloModuleProto`.
    pub hlo_module_proto: HloModuleProto,
    /// Retained `xla.BufferAssignmentProto` for HBM/VMEM allocations.
    pub buffer_assignment_proto: crate::proto::BufferAssignmentProto,
    /// Validated `input_output_alias` / `jax.buffer_donor` zero-copy buffer donation mappings.
    pub buffer_donations: Vec<crate::types::BufferDonationPair>,
    /// Optional ref-counted source payload slab (`>= 4 KiB`) avoiding multi-hundred-MiB `CompiledProgram::clone()` copies.
    pub(crate) source_slab: Option<AlignedTensorSlab>,
    /// Precomputed 64-bit `IMEM` resident cache digest (`0` when unsealed/mutable).
    pub(crate) sealed_resident_hash64: u64,
}

impl CompiledProgram {
    /// Compiles an HLO (`HloModuleProto` or textual HLO) or `StableHLO` MLIR program into a [`CompiledProgram`].
    ///
    /// # Arguments
    ///
    /// * `format` - Program format identifier (`"mlir"`, `"hlo"`, or `"hlo_with_config"`).
    /// * `code` - Raw program bytes (textual MLIR/HLO or binary `HloModuleProto`).
    /// * `compile_options` - Raw serialized `CompileOptionsProto` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::CompilationFailed`] if `code` is empty, `format` is unsupported,
    /// `compile_options` is malformed, or lexical/syntactic validation fails.
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    pub fn compile(format: &str, code: &[u8], compile_options: &[u8]) -> LibTpuResult<Self> {
        Self::compile_with_telemetry(format, code, compile_options, true)
    }

    /// Compiles an HLO or `StableHLO` MLIR program into a [`CompiledProgram`],
    ///
    /// optionally recording compilation counters and executable cache entries in [`crate::runtime_state::SharedTpuRuntimeState`].
    ///
    /// # Arguments
    ///
    /// * `format` - Program format identifier (`"mlir"`, `"hlo"`, or `"hlo_with_config"`).
    /// * `code` - Raw program bytes (textual MLIR/HLO or binary `HloModuleProto`).
    /// * `compile_options` - Raw serialized `CompileOptionsProto` bytes.
    /// * `record_telemetry` - Whether to consult/populate the global executable cache and increment
    ///   global compilation counters (`false` during one-time client pre-warming).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::CompilationFailed`] if `code` is empty, `format` is unsupported,
    /// `compile_options` is malformed, or lexical/syntactic validation fails.
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    fn compile_with_telemetry(
        format: &str,
        code: &[u8],
        compile_options: &[u8],
        record_telemetry: bool,
    ) -> LibTpuResult<Self> {
        let compile_start = crate::types::MonotonicInstant::now();
        let program_format = ProgramFormat::from_str_checked(format)?;
        let fmt_lower = String::from(program_format.as_str());
        if code.is_empty() {
            return Err(LibTpuError::CompilationFailed {
                reason: String::from("Program code payload cannot be empty"),
            });
        }

        let parsed_options = CompileOptionsProto::decode_or_empty(compile_options)?;
        let alias_passthrough_params = parsed_options
            .executable_build_options
            .as_ref()
            .is_some_and(|b| b.alias_passthrough_params);

        let can_use_cache = !global_xla_transform_registry().has_active_hooks();
        let init_cfg = crate::config::resolved_global_init_config();
        let cache_key = crate::runtime_state::SharedTpuRuntimeState::compute_tfnpd_cache_key(
            &fmt_lower,
            code,
            compile_options,
            init_cfg.generation as u8,
            init_cfg.disable_dead_output_elision(),
        );
        if record_telemetry
            && can_use_cache
            && let Some(cached) = crate::runtime_state::global_shared_runtime_state()
                .lookup_cached_executable(&cache_key)
        {
            let elapsed_ns = u64::try_from(compile_start.elapsed().as_nanos()).unwrap_or(1);
            crate::runtime_state::global_shared_runtime_state()
                .record_compilation(&cached.name, elapsed_ns.max(1));
            return Ok((*cached).clone());
        }

        let mut num_replicas = parsed_options
            .executable_build_options
            .as_ref()
            .and_then(|b| usize::try_from(b.num_replicas).ok())
            .unwrap_or(0)
            .max(1);
        let mut num_partitions = parsed_options
            .executable_build_options
            .as_ref()
            .and_then(|b| usize::try_from(b.num_partitions).ok())
            .unwrap_or(0)
            .max(1);

        let (source_bytes, source_slab) = if code.len() >= ZERO_COPY_DENSE_SLAB_MIN_BYTES {
            (Vec::new(), Some(AlignedTensorSlab::from_slice(code)))
        } else {
            (code.to_vec(), None)
        };
        let stripped_code = code.strip_prefix(MLIR_BYTECODE_MAGIC).unwrap_or(code);
        if program_format == ProgramFormat::Mlir && stripped_code.len() == code.len() {
            let _ = crate::runtime_state::validate_streaming_mlir_asm_resource_offsets(code)?;
        }
        let fast_binary_hlo = (stripped_code.len() == code.len())
            .then(|| hlo_bridge::try_decode_binary_hlo_module_fast(stripped_code))
            .flatten();

        let (
            name,
            opcode,
            parameter_shapes,
            output_shapes,
            bundles,
            output_slots,
            mosaic_metadata,
            mut parsed_ast_for_transforms,
            retained_hlo_proto,
            buffer_donations,
        ) = if let Some(hlo_proto) = fast_binary_hlo {
            let (h_name, h_op, h_params, h_outs, h_bundles, h_slots) =
                Self::lower_from_hlo_proto(&hlo_proto)?;
            let donations = hlo_bridge::extract_buffer_donations_from_hlo_proto(
                &hlo_proto,
                &h_params,
                &h_outs,
                &h_slots,
                alias_passthrough_params,
            );
            (
                h_name,
                h_op,
                h_params,
                h_outs,
                h_bundles,
                h_slots,
                MosaicTargetMetadata::default(),
                None,
                hlo_proto,
                donations,
            )
        } else {
            let llvm_v6_decoded =
                mlir_bytecode::decode_llvm_mlir_v6_with_container_slab(code, source_slab.as_ref())?;
            let has_llvm_v6 = llvm_v6_decoded.is_some();
            let decoded_bc = if has_llvm_v6 {
                None
            } else {
                MlirBytecodeHeader::decode(code).ok()
            };
            let (text, borrowed_slabs): (std::borrow::Cow<'_, str>, _) =
                if let Some((v6_txt, v6_slabs)) = llvm_v6_decoded {
                    (std::borrow::Cow::Owned(v6_txt), v6_slabs)
                } else {
                    let txt = decoded_bc.as_ref().map_or_else(
                        || String::from_utf8_lossy(stripped_code),
                        |bc_hdr| {
                            if bc_hdr.string_table.is_empty() {
                                String::from_utf8_lossy(stripped_code)
                            } else {
                                std::borrow::Cow::Owned(bc_hdr.to_synthesized_mlir_text())
                            }
                        },
                    );
                    (txt, std::collections::BTreeMap::new())
                };
            let has_syntax_err_tok = text.contains("SYNTAX_ERROR")
                && HloLexer::tokenize(&text)
                    .iter()
                    .any(|t| matches!(t, HloToken::Ident(id) if id == "SYNTAX_ERROR"));
            if has_syntax_err_tok {
                return Err(LibTpuError::CompilationFailed {
                    reason: String::from("Explicit SYNTAX_ERROR token encountered in program"),
                });
            }
            let mosaic_meta = Self::parse_mosaic_metadata(&text);
            let ast_opt = match parse_unified_ast_module_with_slabs(&text, &borrowed_slabs) {
                Ok(ast_m) => Some(ast_m),
                Err(err @ LibTpuError::MlirDenseResourceBorrowError(_)) => return Err(err),
                Err(_) => None,
            };
            if let Some(ast_mod) = ast_opt.as_ref() {
                if num_partitions == 1
                    && let Some(mesh) = ast_mod.sdy_meshes.values().next()
                {
                    num_partitions = mesh.total_devices().max(1);
                }
                if num_partitions == 1
                    && let Some(p) = ast_mod
                        .attributes
                        .get("num_partitions")
                        .and_then(MlirAttribute::as_usize)
                {
                    num_partitions = p.max(1);
                }
                if num_replicas == 1
                    && let Some(r) = ast_mod
                        .attributes
                        .get("replica_count")
                        .and_then(MlirAttribute::as_usize)
                {
                    num_replicas = r.max(1);
                }
            }

            if let Some(bc_hdr) = decoded_bc.as_ref().filter(|h| !h.ir_op_records.is_empty()) {
                let ast_mod = UpstreamMlirIrSectionReader::read_ast_module(bc_hdr)?;
                let parsed = lower_ast_module_to_parsed_hlo(&ast_mod)?;
                let donations = Self::extract_mlir_buffer_donations(
                    Some(&ast_mod),
                    &text,
                    &parsed.parameter_shapes,
                    &parsed.output_shapes,
                    &parsed.output_slots,
                    alias_passthrough_params,
                );
                let extracted_name = ast_mod.name.clone().unwrap_or_default();
                (
                    extracted_name,
                    parsed.primary_op,
                    parsed.parameter_shapes,
                    parsed.output_shapes,
                    parsed.bundles,
                    parsed.output_slots,
                    mosaic_meta,
                    Some(ast_mod),
                    HloModuleProto::default(),
                    donations,
                )
            } else {
                let extracted_name = ast_opt
                    .as_ref()
                    .and_then(|m| m.name.clone())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| Self::extract_module_name(&text));
                let use_ast_fast = !borrowed_slabs.is_empty()
                    || code.len() >= OPAQUE_WEIGHT_FOLD_SKIP_BYTES
                    || ast_opt
                        .as_ref()
                        .is_some_and(|m| !m.dialect_resources.is_empty())
                    || ["module @", "sdy.", "chlo.", "scf.for", "to_apply="]
                        .iter()
                        .any(|kw| text.contains(kw));
                let parsed = if use_ast_fast
                    && let Some(ref ast_mod) = ast_opt
                    && (!ast_mod.functions.is_empty() || !ast_mod.hlo_computations.is_empty())
                {
                    lower_ast_module_to_parsed_hlo(ast_mod)?
                } else {
                    Self::parse_textual_program(&text)
                };
                let donations = Self::extract_mlir_buffer_donations(
                    ast_opt.as_ref(),
                    &text,
                    &parsed.parameter_shapes,
                    &parsed.output_shapes,
                    &parsed.output_slots,
                    alias_passthrough_params,
                );
                (
                    extracted_name,
                    parsed.primary_op,
                    parsed.parameter_shapes,
                    parsed.output_shapes,
                    parsed.bundles,
                    parsed.output_slots,
                    mosaic_meta,
                    ast_opt,
                    HloModuleProto::default(),
                    donations,
                )
            }
        };

        let mut arg_bytes: i64 = 0;
        for shape in &parameter_shapes {
            let shape_bytes = i64::try_from(shape.unpadded_byte_size().0.max(256)).unwrap_or(256);
            arg_bytes = arg_bytes.saturating_add(shape_bytes);
        }
        let parameter_memory_kinds = vec![MemoryKind::DeviceHbm; parameter_shapes.len()];

        let mut out_bytes: i64 = 0;
        for shape in &output_shapes {
            let shape_bytes = i64::try_from(shape.unpadded_byte_size().0.max(256)).unwrap_or(256);
            out_bytes = out_bytes.saturating_add(shape_bytes);
        }
        let output_memory_kinds = vec![MemoryKind::DeviceHbm; output_shapes.len()];

        let fingerprint = Self::compute_fingerprint(&fmt_lower, code, compile_options);
        let aligned_code_len = code.len().max(256).div_ceil(256) * 256;
        let generated_code_size = i64::try_from(aligned_code_len).unwrap_or(256);

        let out_bytes_f64 = (out_bytes.max(256)) as f64;
        let arg_plus_out_f64 = (arg_bytes.saturating_add(out_bytes).max(512)) as f64;
        #[allow(clippy::cast_possible_truncation)]
        let flops = if opcode == TpuOpCode::Identity {
            0.0_f32
        } else if opcode == TpuOpCode::DotGeneralF32 {
            (out_bytes_f64 * 2.0) as f32
        } else {
            (out_bytes_f64 / 4.0) as f32
        };
        #[allow(clippy::cast_possible_truncation)]
        let transcendentals = if opcode.is_transcendental() {
            (out_bytes_f64 / 4.0) as f32
        } else {
            0.0_f32
        };
        #[allow(clippy::cast_possible_truncation)]
        let bytes_accessed = arg_plus_out_f64 as f32;

        let mut explicit_parameter_shardings = Vec::new();
        let mut explicit_output_shardings = Vec::new();
        if let Some(ref ast_mod) = parsed_ast_for_transforms
            && let Some(entry_fn) = ast_mod
                .functions
                .iter()
                .find(|f| f.name == "main")
                .or_else(|| ast_mod.functions.first())
        {
            let find_sh_attr =
                |attrs: &std::collections::BTreeMap<String, MlirAttribute>| -> Option<String> {
                    for (k, v) in attrs {
                        if k.contains("sharding")
                            && let MlirAttribute::String(s) = v
                            && !s.is_empty()
                        {
                            return Some(s.clone());
                        }
                    }
                    None
                };
            let arg_shs: Vec<Option<String>> = entry_fn
                .arguments
                .iter()
                .map(|a| find_sh_attr(&a.attrs))
                .collect();
            let res_shs: Vec<Option<String>> = entry_fn
                .results
                .iter()
                .map(|r| find_sh_attr(&r.attrs))
                .collect();
            if arg_shs.iter().any(Option::is_some) || res_shs.iter().any(Option::is_some) {
                explicit_parameter_shardings = arg_shs
                    .into_iter()
                    .map(|opt| Some(opt.unwrap_or_else(|| String::from("{replicated}"))))
                    .collect();
                explicit_output_shardings = res_shs;
            }
        }

        let alias_bytes: i64 = buffer_donations
            .iter()
            .filter_map(|pair| output_shapes.get(pair.output.as_usize()))
            .fold(0_i64, |acc, sh| {
                acc.saturating_add(
                    i64::try_from(sh.on_device_byte_size().0.max(256)).unwrap_or(256),
                )
            });
        let global_parameter_shapes = parameter_shapes.clone();
        let global_output_shapes = output_shapes.clone();
        let parameter_shardings =
            vec![crate::proto::OpShardingProto::default(); parameter_shapes.len()];
        let output_shardings = vec![crate::proto::OpShardingProto::default(); output_shapes.len()];
        let mut compiled = Self {
            name,
            program_format,
            format: fmt_lower,
            source_bytes,
            mosaic_metadata,
            num_replicas,
            num_partitions,
            opcode,
            instruction_bundles: bundles,
            output_slots,
            parameter_shapes,
            output_shapes,
            parameter_shardings,
            output_shardings,
            explicit_parameter_shardings,
            explicit_output_shardings,
            global_parameter_shapes,
            global_output_shapes,
            parameter_memory_kinds,
            output_memory_kinds,
            fingerprint,
            compile_options_bytes: compile_options.to_vec(),
            cost_analysis: CostAnalysis {
                flops,
                transcendentals,
                bytes_accessed,
                optimal_seconds: 0.000_001,
            },
            memory_stats: CompiledMemoryStats {
                generated_code_size_in_bytes: generated_code_size,
                argument_size_in_bytes: arg_bytes,
                output_size_in_bytes: out_bytes,
                alias_size_in_bytes: alias_bytes,
                temp_size_in_bytes: 256,
            },
            hlo_module_proto: retained_hlo_proto,
            buffer_assignment_proto: crate::proto::BufferAssignmentProto::default(),
            buffer_donations,
            source_slab,
            sealed_resident_hash64: 0,
        };
        compiled.run_passes_with_proto_policy(!can_use_cache);
        compiled.prewarm_stationary_weight_panels();
        let fa_count = u64::try_from(
            compiled
                .instruction_bundles
                .iter()
                .filter(|b| b.opcode == TpuOpCode::FlashAttentionFused)
                .count(),
        )
        .unwrap_or(0);
        if !can_use_cache {
            let _ = global_xla_transform_registry().apply_registered_transforms(
                parsed_ast_for_transforms.as_mut(),
                &mut compiled.hlo_module_proto,
            )?;
        }
        if record_telemetry {
            crate::runtime_state::global_shared_runtime_state()
                .record_flash_attention_fusions(fa_count);
            if can_use_cache {
                crate::runtime_state::global_shared_runtime_state()
                    .insert_cached_executable(cache_key, std::sync::Arc::new(compiled.clone()));
            }
            let elapsed_ns = u64::try_from(compile_start.elapsed().as_nanos()).unwrap_or(1);
            crate::runtime_state::global_shared_runtime_state()
                .record_compilation(&compiled.name, elapsed_ns.max(1));
        }
        Ok(compiled)
    }

    /// Returns the raw program source bytes from `Self::source_slab` when present, or [`Self::source_bytes`].
    #[inline]
    #[must_use]
    pub fn source_payload(&self) -> &[u8] {
        self.source_slab
            .as_deref()
            .unwrap_or(self.source_bytes.as_slice())
    }

    /// Computes the 64-bit `Blake3` resident `IMEM` digest (`>= 1`) without allocating or copying
    /// multi-hundred-MiB constant or source slabs.
    #[must_use]
    pub fn compute_unsealed_resident_hash64(&self) -> u64 {
        let mut hasher = blake3::Hasher::new();
        hasher.update(self.format.as_bytes());
        hasher.update(b":");
        hasher.update(self.name.as_bytes());
        hasher.update(b":");
        hasher.update(self.fingerprint.as_bytes());
        hasher.update(&[u8::from(self.opcode)]);
        hasher.update(&self.compile_options_bytes);
        if let Some(ref s_slab) = self.source_slab {
            hasher.update(&s_slab.content_hash_blake3());
        } else {
            hasher.update(&self.source_bytes);
        }
        for b in &self.instruction_bundles {
            hasher.update(&[u8::from(b.opcode)]);
            hasher.update(&(b.output_slot as u64).to_le_bytes());
            for &op_s in &b.operand_slots {
                hasher.update(&(op_s as u64).to_le_bytes());
            }
            if let Some(ref c_slab) = b.attrs.constant_slab {
                hasher.update(&c_slab.content_hash_blake3());
            } else if !b.attrs.constant_bytes.is_empty() {
                hasher.update(&b.attrs.constant_bytes);
            }
        }
        let digest = hasher.finalize();
        let &[b0, b1, b2, b3, b4, b5, b6, b7, ..] = digest.as_bytes();
        u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]).max(1)
    }

    /// Seals and caches the immutable 64-bit `IMEM` resident cache digest so warm `execute_program`
    /// dispatches avoid re-serializing and re-hashing [`Self`].
    pub fn seal_resident_hash64(&mut self) {
        self.sealed_resident_hash64 = self.compute_unsealed_resident_hash64();
    }

    /// Pre-schedules `PackedPanelCache` micro-panel packing (`16x16` VNNI `bf16x2` / `4x16` `BFMMLA`) for stationary `2D` `[K, N]` constant weight slabs feeding
    ///
    /// `DotGeneralF32` RHS operands.
    pub fn prewarm_stationary_weight_panels(&self) {
        let mut rhs_slots = std::collections::BTreeSet::new();
        for bundle in &self.instruction_bundles {
            if bundle.opcode == TpuOpCode::DotGeneralF32
                && bundle.attrs.dot_rhs_batch_dims.is_empty()
                && bundle.attrs.dot_rhs_contracting_dims.as_slice() == [0]
                && let Some(&rhs_slot) = bundle.operand_slots.get(1)
            {
                rhs_slots.insert(rhs_slot);
            }
        }
        if rhs_slots.is_empty() {
            return;
        }
        for bundle in &self.instruction_bundles {
            if bundle.opcode == TpuOpCode::Constant
                && rhs_slots.contains(&bundle.output_slot)
                && let Some(ref slab) = bundle.attrs.constant_slab
                && let Some(ref sh) = bundle.attrs.output_shape
                && let &[k_i64, n_i64] = sh.dims.as_slice()
                && let (Ok(k), Ok(n)) = (usize::try_from(k_i64), usize::try_from(n_i64))
            {
                let _ = crate::hal::emulator::prewarm_stationary_weight_panel_cache(
                    sh.element_type,
                    slab,
                    k,
                    n,
                );
            }
        }
    }

    /// Pre-warms one-time static lookup tables (`FP8`/`BF16` LUTs, runtime config, transform registries,
    ///
    /// and MLIR/middle-end/LLO instruction pages) during `PJRT_Client_Create` so even the very first `PJRT_Client_Compile` executes without lazy cold-initialization spikes (`< 0.80 ms`).
    pub fn prewarm_compiler_tables() {
        const PREWARM_MLIR: &[u8] = b"module @__libtpu_prewarm {\n\
  func.func public @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n\
    %0 = stablehlo.multiply %a, %b : tensor<4xf32>\n\
    %1 = stablehlo.add %0, %a : tensor<4xf32>\n\
    return %1 : tensor<4xf32>\n\
  }\n\
}\n";
        static PREWARM_ONCE: std::sync::Once = std::sync::Once::new();
        PREWARM_ONCE.call_once(|| {
            let _ = crate::config::global_init_config();
            let _ = crate::runtime_state::global_shared_runtime_state();
            let _ = global_xla_transform_registry().has_active_hooks();
            let _ = crate::hal::emulator::f8e4m3fn_to_f32_lut();
            let _ = crate::hal::emulator::f8e5m2_to_f32_lut();
            let _ = crate::hal::emulator::bf16_to_f8e4m3fn_lut();
            let _ = crate::hal::SimdIsaLevel::detect_host();
            let _ = crate::hal::active_gemm_worker_pool();
            let _ = global_autotune_cache();
            let _ = Self::compile_with_telemetry("mlir", PREWARM_MLIR, &[], false).map(|mut p| {
                p.seal_resident_hash64();
                std::hint::black_box(p)
            });
        });
    }

    /// Extracts validated [`crate::types::BufferDonationPair`] mappings from `StableHLO` MLIR parameter attributes (`tf.aliasing_output`,
    ///
    /// `jax.buffer_donor`) and `alias_passthrough_params`.
    ///
    /// # Arguments
    ///
    /// * `ast_mod` - Optional parsed [`AstModule`] containing entry `func.func` argument attributes.
    /// * `text` - Textual MLIR program representation (used as fallback when `ast_mod` is absent).
    /// * `parameter_shapes` - Lowered entry parameter shapes.
    /// * `output_shapes` - Lowered entry output shapes.
    /// * `output_slots` - Lowered register slot indices corresponding to `output_shapes`.
    /// * `alias_passthrough_params` - Whether `ExecutableBuildOptionsProto::alias_passthrough_params` is set.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn extract_mlir_buffer_donations(
        ast_mod: Option<&AstModule>,
        text: &str,
        parameter_shapes: &[Shape],
        output_shapes: &[Shape],
        output_slots: &[usize],
        alias_passthrough_params: bool,
    ) -> Vec<crate::types::BufferDonationPair> {
        use crate::types::{BufferDonationPair, OutputSlotIndex, ParameterSlotIndex};
        let mut pairs = Vec::new();
        let mut claimed_params = std::collections::BTreeSet::new();
        let mut claimed_outputs = std::collections::BTreeSet::new();
        let mut pending_donors = Vec::new();

        if let Some(entry_fn) = ast_mod.and_then(|m| {
            m.functions
                .iter()
                .find(|f| f.name == "main")
                .or_else(|| m.functions.first())
        }) {
            for (p_idx, arg) in entry_fn.arguments.iter().enumerate() {
                if let Some(alias_out) =
                    arg.attrs
                        .get("tf.aliasing_output")
                        .and_then(|attr| match attr {
                            MlirAttribute::Integer { value, .. } => usize::try_from(*value).ok(),
                            MlirAttribute::String(s) => s.trim().parse::<usize>().ok(),
                            _ => attr.as_usize(),
                        })
                    && let (Some(p_sh), Some(o_sh)) =
                        (parameter_shapes.get(p_idx), output_shapes.get(alias_out))
                    && p_sh.on_device_byte_size() == o_sh.on_device_byte_size()
                    && !claimed_outputs.contains(&alias_out)
                {
                    let p_u32 = u32::try_from(p_idx).unwrap_or(u32::MAX);
                    let o_u32 = u32::try_from(alias_out).unwrap_or(u32::MAX);
                    claimed_params.insert(p_idx);
                    claimed_outputs.insert(alias_out);
                    pairs.push(BufferDonationPair::new(
                        ParameterSlotIndex(p_u32),
                        OutputSlotIndex(o_u32),
                        true,
                    ));
                    continue;
                }
                let is_donor = arg
                    .attrs
                    .get("jax.buffer_donor")
                    .is_some_and(|attr| match attr {
                        MlirAttribute::Bool(b) => *b,
                        MlirAttribute::Integer { value, .. } => *value != 0,
                        MlirAttribute::String(s) => s.trim().eq_ignore_ascii_case("true"),
                        _ => false,
                    });
                if is_donor {
                    pending_donors.push(p_idx);
                }
            }
        } else if (text.contains("tf.aliasing_output") || text.contains("jax.buffer_donor"))
            && let Some(sig_line) = text.lines().find(|l| l.contains("func.func"))
            && let Some((_, after_paren)) = sig_line.split_once('(')
            && let Some((args_part, _)) = after_paren.split_once(')')
        {
            Self::parse_textual_sig_buffer_donations(
                args_part,
                parameter_shapes,
                output_shapes,
                &mut claimed_params,
                &mut claimed_outputs,
                &mut pairs,
                &mut pending_donors,
            );
        }

        for p_idx in pending_donors {
            if let Some(p_sh) = parameter_shapes.get(p_idx) {
                let p_bytes = p_sh.on_device_byte_size();
                if let Some(o_idx) = output_shapes.iter().enumerate().find_map(|(i, o_sh)| {
                    (!claimed_outputs.contains(&i) && o_sh.on_device_byte_size() == p_bytes)
                        .then_some(i)
                }) {
                    let p_u32 = u32::try_from(p_idx).unwrap_or(u32::MAX);
                    let o_u32 = u32::try_from(o_idx).unwrap_or(u32::MAX);
                    claimed_params.insert(p_idx);
                    claimed_outputs.insert(o_idx);
                    pairs.push(BufferDonationPair::new(
                        ParameterSlotIndex(p_u32),
                        OutputSlotIndex(o_u32),
                        false,
                    ));
                }
            }
        }

        if alias_passthrough_params {
            for (o_idx, &slot) in output_slots.iter().enumerate() {
                if let (Some(p_sh), Some(o_sh)) =
                    (parameter_shapes.get(slot), output_shapes.get(o_idx))
                    && !claimed_params.contains(&slot)
                    && !claimed_outputs.contains(&o_idx)
                    && p_sh.on_device_byte_size() == o_sh.on_device_byte_size()
                {
                    let p_u32 = u32::try_from(slot).unwrap_or(u32::MAX);
                    let o_u32 = u32::try_from(o_idx).unwrap_or(u32::MAX);
                    claimed_params.insert(slot);
                    claimed_outputs.insert(o_idx);
                    pairs.push(BufferDonationPair::new(
                        ParameterSlotIndex(p_u32),
                        OutputSlotIndex(o_u32),
                        false,
                    ));
                }
            }
        }

        pairs
    }

    /// Parses `tf.aliasing_output` and `jax.buffer_donor` parameter annotations from a textual
    /// `func.func` signature argument list (`args_part`).
    ///
    /// # Arguments
    ///
    /// * `args_part` - Substring inside `func.func @main(...)` parentheses.
    /// * `parameter_shapes` - Lowered entry parameter shapes.
    /// * `output_shapes` - Lowered entry output shapes.
    /// * `claimed_params` - Set of already-aliased parameter indices.
    /// * `claimed_outputs` - Set of already-aliased output indices.
    /// * `pairs` - Output vector of validated [`crate::types::BufferDonationPair`] entries.
    /// * `pending_donors` - Output vector of `jax.buffer_donor` candidate parameter indices.
    fn parse_textual_sig_buffer_donations(
        args_part: &str,
        parameter_shapes: &[Shape],
        output_shapes: &[Shape],
        claimed_params: &mut std::collections::BTreeSet<usize>,
        claimed_outputs: &mut std::collections::BTreeSet<usize>,
        pairs: &mut Vec<crate::types::BufferDonationPair>,
        pending_donors: &mut Vec<usize>,
    ) {
        use crate::types::{BufferDonationPair, OutputSlotIndex, ParameterSlotIndex};
        let mut depth = 0_i32;
        let mut start = 0_usize;
        let mut arg_chunks = Vec::new();
        for (i, ch) in args_part.char_indices() {
            match ch {
                '<' | '{' | '[' => depth += 1,
                '>' | '}' | ']' => depth -= 1,
                ',' if depth == 0 => {
                    arg_chunks.push(args_part.get(start..i).unwrap_or(""));
                    start = i + 1;
                }
                _ => {}
            }
        }
        let tail = args_part.get(start..).unwrap_or("");
        if !tail.trim().is_empty() {
            arg_chunks.push(tail);
        }
        for (p_idx, chunk) in arg_chunks.iter().enumerate() {
            if let Some((_, after_key)) = chunk.split_once("tf.aliasing_output")
                && let Some((_, after_eq)) = after_key.split_once('=')
            {
                let digits: String = after_eq
                    .trim_start()
                    .chars()
                    .take_while(char::is_ascii_digit)
                    .collect();
                if let Ok(alias_out) = digits.parse::<usize>()
                    && let (Some(p_sh), Some(o_sh)) =
                        (parameter_shapes.get(p_idx), output_shapes.get(alias_out))
                    && p_sh.on_device_byte_size() == o_sh.on_device_byte_size()
                    && !claimed_outputs.contains(&alias_out)
                {
                    let p_u32 = u32::try_from(p_idx).unwrap_or(u32::MAX);
                    let o_u32 = u32::try_from(alias_out).unwrap_or(u32::MAX);
                    claimed_params.insert(p_idx);
                    claimed_outputs.insert(alias_out);
                    pairs.push(BufferDonationPair::new(
                        ParameterSlotIndex(p_u32),
                        OutputSlotIndex(o_u32),
                        true,
                    ));
                    continue;
                }
            }
            if chunk.contains("jax.buffer_donor") && !chunk.contains("false") {
                pending_donors.push(p_idx);
            }
        }
    }
}

/// Unit and property-based test suite for the `libtpu-rs` HLO / `StableHLO` compiler.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
