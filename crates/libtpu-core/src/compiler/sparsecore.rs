//! `SparseCore` / `BarnaCore` V2 & V3 backend (`crates/libtpu-core/src/compiler/sparsecore/`).
//!
//! Organizes the complete Phase 6.3 `SparseCore` compilation and execution stack:
//! - [`codecs`]: [`SparseCoreV2Codec`] (`16` B) & [`SparseCoreV3Codec`] (`24` B) binary encoders, decoders, disassemblers, and `BarnaCore` / `ProgramWrapper` protobuf lowerers.
//! - [`spmem_coo_gather`]: [`SpmemScratchpadTiler`], [`CooCsrSorter`], and [`EmbeddingGatherDedupEngine`] (`Sum`, `Mean`, `Sqrtn` forward gather + backward gradient coalescing).
//! - [`optimizers`]: All 18+1 gradient optimizers (`SGD`, `Adagrad`, `AdagradMomentum`, `BoundedAdagrad`, `MdlAdagradLight`, `FrequencyAwareAdagrad`, `ProximalAdagrad`, `Adam`, `FTRL`, `Lion`, `Momentum`, `RMSProp`, `CenteredRMSProp`, `OnlineYogi`, `ProximalYogi`, `Assign`, `FrequencyEstimator`, `UserDefinedProgram`, and `Adadelta`) mapped 1:1 to `tensorflow.tpu.OptimizationParametersProto`.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

pub mod codecs;
/// Authentic `DeepSea` `SparseCore` (`SCS`/`TAC`/`TEC`) & `BarnaCore` hardware ISA lowering and physical `SC0..SC3` launch.
///
pub mod deepsea_sparsecore_lowering;
pub mod optimizers;
/// Bare-metal `SC0..SC3` COO/CSR hardware sort-and-dedup silicon queue graduation.
///
pub mod silicon_queue;
pub mod spmem_coo_gather;

pub use self::codecs::{
    SparseCoreBackend, SparseCoreOp, SparseCoreSubcoreKind, SparseCoreV2Codec,
    SparseCoreV2Instruction, SparseCoreV3Codec, SparseCoreV3Instruction, compute_sparsecore_tag8,
};
pub use self::deepsea_sparsecore_lowering::{
    DeepseaSparseCoreProgramEnvelope, EncodedSparseCoreCodeSegments, PhysicalSparseCoreLaunchPort,
    PhysicalSparseCoreLaunchReport, PhysicalSparseCoreSubcoreLauncher, SparseEmbeddingKernelSpec,
    SparseWorkloadKind, build_tpu_core_program_abi_proto,
    decode_code_segments_to_sparsecore_envelope, disassemble_sparsecore_envelope,
    encode_sparsecore_envelope_to_code_segments, lower_sparse_embedding_kernel_to_deepsea_envelope,
    optimizer_hardware_microkernel_profile, package_sparsecore_into_tpu_core_program_proto,
};
pub use self::optimizers::{SparseCoreGradientOptimizer, SparseCoreOptimizerConfig};
pub use self::silicon_queue::{
    OverlappedSparseCoreStepSpec, RecordedSparseCoreSiliconPort,
    SparseCoreDoorbellSubmissionReport, SparseCoreHardwareDoorbellPort,
    SparseCoreSiliconExecutionReport, SparseCoreSiliconQueueExecutor, SparseCoreSiliconQueuePort,
    SparseCoreSpmemOverlapPort,
};
pub use self::spmem_coo_gather::{
    CooCsrSorter, CooSparseEntry, CsrSparseBatch, EightBankSpmemPingPongSchedule,
    EightBankSpmemPingPongScheduler, EightBankSpmemPingPongStage, EmbeddingCombiner,
    EmbeddingGatherDedupEngine, SparseCoreCooDmaQueueEngine, SparseCoreHandshakeReport,
    SparseCoreTensorCoreSyncPipeline, SpmemScratchpadTiler, SubcoreCooDmaDescriptor,
    UnelidedSparseCoreDmaPlan,
};
