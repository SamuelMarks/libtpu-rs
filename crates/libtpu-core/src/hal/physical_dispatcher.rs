//! Wire-exact `TpuExecutableProto` packaging, physical doorbell dispatch, and Coroner fault recovery.
//!
//! Covers HBM segment relocation, GCSR doorbell launches, live host-command servicing, hardware trap
//! decoding, and Coroner core-dump capture across `v2` through `v7x`.
//!
//! Implements Phase 7 (`REAL_TODO_PLAN.md` §10.1, §10.2, and §10.3) in
//! `crates/libtpu-core/src/hal/physical_dispatcher.rs`:
//! - **§10.1 Wire-Exact `xla.TpuExecutableProto` & `tpu.TpuCoreProgramProto` Packaging**:
//!   Lowers [`crate::compiler::CompiledProgram`] into authentic `DeepSea` `TensorCore` (`jfc`/`dfc`/`pfc`/`vfc`/`glc`/`gfc`)
//!   and `SparseCore` (`SCS`/`TAC`/`TEC` & `BarnaCore`) binary `CODE`, `DATA`, and `NOBITS` segments across
//!   `IMEM`, `CMEM`, `HBM`, and `SPMEM` with `TpuCompressionTypeProto` (`None` & `Zstd`), `base_abi_version = 168`,
//!   `CompilerMetadata`, and `xprof.tpu.llo_debug.LloDebugProto` (`SourceMapProto`) HLO-to-PC source maps.
//! - **§10.2 `PhysicalProgramLoader` & `PhysicalExecutionDispatcher`**:
//!   Uploads `CODE` and `DATA` into physical HBM once per loaded executable, updates only parameter/output
//!   HBM descriptor tables on warm steps (`0` `IMEM` re-uploads), rings `TC0`/`TC1`/`SC0..SC3` GCSR doorbells
//!   with `Ordering::Release`, awaits MSI-X `eventfd` + `SyncFlag` completion (**zero** host-CPU kernel eval),
//!   and services live on-chip `HostCommandOpcodeProto` interrupts (`SEND`, `RECV`, `LOG`, `HOST_EXECUTION`).
//! - **§10.3 `PhysicalTrapAndCoronerEngine`**:
//!   Decodes `SCALAR_PROGRAM_ERROR_DATA`, `VECTOR_PROGRAM_ERROR_DATA`, `SYNC_FLAG_OVERFLOW_REMOTE_ERROR_DATA`,
//!   `ErrorSources`, and HBM ECC syndrome GCSRs into [`crate::error::LibTpuError::HardwareAsicTrapError`], maps faulting
//!   `PC` back to the originating HLO op name, captures Riegeli-framed `CoreDumpProto`,
//!   `CoronerCoreDumpCollection`, and `AllCoreStateSummariesProto` snapshots, and recovers chips via
//!   `VFIO_DEVICE_RESET` / `GASKET_IOCTL_RESET` + Phase 3 re-initialization.

#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use std::collections::BTreeMap;
use std::sync::atomic::{Ordering, fence};

use super::KernelDriverMode;
use super::chip_config::GenerationGcsrLayout;
use super::pcie::verify_sysfs_devices_unowned;
use crate::compiler::isa::{
    DeepseaProgramEnvelope, encode_deepsea_program_to_imem, lower_bundles_for_generation,
};
use crate::compiler::serialization::{
    DEEPSEA_COMPILER_HASH_0_0_54, DEEPSEA_COMPILER_HASH_0_0_55,
    TPU_RUNTIME_BASE_ABI_VERSION_0_0_54, TPU_RUNTIME_BASE_ABI_VERSION_0_0_55,
    default_host_command_abi_versions_0_0_54, default_host_command_abi_versions_0_0_55,
};
use crate::compiler::sparsecore::{
    EmbeddingCombiner, SparseCoreGradientOptimizer, SparseCoreOptimizerConfig,
    SparseEmbeddingKernelSpec, SparseWorkloadKind, build_tpu_core_program_abi_proto,
    lower_sparse_embedding_kernel_to_deepsea_envelope,
    package_sparsecore_into_tpu_core_program_proto,
};
use crate::compiler::{CompiledProgram, TpuOpCode};
use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::generated_prost_schemas::{
    accel_ssw::deepsea::slice_builder::proto::{
        CoronerCoreDumpCollection, coroner_core_dump_collection::ChipCoordinateInfo,
    },
    asic_sw::proto::{ChipCoreDump, ChipLocation},
    superpod::routing::proto::ChipCoordinate as SuperpodChipCoordinate,
    tpu::{
        TpuCoreDumpArchState, tpu_core_program_proto, tpu_memory_segment_proto,
        tpu_sequencer_program_proto,
    },
    util::StatusProto as UtilStatusProto,
    xprof::tpu::llo_debug::{
        FrameProto, LloDebugDumpProto, LloDebugProto, SourceInfoProto, SourceMapProto,
    },
};
use crate::proto::{
    AllCoreStateSummariesProto, CompileOptionsProto, CompilerMetadataProto, CoreDumpProto,
    CoreStallSummaryProto, CoredumpGeneralInfoProto, CoredumpInfoProto, CoredumpResultsProto,
    DeepseaExecutableProto, ErrorSources, GeneralErrorClass, GeneralErrorSource,
    HloModuleConfigProto, HloModuleProtoWithConfig, HostCommandOpcodeProto, HostExecutionProto,
    HostTransferProto, LloModuleProto, MemoryEccErrorSource, MemoryEccOffsets,
    ProtoSchemaMessage as _, RIEGELI_BLOCK_MAGIC, RiegeliChunkCompression, RiegeliRecordCodec,
    StallArtifactMetadataProto, TargetArgumentsProto, TelemetryCoreIdentifierProto,
    TpuCompressionTypeProto, TpuCoreProgramAbiProto, TpuCoreProgramProto, TpuExecutableProto,
    TpuGenerationProtoExt as _, TpuMemorySegmentProto, TpuMemorySegmentSetProto,
    TpuPlatformTypeProto, TpuSegmentMemoryTypeProto, TpuSegmentTypeProto, TpuSequencerProgramProto,
    TpuSequencerTypeProto, encode_riegeli_record_container, riegeli_highwayhash64,
};
use crate::types::{
    Bar0MmioOffset, Bar2MmioOffset, PhysicalHbmAddr, SpmemByteOffset, SyncFlagId,
    TcScOverlapSemaphorePair, TpuGeneration,
};

/// Physical HBM program loader, warm relocation, and GCSR doorbell dispatcher.
///
mod program_loader;
/// Trap decoder, Coroner core-dump harvester, host callback bridge, and Linux silicon port.
///
mod silicon_exec_runner;
/// Wire-exact `TpuExecutableProto`, Riegeli framing, and LLO debug source-map builders.
///
mod wire_executable_builder;

pub use self::program_loader::*;
pub use self::silicon_exec_runner::*;
pub use self::wire_executable_builder::*;

/// Unit tests for physical executable packaging, loading, and Coroner fault recovery.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
