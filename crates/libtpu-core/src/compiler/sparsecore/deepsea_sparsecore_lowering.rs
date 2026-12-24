//! Authentic `DeepSea` `SparseCore` (`SCS` / `TAC` / `TEC`) and `BarnaCore` hardware ISA lowering.
//!
//! Provides machine-word encoding, `TpuCoreProgramProto` packaging, and physical `SC0..SC3` GCSR sequencer launch
//! (`crates/libtpu-core/src/compiler/sparsecore/deepsea_sparsecore_lowering.rs`).
//!
//! Implements Phase 6 (`REAL_TODO_PLAN.md` §9.1 & §9.2):
//! - **§9.1 Multi-Engine `SparseCore` (`v5e`, `v5p`, `v6e`, `v7x`) & `BarnaCore` (`v2`, `v3`, `v4`) Lowering**:
//!   Lowers `Gather`, `Scatter`, `SparseCoreEmbeddingUpdateFused`, and `TpuEmbeddingConfigurationProto`
//!   tables across all **19** [`SparseCoreGradientOptimizer`] rules into coordinated `prost`-generated
//!   `SparseCoreScsProgram`, `SparseCoreTacProgram`, `SparseCoreTecProgram`, `BarnaCoreSequencerProgram`,
//!   `BarnaCoreChannelProgram`, `BarnaCoreFsmProgram`, and `BarnaCoreAddressHandlerProgram` messages,
//!   and packages them into wire-authentic `TpuCoreProgramProto` + `TpuSequencerProgramProto` envelopes.
//! - **Stage-2 Hardware Machine Words & Lossless Disassembly**:
//!   Packs and unpacks `32`-byte `SCS` / `BarnaCore` bundles and `64`-byte `TAC` / `TEC` bundles
//!   with `0`-bit-diff `encode(decode(imem)) == imem` round-trip fidelity.
//! - **§9.2 Physical `SC0..SC3` Subcore Sequencer Launch & `TC` <-> `SC` Hardware Overlap**:
//!   Uploads `SCS`, `TAC`, and `TEC` `CODE` segments into HBM, programs physical `SC0..SC3` GCSR
//!   `PROGRAM_LOCATION`, `PC`, and `SPMEM` window registers (`0xD184_1018` `v5e`/`v5p`,
//!   `0xD284_1018` `v6e`, `0xA7F2_0118` `v7x`), triggers `RUN_STATUS`, and synchronizes completion
//!   with `TensorCore` (`TC0`/`TC1`) via hardware `SyncFlag`s and MSI-X completion vectors.
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use std::collections::BTreeMap;

use super::optimizers::{SparseCoreGradientOptimizer, SparseCoreOptimizerConfig};
use super::spmem_coo_gather::EmbeddingCombiner;
use crate::compiler::isa::{read_bundle_bitfield, write_bundle_bitfield};
use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::chip_config::GenerationGcsrLayout;
use crate::proto::generated_prost_schemas::{
    asic_sw::deepsea::{
        gxc::{gfc::isa as gfc_sc, glc::isa as glc_sc},
        isa::ScalarY as CommonScalarY,
        pxc::pfc::isa as pfc_bc,
        vxc::vfc::isa as vfc_sc,
    },
    platforms_deepsea::jellyfish::isa as jf_bc,
    tpu::{tpu_core_program_proto, tpu_memory_segment_proto, tpu_sequencer_program_proto},
};
use crate::proto::{
    GhostliteSparseCoreScsProgramProto, GhostliteSparseCoreTacProgramProto,
    GhostliteSparseCoreTecBundleProto, GhostliteSparseCoreTecProgramProto,
    IronwoodSparseCoreScsProgramProto, IronwoodSparseCoreTecBundleProto,
    IronwoodSparseCoreTecProgramProto, JellyfishBarnaCoreBundleProto,
    JellyfishBarnaCoreFsmProgramProto, JellyfishBarnaCoreProgramProto,
    PufferfishBarnaCoreChannelBundleProto, PufferfishBarnaCoreChannelProgramProto,
    PufferfishBarnaCoreSequencerBundleProto, PufferfishBarnaCoreSequencerProgramProto,
    TpuCompressionTypeProto, TpuCoreProgramAbiOptionsProto, TpuCoreProgramAbiProto,
    TpuCoreProgramProto, TpuEmbeddingConfigurationProto, TpuMemorySegmentProto,
    TpuMemorySegmentSetProto, TpuPlatformTypeProto, TpuSegmentMemoryTypeProto, TpuSegmentTypeProto,
    TpuSequencerProgramProto, TpuSequencerTypeProto, TpuVersionProto,
    ViperfishSparseCoreScsBundleProto, ViperfishSparseCoreScsProgramProto,
    ViperfishSparseCoreTacBundleProto, ViperfishSparseCoreTacProgramProto,
    ViperfishSparseCoreTecBundleProto, ViperfishSparseCoreTecProgramProto, riegeli_highwayhash64,
};
use crate::types::{
    Bar0MmioOffset, Bar2MmioOffset, PhysicalHbmAddr, SpmemByteOffset, SyncFlagId,
    TcScOverlapSemaphorePair, TpuGeneration,
};

/// High-level sparse embedding workload kind lowered onto `SparseCore` or `BarnaCore` (`SparseWorkloadKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparseWorkloadKind {
    /// Forward embedding lookup (`Gather` + tile combiner `Sum` / `Mean` / `Sqrtn`).
    GatherForward,
    /// Standalone sparse row scatter / in-place accumulation (`Scatter`).
    ScatterUpdate,
    /// Fused backward gradient deduplication + optimizer step + HBM writeback (`SparseCoreEmbeddingUpdateFused`).
    FusedEmbeddingGatherAndOptimizerUpdate,
}

/// Strongly-typed specification of a sparse embedding workload lowered to `SparseCore` (`SCS`/`TAC`/`TEC`)
/// or `BarnaCore` hardware programs (`SparseEmbeddingKernelSpec`).
#[derive(Debug, Clone, PartialEq)]
pub struct SparseEmbeddingKernelSpec {
    /// Kernel or embedding table identifier.
    pub kernel_name: String,
    /// Target Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Forward gather, scatter update, or fused gather + optimizer update.
    pub workload_kind: SparseWorkloadKind,
    /// Vocabulary row count (`>= 1`).
    pub vocabulary_rows: u64,
    /// Embedding feature vector width (`>= 1`, padded to hardware sublane multiples).
    pub feature_dim: u32,
    /// Per-core batch sample count (`>= 1`).
    pub batch_samples: u32,
    /// Combiner reduction mode (`Sum`, `Mean`, `Sqrtn`).
    pub combiner: EmbeddingCombiner,
    /// Optimizer rule & learning-rate configuration (supports all **19** hardware optimizers).
    pub optimizer_config: SparseCoreOptimizerConfig,
    /// Base `SPMEM` scratchpad byte offset for double-buffered tiles.
    pub spmem_base_offset: SpmemByteOffset,
    /// Coupled `TensorCore` <-> `SparseCore` hardware `SyncFlag` handshake pair.
    pub tc_sc_semaphores: TcScOverlapSemaphorePair,
    /// Number of active `SparseCore` subcores (`1..=4` on `v5e`–`v7x`) or `BarnaCore` channels (`1..=4` on `v2`–`v4`).
    pub active_subcores_or_channels: u8,
}

impl SparseEmbeddingKernelSpec {
    /// Builds [`SparseEmbeddingKernelSpec`] descriptors for every `TableDescriptor` in a
    /// `tensorflow.tpu.TPUEmbeddingConfiguration` protobuf (`TpuEmbeddingConfigurationProto`).
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    /// * `config` - Source [`TpuEmbeddingConfigurationProto`].
    /// * `base_sync_flag` - Starting [`SyncFlagId`] used to allocate non-colliding `TC <-> SC` handshakes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `config.table_descriptor` is empty or any optimizer parameter proto is invalid.
    pub fn from_embedding_configuration_proto(
        generation: TpuGeneration,
        config: &TpuEmbeddingConfigurationProto,
        base_sync_flag: SyncFlagId,
    ) -> LibTpuResult<Vec<Self>> {
        if config.table_descriptor.is_empty() {
            return Err(LibTpuError::SparseCoreCodecError {
                core_id: 0,
                pc_offset: 0,
                reason: String::from(
                    "TPUEmbeddingConfiguration must contain at least one TableDescriptor",
                ),
            });
        }
        let workload_kind = match config.mode {
            1 => SparseWorkloadKind::GatherForward,
            3 => SparseWorkloadKind::ScatterUpdate,
            _ => SparseWorkloadKind::FusedEmbeddingGatherAndOptimizerUpdate,
        };
        let batch_samples = u32::try_from(config.batch_size_per_tensor_core.max(1)).unwrap_or(1);
        let default_subcores: u8 = match generation {
            TpuGeneration::V5e => 1,
            TpuGeneration::V6e => 2,
            TpuGeneration::V2
            | TpuGeneration::V3
            | TpuGeneration::V4
            | TpuGeneration::V4Lite
            | TpuGeneration::V5p
            | TpuGeneration::V7x => 4,
        };
        let mut specs = Vec::with_capacity(config.table_descriptor.len());
        for (idx, tbl) in config.table_descriptor.iter().enumerate() {
            let idx_u32 = u32::try_from(idx).unwrap_or(0);
            let opt_cfg = if let Some(opt_pb) = &tbl.optimization_parameters {
                SparseCoreOptimizerConfig::from_proto(opt_pb)?
            } else {
                SparseCoreOptimizerConfig::new(SparseCoreGradientOptimizer::Sgd, 0.01)
            };
            let tc_flag = SyncFlagId(base_sync_flag.0.saturating_add(idx_u32 * 2).max(1));
            let sc_flag = SyncFlagId(tc_flag.0.saturating_add(1));
            let sem_pair = TcScOverlapSemaphorePair::new(tc_flag, sc_flag)?;
            let spmem_off = SpmemByteOffset((idx_u32 % 4) * 16_384);
            specs.push(Self {
                kernel_name: if tbl.name.is_empty() {
                    format!("embedding_table_{idx}")
                } else {
                    tbl.name.clone()
                },
                generation,
                workload_kind,
                vocabulary_rows: u64::try_from(tbl.vocabulary_size.max(1)).unwrap_or(1),
                feature_dim: u32::try_from(tbl.dimension.max(1)).unwrap_or(1),
                batch_samples,
                combiner: EmbeddingCombiner::Sum,
                optimizer_config: opt_cfg,
                spmem_base_offset: spmem_off,
                tc_sc_semaphores: sem_pair,
                active_subcores_or_channels: default_subcores,
            });
        }
        Ok(specs)
    }
}

/// Generation-exact `prost`-generated `SparseCore` (`SCS`/`TAC`/`TEC`) or `BarnaCore` hardware program bundle
/// (`DeepseaSparseCoreProgramEnvelope`).
#[derive(Debug, Clone, PartialEq)]
pub enum DeepseaSparseCoreProgramEnvelope {
    /// Cloud TPU v2 / v3 `Jellyfish` / `Dragonfish` `BarnaCore` (`BarnaCoreFsmProgram` + channel `BarnaCoreAddressHandlerProgram`s).
    JellyfishBarnaCore {
        /// Whether this targets `Dragonfish` (`v3`) rather than `Jellyfish` (`v2`).
        is_dragonfish: bool,
        /// Sequencer FSM command program (`platforms_deepsea.jellyfish.isa.BarnaCoreFsmProgram`).
        sequencer_fsm: JellyfishBarnaCoreFsmProgramProto,
        /// Per-channel address-handler programs (`platforms_deepsea.jellyfish.isa.BarnaCoreAddressHandlerProgram`).
        address_handlers: Vec<JellyfishBarnaCoreProgramProto>,
    },
    /// Cloud TPU v4 / v4lite `Pufferfish` `BarnaCore` (`BarnaCoreSequencerProgram` + `BarnaCoreChannelProgram`s).
    PufferfishBarnaCore {
        /// Sequencer program (`asic_sw.deepsea.pxc.pfc.isa.BarnaCoreSequencerProgram`).
        sequencer: PufferfishBarnaCoreSequencerProgramProto,
        /// Per-channel vector address-handler programs (`asic_sw.deepsea.pxc.pfc.isa.BarnaCoreChannelProgram`).
        channels: Vec<PufferfishBarnaCoreChannelProgramProto>,
    },
    /// Cloud TPU v5e / v5p `Viperfish` 3-engine `SparseCore` (`SCS` + `TAC` + `TEC`).
    ViperfishSparseCore {
        /// Sequencer Control Subcore (`asic_sw.deepsea.vxc.vfc.isa.SparseCoreScsProgram`).
        scs: ViperfishSparseCoreScsProgramProto,
        /// Tile Access Controller (`asic_sw.deepsea.vxc.vfc.isa.SparseCoreTacProgram`).
        tac: ViperfishSparseCoreTacProgramProto,
        /// Tile Execute Controller (`asic_sw.deepsea.vxc.vfc.isa.SparseCoreTecProgram`).
        tec: ViperfishSparseCoreTecProgramProto,
    },
    /// Cloud TPU v6e Trillium `Ghostlite` 3-engine `SparseCore` (`SCS` + `TAC` + `TEC`).
    GhostliteSparseCore {
        /// Sequencer Control Subcore (`asic_sw.deepsea.gxc.glc.isa.SparseCoreScsProgram`).
        scs: GhostliteSparseCoreScsProgramProto,
        /// Tile Access Controller (`asic_sw.deepsea.gxc.glc.isa.SparseCoreTacProgram`).
        tac: GhostliteSparseCoreTacProgramProto,
        /// Tile Execute Controller (`asic_sw.deepsea.gxc.glc.isa.SparseCoreTecProgram`).
        tec: GhostliteSparseCoreTecProgramProto,
    },
    /// Cloud TPU v7x Ironwood `Ghostfish` `SparseCore` (`SCS` with integrated stream engine + `TEC`).
    IronwoodSparseCore {
        /// Sequencer & integrated indirect-stream program (`asic_sw.deepsea.gxc.gfc.isa.SparseCoreScsProgram`).
        scs: IronwoodSparseCoreScsProgramProto,
        /// Tile Execute Controller (`asic_sw.deepsea.gxc.gfc.isa.SparseCoreTecProgram`).
        tec: IronwoodSparseCoreTecProgramProto,
    },
}

impl DeepseaSparseCoreProgramEnvelope {
    /// Returns the short `DeepSea` ISA family identifier (`"jfc"`, `"dfc"`, `"pfc"`, `"vfc"`, `"glc"`, `"gfc"`).
    #[must_use]
    pub const fn family_code(&self) -> &'static str {
        match self {
            Self::JellyfishBarnaCore {
                is_dragonfish: false,
                ..
            } => "jfc",
            Self::JellyfishBarnaCore {
                is_dragonfish: true,
                ..
            } => "dfc",
            Self::PufferfishBarnaCore { .. } => "pfc",
            Self::ViperfishSparseCore { .. } => "vfc",
            Self::GhostliteSparseCore { .. } => "glc",
            Self::IronwoodSparseCore { .. } => "gfc",
        }
    }

    /// Returns `(sequencer_bundles, tac_or_channel_bundles, tile_exec_bundles)` counts across all sub-engines.
    #[must_use]
    pub fn engine_bundle_counts(&self) -> (usize, usize, usize) {
        match self {
            Self::JellyfishBarnaCore {
                sequencer_fsm,
                address_handlers,
                ..
            } => (
                sequencer_fsm.fsm_instructions.len(),
                address_handlers.iter().map(|p| p.bundles.len()).sum(),
                0,
            ),
            Self::PufferfishBarnaCore {
                sequencer,
                channels,
            } => (
                sequencer.bundles.len(),
                channels.iter().map(|p| p.bundles.len()).sum(),
                0,
            ),
            Self::ViperfishSparseCore { scs, tac, tec } => {
                (scs.bundles.len(), tac.bundles.len(), tec.bundles.len())
            }
            Self::GhostliteSparseCore { scs, tac, tec } => {
                (scs.bundles.len(), tac.bundles.len(), tec.bundles.len())
            }
            Self::IronwoodSparseCore { scs, tec } => (scs.bundles.len(), 0, tec.bundles.len()),
        }
    }
}

/// Encoded binary `CODE` segments for a lowered `SparseCore` or `BarnaCore` program (`EncodedSparseCoreCodeSegments`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedSparseCoreCodeSegments {
    /// Short ISA family identifier (`"jfc"`, `"dfc"`, `"pfc"`, `"vfc"`, `"glc"`, `"gfc"`).
    pub family_code: &'static str,
    /// `32`-byte-aligned `SCS` or `BarnaCore` sequencer binary `IMEM` segment.
    pub scs_or_sequencer_imem: Vec<u8>,
    /// `64`-byte-aligned `TAC` (or `32`-byte-aligned `BarnaCore` channel) binary `IMEM` segment.
    pub tac_or_channel_imem: Vec<u8>,
    /// `64`-byte-aligned `TEC` vector optimizer/combiner binary `IMEM` segment (`empty` on `BarnaCore`).
    pub tec_imem: Vec<u8>,
}

/// Contiguous `64`-byte-padded HBM `CODE` payload paired with `(scs_range, tile_access_range, tile_exec_range)`.
pub type PackedSparseCoreHbmCodeBlob = (Vec<u8>, (usize, usize), (usize, usize), (usize, usize));

impl EncodedSparseCoreCodeSegments {
    /// Concatenates `[scs_or_sequencer_imem | tac_or_channel_imem | tile_exec_imem]` into a single `64`-byte-padded `HBM` `CODE` payload and returns
    ///
    /// `(combined_bytes, scs_range, tile_access_range, tile_exec_range)`.
    #[must_use]
    pub fn pack_contiguous_hbm_code_blob(&self) -> PackedSparseCoreHbmCodeBlob {
        let align64 = |n: usize| -> usize { (n + 63) & !63 };
        let scs_len = self.scs_or_sequencer_imem.len();
        let tile_access_off = align64(scs_len);
        let tile_access_len = self.tac_or_channel_imem.len();
        let tile_exec_off = align64(tile_access_off + tile_access_len);
        let tile_exec_len = self.tec_imem.len();
        let total_len = align64(tile_exec_off + tile_exec_len).max(64);
        let mut blob = vec![0_u8; total_len];
        for (dst, &b) in blob.iter_mut().zip(&self.scs_or_sequencer_imem) {
            *dst = b;
        }
        for (dst, &b) in blob
            .iter_mut()
            .skip(tile_access_off)
            .zip(&self.tac_or_channel_imem)
        {
            *dst = b;
        }
        for (dst, &b) in blob.iter_mut().skip(tile_exec_off).zip(&self.tec_imem) {
            *dst = b;
        }
        (
            blob,
            (0, scs_len),
            (tile_access_off, tile_access_len),
            (tile_exec_off, tile_exec_len),
        )
    }
}

/// Maps all **19** [`SparseCoreGradientOptimizer`] variants to a deterministic `(opcode_tag, state_slots, uses_rsqrt, uses_clamp)` tuple.
///
/// # Arguments
///
/// * `optimizer` - Active [`SparseCoreGradientOptimizer`].
#[must_use]
pub const fn optimizer_hardware_microkernel_profile(
    optimizer: &SparseCoreGradientOptimizer,
) -> (u32, u8, bool, bool) {
    match optimizer {
        SparseCoreGradientOptimizer::Sgd => (0, 0, false, false),
        SparseCoreGradientOptimizer::Adagrad { .. } => (1, 1, true, false),
        SparseCoreGradientOptimizer::AdagradMomentum { .. } => (2, 2, true, false),
        SparseCoreGradientOptimizer::BoundedAdagrad { .. } => (3, 1, true, true),
        SparseCoreGradientOptimizer::MdlAdagradLight { .. } => (4, 1, true, true),
        SparseCoreGradientOptimizer::FrequencyAwareAdagrad { .. } => (5, 2, true, true),
        SparseCoreGradientOptimizer::ProximalAdagrad { .. } => (6, 1, true, true),
        SparseCoreGradientOptimizer::Adam { .. } => (7, 2, true, false),
        SparseCoreGradientOptimizer::Ftrl { .. } => (8, 2, true, true),
        SparseCoreGradientOptimizer::Lion { .. } => (9, 1, false, true),
        SparseCoreGradientOptimizer::Momentum { .. } => (10, 1, false, false),
        SparseCoreGradientOptimizer::RmsProp { .. } => (11, 2, true, false),
        SparseCoreGradientOptimizer::CenteredRmsProp { .. } => (12, 3, true, false),
        SparseCoreGradientOptimizer::OnlineYogi { .. } => (13, 2, true, true),
        SparseCoreGradientOptimizer::ProximalYogi { .. } => (14, 2, true, true),
        SparseCoreGradientOptimizer::Assign => (15, 0, false, false),
        SparseCoreGradientOptimizer::FrequencyEstimator { .. } => (16, 1, false, true),
        SparseCoreGradientOptimizer::UserDefinedProgram { .. } => (17, 2, true, true),
        SparseCoreGradientOptimizer::Adadelta { .. } => (18, 2, true, false),
    }
}

/// Lowers a [`SparseEmbeddingKernelSpec`] onto its generation-exact `prost`-generated [`DeepseaSparseCoreProgramEnvelope`] (`SparseCore` `SCS`/`TAC`/`TEC` on `v5e`–`v7x`,
///
/// `BarnaCore` on `v2`–`v4`).
///
/// # Arguments
///
/// * `spec` - Source [`SparseEmbeddingKernelSpec`] describing the gather, scatter, or fused optimizer workload.
#[must_use]
pub fn lower_sparse_embedding_kernel_to_deepsea_envelope(
    spec: &SparseEmbeddingKernelSpec,
) -> DeepseaSparseCoreProgramEnvelope {
    match spec.generation {
        TpuGeneration::V2 => lower_to_jellyfish_barnacore(spec, false),
        TpuGeneration::V3 => lower_to_jellyfish_barnacore(spec, true),
        TpuGeneration::V4 | TpuGeneration::V4Lite => lower_to_pufferfish_barnacore(spec),
        TpuGeneration::V5e | TpuGeneration::V5p => lower_to_viperfish_sparsecore(spec),
        TpuGeneration::V6e => lower_to_ghostlite_sparsecore(spec),
        TpuGeneration::V7x => lower_to_ironwood_sparsecore(spec),
    }
}

/// Lowers `spec` into `Jellyfish` / `Dragonfish` `BarnaCoreFsmProgram` + per-channel `BarnaCoreAddressHandlerProgram`s.
///
/// # Arguments
///
/// * `spec` - Source [`SparseEmbeddingKernelSpec`].
/// * `is_dragonfish` - `true` for `TPU v3` (`dfc`), `false` for `TPU v2` (`jfc`).
#[allow(clippy::too_many_lines)]
pub(super) fn lower_to_jellyfish_barnacore(
    spec: &SparseEmbeddingKernelSpec,
    is_dragonfish: bool,
) -> DeepseaSparseCoreProgramEnvelope {
    use jf_bc::barna_core_fsm_instruction::Command;
    let is_backward = !matches!(spec.workload_kind, SparseWorkloadKind::GatherForward);
    let dir = if is_backward {
        jf_bc::TrainingDirection::Backward as i32
    } else {
        jf_bc::TrainingDirection::Forward as i32
    };
    let (opt_tag, _, _, _) =
        optimizer_hardware_microkernel_profile(&spec.optimizer_config.optimizer);
    let ch_count = i32::from(spec.active_subcores_or_channels.clamp(1, 4));
    let tile_lines = (spec.feature_dim.max(8) / 8).max(1);

    let fsm_instructions = vec![
        jf_bc::BarnaCoreFsmInstruction {
            opcode: Some(jf_bc::BarnaOpcode::BarnaOpSyncFlagCommand as i32),
            pc_tag: Some(0),
            step_marker: Some(1),
            command: Some(Command::SyncFlag(jf_bc::SyncFlagCommand {
                smem_address: Some(spec.spmem_base_offset.0),
                expected_sync: Some(spec.tc_sc_semaphores.tc_ready_flag.0),
                sync_mask: Some(0xFFFF),
                modify_flag: Some(false),
                ..jf_bc::SyncFlagCommand::default()
            })),
        },
        jf_bc::BarnaCoreFsmInstruction {
            opcode: Some(jf_bc::BarnaOpcode::BarnaOpProcessBarnacoreIdRequestCommand as i32),
            pc_tag: Some(1),
            step_marker: Some(2),
            command: Some(Command::ProcessBarnaCoreIdRequest(
                jf_bc::ProcessBarnaCoreIdRequestCommand {
                    smem_address: Some(spec.spmem_base_offset.0),
                    training_direction: Some(dir),
                    host_embedding_data_location: Some(spec.batch_samples),
                    weight_gradient_vmem_location_per_channel: Some(opt_tag),
                    ..jf_bc::ProcessBarnaCoreIdRequestCommand::default()
                },
            )),
        },
        jf_bc::BarnaCoreFsmInstruction {
            opcode: Some(jf_bc::BarnaOpcode::BarnaOpFetchUniqueIdsCommand as i32),
            pc_tag: Some(2),
            step_marker: Some(3),
            command: Some(Command::FetchUniqueIds(jf_bc::FetchUniqueIdsCommand {
                channel_id: Some(0),
                vmem_sw_cache_line_offset: Some(0),
                feature_length_multiple: Some(i32::try_from(tile_lines).unwrap_or(1)),
                broadcast: Some(ch_count > 1),
                broadcast_mask: Some((1_i32 << ch_count) - 1),
                ..jf_bc::FetchUniqueIdsCommand::default()
            })),
        },
        jf_bc::BarnaCoreFsmInstruction {
            opcode: Some(jf_bc::BarnaOpcode::BarnaOpIssueAddressHandlerCommand as i32),
            pc_tag: Some(3),
            step_marker: Some(4),
            command: Some(Command::IssueAddressHandler(
                jf_bc::IssueAddressHandlerCommand {
                    channel_id: Some(0),
                    program_counter_start_location: Some(0),
                    program_counter_end_location: Some(2),
                    flush_unique_ids: Some(is_backward),
                    broadcast: Some(ch_count > 1),
                    broadcast_mask: Some((1_i32 << ch_count) - 1),
                    ..jf_bc::IssueAddressHandlerCommand::default()
                },
            )),
        },
        jf_bc::BarnaCoreFsmInstruction {
            opcode: Some(jf_bc::BarnaOpcode::BarnaOpSparseReduceCommand as i32),
            pc_tag: Some(4),
            step_marker: Some(5),
            command: Some(Command::SparseReduce(jf_bc::SparseReduceCommand {
                training_direction: Some(dir),
                mode: Some(if matches!(spec.combiner, EmbeddingCombiner::Sum) {
                    jf_bc::ReductionMode::NoGain as i32
                } else {
                    jf_bc::ReductionMode::ApplyGain as i32
                }),
                tile_size_in_lines: Some(tile_lines),
                no_reduce: Some(matches!(
                    spec.workload_kind,
                    SparseWorkloadKind::ScatterUpdate
                )),
                ..jf_bc::SparseReduceCommand::default()
            })),
        },
        jf_bc::BarnaCoreFsmInstruction {
            opcode: Some(jf_bc::BarnaOpcode::BarnaOpDmaRequestCommand as i32),
            pc_tag: Some(5),
            step_marker: Some(6),
            command: Some(Command::DmaRequest(jf_bc::DmaRequestCommand {
                source_address: Some(u64::from(spec.spmem_base_offset.0)),
                sink_address: Some(spec.vocabulary_rows * u64::from(spec.feature_dim) * 4),
                transfer_size_in_lines: Some(tile_lines),
                destination_update: Some(true),
                ..jf_bc::DmaRequestCommand::default()
            })),
        },
        jf_bc::BarnaCoreFsmInstruction {
            opcode: Some(jf_bc::BarnaOpcode::BarnaOpFlushIdsCommand as i32),
            pc_tag: Some(6),
            step_marker: Some(7),
            command: Some(Command::FlushIds(jf_bc::FlushIdsCommand {
                channel_id: Some(0),
                sync_after_commit: Some(true),
                ..jf_bc::FlushIdsCommand::default()
            })),
        },
        jf_bc::BarnaCoreFsmInstruction {
            opcode: Some(jf_bc::BarnaOpcode::BarnaOpSyncFlagCommand as i32),
            pc_tag: Some(7),
            step_marker: Some(8),
            command: Some(Command::SyncFlag(jf_bc::SyncFlagCommand {
                smem_address: Some(spec.spmem_base_offset.0),
                expected_sync: Some(spec.tc_sc_semaphores.sc_done_flag.0),
                modify_flag: Some(true),
                or_mask: Some(1),
                ..jf_bc::SyncFlagCommand::default()
            })),
        },
    ];

    let mut address_handlers = Vec::with_capacity(usize::try_from(ch_count).unwrap_or(1));
    for ch in 0..u32::try_from(ch_count).unwrap_or(1) {
        let bundles = vec![
            JellyfishBarnaCoreBundleProto {
                common: Some(jf_bc::barna_core_address_handler_bundle::Common {
                    compared_feature_id: Some(ch),
                    imm_0: Some(opt_tag),
                    imm_1: Some(spec.feature_dim),
                    ..jf_bc::barna_core_address_handler_bundle::Common::default()
                }),
                scalar: Some(jf_bc::BarnaCoreAddressHandlerScalarSlot {
                    r#loop: Some(jf_bc::barna_core_address_handler_scalar_slot::Loop {
                        loop_size_minus_one: Some(tile_lines.saturating_sub(1)),
                    }),
                    ..jf_bc::BarnaCoreAddressHandlerScalarSlot::default()
                }),
                vector: Some(jf_bc::BarnaCoreAddressHandlerVectorSlot {
                    load: Some(jf_bc::barna_core_address_handler_vector_slot::Load {
                        feature_length_multiplier: Some(1),
                        use_loop_index: Some(true),
                        ..jf_bc::barna_core_address_handler_vector_slot::Load::default()
                    }),
                    ..jf_bc::BarnaCoreAddressHandlerVectorSlot::default()
                }),
            },
            JellyfishBarnaCoreBundleProto {
                common: Some(jf_bc::barna_core_address_handler_bundle::Common {
                    compared_feature_id: Some(ch),
                    imm_0: Some(u32::from(is_dragonfish)),
                    imm_1: Some(spec.tc_sc_semaphores.sc_done_flag.0),
                    ..jf_bc::barna_core_address_handler_bundle::Common::default()
                }),
                scalar: Some(jf_bc::BarnaCoreAddressHandlerScalarSlot {
                    prog_end: Some(true),
                    ..jf_bc::BarnaCoreAddressHandlerScalarSlot::default()
                }),
                vector: Some(jf_bc::BarnaCoreAddressHandlerVectorSlot {
                    store: Some(jf_bc::barna_core_address_handler_vector_slot::Store {
                        feature_length_multiplier: Some(1),
                        use_loop_index: Some(true),
                        push_to_concat_register: Some(!is_backward),
                        ..jf_bc::barna_core_address_handler_vector_slot::Store::default()
                    }),
                    ..jf_bc::BarnaCoreAddressHandlerVectorSlot::default()
                }),
            },
        ];
        address_handlers.push(JellyfishBarnaCoreProgramProto { bundles });
    }

    DeepseaSparseCoreProgramEnvelope::JellyfishBarnaCore {
        is_dragonfish,
        sequencer_fsm: JellyfishBarnaCoreFsmProgramProto { fsm_instructions },
        address_handlers,
    }
}

/// Lowers `spec` into `Pufferfish` (`v4` / `v4lite`) `BarnaCoreSequencerProgram` + `BarnaCoreChannelProgram`s.
///
/// # Arguments
///
/// * `spec` - Source [`SparseEmbeddingKernelSpec`].
#[allow(clippy::too_many_lines)]
pub(super) fn lower_to_pufferfish_barnacore(
    spec: &SparseEmbeddingKernelSpec,
) -> DeepseaSparseCoreProgramEnvelope {
    use pfc_bc::barna_core_sequencer_scalar0 as bcs0;
    let (opt_tag, _, _, _) =
        optimizer_hardware_microkernel_profile(&spec.optimizer_config.optimizer);
    let seq_bundles = vec![
        PufferfishBarnaCoreSequencerBundleProto {
            scalar_0: Some(pfc_bc::BarnaCoreSequencerScalar0 {
                inst: Some(bcs0::Inst::SyncGreaterOrEqualTo(
                    bcs0::SyncGreaterOrEqualTo {
                        sync_flag: Some(spec.tc_sc_semaphores.tc_ready_flag.0),
                        imm0: Some(1),
                        ..bcs0::SyncGreaterOrEqualTo::default()
                    },
                )),
                latency: Some(1),
                ..pfc_bc::BarnaCoreSequencerScalar0::default()
            }),
            scalar_1: None,
        },
        PufferfishBarnaCoreSequencerBundleProto {
            scalar_0: Some(pfc_bc::BarnaCoreSequencerScalar0 {
                inst: Some(bcs0::Inst::ScalarSetTagRegister(
                    bcs0::ScalarSetTagRegister {
                        imm0: Some(opt_tag),
                        imm1: Some(spec.batch_samples),
                        imm2: Some(spec.feature_dim),
                        ..bcs0::ScalarSetTagRegister::default()
                    },
                )),
                latency: Some(1),
                ..pfc_bc::BarnaCoreSequencerScalar0::default()
            }),
            scalar_1: None,
        },
        PufferfishBarnaCoreSequencerBundleProto {
            scalar_0: Some(pfc_bc::BarnaCoreSequencerScalar0 {
                inst: Some(bcs0::Inst::SyncDone(bcs0::SyncDone {
                    sync_flag: Some(spec.tc_sc_semaphores.sc_done_flag.0),
                })),
                latency: Some(1),
                ..pfc_bc::BarnaCoreSequencerScalar0::default()
            }),
            scalar_1: None,
        },
        PufferfishBarnaCoreSequencerBundleProto {
            scalar_0: Some(pfc_bc::BarnaCoreSequencerScalar0 {
                inst: Some(bcs0::Inst::ScalarHalt(bcs0::ScalarHalt {})),
                latency: Some(1),
                ..pfc_bc::BarnaCoreSequencerScalar0::default()
            }),
            scalar_1: None,
        },
    ];

    let ch_count = usize::from(spec.active_subcores_or_channels.clamp(1, 4));
    let mut channels = Vec::with_capacity(ch_count);
    for ch_idx in 0..ch_count {
        let ch_u32 = u32::try_from(ch_idx).unwrap_or(0);
        let alu_inst = if matches!(spec.workload_kind, SparseWorkloadKind::GatherForward) {
            pfc_bc::barna_core_channel_vector_alu0::Inst::VectorIntAdd(
                pfc_bc::barna_core_channel_vector_alu0::VectorIntAdd {
                    vx: Some(0),
                    dest: Some(1),
                    imm0: Some(ch_u32),
                    imm1: Some(opt_tag),
                    ..pfc_bc::barna_core_channel_vector_alu0::VectorIntAdd::default()
                },
            )
        } else {
            pfc_bc::barna_core_channel_vector_alu0::Inst::VectorFloatMul(
                pfc_bc::barna_core_channel_vector_alu0::VectorFloatMul {
                    vx: Some(0),
                    dest: Some(2),
                    imm0: Some(opt_tag),
                    imm1: Some(spec.learning_rate_bits()),
                    ..pfc_bc::barna_core_channel_vector_alu0::VectorFloatMul::default()
                },
            )
        };
        channels.push(PufferfishBarnaCoreChannelProgramProto {
            bundles: vec![PufferfishBarnaCoreChannelBundleProto {
                vector_load: Some(pfc_bc::BarnaCoreChannelVectorLoad::default()),
                vector_alu_0: Some(pfc_bc::BarnaCoreChannelVectorAlu0 {
                    inst: Some(alu_inst),
                    latency: Some(2),
                    ..pfc_bc::BarnaCoreChannelVectorAlu0::default()
                }),
                vector_store: Some(pfc_bc::BarnaCoreChannelVectorStore::default()),
                ..PufferfishBarnaCoreChannelBundleProto::default()
            }],
        });
    }

    DeepseaSparseCoreProgramEnvelope::PufferfishBarnaCore {
        sequencer: PufferfishBarnaCoreSequencerProgramProto {
            bundles: seq_bundles,
        },
        channels,
    }
}

impl SparseEmbeddingKernelSpec {
    /// Returns the IEEE-754 `u32` bit pattern of `self.optimizer_config.learning_rate`.
    pub(super) const fn learning_rate_bits(&self) -> u32 {
        self.optimizer_config.learning_rate.to_bits()
    }

    /// Returns `true` when gradient or weight clipping bounds are configured.
    pub(super) const fn has_clipping(&self) -> bool {
        self.optimizer_config.gradient_clip.is_some() || self.optimizer_config.weight_clip.is_some()
    }
}

/// `Viperfish` (`v5`), `Ghostlite` (`v6e`), and `Ironwood` (`v7x`) `SCS`/`TAC`/`TEC` emitters.
///
mod vfc_glc_gfc_emitters;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::vfc_glc_gfc_emitters::*;
/// Stage-2 32-byte `SCS`/`BarnaCore` and 64-byte `TAC`/`TEC` machine-word codecs.
///
mod code_segment_codecs;
pub use self::code_segment_codecs::*;
/// `TpuCoreProgramProto` packager and physical `SC0..SC3` GCSR sequencer launcher.
///
mod physical_subcore_launcher;
pub use self::physical_subcore_launcher::*;

/// Unit tests for 19-optimizer `SparseCore`/`BarnaCore` lowering and physical subcore launch.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
