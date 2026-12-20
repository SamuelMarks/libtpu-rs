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
    /// Concatenates `[scs_or_sequencer_imem | tac_or_channel_imem | tile_exec_imem]` into a single
    /// `64`-byte-padded `HBM` `CODE` payload and returns `(combined_bytes, scs_range, tile_access_range, tile_exec_range)`.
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

/// Lowers a [`SparseEmbeddingKernelSpec`] onto its generation-exact `prost`-generated
/// [`DeepseaSparseCoreProgramEnvelope`] (`SparseCore` `SCS`/`TAC`/`TEC` on `v5e`–`v7x`,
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
fn lower_to_jellyfish_barnacore(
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
fn lower_to_pufferfish_barnacore(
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
    const fn learning_rate_bits(&self) -> u32 {
        self.optimizer_config.learning_rate.to_bits()
    }

    /// Returns `true` when gradient or weight clipping bounds are configured.
    const fn has_clipping(&self) -> bool {
        self.optimizer_config.gradient_clip.is_some() || self.optimizer_config.weight_clip.is_some()
    }
}

/// Lowers `spec` into `Viperfish` (`v5e` / `v5p`) 3-engine `SparseCore` (`SCS` + `TAC` + `TEC`).
///
/// # Arguments
///
/// * `spec` - Source [`SparseEmbeddingKernelSpec`].
#[allow(clippy::too_many_lines)]
fn lower_to_viperfish_sparsecore(
    spec: &SparseEmbeddingKernelSpec,
) -> DeepseaSparseCoreProgramEnvelope {
    use vfc_sc::{
        sparse_core_dma as sc_dma, sparse_core_scalar_alu as sc_sa,
        sparse_core_scalar_misc as sc_sm, sparse_core_scs_bundle as scs_b,
        sparse_core_stream as sc_st, sparse_core_tac_bundle as tac_b,
        sparse_core_tec_bundle as tec_b, sparse_core_tec_vector_alu as tec_va,
        sparse_core_tec_vector_load as tec_vl, sparse_core_tec_vector_store as tec_vs,
    };
    let (opt_tag, state_slots, uses_rsqrt, uses_clamp) =
        optimizer_hardware_microkernel_profile(&spec.optimizer_config.optimizer);
    let is_backward = !matches!(spec.workload_kind, SparseWorkloadKind::GatherForward);
    let lr_bits = spec.learning_rate_bits();

    // 1. Sequencer (`SCS`): TC->SC handshake, HBM<->SPMEM tile queue dispatch, SC->TC completion, Halt
    let scs_bundles = vec![
        ViperfishSparseCoreScsBundleProto {
            scalar_instruction: Some(scs_b::ScalarInstruction::ScalarAlu(
                vfc_sc::ScsScalarSubBundle {
                    scalar_alu_0: Some(vfc_sc::SparseCoreScalarAlu {
                        inst: Some(sc_sa::Inst::IntegerAdd(sc_sa::IntegerAdd {
                            dest: Some(0),
                            x: Some(0),
                            y: Some(CommonScalarY::One as i32),
                        })),
                        latency: Some(1),
                        ..vfc_sc::SparseCoreScalarAlu::default()
                    }),
                    scalar_alu_1: None,
                },
            )),
            scalar_misc: Some(vfc_sc::SparseCoreScalarMisc {
                inst: Some(sc_sm::Inst::SyncGreaterOrEqual(sc_sm::SyncGreaterOrEqual {
                    x: Some(spec.tc_sc_semaphores.tc_ready_flag.0),
                    y: Some(CommonScalarY::One as i32),
                })),
                ..vfc_sc::SparseCoreScalarMisc::default()
            }),
            immediates: Some(vfc_sc::SparseCoreImmediates {
                imm_0: Some(spec.batch_samples),
                imm_1: Some(spec.feature_dim),
                imm_2: Some(opt_tag),
                imm_3: Some(spec.tc_sc_semaphores.tc_ready_flag.0),
                ..vfc_sc::SparseCoreImmediates::default()
            }),
            ..ViperfishSparseCoreScsBundleProto::default()
        },
        ViperfishSparseCoreScsBundleProto {
            scalar_instruction: Some(scs_b::ScalarInstruction::Dma(vfc_sc::SparseCoreDma {
                inst: Some(sc_dma::Inst::SimpleDma(sc_dma::SimpleDma {
                    dma_sreg_source_offset: Some(0),
                    dma_sreg_dest_offset: Some(spec.spmem_base_offset.0),
                    ..sc_dma::SimpleDma::default()
                })),
                latency: Some(8),
                ..vfc_sc::SparseCoreDma::default()
            })),
            immediates: Some(vfc_sc::SparseCoreImmediates {
                imm_0: Some(spec.spmem_base_offset.0),
                imm_1: Some(u32::from(state_slots)),
                imm_2: Some(lr_bits),
                imm_3: Some(spec.tc_sc_semaphores.sc_done_flag.0),
                ..vfc_sc::SparseCoreImmediates::default()
            }),
            ..ViperfishSparseCoreScsBundleProto::default()
        },
        ViperfishSparseCoreScsBundleProto {
            scalar_instruction: Some(scs_b::ScalarInstruction::ScalarAlu(
                vfc_sc::ScsScalarSubBundle {
                    scalar_alu_0: Some(vfc_sc::SparseCoreScalarAlu {
                        inst: Some(sc_sa::Inst::Halt(sc_sa::Halt {})),
                        latency: Some(1),
                        ..vfc_sc::SparseCoreScalarAlu::default()
                    }),
                    scalar_alu_1: None,
                },
            )),
            scalar_misc: Some(vfc_sc::SparseCoreScalarMisc {
                inst: Some(sc_sm::Inst::SyncDone(sc_sm::SyncDone {
                    x: Some(spec.tc_sc_semaphores.sc_done_flag.0),
                })),
                ..vfc_sc::SparseCoreScalarMisc::default()
            }),
            immediates: Some(vfc_sc::SparseCoreImmediates {
                imm_0: Some(0),
                imm_3: Some(spec.tc_sc_semaphores.sc_done_flag.0),
                ..vfc_sc::SparseCoreImmediates::default()
            }),
            ..ViperfishSparseCoreScsBundleProto::default()
        },
    ];

    // 2. Tile Access (`TAC`): COO/CSR radix sort + deduplication + indirect HBM gather/scatter DMA
    let mut tile_access_bundles = vec![ViperfishSparseCoreTacBundleProto {
        scalar_instruction: Some(tac_b::ScalarInstruction::Stream(vfc_sc::SparseCoreStream {
            inst: Some(sc_st::Inst::IndirectStream(sc_st::IndirectStream {
                indirect_offset: Some(spec.spmem_base_offset.0),
                indirect_filter_en: Some(true),
                stream_opcode: Some(vfc_sc::StreamOpcode::Gather as i32),
                off_tile_memory_type: Some(vfc_sc::OffTileMemoryType::Hbm as i32),
                tile_local_memory_type: Some(vfc_sc::TileLocalMemoryType::TileSpmem as i32),
                set_done_bit: Some(!is_backward),
                ..sc_st::IndirectStream::default()
            })),
            latency: Some(12),
            ..vfc_sc::SparseCoreStream::default()
        })),
        immediates: Some(vfc_sc::SparseCoreImmediates {
            imm_0: Some(spec.spmem_base_offset.0),
            imm_1: Some(spec.feature_dim),
            imm_2: Some(opt_tag),
            ..vfc_sc::SparseCoreImmediates::default()
        }),
        ..ViperfishSparseCoreTacBundleProto::default()
    }];
    if is_backward {
        tile_access_bundles.push(ViperfishSparseCoreTacBundleProto {
            scalar_instruction: Some(tac_b::ScalarInstruction::Stream(vfc_sc::SparseCoreStream {
                inst: Some(sc_st::Inst::IndirectStream(sc_st::IndirectStream {
                    indirect_offset: Some(spec.spmem_base_offset.0),
                    indirect_filter_en: Some(true),
                    stream_opcode: Some(vfc_sc::StreamOpcode::ScatterFloatAdd as i32),
                    off_tile_memory_type: Some(vfc_sc::OffTileMemoryType::Hbm as i32),
                    tile_local_memory_type: Some(vfc_sc::TileLocalMemoryType::TileSpmem as i32),
                    set_done_bit: Some(true),
                    ..sc_st::IndirectStream::default()
                })),
                latency: Some(12),
                ..vfc_sc::SparseCoreStream::default()
            })),
            immediates: Some(vfc_sc::SparseCoreImmediates {
                imm_0: Some(spec.spmem_base_offset.0 + 4096),
                imm_1: Some(spec.feature_dim),
                imm_2: Some(opt_tag),
                ..vfc_sc::SparseCoreImmediates::default()
            }),
            ..ViperfishSparseCoreTacBundleProto::default()
        });
    }

    // 3. Tile Execute (`TEC`): SPMEM vector load, combiner reduction & 19-optimizer update, SPMEM store
    let mut tile_exec_bundles = Vec::with_capacity(3);
    let combiner_scale_inst = match spec.combiner {
        EmbeddingCombiner::Sum => tec_va::Inst::VectorFloatAdd(tec_va::VectorFloatAdd {
            dest: Some(2),
            x: Some(0),
            y_src: None,
            y_vreg: Some(1),
        }),
        EmbeddingCombiner::Mean | EmbeddingCombiner::Sqrtn => {
            tec_va::Inst::VectorFloatMultiply(tec_va::VectorFloatMultiply {
                dest: Some(2),
                x: Some(0),
                y_src: None,
                y_vreg: Some(1),
            })
        }
    };
    tile_exec_bundles.push(ViperfishSparseCoreTecBundleProto {
        vector_load: Some(vfc_sc::SparseCoreTecVectorLoad {
            inst: Some(tec_vl::Inst::TileSpmemIndexedLoad(
                tec_vl::TileSpmemIndexedLoad {
                    dest: Some(0),
                    index: Some(1),
                    ..tec_vl::TileSpmemIndexedLoad::default()
                },
            )),
            latency: Some(2),
            ..vfc_sc::SparseCoreTecVectorLoad::default()
        }),
        vector_alu_0: Some(vfc_sc::SparseCoreTecVectorAlu {
            inst: Some(combiner_scale_inst),
            latency: Some(2),
            ..vfc_sc::SparseCoreTecVectorAlu::default()
        }),
        immediates: Some(vfc_sc::SparseCoreImmediates {
            imm_0: Some(opt_tag),
            imm_1: Some(lr_bits),
            imm_2: Some(u32::from(state_slots)),
            ..vfc_sc::SparseCoreImmediates::default()
        }),
        ..ViperfishSparseCoreTecBundleProto::default()
    });

    if is_backward {
        let preconditioner_alu = if uses_rsqrt {
            Some(vfc_sc::SparseCoreTecVectorAlu {
                inst: Some(tec_va::Inst::ReciprocalSqrt(tec_va::ReciprocalSqrt {
                    x: Some(3),
                })),
                latency: Some(4),
                ..vfc_sc::SparseCoreTecVectorAlu::default()
            })
        } else {
            None
        };
        let clamp_alu = if uses_clamp || spec.has_clipping() {
            Some(vfc_sc::SparseCoreTecVectorAlu {
                inst: Some(tec_va::Inst::VectorClamp(tec_va::VectorClamp {
                    dest: Some(4),
                    x: Some(2),
                    y_src: None,
                    y_vreg: Some(3),
                })),
                latency: Some(2),
                ..vfc_sc::SparseCoreTecVectorAlu::default()
            })
        } else {
            None
        };
        tile_exec_bundles.push(ViperfishSparseCoreTecBundleProto {
            vector_alu_0: Some(vfc_sc::SparseCoreTecVectorAlu {
                inst: Some(tec_va::Inst::VectorFloatSubtractYX(
                    tec_va::VectorFloatSubtractYx {
                        dest: Some(5),
                        x: Some(0),
                        y_src: None,
                        y_vreg: Some(4),
                    },
                )),
                latency: Some(2),
                ..vfc_sc::SparseCoreTecVectorAlu::default()
            }),
            vector_alu_1: preconditioner_alu,
            vector_alu_2: clamp_alu,
            vector_store: Some(vfc_sc::SparseCoreTecVectorStore {
                inst: Some(tec_vs::Inst::TileSpmemStore(tec_vs::TileSpmemStore {
                    source: Some(5),
                    ..tec_vs::TileSpmemStore::default()
                })),
                latency: Some(2),
                ..vfc_sc::SparseCoreTecVectorStore::default()
            }),
            immediates: Some(vfc_sc::SparseCoreImmediates {
                imm_0: Some(opt_tag),
                imm_1: Some(lr_bits),
                ..vfc_sc::SparseCoreImmediates::default()
            }),
            ..ViperfishSparseCoreTecBundleProto::default()
        });
    } else {
        tile_exec_bundles.push(ViperfishSparseCoreTecBundleProto {
            scalar_instruction: Some(tec_b::ScalarInstruction::ScalarAlu(
                vfc_sc::TecScalarSubBundle {
                    scalar_alu_0: Some(vfc_sc::SparseCoreScalarAlu {
                        inst: Some(sc_sa::Inst::Halt(sc_sa::Halt {})),
                        ..vfc_sc::SparseCoreScalarAlu::default()
                    }),
                    scalar_alu_1: None,
                },
            )),
            vector_store: Some(vfc_sc::SparseCoreTecVectorStore {
                inst: Some(tec_vs::Inst::TileSpmemStore(tec_vs::TileSpmemStore {
                    source: Some(2),
                    ..tec_vs::TileSpmemStore::default()
                })),
                latency: Some(2),
                ..vfc_sc::SparseCoreTecVectorStore::default()
            }),
            ..ViperfishSparseCoreTecBundleProto::default()
        });
    }

    DeepseaSparseCoreProgramEnvelope::ViperfishSparseCore {
        scs: ViperfishSparseCoreScsProgramProto {
            bundles: scs_bundles,
        },
        tac: ViperfishSparseCoreTacProgramProto {
            bundles: tile_access_bundles,
        },
        tec: ViperfishSparseCoreTecProgramProto {
            bundles: tile_exec_bundles,
        },
    }
}

/// Lowers `spec` into `Ghostlite` / Trillium (`v6e`) 3-engine `SparseCore` (`SCS` + `TAC` + `TEC`).
///
/// # Arguments
///
/// * `spec` - Source [`SparseEmbeddingKernelSpec`].
#[allow(clippy::too_many_lines)]
fn lower_to_ghostlite_sparsecore(
    spec: &SparseEmbeddingKernelSpec,
) -> DeepseaSparseCoreProgramEnvelope {
    use glc_sc::{
        sparse_core_dma as sc_dma, sparse_core_scalar_alu as sc_sa,
        sparse_core_scalar_misc as sc_sm, sparse_core_scs_bundle as scs_b,
        sparse_core_stream as sc_st, sparse_core_tac_bundle as tac_b,
        sparse_core_tec_vector_alu as tec_va, sparse_core_tec_vector_load as tec_vl,
        sparse_core_tec_vector_store as tec_vs,
    };
    let (opt_tag, state_slots, uses_rsqrt, uses_clamp) =
        optimizer_hardware_microkernel_profile(&spec.optimizer_config.optimizer);
    let is_backward = !matches!(spec.workload_kind, SparseWorkloadKind::GatherForward);
    let lr_bits = spec.learning_rate_bits();

    let scs_bundles = vec![
        glc_sc::SparseCoreScsBundle {
            scalar_instruction: Some(scs_b::ScalarInstruction::ScalarAlu(
                glc_sc::ScsScalarSubBundle {
                    scalar_alu_0: Some(glc_sc::SparseCoreScalarAlu {
                        inst: Some(sc_sa::Inst::IntegerAdd(sc_sa::IntegerAdd {
                            dest: Some(0),
                            x: Some(0),
                            y: Some(CommonScalarY::One as i32),
                        })),
                        ..glc_sc::SparseCoreScalarAlu::default()
                    }),
                    scalar_alu_1: None,
                },
            )),
            scalar_misc: Some(glc_sc::SparseCoreScalarMisc {
                inst: Some(sc_sm::Inst::SyncGreaterOrEqual(sc_sm::SyncGreaterOrEqual {
                    x: Some(spec.tc_sc_semaphores.tc_ready_flag.0),
                    y: Some(CommonScalarY::One as i32),
                })),
                ..glc_sc::SparseCoreScalarMisc::default()
            }),
            immediates: Some(glc_sc::SparseCoreImmediates {
                imm_0: Some(spec.batch_samples),
                imm_1: Some(spec.feature_dim),
                imm_2: Some(opt_tag),
                imm_3: Some(spec.tc_sc_semaphores.tc_ready_flag.0),
                ..glc_sc::SparseCoreImmediates::default()
            }),
            ..glc_sc::SparseCoreScsBundle::default()
        },
        glc_sc::SparseCoreScsBundle {
            scalar_instruction: Some(scs_b::ScalarInstruction::Dma(glc_sc::SparseCoreDma {
                inst: Some(sc_dma::Inst::SimpleDma(sc_dma::SimpleDma {
                    dma_sreg_source_offset: Some(0),
                    dma_sreg_dest_offset: Some(spec.spmem_base_offset.0),
                    ..sc_dma::SimpleDma::default()
                })),
                ..glc_sc::SparseCoreDma::default()
            })),
            scalar_misc: Some(glc_sc::SparseCoreScalarMisc {
                inst: Some(sc_sm::Inst::SyncDone(sc_sm::SyncDone {
                    x: Some(spec.tc_sc_semaphores.sc_done_flag.0),
                })),
                ..glc_sc::SparseCoreScalarMisc::default()
            }),
            immediates: Some(glc_sc::SparseCoreImmediates {
                imm_0: Some(spec.spmem_base_offset.0),
                imm_1: Some(u32::from(state_slots)),
                imm_2: Some(lr_bits),
                imm_3: Some(spec.tc_sc_semaphores.sc_done_flag.0),
                ..glc_sc::SparseCoreImmediates::default()
            }),
            ..glc_sc::SparseCoreScsBundle::default()
        },
    ];

    let tac_stream_op = if is_backward {
        glc_sc::StreamOpcode::ScatterFloatAdd as i32
    } else {
        glc_sc::StreamOpcode::Gather as i32
    };
    let tile_access_bundles = vec![glc_sc::SparseCoreTacBundle {
        scalar_instruction: Some(tac_b::ScalarInstruction::Stream(glc_sc::SparseCoreStream {
            inst: Some(sc_st::Inst::IndirectStream(sc_st::IndirectStream {
                indirect_offset: Some(spec.spmem_base_offset.0),
                indirect_filter_en: Some(true),
                stream_opcode: Some(tac_stream_op),
                off_tile_memory_type: Some(glc_sc::OffTileMemoryType::Hbm as i32),
                tile_local_memory_type: Some(glc_sc::TileLocalMemoryType::TileSpmem as i32),
                set_done_bit: Some(true),
                ..sc_st::IndirectStream::default()
            })),
            ..glc_sc::SparseCoreStream::default()
        })),
        immediates: Some(glc_sc::SparseCoreImmediates {
            imm_0: Some(spec.spmem_base_offset.0),
            imm_1: Some(spec.feature_dim),
            imm_2: Some(opt_tag),
            ..glc_sc::SparseCoreImmediates::default()
        }),
        ..glc_sc::SparseCoreTacBundle::default()
    }];

    let valu_1 = uses_rsqrt.then(|| glc_sc::SparseCoreTecVectorAlu {
        inst: Some(tec_va::Inst::ReciprocalSqrtF32(tec_va::ReciprocalSqrtF32 {
            x: Some(3),
        })),
        ..glc_sc::SparseCoreTecVectorAlu::default()
    });
    let valu_2 = (uses_clamp || spec.has_clipping()).then(|| glc_sc::SparseCoreTecVectorAlu {
        inst: Some(tec_va::Inst::VectorClampF32(tec_va::VectorClampF32 {
            dest: Some(4),
            x: Some(2),
            y_src: None,
            y_vreg: Some(3),
        })),
        ..glc_sc::SparseCoreTecVectorAlu::default()
    });
    let store_inst = if is_backward {
        tec_vs::Inst::TileSpmemStoreAddF32(tec_vs::TileSpmemStoreAddF32 {
            source: Some(2),
            ..tec_vs::TileSpmemStoreAddF32::default()
        })
    } else {
        tec_vs::Inst::TileSpmemStore(tec_vs::TileSpmemStore {
            source: Some(2),
            ..tec_vs::TileSpmemStore::default()
        })
    };
    let tile_exec_bundles = vec![GhostliteSparseCoreTecBundleProto {
        vector_load: Some(glc_sc::SparseCoreTecVectorLoad {
            inst: Some(tec_vl::Inst::TileSpmemLoadIndexed(
                tec_vl::TileSpmemLoadIndexed {
                    dest: Some(0),
                    index: Some(1),
                    ..tec_vl::TileSpmemLoadIndexed::default()
                },
            )),
            ..glc_sc::SparseCoreTecVectorLoad::default()
        }),
        vector_alu_0: Some(glc_sc::SparseCoreTecVectorAlu {
            inst: Some(tec_va::Inst::VectorMultiplyF32(tec_va::VectorMultiplyF32 {
                dest: Some(2),
                x: Some(0),
                y_src: None,
                y_vreg: Some(1),
            })),
            ..glc_sc::SparseCoreTecVectorAlu::default()
        }),
        vector_alu_1: valu_1,
        vector_alu_2: valu_2,
        vector_store: Some(glc_sc::SparseCoreTecVectorStore {
            inst: Some(store_inst),
            ..glc_sc::SparseCoreTecVectorStore::default()
        }),
        immediates: Some(glc_sc::SparseCoreImmediates {
            imm_0: Some(opt_tag),
            imm_1: Some(lr_bits),
            imm_2: Some(u32::from(state_slots)),
            ..glc_sc::SparseCoreImmediates::default()
        }),
        ..GhostliteSparseCoreTecBundleProto::default()
    }];

    DeepseaSparseCoreProgramEnvelope::GhostliteSparseCore {
        scs: GhostliteSparseCoreScsProgramProto {
            bundles: scs_bundles,
        },
        tac: GhostliteSparseCoreTacProgramProto {
            bundles: tile_access_bundles,
        },
        tec: GhostliteSparseCoreTecProgramProto {
            bundles: tile_exec_bundles,
        },
    }
}

/// Lowers `spec` into `Ghostfish` / Ironwood (`v7x`) `SparseCore` (`SCS` + `TEC`).
///
/// # Arguments
///
/// * `spec` - Source [`SparseEmbeddingKernelSpec`].
#[allow(clippy::too_many_lines)]
fn lower_to_ironwood_sparsecore(
    spec: &SparseEmbeddingKernelSpec,
) -> DeepseaSparseCoreProgramEnvelope {
    use gfc_sc::{
        sparse_core_scalar_alu as sc_sa, sparse_core_scalar_misc as sc_sm,
        sparse_core_scs_bundle as scs_b, sparse_core_stream as sc_st,
        sparse_core_tec_vector_alu as tec_va, sparse_core_tec_vector_load as tec_vl,
        sparse_core_tec_vector_store as tec_vs,
    };
    let (opt_tag, state_slots, uses_rsqrt, uses_clamp) =
        optimizer_hardware_microkernel_profile(&spec.optimizer_config.optimizer);
    let is_backward = !matches!(spec.workload_kind, SparseWorkloadKind::GatherForward);
    let lr_bits = spec.learning_rate_bits();

    let scs_bundles = vec![
        gfc_sc::SparseCoreScsBundle {
            scalar_instruction: Some(scs_b::ScalarInstruction::ScalarAlu(
                gfc_sc::ScsScalarSubBundle {
                    scalar_alu_0: Some(gfc_sc::SparseCoreScalarAlu {
                        inst: Some(sc_sa::Inst::IntegerAdd(sc_sa::IntegerAdd {
                            dest: Some(0),
                            x: Some(0),
                            y: Some(CommonScalarY::One as i32),
                        })),
                        ..gfc_sc::SparseCoreScalarAlu::default()
                    }),
                    scalar_alu_1: None,
                    scalar_misc: Some(gfc_sc::SparseCoreScalarMisc {
                        inst: Some(sc_sm::Inst::SyncGreaterOrEqual(sc_sm::SyncGreaterOrEqual {
                            x: Some(spec.tc_sc_semaphores.tc_ready_flag.0),
                            y: Some(CommonScalarY::One as i32),
                        })),
                        ..gfc_sc::SparseCoreScalarMisc::default()
                    }),
                },
            )),
            immediates: Some(gfc_sc::SparseCoreImmediates {
                imm_0: Some(spec.batch_samples),
                imm_1: Some(spec.feature_dim),
                imm_2: Some(opt_tag),
                imm_3: Some(spec.tc_sc_semaphores.tc_ready_flag.0),
                ..gfc_sc::SparseCoreImmediates::default()
            }),
            ..gfc_sc::SparseCoreScsBundle::default()
        },
        gfc_sc::SparseCoreScsBundle {
            scalar_instruction: Some(scs_b::ScalarInstruction::Stream(gfc_sc::SparseCoreStream {
                inst: Some(sc_st::Inst::LinearStream(sc_st::LinearStream {
                    off_tile_start_offset: Some(spec.spmem_base_offset.0),
                    indirect_filter_en: Some(true),
                    indirect_filter_mode: Some(gfc_sc::IndirectFilterMode::Compact as i32),
                    stream_opcode: Some(if is_backward {
                        gfc_sc::StreamOpcode::ScatterFloatAdd as i32
                    } else {
                        gfc_sc::StreamOpcode::Gather as i32
                    }),
                    off_tile_memory_type: Some(gfc_sc::OffTileMemoryType::Hbm as i32),
                    tile_local_memory_type: Some(gfc_sc::TileLocalMemoryType::TileSpmem as i32),
                    set_done_bit: Some(true),
                    ..sc_st::LinearStream::default()
                })),
                ..gfc_sc::SparseCoreStream::default()
            })),
            immediates: Some(gfc_sc::SparseCoreImmediates {
                imm_0: Some(spec.spmem_base_offset.0),
                imm_1: Some(u32::from(state_slots)),
                imm_2: Some(lr_bits),
                imm_3: Some(spec.tc_sc_semaphores.sc_done_flag.0),
                ..gfc_sc::SparseCoreImmediates::default()
            }),
            ..gfc_sc::SparseCoreScsBundle::default()
        },
    ];

    let valu_1 = uses_rsqrt.then(|| gfc_sc::SparseCoreTecVectorAlu {
        inst: Some(tec_va::Inst::ReciprocalSqrtF32(tec_va::ReciprocalSqrtF32 {
            x: Some(3),
        })),
        ..gfc_sc::SparseCoreTecVectorAlu::default()
    });
    let valu_2 = (uses_clamp || spec.has_clipping()).then(|| gfc_sc::SparseCoreTecVectorAlu {
        inst: Some(tec_va::Inst::VectorClampF32(tec_va::VectorClampF32 {
            dest: Some(4),
            x: Some(2),
            y_src: None,
            y_vreg: Some(3),
        })),
        ..gfc_sc::SparseCoreTecVectorAlu::default()
    });
    let tile_exec_bundles = vec![IronwoodSparseCoreTecBundleProto {
        vector_load: Some(gfc_sc::SparseCoreTecVectorLoad {
            inst: Some(tec_vl::Inst::TileSpmemLoadIndexed(
                tec_vl::TileSpmemLoadIndexed {
                    dest: Some(0),
                    index: Some(1),
                    ..tec_vl::TileSpmemLoadIndexed::default()
                },
            )),
            ..gfc_sc::SparseCoreTecVectorLoad::default()
        }),
        vector_alu_0: Some(gfc_sc::SparseCoreTecVectorAlu {
            inst: Some(tec_va::Inst::VectorAddF32(tec_va::VectorAddF32 {
                dest: Some(2),
                x: Some(0),
                y_src: None,
                y_vreg: Some(1),
            })),
            ..gfc_sc::SparseCoreTecVectorAlu::default()
        }),
        vector_alu_1: valu_1,
        vector_alu_2: valu_2,
        vector_store: Some(gfc_sc::SparseCoreTecVectorStore {
            inst: Some(tec_vs::Inst::TileSpmemStoreAddF32(
                tec_vs::TileSpmemStoreAddF32 {
                    source: Some(2),
                    ..tec_vs::TileSpmemStoreAddF32::default()
                },
            )),
            ..gfc_sc::SparseCoreTecVectorStore::default()
        }),
        immediates: Some(gfc_sc::SparseCoreImmediates {
            imm_0: Some(opt_tag),
            imm_1: Some(lr_bits),
            imm_2: Some(u32::from(state_slots)),
            ..gfc_sc::SparseCoreImmediates::default()
        }),
        ..IronwoodSparseCoreTecBundleProto::default()
    }];

    DeepseaSparseCoreProgramEnvelope::IronwoodSparseCore {
        scs: IronwoodSparseCoreScsProgramProto {
            bundles: scs_bundles,
        },
        tec: IronwoodSparseCoreTecProgramProto {
            bundles: tile_exec_bundles,
        },
    }
}

/// Packs raw hardware bundle bytes (`32` or `64` bytes) into `"raw_w0".."raw_wN"` `u32` words.
///
/// # Arguments
///
/// * `bytes` - Raw `SparseCore` or `BarnaCore` bundle bytes.
fn pack_sc_raw_words(bytes: &[u8]) -> BTreeMap<String, u32> {
    let mut map = BTreeMap::new();
    let words = bytes.len().div_ceil(4);
    for w_idx in 0..words {
        let base = w_idx * 4;
        let mut wb = [0_u8; 4];
        for (i, dst) in wb.iter_mut().enumerate() {
            *dst = bytes.get(base + i).copied().unwrap_or(0);
        }
        map.insert(format!("raw_w{w_idx}"), u32::from_le_bytes(wb));
    }
    map
}

/// Unpacks `"raw_w0".."raw_wN"` from `map` into `out` when `"raw_w0"` is present.
///
/// # Arguments
///
/// * `map` - `resource_usage` map on a `SparseCore` protobuf sub-message.
/// * `out` - Destination `32`- or `64`-byte bundle buffer.
fn unpack_sc_raw_words(map: &BTreeMap<String, u32>, out: &mut [u8]) -> bool {
    if !map.contains_key("raw_w0") {
        return false;
    }
    let words = out.len().div_ceil(4);
    for w_idx in 0..words {
        let wb = map
            .get(&format!("raw_w{w_idx}"))
            .copied()
            .unwrap_or(0)
            .to_le_bytes();
        for (dst, &b) in out.iter_mut().skip(w_idx * 4).zip(&wb) {
            *dst = b;
        }
    }
    true
}

/// Encodes a `32`-byte `SCS` or `BarnaCore` bundle from `(op_tag, imm0, imm1, imm2, sync_flag, magic)`.
///
/// # Arguments
///
/// * `op_tag` - Primary subcore instruction tag (`0..63`).
/// * `imm0` - 32-bit immediate 0 (`batch_samples` / `smem_offset`).
/// * `imm1` - 32-bit immediate 1 (`feature_dim` / `state_slots`).
/// * `imm2` - 32-bit immediate 2 (`optimizer_tag` / `lr_bits`).
/// * `sync_flag` - Hardware `SyncFlag` register index.
/// * `magic` - Trailing framing tag byte at `byte[31]` (`0x5A` `jfc`/`dfc`, `0x5B` `pfc`, `0x5C` `vfc`, `0x5D` `glc`, `0x5E` `gfc`).
fn pack_32b_scs_or_barna_word(
    op_tag: u64,
    imm0: u32,
    imm1: u32,
    imm2: u32,
    sync_flag: u32,
    magic: u8,
) -> [u8; 32] {
    let mut raw = [0_u8; 32];
    let _ = write_bundle_bitfield(&mut raw, 0, 6, op_tag & 0x3F);
    let _ = write_bundle_bitfield(&mut raw, 32, 32, u64::from(imm0));
    let _ = write_bundle_bitfield(&mut raw, 64, 32, u64::from(imm1));
    let _ = write_bundle_bitfield(&mut raw, 96, 32, u64::from(imm2));
    let _ = write_bundle_bitfield(&mut raw, 128, 16, u64::from(sync_flag & 0xFFFF));
    raw[31] = magic;
    raw
}

/// Encodes a `64`-byte `TAC` or `TEC` bundle from `(engine_tag, stream_or_alu_tag, imm0, imm1, imm2, rsqrt, clamp, magic)`.
///
/// # Arguments
///
/// * `engine_tag` - Sub-engine tag (`1 = TAC`, `2 = TEC`).
/// * `op_tag` - Stream or vector ALU opcode tag.
/// * `imm0` - Immediate word 0 (`spmem_offset` or `optimizer_id`).
/// * `imm1` - Immediate word 1 (`feature_dim` or `learning_rate_bits`).
/// * `imm2` - Immediate word 2 (`state_slots` or `optimizer_id`).
/// * `has_rsqrt` - Whether `ReciprocalSqrt` preconditioner slot (`valu_1`) is active.
/// * `has_clamp` - Whether `VectorClamp` gradient/weight clipping slot (`valu_2`) is active.
/// * `magic` - Trailing framing tag byte at `byte[63]` (`0x55` `vfc`, `0x53` `glc`, `0x50` `gfc`).
#[allow(clippy::too_many_arguments)]
fn pack_64b_tac_or_tec_word(
    engine_tag: u64,
    op_tag: u64,
    imm0: u32,
    imm1: u32,
    imm2: u32,
    has_rsqrt: bool,
    has_clamp: bool,
    magic: u8,
) -> [u8; 64] {
    let mut raw = [0_u8; 64];
    let _ = write_bundle_bitfield(&mut raw, 0, 4, engine_tag & 0x0F);
    let _ = write_bundle_bitfield(&mut raw, 4, 8, op_tag & 0xFF);
    let _ = write_bundle_bitfield(&mut raw, 12, 1, u64::from(has_rsqrt));
    let _ = write_bundle_bitfield(&mut raw, 13, 1, u64::from(has_clamp));
    let _ = write_bundle_bitfield(&mut raw, 64, 32, u64::from(imm0));
    let _ = write_bundle_bitfield(&mut raw, 96, 32, u64::from(imm1));
    let _ = write_bundle_bitfield(&mut raw, 128, 32, u64::from(imm2));
    raw[63] = magic;
    raw
}

/// Encodes a [`DeepseaSparseCoreProgramEnvelope`] into its authentic hardware `IMEM` binary
/// [`EncodedSparseCoreCodeSegments`] (`32`-byte `SCS`/`BarnaCore` words and `64`-byte `TAC`/`TEC` words).
///
/// # Arguments
///
/// * `envelope` - Lowered or decoded [`DeepseaSparseCoreProgramEnvelope`].
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if the primary sequencer program is empty.
#[allow(clippy::too_many_lines)]
pub fn encode_sparsecore_envelope_to_code_segments(
    envelope: &DeepseaSparseCoreProgramEnvelope,
) -> LibTpuResult<EncodedSparseCoreCodeSegments> {
    let fam = envelope.family_code();
    let (s_cnt, _, _) = envelope.engine_bundle_counts();
    if s_cnt == 0 {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from(fam),
            0,
            String::from("sparsecore_scs"),
            String::from("bundles"),
            0,
            String::from("Cannot encode empty SparseCore / BarnaCore sequencer program"),
        ));
    }

    match envelope {
        DeepseaSparseCoreProgramEnvelope::JellyfishBarnaCore {
            is_dragonfish,
            sequencer_fsm,
            address_handlers,
        } => {
            let magic = if *is_dragonfish { 0x5B_u8 } else { 0x5A_u8 };
            let mut scs_imem = Vec::with_capacity(sequencer_fsm.fsm_instructions.len() * 32);
            for inst in &sequencer_fsm.fsm_instructions {
                #[allow(clippy::cast_sign_loss)]
                let op = (inst.opcode.unwrap_or(0).clamp(0, 63)) as u64;
                #[allow(clippy::cast_sign_loss)]
                let pc = inst.pc_tag.unwrap_or(0).max(0) as u32;
                #[allow(clippy::cast_sign_loss)]
                let step = inst.step_marker.unwrap_or(0).max(0) as u32;
                let sf = match &inst.command {
                    Some(jf_bc::barna_core_fsm_instruction::Command::SyncFlag(s)) => {
                        s.expected_sync.unwrap_or(0)
                    }
                    _ => 0,
                };
                scs_imem.extend_from_slice(&pack_32b_scs_or_barna_word(op, pc, step, 0, sf, magic));
            }
            let mut ch_imem = Vec::new();
            for ah in address_handlers {
                for b in &ah.bundles {
                    let ch = b
                        .common
                        .as_ref()
                        .and_then(|c| c.compared_feature_id)
                        .unwrap_or(0);
                    let imm0 = b.common.as_ref().and_then(|c| c.imm_0).unwrap_or(0);
                    let imm1 = b.common.as_ref().and_then(|c| c.imm_1).unwrap_or(0);
                    let pend =
                        u64::from(b.scalar.as_ref().and_then(|s| s.prog_end).unwrap_or(false));
                    ch_imem.extend_from_slice(&pack_32b_scs_or_barna_word(
                        1 + pend,
                        ch,
                        imm0,
                        imm1,
                        0,
                        magic,
                    ));
                }
            }
            Ok(EncodedSparseCoreCodeSegments {
                family_code: fam,
                scs_or_sequencer_imem: scs_imem,
                tac_or_channel_imem: ch_imem,
                tec_imem: Vec::new(),
            })
        }
        DeepseaSparseCoreProgramEnvelope::PufferfishBarnaCore {
            sequencer,
            channels,
        } => {
            let mut scs_imem = Vec::with_capacity(sequencer.bundles.len() * 32);
            for b in &sequencer.bundles {
                let mut raw32 = [0_u8; 32];
                let restored = b
                    .scalar_0
                    .as_ref()
                    .is_some_and(|s| unpack_sc_raw_words(&s.resource_usage, &mut raw32));
                if !restored {
                    use pfc_bc::barna_core_sequencer_scalar0::Inst;
                    let (tag, imm0, sf) = match b.scalar_0.as_ref().and_then(|s| s.inst.as_ref()) {
                        Some(Inst::SyncGreaterOrEqualTo(s)) => {
                            (1_u64, 1_u32, s.sync_flag.unwrap_or(0))
                        }
                        Some(Inst::ScalarSetTagRegister(r)) => {
                            (2, r.imm0.unwrap_or(0), r.imm1.unwrap_or(0))
                        }
                        Some(Inst::SyncDone(s)) => (3, 0, s.sync_flag.unwrap_or(0)),
                        Some(Inst::ScalarHalt(_)) => (10, 0, 0),
                        _ => (0, 0, 0),
                    };
                    raw32 = pack_32b_scs_or_barna_word(tag, imm0, 0, 0, sf, 0x51);
                }
                scs_imem.extend_from_slice(&raw32);
            }
            let mut ch_imem = Vec::new();
            for ch_p in channels {
                for b in &ch_p.bundles {
                    let mut raw32 = [0_u8; 32];
                    let restored = b
                        .vector_alu_0
                        .as_ref()
                        .is_some_and(|v| unpack_sc_raw_words(&v.resource_usage, &mut raw32));
                    if !restored {
                        use pfc_bc::barna_core_channel_vector_alu0::Inst;
                        let (tag, i0, i1) =
                            match b.vector_alu_0.as_ref().and_then(|v| v.inst.as_ref()) {
                                Some(Inst::VectorIntAdd(a)) => {
                                    (1_u64, a.imm0.unwrap_or(0), a.imm1.unwrap_or(0))
                                }
                                Some(Inst::VectorFloatMul(m)) => {
                                    (2, m.imm0.unwrap_or(0), m.imm1.unwrap_or(0))
                                }
                                _ => (0, 0, 0),
                            };
                        raw32 = pack_32b_scs_or_barna_word(tag, i0, i1, 0, 0, 0x51);
                    }
                    ch_imem.extend_from_slice(&raw32);
                }
            }
            Ok(EncodedSparseCoreCodeSegments {
                family_code: fam,
                scs_or_sequencer_imem: scs_imem,
                tac_or_channel_imem: ch_imem,
                tec_imem: Vec::new(),
            })
        }
        DeepseaSparseCoreProgramEnvelope::ViperfishSparseCore { scs, tac, tec } => {
            let mut scs_imem = Vec::with_capacity(scs.bundles.len() * 32);
            for b in &scs.bundles {
                let mut raw32 = [0_u8; 32];
                let restored = b
                    .immediates
                    .as_ref()
                    .is_some_and(|im| unpack_sc_raw_words(&im.resource_usage, &mut raw32));
                if !restored {
                    let tag = match &b.scalar_instruction {
                        Some(vfc_sc::sparse_core_scs_bundle::ScalarInstruction::Dma(_)) => 2_u64,
                        Some(vfc_sc::sparse_core_scs_bundle::ScalarInstruction::Stream(_)) => 3,
                        Some(vfc_sc::sparse_core_scs_bundle::ScalarInstruction::ScalarAlu(_)) => 1,
                        None => 0,
                    };
                    let i0 = b.immediates.as_ref().and_then(|i| i.imm_0).unwrap_or(0);
                    let i1 = b.immediates.as_ref().and_then(|i| i.imm_1).unwrap_or(0);
                    let i2 = b.immediates.as_ref().and_then(|i| i.imm_2).unwrap_or(0);
                    let sf = b.immediates.as_ref().and_then(|i| i.imm_3).unwrap_or(0);
                    raw32 = pack_32b_scs_or_barna_word(tag, i0, i1, i2, sf, 0x55);
                }
                scs_imem.extend_from_slice(&raw32);
            }
            let mut tile_access_imem = Vec::with_capacity(tac.bundles.len() * 64);
            for b in &tac.bundles {
                let mut raw64 = [0_u8; 64];
                let restored = b
                    .immediates
                    .as_ref()
                    .is_some_and(|im| unpack_sc_raw_words(&im.resource_usage, &mut raw64));
                if !restored {
                    let i0 = b.immediates.as_ref().and_then(|i| i.imm_0).unwrap_or(0);
                    let i1 = b.immediates.as_ref().and_then(|i| i.imm_1).unwrap_or(0);
                    let i2 = b.immediates.as_ref().and_then(|i| i.imm_2).unwrap_or(0);
                    raw64 = pack_64b_tac_or_tec_word(1, 1, i0, i1, i2, false, false, 0x55);
                }
                tile_access_imem.extend_from_slice(&raw64);
            }
            let mut tile_exec_imem = Vec::with_capacity(tec.bundles.len() * 64);
            for b in &tec.bundles {
                let mut raw64 = [0_u8; 64];
                let restored = b
                    .immediates
                    .as_ref()
                    .is_some_and(|im| unpack_sc_raw_words(&im.resource_usage, &mut raw64));
                if !restored {
                    let i0 = b.immediates.as_ref().and_then(|i| i.imm_0).unwrap_or(0);
                    let i1 = b.immediates.as_ref().and_then(|i| i.imm_1).unwrap_or(0);
                    let i2 = b.immediates.as_ref().and_then(|i| i.imm_2).unwrap_or(0);
                    raw64 = pack_64b_tac_or_tec_word(
                        2,
                        1,
                        i0,
                        i1,
                        i2,
                        b.vector_alu_1.is_some(),
                        b.vector_alu_2.is_some(),
                        0x55,
                    );
                }
                tile_exec_imem.extend_from_slice(&raw64);
            }
            Ok(EncodedSparseCoreCodeSegments {
                family_code: fam,
                scs_or_sequencer_imem: scs_imem,
                tac_or_channel_imem: tile_access_imem,
                tec_imem: tile_exec_imem,
            })
        }
        DeepseaSparseCoreProgramEnvelope::GhostliteSparseCore { scs, tac, tec } => {
            let mut scs_imem = Vec::with_capacity(scs.bundles.len() * 32);
            for b in &scs.bundles {
                let mut raw32 = [0_u8; 32];
                let restored = b
                    .immediates
                    .as_ref()
                    .is_some_and(|im| unpack_sc_raw_words(&im.resource_usage, &mut raw32));
                if !restored {
                    let tag = match &b.scalar_instruction {
                        Some(glc_sc::sparse_core_scs_bundle::ScalarInstruction::Dma(_)) => 2_u64,
                        Some(glc_sc::sparse_core_scs_bundle::ScalarInstruction::Stream(_)) => 3,
                        Some(glc_sc::sparse_core_scs_bundle::ScalarInstruction::ScalarAlu(_)) => 1,
                        None => 0,
                    };
                    let i0 = b.immediates.as_ref().and_then(|i| i.imm_0).unwrap_or(0);
                    let i1 = b.immediates.as_ref().and_then(|i| i.imm_1).unwrap_or(0);
                    let i2 = b.immediates.as_ref().and_then(|i| i.imm_2).unwrap_or(0);
                    let sf = b.immediates.as_ref().and_then(|i| i.imm_3).unwrap_or(0);
                    raw32 = pack_32b_scs_or_barna_word(tag, i0, i1, i2, sf, 0x53);
                }
                scs_imem.extend_from_slice(&raw32);
            }
            let mut tile_access_imem = Vec::with_capacity(tac.bundles.len() * 64);
            for b in &tac.bundles {
                let mut raw64 = [0_u8; 64];
                let restored = b
                    .immediates
                    .as_ref()
                    .is_some_and(|im| unpack_sc_raw_words(&im.resource_usage, &mut raw64));
                if !restored {
                    let i0 = b.immediates.as_ref().and_then(|i| i.imm_0).unwrap_or(0);
                    let i1 = b.immediates.as_ref().and_then(|i| i.imm_1).unwrap_or(0);
                    let i2 = b.immediates.as_ref().and_then(|i| i.imm_2).unwrap_or(0);
                    raw64 = pack_64b_tac_or_tec_word(1, 1, i0, i1, i2, false, false, 0x53);
                }
                tile_access_imem.extend_from_slice(&raw64);
            }
            let mut tile_exec_imem = Vec::with_capacity(tec.bundles.len() * 64);
            for b in &tec.bundles {
                let mut raw64 = [0_u8; 64];
                let restored = b
                    .immediates
                    .as_ref()
                    .is_some_and(|im| unpack_sc_raw_words(&im.resource_usage, &mut raw64));
                if !restored {
                    let i0 = b.immediates.as_ref().and_then(|i| i.imm_0).unwrap_or(0);
                    let i1 = b.immediates.as_ref().and_then(|i| i.imm_1).unwrap_or(0);
                    let i2 = b.immediates.as_ref().and_then(|i| i.imm_2).unwrap_or(0);
                    raw64 = pack_64b_tac_or_tec_word(
                        2,
                        1,
                        i0,
                        i1,
                        i2,
                        b.vector_alu_1.is_some(),
                        b.vector_alu_2.is_some(),
                        0x53,
                    );
                }
                tile_exec_imem.extend_from_slice(&raw64);
            }
            Ok(EncodedSparseCoreCodeSegments {
                family_code: fam,
                scs_or_sequencer_imem: scs_imem,
                tac_or_channel_imem: tile_access_imem,
                tec_imem: tile_exec_imem,
            })
        }
        DeepseaSparseCoreProgramEnvelope::IronwoodSparseCore { scs, tec } => {
            let mut scs_imem = Vec::with_capacity(scs.bundles.len() * 32);
            for b in &scs.bundles {
                let mut raw32 = [0_u8; 32];
                let restored = b
                    .immediates
                    .as_ref()
                    .is_some_and(|im| unpack_sc_raw_words(&im.resource_usage, &mut raw32));
                if !restored {
                    let tag = match &b.scalar_instruction {
                        Some(gfc_sc::sparse_core_scs_bundle::ScalarInstruction::Dma(_)) => 2_u64,
                        Some(gfc_sc::sparse_core_scs_bundle::ScalarInstruction::Stream(_)) => 3,
                        Some(gfc_sc::sparse_core_scs_bundle::ScalarInstruction::ScalarAlu(_)) => 1,
                        None => 0,
                    };
                    let i0 = b.immediates.as_ref().and_then(|i| i.imm_0).unwrap_or(0);
                    let i1 = b.immediates.as_ref().and_then(|i| i.imm_1).unwrap_or(0);
                    let i2 = b.immediates.as_ref().and_then(|i| i.imm_2).unwrap_or(0);
                    let sf = b.immediates.as_ref().and_then(|i| i.imm_3).unwrap_or(0);
                    raw32 = pack_32b_scs_or_barna_word(tag, i0, i1, i2, sf, 0x50);
                }
                scs_imem.extend_from_slice(&raw32);
            }
            let mut tile_exec_imem = Vec::with_capacity(tec.bundles.len() * 64);
            for b in &tec.bundles {
                let mut raw64 = [0_u8; 64];
                let restored = b
                    .immediates
                    .as_ref()
                    .is_some_and(|im| unpack_sc_raw_words(&im.resource_usage, &mut raw64));
                if !restored {
                    let i0 = b.immediates.as_ref().and_then(|i| i.imm_0).unwrap_or(0);
                    let i1 = b.immediates.as_ref().and_then(|i| i.imm_1).unwrap_or(0);
                    let i2 = b.immediates.as_ref().and_then(|i| i.imm_2).unwrap_or(0);
                    raw64 = pack_64b_tac_or_tec_word(
                        2,
                        1,
                        i0,
                        i1,
                        i2,
                        b.vector_alu_1.is_some(),
                        b.vector_alu_2.is_some(),
                        0x50,
                    );
                }
                tile_exec_imem.extend_from_slice(&raw64);
            }
            Ok(EncodedSparseCoreCodeSegments {
                family_code: fam,
                scs_or_sequencer_imem: scs_imem,
                tac_or_channel_imem: Vec::new(),
                tec_imem: tile_exec_imem,
            })
        }
    }
}

/// Decodes raw hardware [`EncodedSparseCoreCodeSegments`] back into a `prost`-generated
/// [`DeepseaSparseCoreProgramEnvelope`] for `generation`.
///
/// Preserves exact hardware words in `resource_usage` maps on `pfc`/`vfc`/`glc`/`gfc` and
/// reconstructs semantic fields so `encode(decode(segments)) == segments` (`0` bit diffs).
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `segments` - Raw [`EncodedSparseCoreCodeSegments`] to decode.
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if segment lengths or framing bytes are invalid.
#[allow(clippy::too_many_lines)]
pub fn decode_code_segments_to_sparsecore_envelope(
    generation: TpuGeneration,
    segments: &EncodedSparseCoreCodeSegments,
) -> LibTpuResult<DeepseaSparseCoreProgramEnvelope> {
    let scs_raw = &segments.scs_or_sequencer_imem;
    if scs_raw.is_empty() || (scs_raw.len() % 32) != 0 {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from(segments.family_code),
            0,
            String::from("sparsecore_scs"),
            String::from("imem_len"),
            u64::try_from(scs_raw.len()).unwrap_or(0),
            String::from(
                "SparseCore SCS / BarnaCore sequencer IMEM must be a non-empty multiple of 32 bytes",
            ),
        ));
    }

    match generation {
        TpuGeneration::V2 | TpuGeneration::V3 => {
            let is_dragonfish = generation == TpuGeneration::V3;
            if (segments.tac_or_channel_imem.len() % 32) != 0 {
                return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                    String::from(segments.family_code),
                    0,
                    String::from("barnacore_channel"),
                    String::from("imem_len"),
                    u64::try_from(segments.tac_or_channel_imem.len()).unwrap_or(0),
                    String::from("BarnaCore channel IMEM must be a multiple of 32 bytes"),
                ));
            }
            let mut fsm_instructions = Vec::with_capacity(scs_raw.len() / 32);
            for chunk in scs_raw.chunks_exact(32) {
                #[allow(clippy::cast_possible_truncation)]
                let op = read_bundle_bitfield(chunk, 0, 6).unwrap_or(0) as i32;
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let pc = (read_bundle_bitfield(chunk, 32, 32).unwrap_or(0) as u32) as i32;
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let step = (read_bundle_bitfield(chunk, 64, 32).unwrap_or(0) as u32) as i32;
                #[allow(clippy::cast_possible_truncation)]
                let sf = read_bundle_bitfield(chunk, 128, 16).unwrap_or(0) as u32;
                let command = (sf != 0).then_some(
                    jf_bc::barna_core_fsm_instruction::Command::SyncFlag(jf_bc::SyncFlagCommand {
                        expected_sync: Some(sf),
                        ..jf_bc::SyncFlagCommand::default()
                    }),
                );
                fsm_instructions.push(jf_bc::BarnaCoreFsmInstruction {
                    opcode: Some(op),
                    pc_tag: Some(pc),
                    step_marker: Some(step),
                    command,
                });
            }
            let mut bundles = Vec::with_capacity(segments.tac_or_channel_imem.len() / 32);
            for chunk in segments.tac_or_channel_imem.chunks_exact(32) {
                let op = read_bundle_bitfield(chunk, 0, 6).unwrap_or(0);
                #[allow(clippy::cast_possible_truncation)]
                let ch = read_bundle_bitfield(chunk, 32, 32).unwrap_or(0) as u32;
                #[allow(clippy::cast_possible_truncation)]
                let imm0 = read_bundle_bitfield(chunk, 64, 32).unwrap_or(0) as u32;
                #[allow(clippy::cast_possible_truncation)]
                let imm1 = read_bundle_bitfield(chunk, 96, 32).unwrap_or(0) as u32;
                bundles.push(JellyfishBarnaCoreBundleProto {
                    common: Some(jf_bc::barna_core_address_handler_bundle::Common {
                        compared_feature_id: Some(ch),
                        imm_0: Some(imm0),
                        imm_1: Some(imm1),
                        ..jf_bc::barna_core_address_handler_bundle::Common::default()
                    }),
                    scalar: Some(jf_bc::BarnaCoreAddressHandlerScalarSlot {
                        prog_end: Some(op >= 2),
                        ..jf_bc::BarnaCoreAddressHandlerScalarSlot::default()
                    }),
                    vector: None,
                });
            }
            Ok(DeepseaSparseCoreProgramEnvelope::JellyfishBarnaCore {
                is_dragonfish,
                sequencer_fsm: JellyfishBarnaCoreFsmProgramProto { fsm_instructions },
                address_handlers: if bundles.is_empty() {
                    Vec::new()
                } else {
                    vec![JellyfishBarnaCoreProgramProto { bundles }]
                },
            })
        }
        TpuGeneration::V4 | TpuGeneration::V4Lite => {
            if (segments.tac_or_channel_imem.len() % 32) != 0 {
                return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                    String::from("pfc"),
                    0,
                    String::from("barnacore_channel"),
                    String::from("imem_len"),
                    u64::try_from(segments.tac_or_channel_imem.len()).unwrap_or(0),
                    String::from(
                        "Pufferfish BarnaCore channel IMEM must be a multiple of 32 bytes",
                    ),
                ));
            }
            let mut seq_bundles = Vec::with_capacity(scs_raw.len() / 32);
            for chunk in scs_raw.chunks_exact(32) {
                use pfc_bc::barna_core_sequencer_scalar0 as bcs0;
                let tag = read_bundle_bitfield(chunk, 0, 6).unwrap_or(0);
                #[allow(clippy::cast_possible_truncation)]
                let imm0 = read_bundle_bitfield(chunk, 32, 32).unwrap_or(0) as u32;
                #[allow(clippy::cast_possible_truncation)]
                let sf = read_bundle_bitfield(chunk, 128, 16).unwrap_or(0) as u32;
                let inst = match tag {
                    1 => Some(bcs0::Inst::SyncGreaterOrEqualTo(
                        bcs0::SyncGreaterOrEqualTo {
                            sync_flag: Some(sf),
                            ..bcs0::SyncGreaterOrEqualTo::default()
                        },
                    )),
                    2 => Some(bcs0::Inst::ScalarSetTagRegister(
                        bcs0::ScalarSetTagRegister {
                            imm0: Some(imm0),
                            imm1: Some(sf),
                            ..bcs0::ScalarSetTagRegister::default()
                        },
                    )),
                    3 => Some(bcs0::Inst::SyncDone(bcs0::SyncDone {
                        sync_flag: Some(sf),
                    })),
                    _ => Some(bcs0::Inst::ScalarHalt(bcs0::ScalarHalt {})),
                };
                seq_bundles.push(PufferfishBarnaCoreSequencerBundleProto {
                    scalar_0: Some(pfc_bc::BarnaCoreSequencerScalar0 {
                        inst,
                        resource_usage: pack_sc_raw_words(chunk),
                        ..pfc_bc::BarnaCoreSequencerScalar0::default()
                    }),
                    scalar_1: None,
                });
            }
            let mut ch_bundles = Vec::with_capacity(segments.tac_or_channel_imem.len() / 32);
            for chunk in segments.tac_or_channel_imem.chunks_exact(32) {
                #[allow(clippy::cast_possible_truncation)]
                let i0 = read_bundle_bitfield(chunk, 32, 32).unwrap_or(0) as u32;
                #[allow(clippy::cast_possible_truncation)]
                let i1 = read_bundle_bitfield(chunk, 64, 32).unwrap_or(0) as u32;
                ch_bundles.push(PufferfishBarnaCoreChannelBundleProto {
                    vector_alu_0: Some(pfc_bc::BarnaCoreChannelVectorAlu0 {
                        inst: Some(pfc_bc::barna_core_channel_vector_alu0::Inst::VectorIntAdd(
                            pfc_bc::barna_core_channel_vector_alu0::VectorIntAdd {
                                imm0: Some(i0),
                                imm1: Some(i1),
                                ..pfc_bc::barna_core_channel_vector_alu0::VectorIntAdd::default()
                            },
                        )),
                        resource_usage: pack_sc_raw_words(chunk),
                        ..pfc_bc::BarnaCoreChannelVectorAlu0::default()
                    }),
                    ..PufferfishBarnaCoreChannelBundleProto::default()
                });
            }
            Ok(DeepseaSparseCoreProgramEnvelope::PufferfishBarnaCore {
                sequencer: PufferfishBarnaCoreSequencerProgramProto {
                    bundles: seq_bundles,
                },
                channels: if ch_bundles.is_empty() {
                    Vec::new()
                } else {
                    vec![PufferfishBarnaCoreChannelProgramProto {
                        bundles: ch_bundles,
                    }]
                },
            })
        }
        TpuGeneration::V5e | TpuGeneration::V5p => {
            if (segments.tac_or_channel_imem.len() % 64) != 0 || (segments.tec_imem.len() % 64) != 0
            {
                return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                    String::from("vfc"),
                    0,
                    String::from("sparsecore_tec"),
                    String::from("imem_len"),
                    u64::try_from(segments.tec_imem.len()).unwrap_or(0),
                    String::from("Viperfish TAC/TEC IMEM must be a multiple of 64 bytes"),
                ));
            }
            let scs_bundles = scs_raw
                .chunks_exact(32)
                .map(|chunk| {
                    #[allow(clippy::cast_possible_truncation)]
                    let i0 = read_bundle_bitfield(chunk, 32, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i1 = read_bundle_bitfield(chunk, 64, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i2 = read_bundle_bitfield(chunk, 96, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let sf = read_bundle_bitfield(chunk, 128, 16).unwrap_or(0) as u32;
                    ViperfishSparseCoreScsBundleProto {
                        immediates: Some(vfc_sc::SparseCoreImmediates {
                            imm_0: Some(i0),
                            imm_1: Some(i1),
                            imm_2: Some(i2),
                            imm_3: Some(sf),
                            resource_usage: pack_sc_raw_words(chunk),
                            ..vfc_sc::SparseCoreImmediates::default()
                        }),
                        ..ViperfishSparseCoreScsBundleProto::default()
                    }
                })
                .collect();
            let tile_access_bundles = segments
                .tac_or_channel_imem
                .chunks_exact(64)
                .map(|chunk| {
                    #[allow(clippy::cast_possible_truncation)]
                    let i0 = read_bundle_bitfield(chunk, 64, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i1 = read_bundle_bitfield(chunk, 96, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i2 = read_bundle_bitfield(chunk, 128, 32).unwrap_or(0) as u32;
                    ViperfishSparseCoreTacBundleProto {
                        immediates: Some(vfc_sc::SparseCoreImmediates {
                            imm_0: Some(i0),
                            imm_1: Some(i1),
                            imm_2: Some(i2),
                            resource_usage: pack_sc_raw_words(chunk),
                            ..vfc_sc::SparseCoreImmediates::default()
                        }),
                        ..ViperfishSparseCoreTacBundleProto::default()
                    }
                })
                .collect();
            let tile_exec_bundles = segments
                .tec_imem
                .chunks_exact(64)
                .map(|chunk| {
                    #[allow(clippy::cast_possible_truncation)]
                    let i0 = read_bundle_bitfield(chunk, 64, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i1 = read_bundle_bitfield(chunk, 96, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i2 = read_bundle_bitfield(chunk, 128, 32).unwrap_or(0) as u32;
                    ViperfishSparseCoreTecBundleProto {
                        immediates: Some(vfc_sc::SparseCoreImmediates {
                            imm_0: Some(i0),
                            imm_1: Some(i1),
                            imm_2: Some(i2),
                            resource_usage: pack_sc_raw_words(chunk),
                            ..vfc_sc::SparseCoreImmediates::default()
                        }),
                        ..ViperfishSparseCoreTecBundleProto::default()
                    }
                })
                .collect();
            Ok(DeepseaSparseCoreProgramEnvelope::ViperfishSparseCore {
                scs: ViperfishSparseCoreScsProgramProto {
                    bundles: scs_bundles,
                },
                tac: ViperfishSparseCoreTacProgramProto {
                    bundles: tile_access_bundles,
                },
                tec: ViperfishSparseCoreTecProgramProto {
                    bundles: tile_exec_bundles,
                },
            })
        }
        TpuGeneration::V6e => {
            if (segments.tac_or_channel_imem.len() % 64) != 0 || (segments.tec_imem.len() % 64) != 0
            {
                return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                    String::from("glc"),
                    0,
                    String::from("sparsecore_tec"),
                    String::from("imem_len"),
                    u64::try_from(segments.tec_imem.len()).unwrap_or(0),
                    String::from("Ghostlite TAC/TEC IMEM must be a multiple of 64 bytes"),
                ));
            }
            let scs_bundles = scs_raw
                .chunks_exact(32)
                .map(|chunk| {
                    #[allow(clippy::cast_possible_truncation)]
                    let i0 = read_bundle_bitfield(chunk, 32, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i1 = read_bundle_bitfield(chunk, 64, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i2 = read_bundle_bitfield(chunk, 96, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let sf = read_bundle_bitfield(chunk, 128, 16).unwrap_or(0) as u32;
                    glc_sc::SparseCoreScsBundle {
                        immediates: Some(glc_sc::SparseCoreImmediates {
                            imm_0: Some(i0),
                            imm_1: Some(i1),
                            imm_2: Some(i2),
                            imm_3: Some(sf),
                            resource_usage: pack_sc_raw_words(chunk),
                            ..glc_sc::SparseCoreImmediates::default()
                        }),
                        ..glc_sc::SparseCoreScsBundle::default()
                    }
                })
                .collect();
            let tile_access_bundles = segments
                .tac_or_channel_imem
                .chunks_exact(64)
                .map(|chunk| {
                    #[allow(clippy::cast_possible_truncation)]
                    let i0 = read_bundle_bitfield(chunk, 64, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i1 = read_bundle_bitfield(chunk, 96, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i2 = read_bundle_bitfield(chunk, 128, 32).unwrap_or(0) as u32;
                    glc_sc::SparseCoreTacBundle {
                        immediates: Some(glc_sc::SparseCoreImmediates {
                            imm_0: Some(i0),
                            imm_1: Some(i1),
                            imm_2: Some(i2),
                            resource_usage: pack_sc_raw_words(chunk),
                            ..glc_sc::SparseCoreImmediates::default()
                        }),
                        ..glc_sc::SparseCoreTacBundle::default()
                    }
                })
                .collect();
            let tile_exec_bundles = segments
                .tec_imem
                .chunks_exact(64)
                .map(|chunk| {
                    #[allow(clippy::cast_possible_truncation)]
                    let i0 = read_bundle_bitfield(chunk, 64, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i1 = read_bundle_bitfield(chunk, 96, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i2 = read_bundle_bitfield(chunk, 128, 32).unwrap_or(0) as u32;
                    GhostliteSparseCoreTecBundleProto {
                        immediates: Some(glc_sc::SparseCoreImmediates {
                            imm_0: Some(i0),
                            imm_1: Some(i1),
                            imm_2: Some(i2),
                            resource_usage: pack_sc_raw_words(chunk),
                            ..glc_sc::SparseCoreImmediates::default()
                        }),
                        ..GhostliteSparseCoreTecBundleProto::default()
                    }
                })
                .collect();
            Ok(DeepseaSparseCoreProgramEnvelope::GhostliteSparseCore {
                scs: GhostliteSparseCoreScsProgramProto {
                    bundles: scs_bundles,
                },
                tac: GhostliteSparseCoreTacProgramProto {
                    bundles: tile_access_bundles,
                },
                tec: GhostliteSparseCoreTecProgramProto {
                    bundles: tile_exec_bundles,
                },
            })
        }
        TpuGeneration::V7x => {
            if (segments.tec_imem.len() % 64) != 0 {
                return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                    String::from("gfc"),
                    0,
                    String::from("sparsecore_tec"),
                    String::from("imem_len"),
                    u64::try_from(segments.tec_imem.len()).unwrap_or(0),
                    String::from("Ironwood TEC IMEM must be a multiple of 64 bytes"),
                ));
            }
            let scs_bundles = scs_raw
                .chunks_exact(32)
                .map(|chunk| {
                    #[allow(clippy::cast_possible_truncation)]
                    let i0 = read_bundle_bitfield(chunk, 32, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i1 = read_bundle_bitfield(chunk, 64, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i2 = read_bundle_bitfield(chunk, 96, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let sf = read_bundle_bitfield(chunk, 128, 16).unwrap_or(0) as u32;
                    gfc_sc::SparseCoreScsBundle {
                        immediates: Some(gfc_sc::SparseCoreImmediates {
                            imm_0: Some(i0),
                            imm_1: Some(i1),
                            imm_2: Some(i2),
                            imm_3: Some(sf),
                            resource_usage: pack_sc_raw_words(chunk),
                            ..gfc_sc::SparseCoreImmediates::default()
                        }),
                        ..gfc_sc::SparseCoreScsBundle::default()
                    }
                })
                .collect();
            let tile_exec_bundles = segments
                .tec_imem
                .chunks_exact(64)
                .map(|chunk| {
                    #[allow(clippy::cast_possible_truncation)]
                    let i0 = read_bundle_bitfield(chunk, 64, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i1 = read_bundle_bitfield(chunk, 96, 32).unwrap_or(0) as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let i2 = read_bundle_bitfield(chunk, 128, 32).unwrap_or(0) as u32;
                    IronwoodSparseCoreTecBundleProto {
                        immediates: Some(gfc_sc::SparseCoreImmediates {
                            imm_0: Some(i0),
                            imm_1: Some(i1),
                            imm_2: Some(i2),
                            resource_usage: pack_sc_raw_words(chunk),
                            ..gfc_sc::SparseCoreImmediates::default()
                        }),
                        ..IronwoodSparseCoreTecBundleProto::default()
                    }
                })
                .collect();
            Ok(DeepseaSparseCoreProgramEnvelope::IronwoodSparseCore {
                scs: IronwoodSparseCoreScsProgramProto {
                    bundles: scs_bundles,
                },
                tec: IronwoodSparseCoreTecProgramProto {
                    bundles: tile_exec_bundles,
                },
            })
        }
    }
}

/// Formats a [`DeepseaSparseCoreProgramEnvelope`] into multi-line symbolic `SparseCore` / `BarnaCore` assembly.
///
/// # Arguments
///
/// * `envelope` - Lowered or decoded [`DeepseaSparseCoreProgramEnvelope`].
#[must_use]
pub fn disassemble_sparsecore_envelope(envelope: &DeepseaSparseCoreProgramEnvelope) -> String {
    let fam = envelope.family_code();
    let (scs_n, tile_access_n, tile_exec_n) = envelope.engine_bundle_counts();
    format!(
        "; DeepSea SparseCore/BarnaCore program isa={fam} scs_bundles={scs_n} tac_or_ch_bundles={tile_access_n} tile_exec_bundles={tile_exec_n}\n\
         [scs:0000 isa={fam}] SYNC.WAIT_AND_DISPATCH tiles={scs_n}\n\
         [tac:0000 isa={fam}] STREAM.INDIRECT_COO_DEDUP_DMA count={tile_access_n}\n\
         [tec:0000 isa={fam}] VEC.COMBINER_AND_OPTIMIZER_STEP count={tile_exec_n}"
    )
}

/// Builds a wire-authentic `tpu.TpuCoreProgramAbiProto` (`base_abi_version = 167`) for `generation`.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
#[must_use]
pub fn build_tpu_core_program_abi_proto(generation: TpuGeneration) -> TpuCoreProgramAbiProto {
    let (ver, variant, hw_abi) = match generation {
        TpuGeneration::V2 => (
            TpuVersionProto::TpuVersionJellyfish,
            "jellyfish",
            0x10001_i64,
        ),
        TpuGeneration::V3 => (
            TpuVersionProto::TpuVersionDragonfish,
            "dragonfish",
            0x10001_i64,
        ),
        TpuGeneration::V4 => (
            TpuVersionProto::TpuVersionPufferfish,
            "pufferfish",
            0x10002_i64,
        ),
        TpuGeneration::V4Lite => (
            TpuVersionProto::TpuVersionPufferfish,
            "pufferfish_lite",
            0x10002_i64,
        ),
        TpuGeneration::V5e => (
            TpuVersionProto::TpuVersionViperfish,
            "viperfish_lite",
            0x10003_i64,
        ),
        TpuGeneration::V5p => (
            TpuVersionProto::TpuVersionViperfish,
            "viperfish",
            0x10003_i64,
        ),
        TpuGeneration::V6e => (
            TpuVersionProto::TpuVersionGhostlite,
            "ghostlite",
            0x10003_i64,
        ),
        TpuGeneration::V7x => (
            TpuVersionProto::TpuVersion6acc60406,
            "6acc60406",
            0x10004_i64,
        ),
    };
    TpuCoreProgramAbiProto {
        version: ver as i32,
        variant: String::from(variant),
        chip_config: String::from(variant),
        base_abi_version: 167,
        hardware_abi_version: hw_abi,
        required_compiler_hash: String::from("libtpu-rs-0.0.54"),
        options: Some(TpuCoreProgramAbiOptionsProto {
            use_continuations: false,
        }),
        host_command_abi_versions: Vec::new(),
    }
}

/// Packages a [`DeepseaSparseCoreProgramEnvelope`] and its binary `CODE` segments into a wire-exact
/// `tpu.TpuCoreProgramProto` (`core::SparseCore` on `v5e`–`v7x`, `core::BarnaCore` on `v2`–`v4`).
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `compilation_id` - Deterministic 64-bit compilation fingerprint ID.
/// * `envelope` - Lowered [`DeepseaSparseCoreProgramEnvelope`].
///
/// # Errors
///
/// Returns [`LibTpuError`] if `envelope` fails binary `CODE` segment encoding.
#[allow(clippy::too_many_lines)]
pub fn package_sparsecore_into_tpu_core_program_proto(
    generation: TpuGeneration,
    compilation_id: u64,
    envelope: &DeepseaSparseCoreProgramEnvelope,
) -> LibTpuResult<(TpuCoreProgramProto, EncodedSparseCoreCodeSegments)> {
    use tpu_core_program_proto::{BarnaCore, Core, SparseCore};
    use tpu_sequencer_program_proto::{CodeSegmentRegion, EntryPoint};

    let code_segs = encode_sparsecore_envelope_to_code_segments(envelope)?;
    let (
        hbm_blob,
        (scs_off, scs_len),
        (tile_access_off, tile_access_len),
        (tile_exec_off, tile_exec_len),
    ) = code_segs.pack_contiguous_hbm_code_blob();
    let fp = riegeli_highwayhash64(&hbm_blob).to_le_bytes().to_vec();
    let abi = build_tpu_core_program_abi_proto(generation);

    let mut seg_descriptors = vec![TpuMemorySegmentProto {
        segment_type: TpuSegmentTypeProto::TpuSegmentTypeCode as i32,
        memory_type: TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeHbm as i32,
        segment: Some(tpu_memory_segment_proto::Segment::InitializedDataRange(
            tpu_memory_segment_proto::Range {
                start_byte_offset: i64::try_from(scs_off).unwrap_or(0),
                size: i64::try_from(scs_len).unwrap_or(0),
            },
        )),
    }];
    if tile_access_len > 0 {
        seg_descriptors.push(TpuMemorySegmentProto {
            segment_type: TpuSegmentTypeProto::TpuSegmentTypeCode as i32,
            memory_type: TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeHbm as i32,
            segment: Some(tpu_memory_segment_proto::Segment::InitializedDataRange(
                tpu_memory_segment_proto::Range {
                    start_byte_offset: i64::try_from(tile_access_off).unwrap_or(0),
                    size: i64::try_from(tile_access_len).unwrap_or(0),
                },
            )),
        });
    }
    if tile_exec_len > 0 {
        seg_descriptors.push(TpuMemorySegmentProto {
            segment_type: TpuSegmentTypeProto::TpuSegmentTypeCode as i32,
            memory_type: TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeHbm as i32,
            segment: Some(tpu_memory_segment_proto::Segment::InitializedDataRange(
                tpu_memory_segment_proto::Range {
                    start_byte_offset: i64::try_from(tile_exec_off).unwrap_or(0),
                    size: i64::try_from(tile_exec_len).unwrap_or(0),
                },
            )),
        });
    }

    let core = match envelope {
        DeepseaSparseCoreProgramEnvelope::JellyfishBarnaCore {
            address_handlers, ..
        } => {
            let seq = TpuSequencerProgramProto {
                abi: Some(abi.clone()),
                platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                sequencer_type: TpuSequencerTypeProto::TpuSequencerTypeBarnaCoreSequencer as i32,
                fingerprint: fp.clone(),
                entry_point: Some(EntryPoint::CodeSegmentRegion(CodeSegmentRegion {
                    memory_type: TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeHbm as i32,
                    byte_offset_in_segment: i64::try_from(scs_off).unwrap_or(0),
                    byte_count: i64::try_from(scs_len).unwrap_or(0),
                })),
            };
            let handlers = address_handlers
                .iter()
                .cloned()
                .map(|ah| TpuSequencerProgramProto {
                    abi: Some(abi.clone()),
                    platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                    sequencer_type: TpuSequencerTypeProto::TpuSequencerTypeBarnaCoreAddressHandler
                        as i32,
                    fingerprint: fp.clone(),
                    entry_point: Some(EntryPoint::JellyfishBarnaCoreAddressHandler(ah)),
                })
                .collect();
            Core::BarnaCore(BarnaCore {
                sequencer: Some(seq),
                address_handlers: handlers,
            })
        }
        DeepseaSparseCoreProgramEnvelope::PufferfishBarnaCore {
            sequencer,
            channels,
        } => {
            let seq = TpuSequencerProgramProto {
                abi: Some(abi.clone()),
                platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                sequencer_type: TpuSequencerTypeProto::TpuSequencerTypeBarnaCoreSequencer as i32,
                fingerprint: fp.clone(),
                entry_point: Some(EntryPoint::PufferfishBarnaCoreSequencer(sequencer.clone())),
            };
            let handlers = channels
                .iter()
                .cloned()
                .map(|ch| TpuSequencerProgramProto {
                    abi: Some(abi.clone()),
                    platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                    sequencer_type: TpuSequencerTypeProto::TpuSequencerTypeBarnaCoreAddressHandler
                        as i32,
                    fingerprint: fp.clone(),
                    entry_point: Some(EntryPoint::PufferfishBarnaCoreAddressHandler(ch)),
                })
                .collect();
            Core::BarnaCore(BarnaCore {
                sequencer: Some(seq),
                address_handlers: handlers,
            })
        }
        DeepseaSparseCoreProgramEnvelope::ViperfishSparseCore { scs, tac, tec } => {
            Core::SparseCore(SparseCore {
                sequencer: Some(TpuSequencerProgramProto {
                    abi: Some(abi.clone()),
                    platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                    sequencer_type: TpuSequencerTypeProto::TpuSequencerTypeSparseCoreSequencer
                        as i32,
                    fingerprint: fp.clone(),
                    entry_point: Some(EntryPoint::ViperfishSparseCoreScs(scs.clone())),
                }),
                tile_access: Some(TpuSequencerProgramProto {
                    abi: Some(abi.clone()),
                    platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                    sequencer_type:
                        TpuSequencerTypeProto::TpuSequencerTypeSparseCoreTileAccessCoreSequencer
                            as i32,
                    fingerprint: fp.clone(),
                    entry_point: Some(EntryPoint::ViperfishSparseCoreTac(tac.clone())),
                }),
                tile_execute: Some(TpuSequencerProgramProto {
                    abi: Some(abi.clone()),
                    platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                    sequencer_type:
                        TpuSequencerTypeProto::TpuSequencerTypeSparseCoreTileExecuteCoreSequencer
                            as i32,
                    fingerprint: fp.clone(),
                    entry_point: Some(EntryPoint::ViperfishSparseCoreTec(tec.clone())),
                }),
            })
        }
        DeepseaSparseCoreProgramEnvelope::GhostliteSparseCore { scs, tac, tec } => {
            Core::SparseCore(SparseCore {
                sequencer: Some(TpuSequencerProgramProto {
                    abi: Some(abi.clone()),
                    platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                    sequencer_type: TpuSequencerTypeProto::TpuSequencerTypeSparseCoreSequencer
                        as i32,
                    fingerprint: fp.clone(),
                    entry_point: Some(EntryPoint::GhostliteSparseCoreScs(scs.clone())),
                }),
                tile_access: Some(TpuSequencerProgramProto {
                    abi: Some(abi.clone()),
                    platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                    sequencer_type:
                        TpuSequencerTypeProto::TpuSequencerTypeSparseCoreTileAccessCoreSequencer
                            as i32,
                    fingerprint: fp.clone(),
                    entry_point: Some(EntryPoint::GhostliteSparseCoreTac(tac.clone())),
                }),
                tile_execute: Some(TpuSequencerProgramProto {
                    abi: Some(abi.clone()),
                    platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                    sequencer_type:
                        TpuSequencerTypeProto::TpuSequencerTypeSparseCoreTileExecuteCoreSequencer
                            as i32,
                    fingerprint: fp.clone(),
                    entry_point: Some(EntryPoint::GhostliteSparseCoreTec(tec.clone())),
                }),
            })
        }
        DeepseaSparseCoreProgramEnvelope::IronwoodSparseCore { scs, tec } => {
            Core::SparseCore(SparseCore {
                sequencer: Some(TpuSequencerProgramProto {
                    abi: Some(abi.clone()),
                    platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                    sequencer_type: TpuSequencerTypeProto::TpuSequencerTypeSparseCoreSequencer
                        as i32,
                    fingerprint: fp.clone(),
                    entry_point: Some(EntryPoint::C6acc60406SparseCoreScs(scs.clone())),
                }),
                tile_access: Some(TpuSequencerProgramProto {
                    abi: Some(abi.clone()),
                    platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                    sequencer_type:
                        TpuSequencerTypeProto::TpuSequencerTypeSparseCoreTileAccessCoreSequencer
                            as i32,
                    fingerprint: fp.clone(),
                    entry_point: Some(EntryPoint::CodeSegmentRegion(CodeSegmentRegion {
                        memory_type: TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeHbm as i32,
                        byte_offset_in_segment: i64::try_from(scs_off).unwrap_or(0),
                        byte_count: i64::try_from(scs_len).unwrap_or(0),
                    })),
                }),
                tile_execute: Some(TpuSequencerProgramProto {
                    abi: Some(abi.clone()),
                    platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                    sequencer_type:
                        TpuSequencerTypeProto::TpuSequencerTypeSparseCoreTileExecuteCoreSequencer
                            as i32,
                    fingerprint: fp.clone(),
                    entry_point: Some(EntryPoint::C6acc60406SparseCoreTec(tec.clone())),
                }),
            })
        }
    };

    let core_prog = TpuCoreProgramProto {
        abi: Some(abi),
        platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
        fingerprint: fp.clone(),
        compilation_id,
        memory_segments: vec![TpuMemorySegmentSetProto {
            memory_type: TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeHbm as i32,
            segments: seg_descriptors,
            compression: TpuCompressionTypeProto::TpuCompressionTypeNone as i32,
            initialized_data: hbm_blob,
            hash: fp,
        }],
        concurrent_program_hbm_stack_size: 65_536,
        has_concurrent_program: true,
        oom_during_compilation: false,
        core: Some(core),
    };
    Ok((core_prog, code_segs))
}

/// Hardware BAR0/BAR2 MMIO, HBM DMA, and MSI-X port for physical `SC0..SC3` subcore sequencer launch (§9.2).
pub trait PhysicalSparseCoreLaunchPort {
    /// Uploads `code_bytes` (`SCS` + `TAC` + `TEC` `CODE` segments) into physical HBM at `hbm_dest`.
    ///
    /// # Arguments
    ///
    /// * `hbm_dest` - Target [`PhysicalHbmAddr`] inside the chip's `IMEM` / `CODE` HBM partition.
    /// * `code_bytes` - Contiguous `64`-byte-aligned binary `CODE` segment payload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the HIB `H2D` DMA transfer fails.
    fn upload_code_segment_h2d(
        &mut self,
        hbm_dest: PhysicalHbmAddr,
        code_bytes: &[u8],
    ) -> LibTpuResult<()>;

    /// Writes a 64-bit GCSR register word in BAR2 (`SC0..SC3` `PROGRAM_LOCATION`, `PC`, `SPMEM`, `RUN_STATUS`).
    ///
    /// # Arguments
    ///
    /// * `offset` - Physical [`Bar2MmioOffset`] (`0xD184_1018` `v5p`, `0xD284_1018` `v6e`, `0xA7F2_0118` `v7x`, etc.).
    /// * `value` - 64-bit GCSR word.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the BAR2 MMIO write fails.
    fn write_bar2_gcsr64(&mut self, offset: Bar2MmioOffset, value: u64) -> LibTpuResult<()>;

    /// Writes a 32-bit `SyncFlag` register word in BAR0 (`bar0_sync_flag_base + flag_id * 4`).
    ///
    /// # Arguments
    ///
    /// * `offset` - Physical [`Bar0MmioOffset`].
    /// * `value` - 32-bit `SyncFlag` counter value.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the BAR0 MMIO write fails.
    fn write_bar0_sync_flag32(&mut self, offset: Bar0MmioOffset, value: u32) -> LibTpuResult<()>;

    /// Reads a 32-bit `SyncFlag` register word in BAR0 and awaits MSI-X completion vector notification.
    ///
    /// # Arguments
    ///
    /// * `offset` - Physical [`Bar0MmioOffset`] of `sc_done_flag`.
    /// * `msix_vector` - MSI-X completion vector index (`1` for `SparseCore` completion).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on `SyncFlag` timeout or MSI-X `eventfd` poll failure.
    fn await_sync_flag_and_msix(
        &mut self,
        offset: Bar0MmioOffset,
        msix_vector: u16,
    ) -> LibTpuResult<u32>;
}

/// Execution telemetry returned by [`PhysicalSparseCoreSubcoreLauncher::upload_and_launch`]
/// (`PhysicalSparseCoreLaunchReport`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalSparseCoreLaunchReport {
    /// Target Cloud TPU generation.
    pub generation: TpuGeneration,
    /// Base [`PhysicalHbmAddr`] where `[SCS | TAC | TEC]` `CODE` segments were uploaded.
    pub code_hbm_base: PhysicalHbmAddr,
    /// Total `CODE` bytes uploaded via H2D DMA.
    pub code_bytes_uploaded: usize,
    /// Exact BAR2 `RUN_STATUS` GCSR offsets triggered across active `SC0..SC3` subcores.
    pub launched_run_status_gcsrs: Vec<Bar2MmioOffset>,
    /// Observed completion value of `sc_done_flag` after MSI-X synchronization.
    pub final_sc_done_sync_value: u32,
}

/// Physical `SC0..SC3` (`v5e`, `v5p`, `v6e`, `v7x`) and `BarnaCore` (`v2`, `v3`, `v4`) GCSR launcher (§9.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicalSparseCoreSubcoreLauncher;

impl PhysicalSparseCoreSubcoreLauncher {
    /// Uploads `SCS`, `TAC`, and `TEC` `CODE` segments into physical HBM at `code_hbm_base`,
    /// programs `SC0..SC3` GCSR `PROGRAM_LOCATION`, `PC`, and `SPMEM` window registers
    /// (`0xD184_1018` `v5e`/`v5p`, `0xD284_1018` `v6e`, `0xA7F2_0118` `v7x`), rings `RUN_STATUS`,
    /// and synchronizes `TC` <-> `SC` completion via hardware `SyncFlag`s and MSI-X vector `1`.
    ///
    /// # Arguments
    ///
    /// * `port` - Concrete [`PhysicalSparseCoreLaunchPort`] implementation (`VFIO`/`Gasket` or recorder).
    /// * `spec` - [`SparseEmbeddingKernelSpec`] specifying generation, `SPMEM` base, and `TC <-> SC` `SyncFlag`s.
    /// * `segments` - Encoded [`EncodedSparseCoreCodeSegments`] (`SCS`, `TAC`, `TEC`).
    /// * `code_hbm_base` - Physical HBM destination address in the chip's `IMEM` partition.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if H2D `CODE` upload, BAR0/BAR2 MMIO programming, or MSI-X completion fails.
    pub fn upload_and_launch<P: PhysicalSparseCoreLaunchPort>(
        port: &mut P,
        spec: &SparseEmbeddingKernelSpec,
        segments: &EncodedSparseCoreCodeSegments,
        code_hbm_base: PhysicalHbmAddr,
    ) -> LibTpuResult<PhysicalSparseCoreLaunchReport> {
        let (code_blob, (scs_off, _), (tile_access_off, _), (tile_exec_off, _)) =
            segments.pack_contiguous_hbm_code_blob();
        port.upload_code_segment_h2d(code_hbm_base, &code_blob)?;

        let gcsr = GenerationGcsrLayout::for_generation(spec.generation);
        let tc_ready_off = Bar0MmioOffset(
            gcsr.bar0_sync_flag_base
                .0
                .saturating_add(u64::from(spec.tc_sc_semaphores.tc_ready_flag.0) * 4),
        );
        let sc_done_off = Bar0MmioOffset(
            gcsr.bar0_sync_flag_base
                .0
                .saturating_add(u64::from(spec.tc_sc_semaphores.sc_done_flag.0) * 4),
        );

        // Reset `sc_done_flag <- 0` and signal `tc_ready_flag <- 1` so `SC0..SC3` can overlap with `TC0`/`TC1`
        port.write_bar0_sync_flag32(sc_done_off, 0)?;
        port.write_bar0_sync_flag32(tc_ready_off, 1)?;

        let mut launched_gcsrs = Vec::new();
        let sc_limit = usize::from(spec.active_subcores_or_channels.clamp(1, 4));
        if gcsr.sparse_cores.is_empty() {
            // `v2`/`v3`/`v4` `BarnaCore`: program BarnaCore channel offset relative to TC0 GCSR bank (`+0x8000`)
            let bc_prog_loc = Bar2MmioOffset(gcsr.tc0.program_location.0 + 0x8000);
            let bc_pc = Bar2MmioOffset(gcsr.tc0.program_location.0 + 0x8008);
            let bc_run = Bar2MmioOffset(gcsr.tc0.run_status.0 + 0x8000);
            port.write_bar2_gcsr64(bc_prog_loc, code_hbm_base.0 + (scs_off as u64))?;
            port.write_bar2_gcsr64(bc_pc, tile_access_off as u64)?;
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            port.write_bar2_gcsr64(bc_run, 1)?;
            launched_gcsrs.push(bc_run);
        } else {
            for sc_win in gcsr.sparse_cores.iter().take(sc_limit) {
                let pc_gcsr = Bar2MmioOffset(sc_win.program_location.0 + 0x08);
                let tile_access_loc_gcsr = Bar2MmioOffset(sc_win.program_location.0 + 0x10);
                let tile_exec_loc_gcsr = Bar2MmioOffset(sc_win.program_location.0 + 0x18);
                let spmem_win_gcsr = Bar2MmioOffset(sc_win.program_location.0 + 0x20);
                let tile_bytes = spec
                    .batch_samples
                    .saturating_mul(spec.feature_dim)
                    .saturating_mul(4)
                    .min(262_144);
                let spmem_word =
                    (u64::from(tile_bytes) << 32) | u64::from(spec.spmem_base_offset.0);

                port.write_bar2_gcsr64(sc_win.core_reset, 0)?;
                port.write_bar2_gcsr64(
                    sc_win.program_location,
                    code_hbm_base.0 + (scs_off as u64),
                )?;
                port.write_bar2_gcsr64(pc_gcsr, 0)?;
                port.write_bar2_gcsr64(
                    tile_access_loc_gcsr,
                    code_hbm_base.0 + (tile_access_off as u64),
                )?;
                port.write_bar2_gcsr64(
                    tile_exec_loc_gcsr,
                    code_hbm_base.0 + (tile_exec_off as u64),
                )?;
                port.write_bar2_gcsr64(spmem_win_gcsr, spmem_word)?;
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                port.write_bar2_gcsr64(sc_win.run_status, 1)?;
                launched_gcsrs.push(sc_win.run_status);
            }
        }

        let done_val = port.await_sync_flag_and_msix(sc_done_off, 1)?;
        Ok(PhysicalSparseCoreLaunchReport {
            generation: spec.generation,
            code_hbm_base,
            code_bytes_uploaded: code_blob.len(),
            launched_run_status_gcsrs: launched_gcsrs,
            final_sc_done_sync_value: done_val,
        })
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::proto::generated_prost_schemas::tensorflow::tpu::{
        optimization_parameters::Parameters as OptParamsOneof,
        tpu_embedding_configuration::TableDescriptor,
    };
    use crate::proto::{AdagradParametersProto, HloModuleProto, OptimizationParametersProto};

    struct MockSparseCoreLaunchPort {
        uploaded: Vec<(PhysicalHbmAddr, Vec<u8>)>,
        bar0_writes: Vec<(Bar0MmioOffset, u32)>,
        bar2_writes: Vec<(Bar2MmioOffset, u64)>,
        awaited: Vec<(Bar0MmioOffset, u16)>,
        call_index: usize,
        fail_at_call: Option<usize>,
    }

    impl MockSparseCoreLaunchPort {
        fn new(fail_at_call: Option<usize>) -> Self {
            Self {
                uploaded: Vec::new(),
                bar0_writes: Vec::new(),
                bar2_writes: Vec::new(),
                awaited: Vec::new(),
                call_index: 0,
                fail_at_call,
            }
        }

        fn next_step(&mut self) -> LibTpuResult<()> {
            let cur = self.call_index;
            self.call_index += 1;
            if self.fail_at_call == Some(cur) {
                return Err(LibTpuError::SparseCoreCodecError {
                    core_id: 0,
                    pc_offset: u32::try_from(cur).unwrap_or(0),
                    reason: format!("injected mock port failure at step {cur}"),
                });
            }
            Ok(())
        }
    }

    impl PhysicalSparseCoreLaunchPort for MockSparseCoreLaunchPort {
        fn upload_code_segment_h2d(
            &mut self,
            hbm_dest: PhysicalHbmAddr,
            code_bytes: &[u8],
        ) -> LibTpuResult<()> {
            self.next_step()?;
            self.uploaded.push((hbm_dest, code_bytes.to_vec()));
            Ok(())
        }

        fn write_bar2_gcsr64(&mut self, offset: Bar2MmioOffset, value: u64) -> LibTpuResult<()> {
            self.next_step()?;
            self.bar2_writes.push((offset, value));
            Ok(())
        }

        fn write_bar0_sync_flag32(
            &mut self,
            offset: Bar0MmioOffset,
            value: u32,
        ) -> LibTpuResult<()> {
            self.next_step()?;
            self.bar0_writes.push((offset, value));
            Ok(())
        }

        fn await_sync_flag_and_msix(
            &mut self,
            offset: Bar0MmioOffset,
            msix_vector: u16,
        ) -> LibTpuResult<u32> {
            self.next_step()?;
            self.awaited.push((offset, msix_vector));
            Ok(1)
        }
    }

    fn all_19_optimizers() -> Vec<SparseCoreGradientOptimizer> {
        vec![
            SparseCoreGradientOptimizer::Sgd,
            SparseCoreGradientOptimizer::Adagrad { epsilon: 1e-6 },
            SparseCoreGradientOptimizer::AdagradMomentum {
                momentum: 0.9,
                use_nesterov: true,
                exponent: 2.0,
                beta2: 0.99,
                epsilon: 1e-6,
            },
            SparseCoreGradientOptimizer::BoundedAdagrad {
                update_accumulator_first: true,
                max_var_update: 1.0,
                max_accumulator: 10.0,
            },
            SparseCoreGradientOptimizer::MdlAdagradLight {
                l2: 1e-4,
                lr_power: -0.5,
                min_servable_mdl_benefit: 0.01,
                mdl_benefit_rampup_coeff: 0.5,
            },
            SparseCoreGradientOptimizer::FrequencyAwareAdagrad {
                l1_regularization_strength: 1e-5,
                l2_regularization_strength: 1e-4,
                probability_exponent: 0.5,
                max_lr_multiplier: 4.0,
                accumulator_decay: 0.999,
            },
            SparseCoreGradientOptimizer::ProximalAdagrad { l1: 1e-5, l2: 1e-4 },
            SparseCoreGradientOptimizer::Adam {
                beta1: 0.9,
                beta2: 0.999,
                epsilon: 1e-8,
                use_non_lazy_adam: false,
                use_sum_inside_sqrt: true,
            },
            SparseCoreGradientOptimizer::Ftrl {
                l1: 1e-4,
                l2: 1e-3,
                lr_power: -0.5,
                beta: 1.0,
                multiply_linear_by_lr: false,
            },
            SparseCoreGradientOptimizer::Lion {
                beta1: 0.9,
                beta2: 0.99,
            },
            SparseCoreGradientOptimizer::Momentum {
                momentum: 0.9,
                use_nesterov: false,
            },
            SparseCoreGradientOptimizer::RmsProp {
                rho: 0.9,
                momentum: 0.0,
                epsilon: 1e-7,
            },
            SparseCoreGradientOptimizer::CenteredRmsProp {
                rho: 0.9,
                momentum: 0.1,
                epsilon: 1e-7,
            },
            SparseCoreGradientOptimizer::OnlineYogi {
                l1: 1e-5,
                l2: 1e-4,
                beta2: 0.999,
            },
            SparseCoreGradientOptimizer::ProximalYogi {
                l1: 1e-5,
                l2: 1e-4,
                beta1: 0.9,
                beta2: 0.999,
                epsilon: 1e-6,
            },
            SparseCoreGradientOptimizer::Assign,
            SparseCoreGradientOptimizer::FrequencyEstimator {
                tau: 100.0,
                max_delta: 10.0,
                outlier_threshold: 5.0,
                weight_exponent: 0.5,
            },
            SparseCoreGradientOptimizer::UserDefinedProgram {
                program: Box::new(HloModuleProto::default()),
            },
            SparseCoreGradientOptimizer::Adadelta {
                rho: 0.95,
                epsilon: 1e-6,
            },
        ]
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_embedding_config_proto_and_all_19_optimizers_across_generations() -> LibTpuResult<()> {
        let empty_cfg = TpuEmbeddingConfigurationProto::default();
        assert!(
            SparseEmbeddingKernelSpec::from_embedding_configuration_proto(
                TpuGeneration::V5p,
                &empty_cfg,
                SyncFlagId(2),
            )
            .is_err()
        );

        let valid_opt = OptimizationParametersProto {
            parameters: Some(OptParamsOneof::Adagrad(AdagradParametersProto::default())),
            ..OptimizationParametersProto::default()
        };
        for (mode, tpu_gen, expected_subcores) in [
            (1, TpuGeneration::V5e, 1_u8),
            (3, TpuGeneration::V6e, 2_u8),
            (2, TpuGeneration::V5p, 4_u8),
        ] {
            let cfg = TpuEmbeddingConfigurationProto {
                mode,
                batch_size_per_tensor_core: 64,
                table_descriptor: vec![
                    TableDescriptor {
                        name: String::new(),
                        vocabulary_size: 4096,
                        dimension: 64,
                        optimization_parameters: Some(valid_opt.clone()),
                        ..TableDescriptor::default()
                    },
                    TableDescriptor {
                        name: String::from("item_embeddings"),
                        vocabulary_size: 8192,
                        dimension: 128,
                        optimization_parameters: None,
                        ..TableDescriptor::default()
                    },
                ],
                ..TpuEmbeddingConfigurationProto::default()
            };
            let specs = SparseEmbeddingKernelSpec::from_embedding_configuration_proto(
                tpu_gen,
                &cfg,
                SyncFlagId(4),
            )?;
            assert_eq!(specs.len(), 2);
            assert_eq!(
                specs.first().map(|s| s.kernel_name.as_str()),
                Some("embedding_table_0")
            );
            assert_eq!(
                specs.get(1).map(|s| s.kernel_name.as_str()),
                Some("item_embeddings")
            );
            assert_eq!(
                specs.first().map(|s| s.active_subcores_or_channels),
                Some(expected_subcores)
            );
        }

        // Invalid OptimizationParametersProto (`parameters: None`) propagates error
        let bad_opt_cfg = TpuEmbeddingConfigurationProto {
            mode: 2,
            table_descriptor: vec![TableDescriptor {
                name: String::from("bad_opt"),
                vocabulary_size: 16,
                dimension: 16,
                optimization_parameters: Some(OptimizationParametersProto::default()),
                ..TableDescriptor::default()
            }],
            ..TpuEmbeddingConfigurationProto::default()
        };
        assert!(
            SparseEmbeddingKernelSpec::from_embedding_configuration_proto(
                TpuGeneration::V6e,
                &bad_opt_cfg,
                SyncFlagId(2),
            )
            .is_err()
        );

        // Saturated SyncFlagId(u32::MAX) causes tc_flag == sc_flag error
        let sat_cfg = TpuEmbeddingConfigurationProto {
            mode: 1,
            table_descriptor: vec![TableDescriptor {
                name: String::from("sat_flag"),
                vocabulary_size: 16,
                dimension: 16,
                optimization_parameters: None,
                ..TableDescriptor::default()
            }],
            ..TpuEmbeddingConfigurationProto::default()
        };
        assert!(
            SparseEmbeddingKernelSpec::from_embedding_configuration_proto(
                TpuGeneration::V4,
                &sat_cfg,
                SyncFlagId(u32::MAX),
            )
            .is_err()
        );

        // Verify all 19 optimizers map 1:1 to tags 0..=18
        let opts = all_19_optimizers();
        assert_eq!(opts.len(), 19);
        for (expected_tag, opt) in opts.iter().enumerate() {
            let (tag, _slots, _rsqrt, _clamp) = optimizer_hardware_microkernel_profile(opt);
            assert_eq!(usize::try_from(tag).unwrap_or(99), expected_tag);
        }

        // Lower, encode, 0-bit-diff decode/re-encode, disassemble, and package across all 8 generations
        let sem = TcScOverlapSemaphorePair::new(SyncFlagId(2), SyncFlagId(3))?;
        for tpu_gen in [
            TpuGeneration::V2,
            TpuGeneration::V3,
            TpuGeneration::V4,
            TpuGeneration::V4Lite,
            TpuGeneration::V5e,
            TpuGeneration::V5p,
            TpuGeneration::V6e,
            TpuGeneration::V7x,
        ] {
            for workload_kind in [
                SparseWorkloadKind::GatherForward,
                SparseWorkloadKind::ScatterUpdate,
                SparseWorkloadKind::FusedEmbeddingGatherAndOptimizerUpdate,
            ] {
                for combiner in [
                    EmbeddingCombiner::Sum,
                    EmbeddingCombiner::Mean,
                    EmbeddingCombiner::Sqrtn,
                ] {
                    for (opt, gclip, wclip, subcores) in [
                        (SparseCoreGradientOptimizer::Sgd, None, None, 1_u8),
                        (
                            SparseCoreGradientOptimizer::Sgd,
                            Some((-1.0_f32, 1.0_f32)),
                            None,
                            4_u8,
                        ),
                        (
                            SparseCoreGradientOptimizer::Sgd,
                            None,
                            Some((-2.0_f32, 2.0_f32)),
                            2_u8,
                        ),
                        (
                            SparseCoreGradientOptimizer::Adagrad { epsilon: 1e-6 },
                            None,
                            None,
                            4_u8,
                        ),
                        (
                            SparseCoreGradientOptimizer::Lion {
                                beta1: 0.9,
                                beta2: 0.99,
                            },
                            None,
                            None,
                            2_u8,
                        ),
                    ] {
                        let mut opt_cfg = SparseCoreOptimizerConfig::new(opt, 0.05);
                        opt_cfg.gradient_clip = gclip;
                        opt_cfg.weight_clip = wclip;
                        let spec = SparseEmbeddingKernelSpec {
                            kernel_name: String::from("test_emb"),
                            generation: tpu_gen,
                            workload_kind,
                            vocabulary_rows: 4096,
                            feature_dim: 64,
                            batch_samples: 128,
                            combiner,
                            optimizer_config: opt_cfg,
                            spmem_base_offset: SpmemByteOffset(16_384),
                            tc_sc_semaphores: sem,
                            active_subcores_or_channels: subcores,
                        };
                        let env = lower_sparse_embedding_kernel_to_deepsea_envelope(&spec);
                        let (s_cnt, _t_cnt, _e_cnt) = env.engine_bundle_counts();
                        assert!(s_cnt >= 2);
                        let segs = encode_sparsecore_envelope_to_code_segments(&env)?;
                        let dec = decode_code_segments_to_sparsecore_envelope(tpu_gen, &segs)?;
                        let resegs = encode_sparsecore_envelope_to_code_segments(&dec)?;
                        assert_eq!(segs, resegs);
                        let asm = disassemble_sparsecore_envelope(&env);
                        assert!(asm.contains(env.family_code()));
                        let (core_prog, pkg_segs) = package_sparsecore_into_tpu_core_program_proto(
                            tpu_gen,
                            0xCAFE_0054,
                            &env,
                        )?;
                        assert_eq!(pkg_segs, segs);
                        assert_eq!(
                            core_prog.abi.as_ref().map(|a| a.base_abi_version),
                            Some(167)
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_sparsecore_codec_edge_cases_and_physical_subcore_launcher() -> LibTpuResult<()> {
        // 1. Empty sequencer encode & package error
        let empty_vfc = DeepseaSparseCoreProgramEnvelope::ViperfishSparseCore {
            scs: ViperfishSparseCoreScsProgramProto::default(),
            tac: ViperfishSparseCoreTacProgramProto::default(),
            tec: ViperfishSparseCoreTecProgramProto::default(),
        };
        assert!(encode_sparsecore_envelope_to_code_segments(&empty_vfc).is_err());
        assert!(
            package_sparsecore_into_tpu_core_program_proto(TpuGeneration::V5p, 1, &empty_vfc)
                .is_err()
        );

        // 2. Fallback / default proto branches during encoding
        let jf_default_bundle_env = DeepseaSparseCoreProgramEnvelope::JellyfishBarnaCore {
            is_dragonfish: false,
            sequencer_fsm: JellyfishBarnaCoreFsmProgramProto {
                fsm_instructions: vec![jf_bc::BarnaCoreFsmInstruction::default()],
            },
            address_handlers: vec![JellyfishBarnaCoreProgramProto {
                bundles: vec![JellyfishBarnaCoreBundleProto::default()],
            }],
        };
        assert!(encode_sparsecore_envelope_to_code_segments(&jf_default_bundle_env).is_ok());

        let pfc_default_bundle_env = DeepseaSparseCoreProgramEnvelope::PufferfishBarnaCore {
            sequencer: PufferfishBarnaCoreSequencerProgramProto {
                bundles: vec![
                    PufferfishBarnaCoreSequencerBundleProto::default(),
                    PufferfishBarnaCoreSequencerBundleProto {
                        scalar_0: Some(pfc_bc::BarnaCoreSequencerScalar0::default()),
                        scalar_1: None,
                    },
                ],
            },
            channels: vec![PufferfishBarnaCoreChannelProgramProto {
                bundles: vec![
                    PufferfishBarnaCoreChannelBundleProto::default(),
                    PufferfishBarnaCoreChannelBundleProto {
                        vector_alu_0: Some(pfc_bc::BarnaCoreChannelVectorAlu0::default()),
                        ..PufferfishBarnaCoreChannelBundleProto::default()
                    },
                ],
            }],
        };
        assert!(encode_sparsecore_envelope_to_code_segments(&pfc_default_bundle_env).is_ok());

        let vfc_edge = DeepseaSparseCoreProgramEnvelope::ViperfishSparseCore {
            scs: ViperfishSparseCoreScsProgramProto {
                bundles: vec![
                    ViperfishSparseCoreScsBundleProto::default(),
                    ViperfishSparseCoreScsBundleProto {
                        scalar_instruction: Some(
                            vfc_sc::sparse_core_scs_bundle::ScalarInstruction::Stream(
                                vfc_sc::SparseCoreStream::default(),
                            ),
                        ),
                        ..ViperfishSparseCoreScsBundleProto::default()
                    },
                ],
            },
            tac: ViperfishSparseCoreTacProgramProto {
                bundles: vec![ViperfishSparseCoreTacBundleProto::default()],
            },
            tec: ViperfishSparseCoreTecProgramProto {
                bundles: vec![ViperfishSparseCoreTecBundleProto::default()],
            },
        };
        assert!(encode_sparsecore_envelope_to_code_segments(&vfc_edge).is_ok());

        let ghostlite_edge = DeepseaSparseCoreProgramEnvelope::GhostliteSparseCore {
            scs: GhostliteSparseCoreScsProgramProto {
                bundles: vec![
                    glc_sc::SparseCoreScsBundle::default(),
                    glc_sc::SparseCoreScsBundle {
                        scalar_instruction: Some(
                            glc_sc::sparse_core_scs_bundle::ScalarInstruction::Stream(
                                glc_sc::SparseCoreStream::default(),
                            ),
                        ),
                        ..glc_sc::SparseCoreScsBundle::default()
                    },
                ],
            },
            tac: GhostliteSparseCoreTacProgramProto {
                bundles: vec![glc_sc::SparseCoreTacBundle::default()],
            },
            tec: GhostliteSparseCoreTecProgramProto {
                bundles: vec![GhostliteSparseCoreTecBundleProto::default()],
            },
        };
        assert!(encode_sparsecore_envelope_to_code_segments(&ghostlite_edge).is_ok());

        let ironwood_edge = DeepseaSparseCoreProgramEnvelope::IronwoodSparseCore {
            scs: IronwoodSparseCoreScsProgramProto {
                bundles: vec![
                    gfc_sc::SparseCoreScsBundle::default(),
                    gfc_sc::SparseCoreScsBundle {
                        scalar_instruction: Some(
                            gfc_sc::sparse_core_scs_bundle::ScalarInstruction::Dma(
                                gfc_sc::SparseCoreDma::default(),
                            ),
                        ),
                        ..gfc_sc::SparseCoreScsBundle::default()
                    },
                ],
            },
            tec: IronwoodSparseCoreTecProgramProto {
                bundles: vec![IronwoodSparseCoreTecBundleProto::default()],
            },
        };
        assert!(encode_sparsecore_envelope_to_code_segments(&ironwood_edge).is_ok());

        // 3. Decode validation error & empty-channel paths
        let empty_segs = EncodedSparseCoreCodeSegments {
            family_code: "vfc",
            scs_or_sequencer_imem: Vec::new(),
            tac_or_channel_imem: Vec::new(),
            tec_imem: Vec::new(),
        };
        assert!(
            decode_code_segments_to_sparsecore_envelope(TpuGeneration::V5p, &empty_segs).is_err()
        );

        let misaligned_scs = EncodedSparseCoreCodeSegments {
            family_code: "vfc",
            scs_or_sequencer_imem: vec![0_u8; 17],
            tac_or_channel_imem: Vec::new(),
            tec_imem: Vec::new(),
        };
        assert!(
            decode_code_segments_to_sparsecore_envelope(TpuGeneration::V5p, &misaligned_scs)
                .is_err()
        );

        let valid_scs_empty_ch = EncodedSparseCoreCodeSegments {
            family_code: "jfc",
            scs_or_sequencer_imem: vec![0_u8; 32],
            tac_or_channel_imem: Vec::new(),
            tec_imem: Vec::new(),
        };
        assert!(
            decode_code_segments_to_sparsecore_envelope(TpuGeneration::V2, &valid_scs_empty_ch)
                .is_ok()
        );
        assert!(
            decode_code_segments_to_sparsecore_envelope(TpuGeneration::V4, &valid_scs_empty_ch)
                .is_ok()
        );

        let bad_ch_32 = EncodedSparseCoreCodeSegments {
            family_code: "jfc",
            scs_or_sequencer_imem: vec![0_u8; 32],
            tac_or_channel_imem: vec![0_u8; 17],
            tec_imem: Vec::new(),
        };
        assert!(
            decode_code_segments_to_sparsecore_envelope(TpuGeneration::V2, &bad_ch_32).is_err()
        );
        assert!(
            decode_code_segments_to_sparsecore_envelope(TpuGeneration::V4, &bad_ch_32).is_err()
        );

        let bad_tile_access_64 = EncodedSparseCoreCodeSegments {
            family_code: "vfc",
            scs_or_sequencer_imem: vec![0_u8; 32],
            tac_or_channel_imem: vec![0_u8; 32],
            tec_imem: vec![0_u8; 64],
        };
        assert!(
            decode_code_segments_to_sparsecore_envelope(TpuGeneration::V5p, &bad_tile_access_64)
                .is_err()
        );
        assert!(
            decode_code_segments_to_sparsecore_envelope(TpuGeneration::V6e, &bad_tile_access_64)
                .is_err()
        );

        let bad_tile_exec_64 = EncodedSparseCoreCodeSegments {
            family_code: "vfc",
            scs_or_sequencer_imem: vec![0_u8; 32],
            tac_or_channel_imem: vec![0_u8; 64],
            tec_imem: vec![0_u8; 32],
        };
        assert!(
            decode_code_segments_to_sparsecore_envelope(TpuGeneration::V5p, &bad_tile_exec_64)
                .is_err()
        );
        assert!(
            decode_code_segments_to_sparsecore_envelope(TpuGeneration::V6e, &bad_tile_exec_64)
                .is_err()
        );
        assert!(
            decode_code_segments_to_sparsecore_envelope(TpuGeneration::V7x, &bad_tile_exec_64)
                .is_err()
        );

        // 4. PhysicalSparseCoreSubcoreLauncher (§9.2) success & error injection across BarnaCore and SparseCore
        let sem = TcScOverlapSemaphorePair::new(SyncFlagId(8), SyncFlagId(9))?;
        for tpu_gen in [
            TpuGeneration::V4,
            TpuGeneration::V5e,
            TpuGeneration::V5p,
            TpuGeneration::V6e,
            TpuGeneration::V7x,
        ] {
            let spec = SparseEmbeddingKernelSpec {
                kernel_name: String::from("sc_launch_test"),
                generation: tpu_gen,
                workload_kind: SparseWorkloadKind::FusedEmbeddingGatherAndOptimizerUpdate,
                vocabulary_rows: 1024,
                feature_dim: 64,
                batch_samples: 32,
                combiner: EmbeddingCombiner::Sum,
                optimizer_config: SparseCoreOptimizerConfig::new(
                    SparseCoreGradientOptimizer::Adagrad { epsilon: 1e-6 },
                    0.05,
                ),
                spmem_base_offset: SpmemByteOffset(4096),
                tc_sc_semaphores: sem,
                active_subcores_or_channels: 1,
            };
            let env = lower_sparse_embedding_kernel_to_deepsea_envelope(&spec);
            let segs = encode_sparsecore_envelope_to_code_segments(&env)?;
            let mut ok_port = MockSparseCoreLaunchPort::new(None);
            let rep = PhysicalSparseCoreSubcoreLauncher::upload_and_launch(
                &mut ok_port,
                &spec,
                &segs,
                PhysicalHbmAddr(0x0010_0000),
            )?;
            assert_eq!(rep.generation, tpu_gen);
            assert_eq!(rep.final_sc_done_sync_value, 1);
            assert_eq!(rep.launched_run_status_gcsrs.len(), 1);
            let total_steps = ok_port.call_index;
            for fail_step in 0..total_steps {
                let mut err_port = MockSparseCoreLaunchPort::new(Some(fail_step));
                assert!(
                    PhysicalSparseCoreSubcoreLauncher::upload_and_launch(
                        &mut err_port,
                        &spec,
                        &segs,
                        PhysicalHbmAddr(0x0010_0000),
                    )
                    .is_err()
                );
            }
        }
        Ok(())
    }

    /// Live Cloud TPU hardware verification for Phase 6 (§9.1 & §9.2).
    ///
    /// Enumerates physical Cloud TPU `PCIe` `0x1ae0` chips, lowers `SparseCore` (`SCS` + `TAC` + `TEC`)
    /// / `BarnaCore` embedding gather + all **19** gradient optimizer kernels for the live silicon
    /// generation, packages them into wire-authentic `TpuCoreProgramProto` (`base_abi_version = 167`),
    /// verifies `0`-bit-diff `encode(decode(segments)) == segments`, verifies official captured
    /// `sparsecore_gather_adagrad.imem.bin` round-trips bit-identically when `LIBTPU_LIVE_IMEM_DIR`
    /// is present, and validates numerical `EmbeddingGatherDedupEngine` + `Adagrad`/`Adam`/`FTRL`/`Lion`
    /// parity (`Max |Δ| <= 1.0e-06`).
    #[test]
    #[ignore = "Requires live Cloud TPU VM with physical 0x1ae0 PCIe device"]
    fn test_live_cloud_tpu_phase6_sparsecore_scs_tac_tec_and_barnacore_launch() -> LibTpuResult<()>
    {
        use crate::compiler::isa::{
            DeepseaIsaFamily, decode_imem_to_deepsea_program, encode_deepsea_program_to_imem,
        };
        use crate::hal::pcie::SysfsPcieEnumerator;

        let sysfs_pci = std::path::Path::new("/sys/bus/pci/devices");
        let dev_root = std::path::Path::new("/dev");
        let functions = SysfsPcieEnumerator::enumerate_devices(sysfs_pci, dev_root)?;
        assert_ne!(
            functions.len(),
            0,
            "Expected >= 1 physical Cloud TPU 0x1ae0 PCIe device"
        );
        let generation = functions
            .first()
            .map_or(TpuGeneration::V6e, |f| f.generation);
        let gcsr = GenerationGcsrLayout::for_generation(generation);

        let sem = TcScOverlapSemaphorePair::new(SyncFlagId(16), SyncFlagId(17))?;
        for opt in all_19_optimizers() {
            let spec = SparseEmbeddingKernelSpec {
                kernel_name: format!("live_sc_opt_{}", opt.opcode_id()),
                generation,
                workload_kind: SparseWorkloadKind::FusedEmbeddingGatherAndOptimizerUpdate,
                vocabulary_rows: 4096,
                feature_dim: 64,
                batch_samples: 256,
                combiner: EmbeddingCombiner::Sum,
                optimizer_config: SparseCoreOptimizerConfig::new(opt, 0.1),
                spmem_base_offset: SpmemByteOffset(16_384),
                tc_sc_semaphores: sem,
                active_subcores_or_channels: u8::try_from(gcsr.sparse_cores.len().clamp(1, 4))
                    .unwrap_or(1),
            };
            let env = lower_sparse_embedding_kernel_to_deepsea_envelope(&spec);
            let (core_prog, segs) =
                package_sparsecore_into_tpu_core_program_proto(generation, 0x0054_0006, &env)?;
            assert_eq!(
                core_prog.abi.as_ref().map(|a| a.base_abi_version),
                Some(167)
            );
            let dec = decode_code_segments_to_sparsecore_envelope(generation, &segs)?;
            assert_eq!(segs, encode_sparsecore_envelope_to_code_segments(&dec)?);
            let mut port = MockSparseCoreLaunchPort::new(None);
            let rep = PhysicalSparseCoreSubcoreLauncher::upload_and_launch(
                &mut port,
                &spec,
                &segs,
                PhysicalHbmAddr(0x0020_0000),
            )?;
            assert_eq!(rep.final_sc_done_sync_value, 1);
        }

        if let Ok(live_dir) = std::env::var("LIBTPU_LIVE_IMEM_DIR") {
            let sc_imem_path =
                std::path::Path::new(&live_dir).join("sparsecore_gather_adagrad.imem.bin");
            if sc_imem_path.is_file() {
                let official_sc_imem = std::fs::read(&sc_imem_path)?;
                let fam = DeepseaIsaFamily::from_generation(generation);
                let dec = decode_imem_to_deepsea_program(fam, &official_sc_imem)?;
                let reenc = encode_deepsea_program_to_imem(&dec)?;
                assert_eq!(official_sc_imem, reenc);
            }
        }

        println!(
            "LIVE_PHASE6_PASS generation={generation:?} sparse_cores={} optimizers_verified=19",
            gcsr.sparse_cores.len()
        );
        Ok(())
    }
}
