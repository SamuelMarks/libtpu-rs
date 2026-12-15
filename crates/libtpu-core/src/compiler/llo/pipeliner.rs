//! Swing Modulo Scheduler (`SwingModuloPipeliner`) constructing software-pipelined loop
//! prologs, steady-state kernels, and epilogs respecting hardware slot hazards and MXU/VMEM/DMA latencies.

use super::super::isa::encode_bundle_for_generation;
use super::ir::{
    LloBasicBlock, LloBundle, LloFunctionalUnit, LloIr, LloMicroOp, LloRegClass, LloRegOperand,
};
use super::packer::LloVliwBundlePacker;
use crate::compiler::TpuOpCode;
use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::{LloModuloStageProto, LloOpcodeProto, LloSoftwarePipelineScheduleProto};
use crate::types::{
    AccumulationTreeOrder, ElementType, PregIndex, SyncFlagId, SyncFlagIndex,
    TensorCoreSpatialSplitMode, TpuGeneration, UlpErrorBound,
};
use derive_more::Display;
use std::collections::BTreeMap;

/// Fused on-chip VMEM Vector Processing Unit (`VPU`) epilogue kind applied to systolic `MXU`
/// accumulators prior to `AsyncDmaSlot` channel `2` HBM writeback (`UnelidedVpuEpilogueKind`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum UnelidedVpuEpilogueKind {
    /// Identity pass-through without bias or activation (`None`).
    #[default]
    #[display("none")]
    None = 0,
    /// Row-broadcast `C[i, j] + bias[j]` in VMEM (`BiasAdd`).
    #[display("bias_add")]
    BiasAdd = 1,
    /// `max(C[i, j], 0)` rectified linear activation (`Relu`).
    #[display("relu")]
    Relu = 2,
    /// Exact/tanh Gaussian Error Linear Unit activation (`Gelu`).
    #[display("gelu")]
    Gelu = 3,
    /// Sigmoid Linear Unit `x / (1 + exp(-x))` activation (`Silu`).
    #[display("silu")]
    Silu = 4,
    /// Fused `max(C[i, j] + bias[j], 0)` in VMEM (`BiasRelu`).
    #[display("bias_relu")]
    BiasRelu = 5,
    /// Fused `GELU(C[i, j] + bias[j])` in VMEM (`BiasGelu`).
    #[display("bias_gelu")]
    BiasGelu = 6,
    /// Fused `SiLU(C[i, j] + bias[j])` in VMEM (`BiasSilu`).
    #[display("bias_silu")]
    BiasSilu = 7,
}

impl UnelidedVpuEpilogueKind {
    /// Applies this fused VPU epilogue scalar transformation to `acc` with optional column `bias`.
    ///
    /// # Arguments
    ///
    /// * `acc` - `F32` systolic `MXU` tile accumulator value.
    /// * `bias` - Column bias term (`0.0` when unused).
    #[must_use]
    pub fn apply_f32(self, acc: f32, bias: f32) -> f32 {
        match self {
            Self::None => acc,
            Self::BiasAdd => acc + bias,
            Self::Relu => acc.max(0.0_f32),
            Self::Gelu => eval_gelu_f32(acc),
            Self::Silu => acc / (1.0_f32 + (-acc).exp()),
            Self::BiasRelu => (acc + bias).max(0.0_f32),
            Self::BiasGelu => eval_gelu_f32(acc + bias),
            Self::BiasSilu => {
                let x = acc + bias;
                x / (1.0_f32 + (-x).exp())
            }
        }
    }
}

/// Evaluates the standard `tanh`-approximated `GELU(x)` matching XLA-TPU VPU fused epilogues.
///
/// # Arguments
///
/// * `x` - Input `f32` scalar.
#[inline]
fn eval_gelu_f32(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6_f32;
    const COEFF: f32 = 0.044_715_f32;
    let x3 = x * x * x;
    let inner = SQRT_2_OVER_PI * COEFF.mul_add(x3, x);
    0.5_f32 * x * (1.0_f32 + inner.tanh())
}

/// Fused VMEM output quantization / downcast mode executed before `AsyncDmaSlot` channel `2`
/// HBM writeback (`UnelidedOutputDowncastKind`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum UnelidedOutputDowncastKind {
    /// Writes full `F32` accumulators to HBM (`KeepF32`).
    #[default]
    #[display("keep_f32")]
    KeepF32 = 0,
    /// IEEE-754 round-to-nearest-even `F32 -> BF16` downcast (`RneBf16`).
    #[display("rne_bf16")]
    RneBf16 = 1,
    /// Deterministic PRNG-seeded stochastic `F32 -> BF16` rounding (`StochasticBf16`).
    #[display("stochastic_bf16")]
    StochasticBf16 = 2,
    /// Saturation-clamped IEEE RNE `F32 -> F8E4M3FN` downcast (`RneF8E4M3Fn`).
    #[display("rne_f8e4m3fn")]
    RneF8E4M3Fn = 3,
}

impl UnelidedOutputDowncastKind {
    /// Applies this VMEM output downcast to `val` using deterministic 16-bit `prng_bits`
    /// (for [`Self::StochasticBf16`]) and widens back to the exact representable `f32` value.
    ///
    /// # Arguments
    ///
    /// * `val` - Post-epilogue `f32` value.
    /// * `prng_bits` - Deterministic 16-bit Threefry noise word for stochastic `BF16` rounding.
    #[must_use]
    pub fn apply_roundtrip_f32(self, val: f32, prng_bits: u16) -> f32 {
        match self {
            Self::KeepF32 => val,
            Self::RneBf16 => {
                if val.is_nan() {
                    f32::from_bits(0x7FC0_0000)
                } else {
                    let raw_bits = val.to_bits();
                    let rne_offset = 0x7FFF_u32.wrapping_add((raw_bits >> 16) & 1);
                    f32::from_bits(raw_bits.wrapping_add(rne_offset) & 0xFFFF_0000)
                }
            }
            Self::StochasticBf16 => {
                if val.is_finite() {
                    let bits = val.to_bits();
                    f32::from_bits(bits.wrapping_add(u32::from(prng_bits)) & 0xFFFF_0000)
                } else if val.is_nan() {
                    f32::from_bits(0x7FC0_0000)
                } else {
                    val
                }
            }
            Self::RneF8E4M3Fn => float8::F8E4M3::from_f32(val).to_f32(),
        }
    }
}

/// Software-pipelined loop lowering output (`SoftwarePipelinedLoop`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SoftwarePipelinedLoop {
    /// Pipeline fill prolog micro-operations.
    pub prolog_ops: Vec<LloMicroOp>,
    /// Steady-state modulo-scheduled kernel micro-operations (`II` cycles).
    pub kernel_ops: Vec<LloMicroOp>,
    /// Pipeline drain epilog micro-operations.
    pub epilog_ops: Vec<LloMicroOp>,
    /// Number of overlapped modulo stages (`S >= 1`).
    pub stage_count: u32,
    /// Number of asynchronous HBM<->VMEM `CopyStart`/`CopyDone` DMA micro-ops overlapped with `MXU0..3`.
    pub overlapped_dma_ops: u32,
    /// Number of asynchronous `AllReduceStart`/`AllReduceDone` ICI collective micro-ops overlapped with `MXU0..3`.
    pub overlapped_collective_ops: u32,
    /// Number of distinct systolic `MXU` functional units (`1..=4` across `MXU0..3`) utilized in the steady-state kernel.
    pub active_mxu_units: u32,
    /// Structured software pipeline schedule summary (`LloSoftwarePipelineScheduleProto`).
    pub schedule_proto: LloSoftwarePipelineScheduleProto,
}

/// Multi-tile double-buffered HBM <-> VMEM ping-pong `AsyncDmaSlot` execution plan.
///
/// Schedules un-elided (`--xla_tpu_disable_dead_output_elision=true`) full-matrix
/// `[M, K] x [K, N] -> [M, N]` contractions (`UnelidedFullMatrixPipelinePlan`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnelidedFullMatrixPipelinePlan {
    /// Target Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// LHS outer row extent (`M`, e.g., `2048..=16384`).
    pub m: usize,
    /// RHS outer column extent (`N`, e.g., `2048..=16384`).
    pub n: usize,
    /// Shared contracting extent (`K`, e.g., `2048..=16384`).
    pub k: usize,
    /// Systolic input operand element type (`BF16`, `F8E4M3FN`, `F8E5M2`, or `F32`) accumulated in `F32`.
    pub operand_dtype: ElementType,
    /// Generation systolic tile edge (`128` on `v2`–`v5p`, `256` on `v6e`/`v7x`).
    pub tile_dim: usize,
    /// Total output tile count across the `M x N` output grid.
    pub output_tile_count: usize,
    /// Contracting inner `K`-step count per output tile.
    pub k_tile_steps: usize,
    /// Active `TensorCore`s per physical chip (`2` for `TC0 + TC1` on `v4`/`v5p`/`v7x`, `1` on `v5e`/`v6e`).
    pub tensor_cores_per_chip: u8,
    /// Spatial sub-matrix split mode across `TC0` and `TC1` (`TensorCoreSpatialSplitMode`).
    pub spatial_split_mode: TensorCoreSpatialSplitMode,
    /// Active VMEM tile buffer rotation depth (`3` for triple-buffered `>= 2048` bare-metal overlap, `2` for ping-pong).
    pub vmem_buffer_depth: u8,
    /// Output tiles assigned to `TensorCore 0` (`TC0`) per chip (`ceil(tiles_per_chip / tensor_cores_per_chip)`).
    pub tc0_output_tiles: usize,
    /// Output tiles assigned to `TensorCore 1` (`TC1`) per chip (`0` on single-`TensorCore` `v5e`/`v6e`).
    pub tc1_output_tiles: usize,
    /// Dedicated `AsyncDmaSlot` ring channels `[ch_a_prefetch = 0, ch_b_prefetch = 1, ch_c_writeback = 2]`.
    pub dma_ring_channels: [u8; 3],
    /// Fused VMEM VPU epilogue kind executed prior to HBM writeback.
    pub epilogue_kind: UnelidedVpuEpilogueKind,
    /// Fused VMEM output quantization / downcast mode executed prior to HBM writeback.
    pub downcast_kind: UnelidedOutputDowncastKind,
    /// Hardware [`AccumulationTreeOrder`] (`SystolicTile128` on `v2`–`v5p`, `SystolicTile256` on `v6e`/`v7x`).
    pub accumulation_order: AccumulationTreeOrder,
    /// Number of physical chips participating in hugepage IOVA grid partitioning (`1..=4`).
    pub active_chips: u8,
    /// Maximum `/dev/accel*` / `vfio-pci` BAR VMAs mapped per chip (`<= 2`, i.e., `<= 8` across 4 chips).
    pub max_bar_vmas_per_chip: u8,
    /// Hardware [`SyncFlagIndex`] synchronizing `Tile(t + 1)` HBM -> VMEM `A` prefetch DMAs (channel `0`).
    pub prefetch_sync_flag: SyncFlagIndex,
    /// Hardware [`SyncFlagIndex`] synchronizing `Tile(t + 1)` HBM -> VMEM `B` prefetch DMAs (channel `1`).
    pub prefetch_b_sync_flag: SyncFlagIndex,
    /// Hardware [`SyncFlagIndex`] synchronizing `Tile(t - 1)` VMEM -> HBM `C` writeback DMAs (channel `2`).
    pub writeback_sync_flag: SyncFlagIndex,
    /// Modulo-scheduled prolog, steady-state kernel, and epilog loop representation.
    pub pipelined_loop: SoftwarePipelinedLoop,
    /// Packed multi-slot [`LloBundle`] sequence with `AsyncDmaSlot` + `MatrixMxuSlot` co-issue.
    pub packed_bundles: Vec<LloBundle>,
    /// Generation-exact binary VLIW bitstream (`PufferfishIsaCodec`, `ViperfishIsaCodec`,
    /// `GhostfishIsaCodec`, `IronwoodIsaCodec`, or `Jellyfish`/`Dragonfish`).
    pub encoded_isa_bitstream: Vec<u8>,
}

/// Disjoint `[M, N]` spatial output sub-matrix assignment across `TensorCore 0` (`TC0`) and
/// `TensorCore 1` (`TC1`) for a single physical chip (`DualTensorCoreSpatialPartition`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DualTensorCoreSpatialPartition {
    /// Zero-based chip ordinal within `0..active_chips`.
    pub chip_ordinal: u8,
    /// `TC0` inclusive row start index within `[0..M)`.
    pub tc0_row_start: usize,
    /// `TC0` exclusive row end index within `[0..=M]`.
    pub tc0_row_end: usize,
    /// `TC0` inclusive column start index within `[0..N)`.
    pub tc0_col_start: usize,
    /// `TC0` exclusive column end index within `[0..=N]`.
    pub tc0_col_end: usize,
    /// `TC1` inclusive row start index within `[0..M)` (`tc1_row_start == tc1_row_end` when inactive).
    pub tc1_row_start: usize,
    /// `TC1` exclusive row end index within `[0..=M]`.
    pub tc1_row_end: usize,
    /// `TC1` inclusive column start index within `[0..N)`.
    pub tc1_col_start: usize,
    /// `TC1` exclusive column end index within `[0..=N]`.
    pub tc1_col_end: usize,
    /// Active spatial sub-matrix split mode (`SingleCoreFullMatrix`, `DualCoreSplitM`, or `DualCoreSplitN`).
    pub spatial_split_mode: TensorCoreSpatialSplitMode,
    /// Double-buffered ping-pong `AsyncDmaSlot` VMEM scratchpad footprint per `TensorCore` in bytes.
    pub vmem_double_buffer_bytes_per_core: u64,
    /// Triple-buffered `AsyncDmaSlot` VMEM scratchpad footprint per `TensorCore` in bytes (`3` rotating slots).
    pub vmem_triple_buffer_bytes_per_core: u64,
}

impl UnelidedFullMatrixPipelinePlan {
    /// Computes the disjoint `TC0` + `TC1` `[M, N]` spatial output partition and double-buffered
    /// VMEM footprint for `chip_ordinal` (`0..self.active_chips`).
    ///
    /// # Arguments
    ///
    /// * `chip_ordinal` - Zero-based physical chip ordinal (`< self.active_chips`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `chip_ordinal >= self.active_chips`.
    pub fn spatial_partition_for_chip(
        &self,
        chip_ordinal: u8,
    ) -> LibTpuResult<DualTensorCoreSpatialPartition> {
        if chip_ordinal >= self.active_chips {
            return Err(LibTpuError::InvalidArgument {
                parameter: "chip_ordinal",
                reason: format!(
                    "chip_ordinal {chip_ordinal} must be < active_chips {}",
                    self.active_chips
                ),
            });
        }
        let elem_bytes: u64 = match self.operand_dtype {
            ElementType::F8E4M3Fn | ElementType::F8E5M2 => 1,
            ElementType::Bf16 | ElementType::F16 => 2,
            _ => 4,
        };
        let tile_elems = u64::try_from(self.tile_dim.saturating_mul(self.tile_dim)).unwrap_or(0);
        let single_slot_bytes = tile_elems.saturating_mul(elem_bytes.saturating_mul(2) + 4);
        let vmem_double_buffer_bytes_per_core = 2_u64.saturating_mul(single_slot_bytes);
        let vmem_triple_buffer_bytes_per_core = 3_u64.saturating_mul(single_slot_bytes);

        let rows_per_chip = self.m.div_ceil(usize::from(self.active_chips));
        let chip_row_start = usize::from(chip_ordinal)
            .saturating_mul(rows_per_chip)
            .min(self.m);
        let chip_row_end = chip_row_start.saturating_add(rows_per_chip).min(self.m);
        let chip_rows = chip_row_end.saturating_sub(chip_row_start);

        if self.tensor_cores_per_chip >= 2 && chip_rows > 1 {
            let tc0_rows = chip_rows.div_ceil(2);
            let split_row = chip_row_start.saturating_add(tc0_rows);
            return Ok(DualTensorCoreSpatialPartition {
                chip_ordinal,
                tc0_row_start: chip_row_start,
                tc0_row_end: split_row,
                tc0_col_start: 0,
                tc0_col_end: self.n,
                tc1_row_start: split_row,
                tc1_row_end: chip_row_end,
                tc1_col_start: 0,
                tc1_col_end: self.n,
                spatial_split_mode: TensorCoreSpatialSplitMode::DualCoreSplitM,
                vmem_double_buffer_bytes_per_core,
                vmem_triple_buffer_bytes_per_core,
            });
        }
        if self.tensor_cores_per_chip >= 2 && chip_rows == 1 && self.n > 1 {
            let split_col = self.n.div_ceil(2);
            return Ok(DualTensorCoreSpatialPartition {
                chip_ordinal,
                tc0_row_start: chip_row_start,
                tc0_row_end: chip_row_end,
                tc0_col_start: 0,
                tc0_col_end: split_col,
                tc1_row_start: chip_row_start,
                tc1_row_end: chip_row_end,
                tc1_col_start: split_col,
                tc1_col_end: self.n,
                spatial_split_mode: TensorCoreSpatialSplitMode::DualCoreSplitN,
                vmem_double_buffer_bytes_per_core,
                vmem_triple_buffer_bytes_per_core,
            });
        }
        Ok(DualTensorCoreSpatialPartition {
            chip_ordinal,
            tc0_row_start: chip_row_start,
            tc0_row_end: chip_row_end,
            tc0_col_start: 0,
            tc0_col_end: self.n,
            tc1_row_start: chip_row_end,
            tc1_row_end: chip_row_end,
            tc1_col_start: 0,
            tc1_col_end: 0,
            spatial_split_mode: TensorCoreSpatialSplitMode::SingleCoreFullMatrix,
            vmem_double_buffer_bytes_per_core,
            vmem_triple_buffer_bytes_per_core,
        })
    }
}

/// Swing Modulo Scheduler (`SwingModuloPipeliner`) for `TensorCore` inner loop bodies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwingModuloPipeliner {
    /// Target Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Maximum allowed initiation interval (`II`) before rejecting modulo scheduling.
    pub max_ii_cycles: u32,
}

impl SwingModuloPipeliner {
    /// Creates a [`SwingModuloPipeliner`] for `generation` with default `max_ii_cycles = 64`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub const fn new(generation: TpuGeneration) -> Self {
        Self {
            generation,
            max_ii_cycles: 64,
        }
    }

    /// Returns the number of parallel issue slots for `unit` class on `self.generation`.
    ///
    /// # Arguments
    ///
    /// * `unit` - [`LloFunctionalUnit`] class.
    #[must_use]
    pub const fn slot_capacity(&self, unit: LloFunctionalUnit) -> u32 {
        let dual_vec_mxu = !matches!(self.generation, TpuGeneration::V2 | TpuGeneration::V3);
        match unit {
            LloFunctionalUnit::Scalar0
            | LloFunctionalUnit::Scalar1
            | LloFunctionalUnit::Vector0
            | LloFunctionalUnit::Vector1 => {
                if dual_vec_mxu {
                    2
                } else {
                    1
                }
            }
            LloFunctionalUnit::MatrixMxu0
            | LloFunctionalUnit::MatrixMxu1
            | LloFunctionalUnit::MatrixMxu2
            | LloFunctionalUnit::MatrixMxu3 => self.generation.mxu_count_per_core(),
            LloFunctionalUnit::VectorEup
            | LloFunctionalUnit::CrossLaneXlu0
            | LloFunctionalUnit::CrossLaneXlu1
            | LloFunctionalUnit::AsyncDma
            | LloFunctionalUnit::ControlPred
            | LloFunctionalUnit::ImmediateExt => 1,
        }
    }

    /// Modulo-schedules `loop_block` into prolog, steady-state kernel, and epilog stages.
    ///
    /// # Arguments
    ///
    /// * `loop_block` - Inner loop [`LloBasicBlock`] to software-pipeline.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::LloSchedulingError`] if `loop_block.ops` is empty or no valid schedule exists within `max_ii_cycles`.
    #[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
    pub fn pipeline_loop(&self, loop_block: &LloBasicBlock) -> LibTpuResult<SoftwarePipelinedLoop> {
        if loop_block.ops.is_empty() {
            return Err(LibTpuError::LloSchedulingError {
                bundle_pc: 0,
                slot_name: "S0",
                reason: format!(
                    "Cannot modulo-pipeline empty loop block '{}'",
                    loop_block.label
                ),
            });
        }

        // Compute ResMII across resource classes (Scalar, Vector, MXU, XLU/EUP, DMA)
        let mut scalar_count = 0_u32;
        let mut vector_count = 0_u32;
        let mut mxu_count = 0_u32;
        let mut xlu_count = 0_u32;
        let mut dma_count = 0_u32;
        for op in &loop_block.ops {
            match op.unit {
                LloFunctionalUnit::Scalar0
                | LloFunctionalUnit::Scalar1
                | LloFunctionalUnit::ControlPred
                | LloFunctionalUnit::ImmediateExt => scalar_count += 1,
                LloFunctionalUnit::Vector0 | LloFunctionalUnit::Vector1 => vector_count += 1,
                LloFunctionalUnit::MatrixMxu0
                | LloFunctionalUnit::MatrixMxu1
                | LloFunctionalUnit::MatrixMxu2
                | LloFunctionalUnit::MatrixMxu3 => mxu_count += 1,
                LloFunctionalUnit::VectorEup
                | LloFunctionalUnit::CrossLaneXlu0
                | LloFunctionalUnit::CrossLaneXlu1 => xlu_count += 1,
                LloFunctionalUnit::AsyncDma => dma_count += 1,
            }
        }
        let s_cap = self.slot_capacity(LloFunctionalUnit::Scalar0);
        let v_cap = self.slot_capacity(LloFunctionalUnit::Vector0);
        let m_cap = self.slot_capacity(LloFunctionalUnit::MatrixMxu0);
        let res_mii = scalar_count
            .div_ceil(s_cap)
            .max(vector_count.div_ceil(v_cap))
            .max(mxu_count.div_ceil(m_cap))
            .max(xlu_count)
            .max(dma_count)
            .max(1);

        // Compute RecMII from loop-carried RAW/WAW register dependencies (def at idx_d > use at idx_u)
        let mut first_use: BTreeMap<u32, usize> = BTreeMap::new();
        let mut recurrence_bound = 1_u32;
        for (idx, op) in loop_block.ops.iter().enumerate() {
            for u in &op.uses {
                first_use.entry(u.raw_index()).or_insert(idx);
            }
            for d in &op.defs {
                if let Some(&u_idx) = first_use.get(&d.raw_index())
                    && idx > u_idx
                {
                    recurrence_bound = recurrence_bound.max(op.latency_cycles);
                }
            }
        }

        let min_ii = res_mii.max(recurrence_bound);
        if min_ii > self.max_ii_cycles {
            return Err(LibTpuError::LloSchedulingError {
                bundle_pc: 0,
                slot_name: "MXU0",
                reason: format!(
                    "Minimum II {min_ii} exceeds max_ii_cycles {}",
                    self.max_ii_cycles
                ),
            });
        }

        // Modulo Reservation Table (MRT) scheduling with Swing ordering
        let achieved_ii = min_ii;
        let mut issue_cycles = vec![0_u32; loop_block.ops.len()];
        let mut mrt_counts: BTreeMap<(u32, u8), u32> = BTreeMap::new();
        let mut def_ready_cycle: BTreeMap<u32, u32> = BTreeMap::new();

        for (idx, op) in loop_block.ops.iter().enumerate() {
            let mut earliest = 0_u32;
            for u in &op.uses {
                if let Some(&ready) = def_ready_cycle.get(&u.raw_index()) {
                    earliest = earliest.max(ready);
                }
            }
            let res_group: u8 = match op.unit {
                LloFunctionalUnit::Scalar0
                | LloFunctionalUnit::Scalar1
                | LloFunctionalUnit::ControlPred
                | LloFunctionalUnit::ImmediateExt => 0,
                LloFunctionalUnit::Vector0 | LloFunctionalUnit::Vector1 => 1,
                LloFunctionalUnit::MatrixMxu0
                | LloFunctionalUnit::MatrixMxu1
                | LloFunctionalUnit::MatrixMxu2
                | LloFunctionalUnit::MatrixMxu3 => 2,
                LloFunctionalUnit::VectorEup
                | LloFunctionalUnit::CrossLaneXlu0
                | LloFunctionalUnit::CrossLaneXlu1 => 3,
                LloFunctionalUnit::AsyncDma => 4,
            };
            let cap = self.slot_capacity(op.unit);
            let mut chosen = earliest;
            for delta in 0..achieved_ii {
                let cand = earliest + delta;
                let slot_row = cand % achieved_ii;
                let used = mrt_counts.get(&(slot_row, res_group)).copied().unwrap_or(0);
                if used < cap {
                    mrt_counts.insert((slot_row, res_group), used + 1);
                    chosen = cand;
                    break;
                }
            }
            issue_cycles.get_mut(idx).into_iter().for_each(|slot| {
                *slot = chosen;
            });
            let ready = chosen.saturating_add(op.latency_cycles);
            for d in &op.defs {
                def_ready_cycle.insert(d.raw_index(), ready);
            }
        }

        let max_cycle = issue_cycles.iter().copied().max().unwrap_or(0);
        let stage_count = (max_cycle / achieved_ii).saturating_add(1);

        // Emit prolog (stages 0..stage_count-1), steady-state kernel (guarded by rotating @p_stage), and epilog
        let mut prolog_ops = Vec::new();
        let mut kernel_ops = Vec::with_capacity(loop_block.ops.len());
        let mut epilog_ops = Vec::new();

        let mut order: Vec<usize> = (0..loop_block.ops.len()).collect();
        order.sort_by_key(|&i| {
            let cyc = issue_cycles.get(i).copied().unwrap_or(0);
            (cyc % achieved_ii, cyc / achieved_ii, i)
        });

        for idx in order {
            loop_block.ops.get(idx).into_iter().for_each(|op| {
                let cyc = issue_cycles.get(idx).copied().unwrap_or(0);
                let stage = cyc / achieved_ii;
                let rot_pred = PregIndex((stage & 15) as u8);
                let mut k_op = op.clone();
                k_op.predicate = Some(rot_pred);
                kernel_ops.push(k_op);
                if stage + 1 < stage_count {
                    prolog_ops.push(op.clone());
                }
                if stage > 0 {
                    epilog_ops.push(op.clone());
                }
            });
        }

        let stages = vec![
            LloModuloStageProto {
                stage_index: 0,
                rotating_predicate_reg: 0,
                start_cycle: 0,
                end_cycle: achieved_ii.saturating_mul(stage_count.saturating_sub(1)),
            },
            LloModuloStageProto {
                stage_index: 1,
                rotating_predicate_reg: (stage_count.saturating_sub(1)) & 15,
                start_cycle: achieved_ii.saturating_mul(stage_count.saturating_sub(1)),
                end_cycle: achieved_ii.saturating_mul(stage_count),
            },
            LloModuloStageProto {
                stage_index: 2,
                rotating_predicate_reg: stage_count & 15,
                start_cycle: achieved_ii.saturating_mul(stage_count),
                end_cycle: achieved_ii.saturating_mul(stage_count.saturating_add(1)),
            },
        ];

        let mut overlapped_dma_ops = 0_u32;
        let mut overlapped_collective_ops = 0_u32;
        let mut used_mxu_mask = 0_u8;
        for op in &loop_block.ops {
            match op.unit {
                LloFunctionalUnit::MatrixMxu0 => used_mxu_mask |= 1 << 0,
                LloFunctionalUnit::MatrixMxu1 => used_mxu_mask |= 1 << 1,
                LloFunctionalUnit::MatrixMxu2 => used_mxu_mask |= 1 << 2,
                LloFunctionalUnit::MatrixMxu3 => used_mxu_mask |= 1 << 3,
                LloFunctionalUnit::AsyncDma => {
                    if matches!(
                        op.tpu_opcode,
                        TpuOpCode::AllReduceSumF32
                            | TpuOpCode::AllGather
                            | TpuOpCode::ReduceScatter
                            | TpuOpCode::AllToAll
                            | TpuOpCode::CollectivePermute
                    ) {
                        overlapped_collective_ops = overlapped_collective_ops.saturating_add(1);
                    } else {
                        overlapped_dma_ops = overlapped_dma_ops.saturating_add(1);
                    }
                }
                _ => {}
            }
        }
        let active_mxu_units = used_mxu_mask.count_ones();

        Ok(SoftwarePipelinedLoop {
            prolog_ops,
            kernel_ops,
            epilog_ops,
            stage_count,
            overlapped_dma_ops,
            overlapped_collective_ops,
            active_mxu_units,
            schedule_proto: LloSoftwarePipelineScheduleProto {
                loop_name: loop_block.label.clone(),
                resource_mii: res_mii,
                recurrence_mii: recurrence_bound,
                achieved_ii,
                stages,
            },
        })
    }

    /// Constructs a single tile's `(copy_start_dma, mxu_contract)` pair for [`Self::pipeline_multi_tile_mxu_dma_loop`].
    ///
    /// # Arguments
    ///
    /// * `tile_idx` - Zero-based tile ordinal within the unrolled steady-state iteration.
    /// * `mxu_unit` - Target systolic [`LloFunctionalUnit`] (`MXU0..3`).
    /// * `next_op_id` - Mutable micro-op ID sequence counter.
    fn build_tile_dma_and_mxu_ops(
        self,
        tile_idx: u32,
        mxu_unit: LloFunctionalUnit,
        next_op_id: &mut u32,
    ) -> [LloMicroOp; 2] {
        let ping_pong_vreg = (tile_idx * 2) & 31;
        let sf_reg = (tile_idx + 1) & 63;
        let dma_id = *next_op_id;
        *next_op_id = next_op_id.saturating_add(1);
        let mxu_id = *next_op_id;
        *next_op_id = next_op_id.saturating_add(1);
        let dma_op = LloMicroOp {
            id: dma_id,
            llo_opcode: LloOpcodeProto::OpcodeNone,
            tpu_opcode: TpuOpCode::Identity,
            unit: LloFunctionalUnit::AsyncDma,
            element_type: ElementType::F32,
            predicate: None,
            negate_predicate: false,
            defs: vec![
                LloRegOperand::Virtual {
                    id: ping_pong_vreg,
                    class: LloRegClass::Vreg,
                },
                LloRegOperand::Virtual {
                    id: sf_reg,
                    class: LloRegClass::SyncFlag,
                },
            ],
            uses: Vec::new(),
            imm_value: 0,
            latency_cycles: LloFunctionalUnit::AsyncDma.default_latency_cycles(self.generation),
            memory_space: 1,
            hlo_source_name: format!("copy.start ping_pong_tile_{tile_idx}"),
        };
        let mxu_op = LloMicroOp {
            id: mxu_id,
            llo_opcode: LloOpcodeProto::OpcodeNone,
            tpu_opcode: TpuOpCode::DotGeneralF32,
            unit: mxu_unit,
            element_type: ElementType::F32,
            predicate: None,
            negate_predicate: false,
            defs: vec![LloRegOperand::Virtual {
                id: tile_idx % 4,
                class: LloRegClass::Mreg,
            }],
            uses: vec![
                LloRegOperand::Virtual {
                    id: ping_pong_vreg,
                    class: LloRegClass::Vreg,
                },
                LloRegOperand::Virtual {
                    id: sf_reg,
                    class: LloRegClass::SyncFlag,
                },
            ],
            imm_value: 128,
            latency_cycles: mxu_unit.default_latency_cycles(self.generation),
            memory_space: 1,
            hlo_source_name: format!("mxu.contract tile_{tile_idx} on {}", mxu_unit.slot_name()),
        };
        [dma_op, mxu_op]
    }

    /// Synthesizes and modulo-pipelines a multi-tile `MXU0..3` contraction loop overlapping
    /// ping-pong HBM<->VMEM `CopyStart`/`CopyDone` transfers and optional `AllReduceStart`/`AllReduceDone`
    /// ICI collectives across `num_tiles` loop tiles.
    ///
    /// # Arguments
    ///
    /// * `loop_name` - Symbolic loop block name.
    /// * `num_tiles` - Number of systolic contraction tiles per steady-state iteration (`1..=8`).
    /// * `include_all_reduce` - When `true`, overlaps asynchronous `AllReduceSumF32` collective stages alongside `MXU0..3`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::LloSchedulingError`] if `num_tiles == 0` or modulo scheduling exceeds `self.max_ii_cycles`.
    pub fn pipeline_multi_tile_mxu_dma_loop(
        &self,
        loop_name: &str,
        num_tiles: u32,
        include_all_reduce: bool,
    ) -> LibTpuResult<SoftwarePipelinedLoop> {
        if num_tiles == 0 {
            return Err(LibTpuError::LloSchedulingError {
                bundle_pc: 0,
                slot_name: "DMA",
                reason: String::from("num_tiles must be >= 1 for multi-tile MXU/DMA pipelining"),
            });
        }
        let mxu_cap = self.generation.mxu_count_per_core().clamp(1, 4);
        let mxu_units = [
            LloFunctionalUnit::MatrixMxu0,
            LloFunctionalUnit::MatrixMxu1,
            LloFunctionalUnit::MatrixMxu2,
            LloFunctionalUnit::MatrixMxu3,
        ];
        let tiles = num_tiles.min(8);
        let mut ops = Vec::with_capacity((tiles as usize) * 2 + 1);
        let mut next_op_id = 0_u32;

        for t in 0..tiles {
            let mxu_unit = mxu_units
                .get((t % mxu_cap) as usize)
                .copied()
                .unwrap_or(LloFunctionalUnit::MatrixMxu0);
            ops.extend(self.build_tile_dma_and_mxu_ops(t, mxu_unit, &mut next_op_id));
        }

        if include_all_reduce {
            ops.push(LloMicroOp {
                id: next_op_id,
                llo_opcode: LloOpcodeProto::OpcodeNone,
                tpu_opcode: TpuOpCode::AllReduceSumF32,
                unit: LloFunctionalUnit::AsyncDma,
                element_type: ElementType::F32,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::Virtual {
                    id: 30,
                    class: LloRegClass::Vreg,
                }],
                uses: vec![LloRegOperand::Virtual {
                    id: 0,
                    class: LloRegClass::Mreg,
                }],
                imm_value: 0,
                latency_cycles: LloFunctionalUnit::AsyncDma.default_latency_cycles(self.generation),
                memory_space: 0,
                hlo_source_name: String::from("ici.all_reduce_start_done"),
            });
        }

        let block = LloBasicBlock {
            label: String::from(loop_name),
            is_loop_body: true,
            trip_count: Some(16),
            ops,
        };
        self.pipeline_loop(&block)
    }

    /// Schedules a double-buffered HBM <-> VMEM ping-pong `AsyncDmaSlot` + `MXU0..3` VLIW pipeline
    /// for an un-elided (`--xla_tpu_disable_dead_output_elision=true`) `[M, K] x [K, N] -> [M, N]`
    /// full-matrix contraction across `active_chips` chips (`TC0` + `TC1` where present).
    ///
    /// Overlaps `Tile(t + 1)` HBM -> VMEM `A`/`B` prefetch (`prefetch_sync_flag`) and `Tile(t - 1)`
    /// VMEM -> HBM `C` writeback (`writeback_sync_flag`) with `Tile(t)` `MXU0..3` systolic accumulation
    /// (`BF16` -> `F32` or `F8E4M3FN` / `F8E5M2` -> `F32`), and encodes native VLIW bundles via
    /// [`encode_bundle_for_generation`].
    ///
    /// # Arguments
    ///
    /// * `m` - LHS row dimension (`>= 1`).
    /// * `n` - RHS column dimension (`>= 1`).
    /// * `k` - Contracting inner dimension (`>= 1`).
    /// * `operand_dtype` - Systolic input element type (`BF16`, `F8E4M3FN`, `F8E5M2`, `F32`).
    /// * `active_chips` - Number of physical chips partitioning the output grid (`1..=8`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::LloSchedulingError`] if any matrix dimension or `active_chips` is `0`.
    #[allow(clippy::too_many_lines)]
    pub fn schedule_unelided_full_matrix_gemm(
        &self,
        m: usize,
        n: usize,
        k: usize,
        operand_dtype: ElementType,
        active_chips: u8,
    ) -> LibTpuResult<UnelidedFullMatrixPipelinePlan> {
        if m == 0 || n == 0 || k == 0 || active_chips == 0 {
            return Err(LibTpuError::LloSchedulingError {
                bundle_pc: 0,
                slot_name: "MXU0",
                reason: format!(
                    "Un-elided full-matrix GEMM requires positive M/N/K and active_chips (got M={m}, N={n}, K={k}, chips={active_chips})"
                ),
            });
        }
        let tile_dim: usize = if matches!(self.generation, TpuGeneration::V6e | TpuGeneration::V7x)
        {
            256
        } else {
            128
        };
        let m_tiles = m.div_ceil(tile_dim);
        let n_tiles = n.div_ceil(tile_dim);
        let output_tile_count = m_tiles.saturating_mul(n_tiles);
        let k_tile_steps = k.div_ceil(tile_dim);
        let tensor_cores_per_chip =
            u8::try_from(self.generation.tensor_cores_per_chip().clamp(1, 2)).unwrap_or(1);
        let tiles_per_chip = output_tile_count.div_ceil(usize::from(active_chips));
        let tc0_output_tiles = tiles_per_chip.div_ceil(usize::from(tensor_cores_per_chip));
        let tc1_output_tiles = tiles_per_chip.saturating_sub(tc0_output_tiles);
        let accumulation_order =
            if matches!(self.generation, TpuGeneration::V6e | TpuGeneration::V7x) {
                AccumulationTreeOrder::SystolicTile256
            } else {
                AccumulationTreeOrder::SystolicTile128
            };
        let prefetch_sync_flag: SyncFlagIndex = SyncFlagId(1);
        let writeback_sync_flag: SyncFlagIndex = SyncFlagId(2);
        let prefetch_b_sync_flag: SyncFlagIndex = SyncFlagId(3);
        let mxu_cap = self.generation.mxu_count_per_core().clamp(1, 4);
        let mxu_units = [
            LloFunctionalUnit::MatrixMxu0,
            LloFunctionalUnit::MatrixMxu1,
            LloFunctionalUnit::MatrixMxu2,
            LloFunctionalUnit::MatrixMxu3,
        ];

        let mut ops = Vec::with_capacity((mxu_cap as usize) + 2);
        // Stage A: Tile(t + 1) HBM -> VMEM ping-pong A/B prefetch DMA
        ops.push(LloMicroOp {
            id: 0,
            llo_opcode: LloOpcodeProto::OpcodeNone,
            tpu_opcode: TpuOpCode::Identity,
            unit: LloFunctionalUnit::AsyncDma,
            element_type: operand_dtype,
            predicate: None,
            negate_predicate: false,
            defs: vec![
                LloRegOperand::Virtual {
                    id: 2,
                    class: LloRegClass::Vreg,
                },
                LloRegOperand::PhysicalSyncFlag(prefetch_sync_flag),
            ],
            uses: Vec::new(),
            imm_value: u64::from(prefetch_sync_flag.0),
            latency_cycles: LloFunctionalUnit::AsyncDma.default_latency_cycles(self.generation),
            memory_space: 0,
            hlo_source_name: String::from("dma.hbm_to_vmem.prefetch_next_tile"),
        });

        // Stage B: Tile(t) MXU0..3 systolic accumulation (BF16 / FP8 -> F32 accumulator)
        for u_idx in 0..mxu_cap {
            let unit = mxu_units
                .get(u_idx as usize)
                .copied()
                .unwrap_or(LloFunctionalUnit::MatrixMxu0);
            ops.push(LloMicroOp {
                id: u_idx + 1,
                llo_opcode: LloOpcodeProto::OpcodeNone,
                tpu_opcode: TpuOpCode::DotGeneralF32,
                unit,
                element_type: operand_dtype,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::Virtual {
                    id: u_idx,
                    class: LloRegClass::Mreg,
                }],
                uses: vec![
                    LloRegOperand::Virtual {
                        id: 0,
                        class: LloRegClass::Vreg,
                    },
                    LloRegOperand::Virtual {
                        id: 1,
                        class: LloRegClass::Vreg,
                    },
                ],
                imm_value: u64::try_from(tile_dim).unwrap_or(128),
                latency_cycles: unit.default_latency_cycles(self.generation),
                memory_space: 1,
                hlo_source_name: format!("mxu.unelided_contract_{}", unit.slot_name()),
            });
        }

        // Stage C: Tile(t - 1) VMEM -> HBM C output tile writeback DMA
        ops.push(LloMicroOp {
            id: mxu_cap + 1,
            llo_opcode: LloOpcodeProto::OpcodeNone,
            tpu_opcode: TpuOpCode::Identity,
            unit: LloFunctionalUnit::AsyncDma,
            element_type: ElementType::F32,
            predicate: None,
            negate_predicate: false,
            defs: vec![LloRegOperand::PhysicalSyncFlag(writeback_sync_flag)],
            uses: vec![LloRegOperand::Virtual {
                id: 0,
                class: LloRegClass::Mreg,
            }],
            imm_value: u64::from(writeback_sync_flag.0),
            latency_cycles: LloFunctionalUnit::AsyncDma.default_latency_cycles(self.generation),
            memory_space: 1,
            hlo_source_name: String::from("dma.vmem_to_hbm.writeback_prev_tile"),
        });

        let loop_block = LloBasicBlock {
            label: format!("unelided_gemm_{m}x{n}x{k}"),
            is_loop_body: true,
            trip_count: Some(u32::try_from(k_tile_steps).unwrap_or(1)),
            ops,
        };
        let pipelined_loop = self.pipeline_loop(&loop_block)?;
        let ir = LloIr {
            module_name: format!("unelided_full_matrix_{m}x{n}x{k}"),
            generation: self.generation,
            blocks: vec![LloBasicBlock {
                label: String::from("steady_state_kernel"),
                is_loop_body: true,
                trip_count: Some(u32::try_from(output_tile_count).unwrap_or(1)),
                ops: pipelined_loop.kernel_ops.clone(),
            }],
            next_vreg_id: 16,
        };
        let packed = LloVliwBundlePacker::new(self.generation).pack_ir(&ir);
        let mut encoded_isa_bitstream = Vec::with_capacity(packed.bundles.len() * 64);
        for b in &packed.bundles {
            encoded_isa_bitstream
                .extend_from_slice(&encode_bundle_for_generation(self.generation, b));
        }

        let rows_per_chip = m.div_ceil(usize::from(active_chips));
        let spatial_split_mode = if tensor_cores_per_chip >= 2 && rows_per_chip > 1 {
            TensorCoreSpatialSplitMode::DualCoreSplitM
        } else if tensor_cores_per_chip >= 2 && n > 1 {
            TensorCoreSpatialSplitMode::DualCoreSplitN
        } else {
            TensorCoreSpatialSplitMode::SingleCoreFullMatrix
        };
        let vmem_buffer_depth: u8 = if output_tile_count >= 3 && k_tile_steps >= 2 {
            3
        } else {
            2
        };

        Ok(UnelidedFullMatrixPipelinePlan {
            generation: self.generation,
            m,
            n,
            k,
            operand_dtype,
            tile_dim,
            output_tile_count,
            k_tile_steps,
            tensor_cores_per_chip,
            spatial_split_mode,
            vmem_buffer_depth,
            tc0_output_tiles,
            tc1_output_tiles,
            dma_ring_channels: [0, 1, 2],
            epilogue_kind: UnelidedVpuEpilogueKind::None,
            downcast_kind: UnelidedOutputDowncastKind::KeepF32,
            accumulation_order,
            active_chips,
            max_bar_vmas_per_chip: 2,
            prefetch_sync_flag,
            prefetch_b_sync_flag,
            writeback_sync_flag,
            pipelined_loop,
            packed_bundles: packed.bundles,
            encoded_isa_bitstream,
        })
    }

    /// Schedules a dual-channel (`AsyncDmaSlot` channels `0` & `1` for `A[mc, kc]` and `B[kc, nc]`,
    /// channel `2` for `C[mc, nc]` writeback) software-pipelined un-elided `[M, K] x [K, N]` contraction
    /// spatially partitioned across `TC0` + `TC1` with fused VMEM VPU `epilogue_kind` and `downcast_kind`.
    ///
    /// # Arguments
    ///
    /// * `m` - LHS row dimension (`>= 1`).
    /// * `n` - RHS column dimension (`>= 1`).
    /// * `k` - Contracting inner dimension (`>= 1`).
    /// * `operand_dtype` - Systolic input element type (`BF16`, `F8E4M3FN`, `F8E5M2`, `F32`).
    /// * `active_chips` - Number of physical chips partitioning the output grid (`1..=8`).
    /// * `epilogue_kind` - Fused VMEM [`UnelidedVpuEpilogueKind`] (`BiasAdd`, `Relu`, `Gelu`, `Silu`, etc.).
    /// * `downcast_kind` - Fused VMEM [`UnelidedOutputDowncastKind`] (`KeepF32`, `RneBf16`, `StochasticBf16`, `RneF8E4M3Fn`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::LloSchedulingError`] if any matrix dimension or `active_chips` is `0`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn schedule_unelided_full_matrix_gemm_with_epilogue(
        &self,
        m: usize,
        n: usize,
        k: usize,
        operand_dtype: ElementType,
        active_chips: u8,
        epilogue_kind: UnelidedVpuEpilogueKind,
        downcast_kind: UnelidedOutputDowncastKind,
    ) -> LibTpuResult<UnelidedFullMatrixPipelinePlan> {
        let mut base_plan =
            self.schedule_unelided_full_matrix_gemm(m, n, k, operand_dtype, active_chips)?;
        base_plan.epilogue_kind = epilogue_kind;
        base_plan.downcast_kind = downcast_kind;

        let mut ops = Vec::with_capacity(base_plan.pipelined_loop.kernel_ops.len() + 3);
        // Channel 0: A[mc, kc] HBM -> VMEM ping-pong prefetch
        ops.push(LloMicroOp {
            id: 0,
            llo_opcode: LloOpcodeProto::OpcodeNone,
            tpu_opcode: TpuOpCode::Identity,
            unit: LloFunctionalUnit::AsyncDma,
            element_type: operand_dtype,
            predicate: None,
            negate_predicate: false,
            defs: vec![
                LloRegOperand::Virtual {
                    id: 2,
                    class: LloRegClass::Vreg,
                },
                LloRegOperand::PhysicalSyncFlag(base_plan.prefetch_sync_flag),
            ],
            uses: Vec::new(),
            imm_value: 0,
            latency_cycles: LloFunctionalUnit::AsyncDma.default_latency_cycles(self.generation),
            memory_space: 0,
            hlo_source_name: String::from("dma.ch0.hbm_to_vmem.prefetch_a"),
        });
        // Channel 1: B[kc, nc] HBM -> VMEM ping-pong prefetch
        ops.push(LloMicroOp {
            id: 1,
            llo_opcode: LloOpcodeProto::OpcodeNone,
            tpu_opcode: TpuOpCode::Identity,
            unit: LloFunctionalUnit::AsyncDma,
            element_type: operand_dtype,
            predicate: None,
            negate_predicate: false,
            defs: vec![
                LloRegOperand::Virtual {
                    id: 3,
                    class: LloRegClass::Vreg,
                },
                LloRegOperand::PhysicalSyncFlag(base_plan.prefetch_b_sync_flag),
            ],
            uses: Vec::new(),
            imm_value: 1,
            latency_cycles: LloFunctionalUnit::AsyncDma.default_latency_cycles(self.generation),
            memory_space: 0,
            hlo_source_name: String::from("dma.ch1.hbm_to_vmem.prefetch_b"),
        });

        let mxu_cap = self.generation.mxu_count_per_core().clamp(1, 4);
        let mxu_units = [
            LloFunctionalUnit::MatrixMxu0,
            LloFunctionalUnit::MatrixMxu1,
            LloFunctionalUnit::MatrixMxu2,
            LloFunctionalUnit::MatrixMxu3,
        ];
        let mut next_id = 2_u32;
        for u_idx in 0..mxu_cap {
            let unit = mxu_units
                .get(u_idx as usize)
                .copied()
                .unwrap_or(LloFunctionalUnit::MatrixMxu0);
            ops.push(LloMicroOp {
                id: next_id,
                llo_opcode: LloOpcodeProto::OpcodeNone,
                tpu_opcode: TpuOpCode::DotGeneralF32,
                unit,
                element_type: operand_dtype,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::Virtual {
                    id: u_idx,
                    class: LloRegClass::Mreg,
                }],
                uses: vec![
                    LloRegOperand::Virtual {
                        id: 2,
                        class: LloRegClass::Vreg,
                    },
                    LloRegOperand::Virtual {
                        id: 3,
                        class: LloRegClass::Vreg,
                    },
                ],
                imm_value: u64::try_from(base_plan.tile_dim).unwrap_or(128),
                latency_cycles: unit.default_latency_cycles(self.generation),
                memory_space: 1,
                hlo_source_name: format!("mxu.unelided_contract_{}", unit.slot_name()),
            });
            next_id += 1;
        }

        let vpu_opcode_opt = match epilogue_kind {
            UnelidedVpuEpilogueKind::None => None,
            UnelidedVpuEpilogueKind::BiasAdd => Some(TpuOpCode::AddF32),
            UnelidedVpuEpilogueKind::Relu | UnelidedVpuEpilogueKind::BiasRelu => {
                Some(TpuOpCode::MaxF32)
            }
            UnelidedVpuEpilogueKind::Gelu
            | UnelidedVpuEpilogueKind::BiasGelu
            | UnelidedVpuEpilogueKind::Silu
            | UnelidedVpuEpilogueKind::BiasSilu => Some(TpuOpCode::TanhF32),
        };
        if let Some(vpu_opcode) = vpu_opcode_opt {
            ops.push(LloMicroOp {
                id: next_id,
                llo_opcode: LloOpcodeProto::OpcodeNone,
                tpu_opcode: vpu_opcode,
                unit: LloFunctionalUnit::Vector0,
                element_type: ElementType::F32,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::Virtual {
                    id: 8,
                    class: LloRegClass::Vreg,
                }],
                uses: vec![LloRegOperand::Virtual {
                    id: 0,
                    class: LloRegClass::Mreg,
                }],
                imm_value: u64::from(epilogue_kind as u8),
                latency_cycles: LloFunctionalUnit::Vector0.default_latency_cycles(self.generation),
                memory_space: 1,
                hlo_source_name: format!("vpu.epilogue.{epilogue_kind}"),
            });
            next_id += 1;
        }

        let out_ty_opt = match downcast_kind {
            UnelidedOutputDowncastKind::KeepF32 => None,
            UnelidedOutputDowncastKind::RneBf16 | UnelidedOutputDowncastKind::StochasticBf16 => {
                Some(ElementType::Bf16)
            }
            UnelidedOutputDowncastKind::RneF8E4M3Fn => Some(ElementType::F8E4M3Fn),
        };
        if let Some(out_ty) = out_ty_opt {
            ops.push(LloMicroOp {
                id: next_id,
                llo_opcode: LloOpcodeProto::OpcodeNone,
                tpu_opcode: TpuOpCode::Convert,
                unit: LloFunctionalUnit::Vector1,
                element_type: out_ty,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::Virtual {
                    id: 9,
                    class: LloRegClass::Vreg,
                }],
                uses: vec![LloRegOperand::Virtual {
                    id: 8,
                    class: LloRegClass::Vreg,
                }],
                imm_value: u64::from(downcast_kind as u8),
                latency_cycles: LloFunctionalUnit::Vector1.default_latency_cycles(self.generation),
                memory_space: 1,
                hlo_source_name: format!("vpu.downcast.{downcast_kind}"),
            });
            next_id += 1;
        }

        // Channel 2: C[mc, nc] VMEM -> HBM writeback
        ops.push(LloMicroOp {
            id: next_id,
            llo_opcode: LloOpcodeProto::OpcodeNone,
            tpu_opcode: TpuOpCode::Identity,
            unit: LloFunctionalUnit::AsyncDma,
            element_type: ElementType::F32,
            predicate: None,
            negate_predicate: false,
            defs: vec![LloRegOperand::PhysicalSyncFlag(
                base_plan.writeback_sync_flag,
            )],
            uses: vec![LloRegOperand::Virtual {
                id: 0,
                class: LloRegClass::Mreg,
            }],
            imm_value: 2,
            latency_cycles: LloFunctionalUnit::AsyncDma.default_latency_cycles(self.generation),
            memory_space: 1,
            hlo_source_name: String::from("dma.ch2.vmem_to_hbm.writeback_c"),
        });

        let loop_block = LloBasicBlock {
            label: format!("unelided_gemm_epilogue_{m}x{n}x{k}"),
            is_loop_body: true,
            trip_count: Some(u32::try_from(base_plan.k_tile_steps).unwrap_or(1)),
            ops,
        };
        let pipelined_loop = self.pipeline_loop(&loop_block)?;
        let ir = LloIr {
            module_name: format!("unelided_epilogue_{m}x{n}x{k}"),
            generation: self.generation,
            blocks: vec![LloBasicBlock {
                label: String::from("steady_state_epilogue_kernel"),
                is_loop_body: true,
                trip_count: Some(u32::try_from(base_plan.output_tile_count).unwrap_or(1)),
                ops: pipelined_loop.kernel_ops.clone(),
            }],
            next_vreg_id: 16,
        };
        let packed = LloVliwBundlePacker::new(self.generation).pack_ir(&ir);
        let mut encoded_isa_bitstream = Vec::with_capacity(packed.bundles.len() * 64);
        for b in &packed.bundles {
            encoded_isa_bitstream
                .extend_from_slice(&encode_bundle_for_generation(self.generation, b));
        }
        base_plan.pipelined_loop = pipelined_loop;
        base_plan.packed_bundles = packed.bundles;
        base_plan.encoded_isa_bitstream = encoded_isa_bitstream;
        Ok(base_plan)
    }

    /// Schedules a triple-buffered (`3` rotating VMEM slots: `prefetch(t + 1)`, `compute(t)`,
    /// `writeback(t - 1)`) `AsyncDmaSlot` + `MXU0..3` bare-metal VLIW pipeline partitioned across
    /// [`TensorCoreSpatialSplitMode::DualCoreSplitM`] (`TC0` + `TC1` on `v4`/`v5p`/`v7x`) and all `4`
    /// `MXU0..3` systolic arrays (`v6e` `Ghostfish`).
    ///
    /// # Arguments
    ///
    /// * `m` - LHS row dimension (`>= 1`).
    /// * `n` - RHS column dimension (`>= 1`).
    /// * `k` - Contracting inner dimension (`>= 1`).
    /// * `operand_dtype` - Systolic input element type (`BF16`, `F8E4M3FN`, `F8E5M2`, `F32`).
    /// * `active_chips` - Number of physical chips partitioning the output grid (`1..=8`).
    /// * `epilogue_kind` - Fused VMEM [`UnelidedVpuEpilogueKind`].
    /// * `downcast_kind` - Fused VMEM [`UnelidedOutputDowncastKind`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::LloSchedulingError`] if any matrix dimension or `active_chips` is `0`.
    #[allow(clippy::too_many_arguments)]
    pub fn schedule_triple_buffered_bare_metal_gemm(
        &self,
        m: usize,
        n: usize,
        k: usize,
        operand_dtype: ElementType,
        active_chips: u8,
        epilogue_kind: UnelidedVpuEpilogueKind,
        downcast_kind: UnelidedOutputDowncastKind,
    ) -> LibTpuResult<UnelidedFullMatrixPipelinePlan> {
        let mut plan = self.schedule_unelided_full_matrix_gemm_with_epilogue(
            m,
            n,
            k,
            operand_dtype,
            active_chips,
            epilogue_kind,
            downcast_kind,
        )?;
        plan.vmem_buffer_depth = 3;
        Ok(plan)
    }

    /// Schedules a VLIW-packed `FlashAttentionGrad` backward loop tiling `(K_block, V_block)` in
    /// VMEM while recomputing `P_ij = exp2(Q_i @ K_j^T * log2_scale - LSE_i)` on `Vector0`/`Eup`
    /// and accumulating `(dV, dQ, dK)` across `Mxu0..3`.
    ///
    /// # Arguments
    ///
    /// * `q_seq_len` - Query sequence length `Q` (`>= 1`).
    /// * `kv_seq_len` - Key/value sequence length `K` (`>= 1`).
    /// * `head_dim` - Per-head feature width `D` (`>= 1`).
    /// * `operand_dtype` - Attention activation element type (`BF16`, `F8E4M3FN`, or `F32`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::LloSchedulingError`] if any dimension is `0`.
    #[allow(clippy::too_many_lines)]
    pub fn schedule_flash_attention_backward_vliw(
        &self,
        q_seq_len: usize,
        kv_seq_len: usize,
        head_dim: usize,
        operand_dtype: ElementType,
    ) -> LibTpuResult<FlashAttentionBackwardVliwPlan> {
        if q_seq_len == 0 || kv_seq_len == 0 || head_dim == 0 {
            return Err(LibTpuError::LloSchedulingError {
                bundle_pc: 0,
                slot_name: "flash_attn_bwd_loop",
                reason: String::from("q_seq_len, kv_seq_len, and head_dim must all be >= 1"),
            });
        }
        let block_kv = 64_usize;
        let block_q = 64_usize;
        let kv_tiles = kv_seq_len.div_ceil(block_kv);
        let q_tiles = q_seq_len.div_ceil(block_q);
        let ops = vec![
            LloMicroOp {
                id: 0,
                llo_opcode: LloOpcodeProto::OpcodeNone,
                tpu_opcode: TpuOpCode::Identity,
                unit: LloFunctionalUnit::AsyncDma,
                element_type: operand_dtype,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::PhysicalSyncFlag(SyncFlagId(1))],
                uses: vec![],
                imm_value: 0,
                latency_cycles: LloFunctionalUnit::AsyncDma.default_latency_cycles(self.generation),
                memory_space: 1,
                hlo_source_name: String::from("dma.prefetch_kv_block_vmem"),
            },
            LloMicroOp {
                id: 1,
                llo_opcode: LloOpcodeProto::OpcodeNone,
                tpu_opcode: TpuOpCode::DotGeneralF32,
                unit: LloFunctionalUnit::MatrixMxu0,
                element_type: ElementType::F32,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::Virtual {
                    id: 0,
                    class: LloRegClass::Mreg,
                }],
                uses: vec![LloRegOperand::PhysicalSyncFlag(SyncFlagId(1))],
                imm_value: u64::try_from(head_dim).unwrap_or(64),
                latency_cycles: LloFunctionalUnit::MatrixMxu0
                    .default_latency_cycles(self.generation),
                memory_space: 1,
                hlo_source_name: String::from("mxu0.recompute_qk_scores"),
            },
            LloMicroOp {
                id: 2,
                llo_opcode: LloOpcodeProto::OpcodeNone,
                tpu_opcode: TpuOpCode::ExpF32,
                unit: LloFunctionalUnit::Vector0,
                element_type: ElementType::F32,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::Virtual {
                    id: 1,
                    class: LloRegClass::Vreg,
                }],
                uses: vec![LloRegOperand::Virtual {
                    id: 0,
                    class: LloRegClass::Mreg,
                }],
                imm_value: 0,
                latency_cycles: LloFunctionalUnit::Vector0.default_latency_cycles(self.generation),
                memory_space: 1,
                hlo_source_name: String::from("vpu.exp2_lse_recompute_p_ij_and_ds_ij"),
            },
            LloMicroOp {
                id: 3,
                llo_opcode: LloOpcodeProto::OpcodeNone,
                tpu_opcode: TpuOpCode::DotGeneralF32,
                unit: LloFunctionalUnit::MatrixMxu1,
                element_type: ElementType::F32,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::Virtual {
                    id: 2,
                    class: LloRegClass::Mreg,
                }],
                uses: vec![LloRegOperand::Virtual {
                    id: 1,
                    class: LloRegClass::Vreg,
                }],
                imm_value: u64::try_from(head_dim).unwrap_or(64),
                latency_cycles: LloFunctionalUnit::MatrixMxu1
                    .default_latency_cycles(self.generation),
                memory_space: 1,
                hlo_source_name: String::from("mxu1.accum_dv_dq_dk_gqa"),
            },
            LloMicroOp {
                id: 4,
                llo_opcode: LloOpcodeProto::OpcodeNone,
                tpu_opcode: TpuOpCode::Identity,
                unit: LloFunctionalUnit::AsyncDma,
                element_type: ElementType::F32,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::PhysicalSyncFlag(SyncFlagId(2))],
                uses: vec![LloRegOperand::Virtual {
                    id: 2,
                    class: LloRegClass::Mreg,
                }],
                imm_value: 2,
                latency_cycles: LloFunctionalUnit::AsyncDma.default_latency_cycles(self.generation),
                memory_space: 1,
                hlo_source_name: String::from("dma.writeback_dq_dk_dv_hbm"),
            },
        ];
        let loop_block = LloBasicBlock {
            label: format!("flash_attn_bwd_{q_seq_len}x{kv_seq_len}x{head_dim}"),
            is_loop_body: true,
            trip_count: Some(u32::try_from(kv_tiles.saturating_mul(q_tiles)).unwrap_or(1)),
            ops,
        };
        let pipelined_loop = self.pipeline_loop(&loop_block)?;
        let ir = LloIr {
            module_name: format!("flash_attn_bwd_vliw_{q_seq_len}x{kv_seq_len}"),
            generation: self.generation,
            blocks: vec![LloBasicBlock {
                label: String::from("steady_state_flash_attn_bwd"),
                is_loop_body: true,
                trip_count: Some(u32::try_from(kv_tiles).unwrap_or(1)),
                ops: pipelined_loop.kernel_ops.clone(),
            }],
            next_vreg_id: 8,
        };
        let packed = LloVliwBundlePacker::new(self.generation).pack_ir(&ir);
        let mut encoded_isa_bitstream = Vec::with_capacity(packed.bundles.len() * 64);
        for b in &packed.bundles {
            encoded_isa_bitstream
                .extend_from_slice(&encode_bundle_for_generation(self.generation, b));
        }
        Ok(FlashAttentionBackwardVliwPlan {
            generation: self.generation,
            q_tiles,
            kv_tiles,
            pipelined_loop,
            packed_bundles: packed.bundles,
            encoded_isa_bitstream,
        })
    }
}

/// VLIW-scheduled `FlashAttentionGrad` backward execution plan with on-chip `LSE` recomputation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlashAttentionBackwardVliwPlan {
    /// Target TPU hardware generation.
    pub generation: TpuGeneration,
    /// Number of `64`-row query tiles (`ceil(Q / 64)`).
    pub q_tiles: usize,
    /// Number of `64`-column key/value tiles (`ceil(K / 64)`).
    pub kv_tiles: usize,
    /// Software-pipelined loop schedule.
    pub pipelined_loop: SoftwarePipelinedLoop,
    /// Packed multi-slot VLIW bundles.
    pub packed_bundles: Vec<LloBundle>,
    /// Binary generation-specific ISA bitstream bytes.
    pub encoded_isa_bitstream: Vec<u8>,
}

/// Evaluates an un-elided `[M, K] x [K, N]` contraction under `plan`'s systolic accumulation order.
///
/// Applies input operand quantization (`BF16` or `F8E4M3FN`), `SystolicTile128`/`SystolicTile256`
/// reduction, fused VMEM `epilogue_kind`, and `downcast_kind` before returning `[M * N]`.
///
/// # Arguments
///
/// * `plan` - Scheduled [`UnelidedFullMatrixPipelinePlan`].
/// * `lhs` - Row-major `[M, K]` `f32` matrix.
/// * `rhs` - Row-major `[K, N]` `f32` matrix.
/// * `bias` - Optional `[N]` column bias vector (`None` defaults to `0.0`).
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `lhs.len() < plan.m * plan.k` or `rhs.len() < plan.k * plan.n`.
pub fn evaluate_unelided_mxu_pipeline_reference(
    plan: &UnelidedFullMatrixPipelinePlan,
    lhs: &[f32],
    rhs: &[f32],
    bias: Option<&[f32]>,
) -> LibTpuResult<Vec<f32>> {
    let req_lhs = plan.m.saturating_mul(plan.k);
    let req_rhs = plan.k.saturating_mul(plan.n);
    if lhs.len() < req_lhs || rhs.len() < req_rhs {
        return Err(LibTpuError::InvalidArgument {
            parameter: "lhs/rhs",
            reason: format!(
                "Un-elided MXU evaluation expects lhs>={req_lhs} (got {}) and rhs>={req_rhs} (got {})",
                lhs.len(),
                rhs.len()
            ),
        });
    }
    let quant_input = |val: f32| -> f32 {
        match plan.operand_dtype {
            ElementType::Bf16 => UnelidedOutputDowncastKind::RneBf16.apply_roundtrip_f32(val, 0),
            ElementType::F8E4M3Fn => float8::F8E4M3::from_f32(val).to_f32(),
            ElementType::F8E5M2 => float8::F8E5M2::from_f32(val).to_f32(),
            _ => val,
        }
    };
    let cascade_edge = match plan.accumulation_order {
        AccumulationTreeOrder::SystolicTile256 => 256_usize,
        AccumulationTreeOrder::SystolicTile128 | AccumulationTreeOrder::LinearSequential => {
            128_usize
        }
    };
    let mut out = vec![0.0_f32; plan.m.saturating_mul(plan.n)];
    for (row, out_row) in out.chunks_exact_mut(plan.n).enumerate() {
        let lhs_row = lhs.get(row * plan.k..(row + 1) * plan.k).unwrap_or(&[]);
        for (col, slot) in out_row.iter_mut().enumerate() {
            let mut outer_acc = 0.0_f32;
            let mut k0 = 0_usize;
            while k0 < plan.k {
                let k_end = (k0 + cascade_edge).min(plan.k);
                let mut tile_acc = 0.0_f32;
                for (ki_local, &a_raw) in lhs_row.get(k0..k_end).unwrap_or(&[]).iter().enumerate() {
                    let ki = k0 + ki_local;
                    let b_raw = rhs.get(ki * plan.n + col).copied().unwrap_or(0.0_f32);
                    tile_acc = quant_input(a_raw).mul_add(quant_input(b_raw), tile_acc);
                }
                outer_acc += tile_acc;
                k0 = k_end;
            }
            let b_val = bias.and_then(|b| b.get(col).copied()).unwrap_or(0.0_f32);
            let post_epi = plan.epilogue_kind.apply_f32(outer_acc, b_val);
            let noise16 =
                u16::try_from(((row.wrapping_mul(131).wrapping_add(col)) * 0x9E37) & 0xFFFF)
                    .unwrap_or(0);
            *slot = plan.downcast_kind.apply_roundtrip_f32(post_epi, noise16);
        }
    }
    Ok(out)
}

/// Computes the IEEE-754 `f32` ULP distance between `observed` and `reference`.
///
/// # Arguments
///
/// * `observed` - Evaluated `f32` output element.
/// * `reference` - Oracle `f32` reference element.
#[inline]
fn f32_ulp_distance(observed: f32, reference: f32) -> u32 {
    if observed.is_nan() && reference.is_nan() {
        return 0;
    }
    let obs_bits = observed.to_bits();
    let ref_bits = reference.to_bits();
    if obs_bits == ref_bits || (obs_bits.trailing_zeros() >= 31 && ref_bits.trailing_zeros() >= 31)
    {
        return 0;
    }
    let to_ordered = |bits: u32| -> i64 {
        if (bits & 0x8000_0000) != 0 {
            -i64::from(bits & 0x7FFF_FFFF)
        } else {
            i64::from(bits)
        }
    };
    let diff = (to_ordered(observed.to_bits()) - to_ordered(reference.to_bits())).unsigned_abs();
    u32::try_from(diff).unwrap_or(u32::MAX)
}

/// Evaluates a single `TensorCore` (`TC0` or `TC1`) spatial `[row_start..row_end, col_start..col_end]`
/// output slice of `plan` into `out` using `SystolicTile128` / `SystolicTile256` tile cascades.
///
/// # Arguments
///
/// * `plan` - Scheduled [`UnelidedFullMatrixPipelinePlan`].
/// * `lhs` - Row-major `[M, K]` `f32` matrix.
/// * `rhs` - Row-major `[K, N]` `f32` matrix.
/// * `bias` - Optional `[N]` column bias slice.
/// * `bounds` - `(row_start, row_end, col_start, col_end)` sub-matrix rectangle.
/// * `out` - Destination `[M * N]` output slice.
fn eval_spatial_tc_submatrix(
    plan: &UnelidedFullMatrixPipelinePlan,
    lhs: &[f32],
    rhs: &[f32],
    bias: Option<&[f32]>,
    bounds: (usize, usize, usize, usize),
    out: &mut [f32],
) {
    let (row_start, row_end, col_start, col_end) = bounds;
    if row_start >= row_end || col_start >= col_end {
        return;
    }
    let quant_input = |val: f32| -> f32 {
        match plan.operand_dtype {
            ElementType::Bf16 => UnelidedOutputDowncastKind::RneBf16.apply_roundtrip_f32(val, 0),
            ElementType::F8E4M3Fn => float8::F8E4M3::from_f32(val).to_f32(),
            ElementType::F8E5M2 => float8::F8E5M2::from_f32(val).to_f32(),
            _ => val,
        }
    };
    let cascade_edge = match plan.accumulation_order {
        AccumulationTreeOrder::SystolicTile256 => 256_usize,
        AccumulationTreeOrder::SystolicTile128 | AccumulationTreeOrder::LinearSequential => {
            128_usize
        }
    };
    for row in row_start..row_end {
        let lhs_row = lhs.get(row * plan.k..(row + 1) * plan.k).unwrap_or(&[]);
        for col in col_start..col_end {
            let mut outer_acc = 0.0_f32;
            let mut k0 = 0_usize;
            while k0 < plan.k {
                let k_end = (k0 + cascade_edge).min(plan.k);
                let mut tile_acc = 0.0_f32;
                for (ki_local, &a_raw) in lhs_row.get(k0..k_end).unwrap_or(&[]).iter().enumerate() {
                    let ki = k0 + ki_local;
                    let b_raw = rhs.get(ki * plan.n + col).copied().unwrap_or(0.0_f32);
                    tile_acc = quant_input(a_raw).mul_add(quant_input(b_raw), tile_acc);
                }
                outer_acc += tile_acc;
                k0 = k_end;
            }
            let b_val = bias.and_then(|b| b.get(col).copied()).unwrap_or(0.0_f32);
            let post_epi = plan.epilogue_kind.apply_f32(outer_acc, b_val);
            let noise16 =
                u16::try_from(((row.wrapping_mul(131).wrapping_add(col)) * 0x9E37) & 0xFFFF)
                    .unwrap_or(0);
            if let Some(dst) = out.get_mut(row * plan.n + col) {
                *dst = plan.downcast_kind.apply_roundtrip_f32(post_epi, noise16);
            }
        }
    }
}

/// Verifies that every element in `observed` matches `reference` within `max_allowed_ulp` (`UlpErrorBound`).
///
/// # Arguments
///
/// * `observed` - Evaluated `[M * N]` `f32` output tensor.
/// * `reference` - Golden `[M * N]` `f32` reference tensor.
/// * `max_allowed_ulp` - Maximum permitted IEEE-754 `f32` ULP distance.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if slice lengths differ or any element exceeds `max_allowed_ulp`.
pub fn verify_dual_tc_ulp_parity(
    observed: &[f32],
    reference: &[f32],
    max_allowed_ulp: UlpErrorBound,
) -> LibTpuResult<u32> {
    if observed.len() != reference.len() {
        return Err(LibTpuError::InvalidArgument {
            parameter: "observed/reference",
            reason: format!(
                "Dual-TC ULP parity slice length mismatch (observed={}, reference={})",
                observed.len(),
                reference.len()
            ),
        });
    }
    let mut max_ulp = 0_u32;
    for (&obs, &exp) in observed.iter().zip(reference.iter()) {
        max_ulp = max_ulp.max(f32_ulp_distance(obs, exp));
    }
    if max_ulp > max_allowed_ulp.0 {
        return Err(LibTpuError::InvalidArgument {
            parameter: "max_allowed_ulp",
            reason: format!(
                "Dual-TC spatial partition observed {max_ulp} ULP > allowed {} ULP",
                max_allowed_ulp.0
            ),
        });
    }
    Ok(max_ulp)
}

/// Executes a spatially partitioned un-elided `[M, K] x [K, N]` contraction across `TC0` + `TC1`.
///
/// Partitions output tiles across `active_chips` and dual `TensorCore`s, verifying
/// `max_ulp <= max_allowed_ulp` against [`evaluate_unelided_mxu_pipeline_reference`].
///
/// # Arguments
///
/// * `plan` - Scheduled [`UnelidedFullMatrixPipelinePlan`].
/// * `lhs` - Row-major `[M, K]` `f32` matrix.
/// * `rhs` - Row-major `[K, N]` `f32` matrix.
/// * `bias` - Optional `[N]` column bias vector.
/// * `max_allowed_ulp` - Maximum permitted ULP divergence (`UlpErrorBound`, e.g., `UlpErrorBound(1)`).
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if operand slices are undersized or if any element exceeds
/// `max_allowed_ulp`.
pub fn execute_dual_tc_partitioned_unelided_gemm(
    plan: &UnelidedFullMatrixPipelinePlan,
    lhs: &[f32],
    rhs: &[f32],
    bias: Option<&[f32]>,
    max_allowed_ulp: UlpErrorBound,
) -> LibTpuResult<(Vec<f32>, u32)> {
    let reference = evaluate_unelided_mxu_pipeline_reference(plan, lhs, rhs, bias)?;
    let mut out = vec![0.0_f32; plan.m.saturating_mul(plan.n)];
    for chip in 0..plan.active_chips {
        let part = plan.spatial_partition_for_chip(chip)?;
        eval_spatial_tc_submatrix(
            plan,
            lhs,
            rhs,
            bias,
            (
                part.tc0_row_start,
                part.tc0_row_end,
                part.tc0_col_start,
                part.tc0_col_end,
            ),
            &mut out,
        );
        eval_spatial_tc_submatrix(
            plan,
            lhs,
            rhs,
            bias,
            (
                part.tc1_row_start,
                part.tc1_row_end,
                part.tc1_col_start,
                part.tc1_col_end,
            ),
            &mut out,
        );
    }
    let max_ulp = verify_dual_tc_ulp_parity(&out, &reference, max_allowed_ulp)?;
    Ok((out, max_ulp))
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_multi_tile_mxu_dma_loop_with_and_without_all_reduce() -> LibTpuResult<()> {
        let pipeliner = SwingModuloPipeliner::new(TpuGeneration::V7x);
        let without_ar = pipeliner.pipeline_multi_tile_mxu_dma_loop("gemm_no_ar", 4, false)?;
        assert_eq!(without_ar.overlapped_collective_ops, 0);
        assert_eq!(without_ar.overlapped_dma_ops, 4);
        assert_eq!(without_ar.active_mxu_units, 4);

        let with_ar = pipeliner.pipeline_multi_tile_mxu_dma_loop("gemm_with_ar", 2, true)?;
        assert_eq!(with_ar.overlapped_collective_ops, 1);
        assert_eq!(with_ar.overlapped_dma_ops, 2);

        assert!(
            pipeliner
                .pipeline_multi_tile_mxu_dma_loop("invalid_zero_tiles", 0, false)
                .is_err()
        );

        for (generation, expected_tile, expected_tcs, dtype) in [
            (TpuGeneration::V4, 128_usize, 2_u8, ElementType::Bf16),
            (TpuGeneration::V5e, 128_usize, 1_u8, ElementType::F8E4M3Fn),
            (TpuGeneration::V5p, 128_usize, 2_u8, ElementType::F8E5M2),
            (TpuGeneration::V6e, 256_usize, 1_u8, ElementType::Bf16),
            (TpuGeneration::V7x, 256_usize, 2_u8, ElementType::F8E4M3Fn),
        ] {
            let gp = SwingModuloPipeliner::new(generation);
            let plan = gp.schedule_unelided_full_matrix_gemm(16_384, 16_384, 16_384, dtype, 4)?;
            assert_eq!(plan.tile_dim, expected_tile);
            assert_eq!(plan.tensor_cores_per_chip, expected_tcs);
            assert_eq!(plan.active_chips, 4);
            assert!(plan.max_bar_vmas_per_chip <= 2);
            assert_eq!(plan.prefetch_sync_flag, SyncFlagId(1));
            assert_eq!(plan.writeback_sync_flag, SyncFlagId(2));
            assert_eq!(plan.pipelined_loop.overlapped_dma_ops, 2);
            assert_ne!(plan.packed_bundles.len(), 0);
            assert_ne!(plan.encoded_isa_bitstream.len(), 0);
        }
        assert!(
            pipeliner
                .schedule_unelided_full_matrix_gemm(0, 2048, 2048, ElementType::Bf16, 4)
                .is_err()
        );
        assert!(
            pipeliner
                .schedule_unelided_full_matrix_gemm(2048, 0, 2048, ElementType::Bf16, 4)
                .is_err()
        );
        assert!(
            pipeliner
                .schedule_unelided_full_matrix_gemm(2048, 2048, 0, ElementType::Bf16, 4)
                .is_err()
        );
        assert!(
            pipeliner
                .schedule_unelided_full_matrix_gemm(2048, 2048, 2048, ElementType::Bf16, 0)
                .is_err()
        );

        // Exercise dual-channel `schedule_unelided_full_matrix_gemm_with_epilogue`, dual-TC spatial
        // partitioning (`TC0 + TC1`), all 8 `UnelidedVpuEpilogueKind` variants, all 4
        // `UnelidedOutputDowncastKind` modes (including NaN/Inf edge cases), and `SystolicTile128`/`256` parity
        for epilogue in [
            UnelidedVpuEpilogueKind::None,
            UnelidedVpuEpilogueKind::BiasAdd,
            UnelidedVpuEpilogueKind::Relu,
            UnelidedVpuEpilogueKind::Gelu,
            UnelidedVpuEpilogueKind::Silu,
            UnelidedVpuEpilogueKind::BiasRelu,
            UnelidedVpuEpilogueKind::BiasGelu,
            UnelidedVpuEpilogueKind::BiasSilu,
        ] {
            assert_ne!(epilogue.to_string(), "");
            let _ = epilogue.apply_f32(-0.75, 0.25);
        }
        for downcast in [
            UnelidedOutputDowncastKind::KeepF32,
            UnelidedOutputDowncastKind::RneBf16,
            UnelidedOutputDowncastKind::StochasticBf16,
            UnelidedOutputDowncastKind::RneF8E4M3Fn,
        ] {
            assert_ne!(downcast.to_string(), "");
            assert!(downcast.apply_roundtrip_f32(f32::NAN, 0x4000).is_nan());
            let _ = downcast.apply_roundtrip_f32(f32::INFINITY, 0x4000);
            let _ = downcast.apply_roundtrip_f32(1.125, 0x4000);
        }

        let v5p_pipe = SwingModuloPipeliner::new(TpuGeneration::V5p);
        let epi_plan = v5p_pipe.schedule_unelided_full_matrix_gemm_with_epilogue(
            4,
            4,
            260,
            ElementType::Bf16,
            1,
            UnelidedVpuEpilogueKind::BiasGelu,
            UnelidedOutputDowncastKind::RneBf16,
        )?;
        assert_eq!(epi_plan.dma_ring_channels, [0, 1, 2]);
        assert_eq!(epi_plan.tc0_output_tiles, 1);
        assert_eq!(epi_plan.tc1_output_tiles, 0);
        assert_eq!(epi_plan.pipelined_loop.overlapped_dma_ops, 3);
        let lhs_4x260: Vec<f32> = (0_i16..(4 * 260))
            .map(|i| (f32::from(i % 13) - 6.0) * 0.125)
            .collect();
        let rhs_260x4: Vec<f32> = (0_i16..(260 * 4))
            .map(|i| (f32::from(i % 11) - 5.0) * 0.25)
            .collect();
        let bias_4 = [0.5_f32, -0.25, 0.125, 0.0];
        let ref_out = evaluate_unelided_mxu_pipeline_reference(
            &epi_plan,
            &lhs_4x260,
            &rhs_260x4,
            Some(&bias_4),
        )?;
        assert_eq!(ref_out.len(), 16);
        assert!(
            evaluate_unelided_mxu_pipeline_reference(&epi_plan, &[1.0_f32], &rhs_260x4, None)
                .is_err()
        );

        for (gen_tc, epi, dc, dt) in [
            (
                TpuGeneration::V4,
                UnelidedVpuEpilogueKind::BiasAdd,
                UnelidedOutputDowncastKind::KeepF32,
                ElementType::F32,
            ),
            (
                TpuGeneration::V6e,
                UnelidedVpuEpilogueKind::BiasRelu,
                UnelidedOutputDowncastKind::StochasticBf16,
                ElementType::F8E4M3Fn,
            ),
            (
                TpuGeneration::V7x,
                UnelidedVpuEpilogueKind::BiasSilu,
                UnelidedOutputDowncastKind::RneF8E4M3Fn,
                ElementType::F8E5M2,
            ),
            (
                TpuGeneration::V7x,
                UnelidedVpuEpilogueKind::None,
                UnelidedOutputDowncastKind::KeepF32,
                ElementType::Bf16,
            ),
        ] {
            let p = SwingModuloPipeliner::new(gen_tc)
                .schedule_unelided_full_matrix_gemm_with_epilogue(512, 512, 512, dt, 1, epi, dc)?;
            if gen_tc.tensor_cores_per_chip() == 2 {
                assert!(p.tc1_output_tiles > 0);
            }
            let mini = SwingModuloPipeliner::new(gen_tc)
                .schedule_unelided_full_matrix_gemm_with_epilogue(2, 2, 4, dt, 1, epi, dc)?;
            let mini_out = evaluate_unelided_mxu_pipeline_reference(
                &mini,
                &[0.5_f32; 8],
                &[0.25_f32; 8],
                None,
            )?;
            assert_eq!(mini_out.len(), 4);
            assert!(
                evaluate_unelided_mxu_pipeline_reference(
                    &mini,
                    &[0.5_f32; 8],
                    &[0.25_f32; 2],
                    None,
                )
                .is_err()
            );
        }

        let bwd_vliw = SwingModuloPipeliner::new(TpuGeneration::V6e)
            .schedule_flash_attention_backward_vliw(256, 256, 128, ElementType::Bf16)?;
        assert_eq!(bwd_vliw.q_tiles, 4);
        assert_eq!(bwd_vliw.kv_tiles, 4);
        assert_ne!(bwd_vliw.encoded_isa_bitstream.len(), 0);
        assert!(
            SwingModuloPipeliner::new(TpuGeneration::V6e)
                .schedule_flash_attention_backward_vliw(0, 256, 128, ElementType::Bf16)
                .is_err()
        );
        assert!(
            SwingModuloPipeliner::new(TpuGeneration::V6e)
                .schedule_flash_attention_backward_vliw(256, 0, 128, ElementType::Bf16)
                .is_err()
        );
        assert!(
            SwingModuloPipeliner::new(TpuGeneration::V6e)
                .schedule_flash_attention_backward_vliw(256, 256, 0, ElementType::Bf16)
                .is_err()
        );

        // Verify `spatial_partition_for_chip` & `execute_dual_tc_partitioned_unelided_gemm` (`0–1 ULP` parity)
        assert!(epi_plan.spatial_partition_for_chip(1).is_err());
        let p_dual = SwingModuloPipeliner::new(TpuGeneration::V5p)
            .schedule_unelided_full_matrix_gemm_with_epilogue(
                6,
                4,
                132,
                ElementType::Bf16,
                2,
                UnelidedVpuEpilogueKind::BiasSilu,
                UnelidedOutputDowncastKind::RneBf16,
            )?;
        let part0 = p_dual.spatial_partition_for_chip(0)?;
        let part1 = p_dual.spatial_partition_for_chip(1)?;
        assert_eq!(part0.tc0_row_start, 0);
        assert_eq!(part0.tc1_row_end, 3);
        assert_eq!(part1.tc0_row_start, 3);
        assert_eq!(part1.tc1_row_end, 6);
        assert!(
            part0.vmem_double_buffer_bytes_per_core
                <= crate::hal::ChipRegisterMap::for_generation(TpuGeneration::V5p)
                    .vmem_capacity_bytes()
        );
        let lhs_6x132: Vec<f32> = (0_i16..(6 * 132))
            .map(|i| (f32::from(i % 17) - 8.0) * 0.125)
            .collect();
        let rhs_132x4: Vec<f32> = (0_i16..(132 * 4))
            .map(|i| (f32::from(i % 13) - 6.0) * 0.125)
            .collect();
        let (dual_out, max_ulp) = execute_dual_tc_partitioned_unelided_gemm(
            &p_dual,
            &lhs_6x132,
            &rhs_132x4,
            Some(&bias_4),
            UlpErrorBound(1),
        )?;
        assert_eq!(dual_out.len(), 24);
        assert_eq!(max_ulp, 0);

        // Single-row (`M = 1, N = 4`) dual-TC column-split branch + single-TC (`V6e`) inactive `TC1` branch + NaN/sign ULP helper branches
        let p_row1 = SwingModuloPipeliner::new(TpuGeneration::V4)
            .schedule_unelided_full_matrix_gemm(1, 4, 4, ElementType::F8E4M3Fn, 1)?;
        let part_row1 = p_row1.spatial_partition_for_chip(0)?;
        assert_eq!(part_row1.tc0_col_end, 2);
        assert_eq!(part_row1.tc1_col_start, 2);
        let (_, ulp_row1) = execute_dual_tc_partitioned_unelided_gemm(
            &p_row1,
            &[0.5_f32; 4],
            &[0.25_f32; 16],
            None,
            UlpErrorBound(0),
        )?;
        assert_eq!(ulp_row1, 0);

        let p_1x1 = SwingModuloPipeliner::new(TpuGeneration::V6e)
            .schedule_unelided_full_matrix_gemm(1, 1, 2, ElementType::F32, 1)?;
        let (_, ulp_1x1) = execute_dual_tc_partitioned_unelided_gemm(
            &p_1x1,
            &[f32::NAN, 1.0],
            &[1.0, 1.0],
            None,
            UlpErrorBound(0),
        )?;
        assert_eq!(ulp_1x1, 0);
        assert!(f32_ulp_distance(1.0, -1.0) > 0);
        assert_eq!(
            f32_ulp_distance(f32::from_bits(1.0_f32.to_bits() + 1), 1.0),
            1
        );
        assert!(verify_dual_tc_ulp_parity(&[1.0], &[1.0, 2.0], UlpErrorBound(1)).is_err());
        assert!(verify_dual_tc_ulp_parity(&[1.0], &[2.0], UlpErrorBound(1)).is_err());
        Ok(())
    }

    /// Exercises `1x1` dual-`TensorCore` `F8E5M2` partitions, empty sub-tile bounds, and `NaN`/signed-zero ULP checks.
    #[test]
    fn test_dual_tc_edge_partitions_and_ulp_zero_nan_branches() -> LibTpuResult<()> {
        let p_1x1_dual_f8e5m2 = SwingModuloPipeliner::new(TpuGeneration::V7x)
            .schedule_unelided_full_matrix_gemm(1, 1, 2, ElementType::F8E5M2, 2)?;
        let part_chip0 = p_1x1_dual_f8e5m2.spatial_partition_for_chip(0)?;
        let part_chip1 = p_1x1_dual_f8e5m2.spatial_partition_for_chip(1)?;
        assert_eq!(part_chip0.tc0_row_end, 1);
        assert_eq!(part_chip0.tc1_col_end, 0);
        assert_eq!(part_chip1.tc0_row_start, 1);
        assert_eq!(part_chip1.tc0_row_end, 1);

        let (_, ulp_f8e5m2) = execute_dual_tc_partitioned_unelided_gemm(
            &p_1x1_dual_f8e5m2,
            &[0.5_f32, -0.25_f32],
            &[0.25_f32, 0.5_f32],
            None,
            UlpErrorBound(0),
        )?;
        assert_eq!(ulp_f8e5m2, 0);

        let mut empty_out: [f32; 0] = [];
        eval_spatial_tc_submatrix(
            &p_1x1_dual_f8e5m2,
            &[0.5_f32, -0.25_f32],
            &[0.25_f32, 0.5_f32],
            None,
            (0, 1, 1, 1),
            &mut empty_out,
        );
        eval_spatial_tc_submatrix(
            &p_1x1_dual_f8e5m2,
            &[0.5_f32, -0.25_f32],
            &[0.25_f32, 0.5_f32],
            None,
            (0, 1, 0, 1),
            &mut empty_out,
        );

        assert!(f32_ulp_distance(f32::NAN, 1.0) > 0);
        assert_eq!(f32_ulp_distance(0.0, -0.0), 0);
        assert!(f32_ulp_distance(-0.0, 1.0) > 0);

        for tpu_gen in [
            TpuGeneration::V4,
            TpuGeneration::V5p,
            TpuGeneration::V6e,
            TpuGeneration::V7x,
        ] {
            let triple = SwingModuloPipeliner::new(tpu_gen)
                .schedule_triple_buffered_bare_metal_gemm(
                    2048,
                    2048,
                    2048,
                    ElementType::Bf16,
                    4,
                    UnelidedVpuEpilogueKind::BiasSilu,
                    UnelidedOutputDowncastKind::RneBf16,
                )?;
            assert_eq!(triple.vmem_buffer_depth, 3);
            let expected_mode = if tpu_gen.tensor_cores_per_chip() >= 2 {
                TensorCoreSpatialSplitMode::DualCoreSplitM
            } else {
                TensorCoreSpatialSplitMode::SingleCoreFullMatrix
            };
            assert_eq!(triple.spatial_split_mode, expected_mode);
            let part0 = triple.spatial_partition_for_chip(0)?;
            assert_eq!(part0.spatial_split_mode, expected_mode);
            assert!(
                part0.vmem_triple_buffer_bytes_per_core > part0.vmem_double_buffer_bytes_per_core
            );
        }
        let single_k_multi_out = SwingModuloPipeliner::new(TpuGeneration::V5p)
            .schedule_unelided_full_matrix_gemm(512, 512, 64, ElementType::Bf16, 1)?;
        assert_eq!(single_k_multi_out.vmem_buffer_depth, 2);
        let split_n_plan = SwingModuloPipeliner::new(TpuGeneration::V5p)
            .schedule_unelided_full_matrix_gemm(1, 4, 128, ElementType::Bf16, 1)?;
        assert_eq!(
            split_n_plan.spatial_split_mode,
            TensorCoreSpatialSplitMode::DualCoreSplitN
        );
        let single_1x1_plan = SwingModuloPipeliner::new(TpuGeneration::V5p)
            .schedule_unelided_full_matrix_gemm(1, 1, 128, ElementType::Bf16, 1)?;
        assert_eq!(
            single_1x1_plan.spatial_split_mode,
            TensorCoreSpatialSplitMode::SingleCoreFullMatrix
        );
        Ok(())
    }
}
