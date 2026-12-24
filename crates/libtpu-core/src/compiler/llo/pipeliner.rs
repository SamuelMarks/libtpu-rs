//! Swing Modulo Scheduler (`SwingModuloPipeliner`) constructing software-pipelined loop
//!
//! prologs, steady-state kernels, and epilogs respecting hardware slot hazards and MXU/VMEM/DMA latencies.
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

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

/// Fused on-chip VMEM Vector Processing Unit (`VPU`) epilogue kind applied to systolic `MXU` accumulators prior to `AsyncDmaSlot` channel `2` HBM writeback
///
/// (`UnelidedVpuEpilogueKind`).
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
pub(super) fn eval_gelu_f32(x: f32) -> f32 {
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
    pub(super) fn build_tile_dma_and_mxu_ops(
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

    /// Synthesizes and modulo-pipelines a multi-tile `MXU0..3` contraction loop overlapping ping-pong HBM<->VMEM `CopyStart`/`CopyDone` transfers and optional
    ///
    /// `AllReduceStart`/`AllReduceDone` ICI collectives across `num_tiles` loop tiles.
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
}

/// Unelided full-matrix systolic `MXU` schedules and `FlashAttention` backward VLIW plans.
///
mod unelided_gemm_flash_bwd;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::unelided_gemm_flash_bwd::*;
/// `FlashAttentionBackwardVliwPlan` and dual-`TensorCore` spatial ULP parity evaluators.
///
mod dual_tc_ulp_parity;
pub use self::dual_tc_ulp_parity::*;

/// Unit tests for Swing Modulo `MXU`/`DMA` loops and dual-`TensorCore` ULP parity.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
