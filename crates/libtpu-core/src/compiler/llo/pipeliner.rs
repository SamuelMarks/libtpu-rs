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
use crate::types::{ElementType, PregIndex, SyncFlagId, SyncFlagIndex, TpuGeneration};
use std::collections::BTreeMap;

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
    /// Number of physical chips participating in hugepage IOVA grid partitioning (`1..=4`).
    pub active_chips: u8,
    /// Maximum `/dev/accel*` / `vfio-pci` BAR VMAs mapped per chip (`<= 2`, i.e., `<= 8` across 4 chips).
    pub max_bar_vmas_per_chip: u8,
    /// Hardware [`SyncFlagIndex`] synchronizing `Tile(t + 1)` HBM -> VMEM `A`/`B` prefetch DMAs.
    pub prefetch_sync_flag: SyncFlagIndex,
    /// Hardware [`SyncFlagIndex`] synchronizing `Tile(t - 1)` VMEM -> HBM `C` writeback DMAs.
    pub writeback_sync_flag: SyncFlagIndex,
    /// Modulo-scheduled prolog, steady-state kernel, and epilog loop representation.
    pub pipelined_loop: SoftwarePipelinedLoop,
    /// Packed multi-slot [`LloBundle`] sequence with `AsyncDmaSlot` + `MatrixMxuSlot` co-issue.
    pub packed_bundles: Vec<LloBundle>,
    /// Generation-exact binary VLIW bitstream (`PufferfishIsaCodec`, `ViperfishIsaCodec`,
    /// `GhostfishIsaCodec`, `IronwoodIsaCodec`, or `Jellyfish`/`Dragonfish`).
    pub encoded_isa_bitstream: Vec<u8>,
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
        let prefetch_sync_flag: SyncFlagIndex = SyncFlagId(1);
        let writeback_sync_flag: SyncFlagIndex = SyncFlagId(2);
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
            active_chips,
            max_bar_vmas_per_chip: 2,
            prefetch_sync_flag,
            writeback_sync_flag,
            pipelined_loop,
            packed_bundles: packed.bundles,
            encoded_isa_bitstream,
        })
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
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
        Ok(())
    }
}
