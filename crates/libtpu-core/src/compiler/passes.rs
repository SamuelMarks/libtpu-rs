//! Compiler optimization passes, VMEM liveness analysis, cost analysis, and HLO DAG scheduling.
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use super::llo::LloBundle;
use super::opcode::{InstructionAttrs, TpuInstructionBundle, TpuOpCode};
use super::{COMPILATION_PHASE_NAMES, CompiledProgram};
use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::{HloComputationProto, PjRtPartialProgramProto, ProtoSchemaMessage as _};
use crate::types::{ElementType, MemoryKind, MemoryLayout, Shape};
use indexmap::IndexMap;
use petgraph::algo::toposort;
use petgraph::graph::DiGraph;

/// Parsed GSPMD / `OpenXLA` Shardy (`sdy`) tensor sharding specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedShardingSpec {
    /// True if the tensor is replicated across all partitions (`{replicated}`).
    pub is_replicated: bool,
    /// True if the final tile dimension represents subgroup replication (`last_tile_dim_replicate`).
    pub replicate_on_last_tile_dim: bool,
    /// Per-dimension tile factors (`[t_0, t_1, ...]`), e.g. `[2, 2]` for `{devices=[2,2]0,1,2,3}`.
    pub tile_factors: Vec<usize>,
    /// Explicit flattened device assignment (`[0, 2, 1, 3]` when `<=[2,2]T(1,0)` is specified).
    pub device_assignment: Vec<i64>,
    /// Canonical normalized sharding identifier used for resharding edge detection.
    pub canonical_key: String,
}

impl ParsedShardingSpec {
    /// Computes the flattened `tile_assignment_devices` list from an XLA v2 `<=[dims]T(perm)`
    /// or legacy trailing `0,1,2,3` specification.
    ///
    /// # Arguments
    ///
    /// * `after_bracket` - Suffix following `devices=[...]` in an HLO sharding string.
    /// * `total_devices` - Expected total device count (`product(tile_factors)`).
    #[must_use]
    pub(super) fn parse_device_assignment(after_bracket: &str, total_devices: usize) -> Vec<i64> {
        let total = total_devices.max(1);
        if let Some((_, after_le)) = after_bracket.split_once("<=[")
            && let Some((reshape_s, after_r)) = after_le.split_once(']')
        {
            let r_dims: Vec<usize> = reshape_s
                .split(|c: char| !c.is_ascii_digit())
                .filter_map(|t| t.parse::<usize>().ok())
                .filter(|&v| v > 0)
                .collect();
            if let Some((_, after_t)) = after_r.split_once("T(")
                && let Some((perm_s, _)) = after_t.split_once(')')
            {
                let perm: Vec<usize> = perm_s
                    .split(|c: char| !c.is_ascii_digit())
                    .filter_map(|t| t.parse::<usize>().ok())
                    .collect();
                if perm.len() == r_dims.len() && !r_dims.is_empty() {
                    let src_sh = Shape {
                        element_type: ElementType::S32,
                        dims: r_dims
                            .iter()
                            .map(|&d| i64::try_from(d).unwrap_or(1))
                            .collect(),
                        dynamic_dims: vec![false; r_dims.len()],
                        layout: MemoryLayout::default_tpu_tiled(r_dims.len()),
                    };
                    let dst_dims: Vec<i64> = perm
                        .iter()
                        .map(|&p| i64::try_from(r_dims.get(p).copied().unwrap_or(1)).unwrap_or(1))
                        .collect();
                    let dst_sh = Shape {
                        element_type: ElementType::S32,
                        dims: dst_dims,
                        dynamic_dims: vec![false; perm.len()],
                        layout: MemoryLayout::default_tpu_tiled(perm.len()),
                    };
                    let mut out = Vec::with_capacity(dst_sh.element_count());
                    for dst_lin in 0..dst_sh.element_count() {
                        let dst_c = dst_sh.linear_to_coords(dst_lin);
                        let mut src_c = vec![0_usize; r_dims.len()];
                        for (dst_ax, &src_ax) in perm.iter().enumerate() {
                            let mut scratch_ax = 0_usize;
                            *src_c
                                .get_mut(src_ax.min(r_dims.len() - 1))
                                .unwrap_or(&mut scratch_ax) =
                                dst_c.get(dst_ax).copied().unwrap_or(0);
                        }
                        let src_lin = src_sh.coords_to_linear(&src_c).unwrap_or(dst_lin);
                        out.push(i64::try_from(src_lin).unwrap_or(0));
                    }
                    return out;
                }
            }
            return (0..i64::try_from(total).unwrap_or(1)).collect();
        }
        let dev_part = after_bracket.split_whitespace().next().unwrap_or("");
        let explicit: Vec<i64> = dev_part
            .split(|c: char| !c.is_ascii_digit())
            .filter(|t| !t.is_empty())
            .filter_map(|t| t.parse::<i64>().ok())
            .collect();
        if explicit.len() == total {
            explicit
        } else {
            (0..i64::try_from(total).unwrap_or(1)).collect()
        }
    }

    /// Parses a sharding specification string from XLA HLO (`{devices=[2,1]0,1}`, `{replicated}`)
    /// or `OpenXLA` Shardy (`#sdy.sharding<@mesh, [{"x"}, {}]>`) syntax.
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw sharding specification string.
    /// * `num_partitions` - Total number of SPMD partitions in the compilation environment.
    #[must_use]
    pub fn from_str_with_partitions(raw: &str, num_partitions: usize) -> Self {
        let trimmed = raw.trim().trim_matches('"').trim();
        let lower = trimmed.to_ascii_lowercase();
        let is_replicated =
            trimmed.is_empty() || lower.contains("replicated") || lower.contains("manual");
        if is_replicated {
            return Self {
                is_replicated: true,
                replicate_on_last_tile_dim: false,
                tile_factors: Vec::new(),
                device_assignment: Vec::new(),
                canonical_key: String::from("replicated"),
            };
        }
        let replicate_on_last_tile_dim = lower.contains("last_tile_dim_replicate");
        let (bracket_scope, after_bracket) = trimmed
            .split_once('[')
            .and_then(|(_, rest)| rest.split_once(']'))
            .unwrap_or((trimmed, ""));
        let mut factors: Vec<usize> = bracket_scope
            .split(|c: char| !c.is_ascii_digit())
            .filter_map(|token| token.parse::<usize>().ok())
            .map(|v| v.max(1))
            .collect();
        if factors.is_empty() {
            factors.push(num_partitions.max(1));
        }
        let total_devs: usize = factors.iter().fold(1_usize, |a, &b| a.saturating_mul(b));
        let device_assignment = Self::parse_device_assignment(after_bracket, total_devs);
        Self {
            is_replicated: false,
            replicate_on_last_tile_dim,
            tile_factors: factors,
            device_assignment,
            canonical_key: String::from(trimmed),
        }
    }

    /// Computes the local per-partition [`Shape`] by dividing each dimension `d` of `global_shape` by `tile_factors[d]` (rounded up),
    ///
    /// ignoring any trailing subgroup replication dimension.
    ///
    /// # Arguments
    ///
    /// * `global_shape` - Global unpartitioned tensor [`Shape`].
    #[must_use]
    pub fn partition_shape(&self, global_shape: &Shape) -> Shape {
        if self.is_replicated {
            return global_shape.clone();
        }
        let data_rank = if self.replicate_on_last_tile_dim {
            self.tile_factors.len().saturating_sub(1)
        } else {
            self.tile_factors.len()
        };
        let mut local_dims = global_shape.dims.clone();
        for (axis, dim_mut) in local_dims.iter_mut().enumerate().take(data_rank) {
            let factor = i64::try_from(self.tile_factors.get(axis).copied().unwrap_or(1).max(1))
                .unwrap_or(1);
            *dim_mut = ((*dim_mut).max(1) + factor - 1) / factor;
        }
        Shape {
            element_type: global_shape.element_type,
            dims: local_dims,
            dynamic_dims: global_shape.dynamic_dims.clone(),
            layout: global_shape.layout.clone(),
        }
    }

    /// Converts this [`ParsedShardingSpec`] into a wire-compatible [`crate::proto::OpShardingProto`].
    #[must_use]
    pub fn to_op_sharding_proto(&self) -> crate::proto::OpShardingProto {
        if self.is_replicated {
            return crate::proto::OpShardingProto::default();
        }
        let tile_dims: Vec<i64> = self
            .tile_factors
            .iter()
            .map(|&f| i64::try_from(f.max(1)).unwrap_or(1))
            .collect();
        let total_devices: i64 = tile_dims
            .iter()
            .fold(1_i64, |acc, &d| acc.saturating_mul(d.max(1)));
        let devices = if i64::try_from(self.device_assignment.len()).unwrap_or(0) == total_devices {
            self.device_assignment.clone()
        } else {
            (0..total_devices).collect()
        };
        crate::proto::OpShardingProto {
            r#type: 3,
            tile_assignment_dimensions: tile_dims,
            tile_assignment_devices: devices,
            replicate_on_last_tile_dim: self.replicate_on_last_tile_dim,
            ..crate::proto::OpShardingProto::default()
        }
    }

    /// Converts this [`ParsedShardingSpec`] into a wire-compatible `OpenXLA` Shardy [`crate::proto::ShardyTensorShardingProto`] with explicit `dim_shardings`,
    ///
    /// `replicated_axes`, and `unreduced_axes`.
    ///
    /// # Arguments
    ///
    /// * `mesh_name` - Symbolic Shardy mesh name (e.g., `"mesh"`).
    #[must_use]
    pub fn to_shardy_tensor_sharding_proto(
        &self,
        mesh_name: &str,
    ) -> crate::proto::ShardyTensorShardingProto {
        let lower = self.canonical_key.to_ascii_lowercase();
        let is_closed = lower.contains("closed") || lower.contains("manual");
        let has_unreduced = lower.contains("unreduced");
        let dim_shardings: Vec<crate::proto::ShardyDimensionShardingProto> = self
            .tile_factors
            .iter()
            .enumerate()
            .map(|(idx, &factor)| {
                let axes = if factor > 1 {
                    vec![crate::proto::ShardyAxisRefProto {
                        name: format!("axis_{idx}"),
                        sub_axis_info: None,
                    }]
                } else {
                    Vec::new()
                };
                crate::proto::ShardyDimensionShardingProto {
                    axes,
                    is_closed,
                    priority: i64::try_from(idx).unwrap_or(0),
                }
            })
            .collect();
        let replicated_axes = if self.is_replicated {
            vec![crate::proto::ShardyAxisRefProto {
                name: String::from("data"),
                sub_axis_info: None,
            }]
        } else {
            Vec::new()
        };
        let unreduced_axes = if has_unreduced {
            vec![crate::proto::ShardyAxisRefProto {
                name: String::from("model"),
                sub_axis_info: None,
            }]
        } else {
            Vec::new()
        };
        crate::proto::ShardyTensorShardingProto {
            mesh_name: String::from(mesh_name),
            dim_shardings,
            replicated_axes,
            unreduced_axes,
        }
    }

    /// Reconstructs a [`ParsedShardingSpec`] from a wire-compatible
    /// [`crate::proto::ShardyTensorShardingProto`] and [`crate::proto::ShardyMeshProto`].
    ///
    /// # Arguments
    ///
    /// * `sharding` - Shardy tensor sharding protobuf descriptor.
    /// * `mesh` - Shardy mesh protobuf descriptor defining axis sizes.
    #[must_use]
    pub fn from_shardy_tensor_sharding_proto(
        sharding: &crate::proto::ShardyTensorShardingProto,
        mesh: &crate::proto::ShardyMeshProto,
    ) -> Self {
        let axis_sizes: std::collections::BTreeMap<&str, usize> = mesh
            .axes
            .iter()
            .map(|a| (a.name.as_str(), usize::try_from(a.size.max(1)).unwrap_or(1)))
            .collect();
        let mut tile_factors = Vec::with_capacity(sharding.dim_shardings.len());
        for dim_sh in &sharding.dim_shardings {
            let mut factor = 1_usize;
            for ax in &dim_sh.axes {
                let sz = ax.sub_axis_info.as_ref().map_or_else(
                    || axis_sizes.get(ax.name.as_str()).copied().unwrap_or(2),
                    |sub| usize::try_from(sub.size.max(1)).unwrap_or(1),
                );
                factor = factor.saturating_mul(sz);
            }
            tile_factors.push(factor);
        }
        let is_replicated =
            tile_factors.iter().all(|&f| f <= 1) && sharding.unreduced_axes.is_empty();
        let unreduced_suffix = if sharding.unreduced_axes.is_empty() {
            ""
        } else {
            ", unreduced"
        };
        let canonical_key = if is_replicated {
            String::from("replicated")
        } else {
            format!(
                "#sdy.sharding<@{}, {:?}{unreduced_suffix}>",
                sharding.mesh_name, tile_factors
            )
        };
        let total_devs: i64 = tile_factors.iter().fold(1_i64, |a, &b| {
            a.saturating_mul(i64::try_from(b.max(1)).unwrap_or(1))
        });
        let device_assignment = if is_replicated {
            Vec::new()
        } else {
            (0..total_devs).collect()
        };
        Self {
            is_replicated,
            replicate_on_last_tile_dim: false,
            tile_factors,
            device_assignment,
            canonical_key,
        }
    }
}
/// Strongly-typed Common Subexpression Elimination (`CSE`) equivalence key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CseExpressionKey {
    /// Hardware [`TpuOpCode`] discriminant.
    pub opcode: TpuOpCode,
    /// Ordered input register slot indices.
    pub operand_slots: Vec<usize>,
    /// Full instruction attributes (`slice_starts`, `permutation`, `constant_bytes`, `output_shape`, etc.).
    pub attrs: InstructionAttrs,
}

/// Static cost analysis metrics for a compiled TPU executable (`PJRT_Executable_GetCostAnalysis`).
#[derive(Debug, Clone, Copy)]
pub struct CostAnalysis {
    /// Total floating-point operations estimated for one execution.
    pub flops: f32,
    /// Total transcendental operations estimated for one execution.
    pub transcendentals: f32,
    /// Total HBM bytes read and written during execution.
    pub bytes_accessed: f32,
    /// Estimated optimal execution time in seconds on target TPU MXU.
    pub optimal_seconds: f32,
}

/// Hardware roofline and `EmitterLearnedCostModelOptionsProto` evaluator (`LearnedCostModelEvaluator`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LearnedCostModelEvaluator {
    /// Target Cloud TPU generation.
    pub generation: crate::types::TpuGeneration,
    /// Whether the learned cost model adjustment is enabled.
    pub enabled: bool,
    /// Confidence threshold (`[0.0, 1.0]`).
    pub confidence_threshold: f64,
}

impl LearnedCostModelEvaluator {
    /// Creates a [`LearnedCostModelEvaluator`] for `generation` and optional [`crate::proto::EmitterLearnedCostModelOptionsProto`].
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU generation.
    /// * `options` - Optional [`crate::proto::EmitterLearnedCostModelOptionsProto`].
    #[must_use]
    pub fn from_options(
        generation: crate::types::TpuGeneration,
        options: Option<&crate::proto::EmitterLearnedCostModelOptionsProto>,
    ) -> Self {
        let (enabled, confidence_threshold) =
            options.map_or((true, 0.85), |o| (o.enable_learned_cost_model, 0.85));
        Self {
            generation,
            enabled,
            confidence_threshold,
        }
    }

    /// Evaluates the embedded two-layer `ReLU(W1 * x + b1) * W2 + b2` learned cost model MLP over normalized
    ///
    /// `[log10_flops, log10_transcendentals, log10_bytes, arithmetic_intensity]` features.
    ///
    /// # Arguments
    ///
    /// * `flops` - Total floating-point operations.
    /// * `transcendentals` - Total transcendental (`EUP`/`XLU`) operations.
    /// * `bytes` - Total HBM/VMEM bytes accessed.
    #[must_use]
    pub fn evaluate_mlp_neural_penalty(&self, flops: f64, transcendentals: f64, bytes: f64) -> f64 {
        if !self.enabled {
            return 1.0;
        }
        let x0 = (flops.max(1.0).log10() / 12.0).clamp(0.0, 2.0);
        let x1 = (transcendentals.max(1.0).log10() / 9.0).clamp(0.0, 2.0);
        let x2 = (bytes.max(1.0).log10() / 10.0).clamp(0.0, 2.0);
        let x3 = ((flops / bytes.max(1.0)).max(1.0).log10() / 4.0).clamp(0.0, 2.0);
        let w1: [[f64; 4]; 4] = [
            [0.35, 0.15, 0.25, -0.10],
            [0.10, 0.45, 0.20, 0.05],
            [0.20, 0.10, 0.40, -0.15],
            [-0.05, 0.25, 0.15, 0.30],
        ];
        let b1: [f64; 4] = [0.05, 0.02, 0.04, 0.01];
        let w2: [f64; 4] = [0.08, 0.06, 0.07, 0.04];
        let b2 = 1.0_f64;
        let features = [x0, x1, x2, x3];
        let mut out = b2;
        for (h_idx, row) in w1.iter().enumerate() {
            let mut pre = b1.get(h_idx).copied().unwrap_or(0.0);
            for (f_idx, &w) in row.iter().enumerate() {
                let x = features.get(f_idx).copied().unwrap_or(0.0);
                pre = f64::mul_add(w, x, pre);
            }
            let relu = pre.max(0.0);
            let w_out = w2.get(h_idx).copied().unwrap_or(0.0);
            out = f64::mul_add(relu, w_out, out);
        }
        let blend = (1.0 - self.confidence_threshold).clamp(0.0, 1.0);
        f64::mul_add(out - 1.0, blend.mul_add(-0.5, 1.0), 1.0).clamp(1.0, 2.5)
    }

    /// Evaluates the roofline [`CostAnalysis`] and returns a dictionary of `PJRT_NamedValue`-compatible metrics (`"flops"`, `"transcendentals"`, `"bytes_accessed"`,
    ///
    /// `"optimal_seconds"`, `"utilization0"`, `"vmem_bytes"`).
    ///
    /// # Arguments
    ///
    /// * `program` - Compiled [`CompiledProgram`] to evaluate.
    #[must_use]
    pub fn evaluate_dictionary(
        &self,
        program: &CompiledProgram,
    ) -> std::collections::BTreeMap<String, f64> {
        let flops = f64::from(program.cost_analysis.flops);
        let trans = f64::from(program.cost_analysis.transcendentals);
        let bytes = f64::from(program.cost_analysis.bytes_accessed);
        let peak_tflops = match self.generation {
            crate::types::TpuGeneration::V2 | crate::types::TpuGeneration::V3 => 123e12,
            crate::types::TpuGeneration::V4 | crate::types::TpuGeneration::V4Lite => 275e12,
            crate::types::TpuGeneration::V5e => 197e12,
            crate::types::TpuGeneration::V5p => 459e12,
            crate::types::TpuGeneration::V6e => 918e12,
            crate::types::TpuGeneration::V7x => 4614e12,
        };
        let hbm_bw = match self.generation {
            crate::types::TpuGeneration::V2 | crate::types::TpuGeneration::V3 => 900e9,
            crate::types::TpuGeneration::V4 | crate::types::TpuGeneration::V4Lite => 1200e9,
            crate::types::TpuGeneration::V5e => 819e9,
            crate::types::TpuGeneration::V5p => 2765e9,
            crate::types::TpuGeneration::V6e => 1638e9,
            crate::types::TpuGeneration::V7x => 7372e9,
        };
        let compute_sec = f64::mul_add(trans, 4.0, flops) / peak_tflops;
        let mem_sec = bytes / hbm_bw;
        let mlp_multiplier = self.evaluate_mlp_neural_penalty(flops, trans, bytes);
        let factor = if self.enabled {
            (1.0 - self.confidence_threshold).mul_add(0.1, 1.0) * mlp_multiplier
        } else {
            1.0
        };
        let optimal_sec = compute_sec.max(mem_sec) * factor;
        let total_sec = (compute_sec + mem_sec).max(1e-15);
        let mut dict = std::collections::BTreeMap::new();
        dict.insert(String::from("flops"), flops);
        dict.insert(String::from("transcendentals"), trans);
        dict.insert(String::from("bytes_accessed"), bytes);
        dict.insert(String::from("optimal_seconds"), optimal_sec);
        dict.insert(String::from("neural_cost_multiplier"), mlp_multiplier);
        dict.insert(String::from("compute_bound_ratio"), compute_sec / total_sec);
        dict.insert(String::from("memory_bound_ratio"), mem_sec / total_sec);
        #[allow(clippy::cast_precision_loss)]
        dict.insert(
            String::from("vmem_bytes"),
            program.memory_stats.temp_size_in_bytes as f64,
        );
        dict
    }
}

/// On-device memory usage breakdown for a compiled executable (`PJRT_Executable_GetCompiledMemoryStats`).
#[derive(Debug, Clone, Copy)]
pub struct CompiledMemoryStats {
    /// Size of generated machine code in bytes.
    pub generated_code_size_in_bytes: i64,
    /// Total size of input argument buffers in bytes.
    pub argument_size_in_bytes: i64,
    /// Total size of output buffers in bytes.
    pub output_size_in_bytes: i64,
    /// Amount of aliased (reused) input-to-output memory in bytes.
    pub alias_size_in_bytes: i64,
    /// Temporary scratchpad HBM bytes required during execution.
    pub temp_size_in_bytes: i64,
}

/// SSA register liveness interval `[first_def_pc, last_use_pc]` and assigned linear-scan VMEM offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegisterLivenessInterval {
    /// SSA register slot index.
    pub slot_index: usize,
    /// VLIW bundle PC index where the slot is defined (`0` for entry parameters).
    pub first_def_pc: u32,
    /// Last VLIW bundle PC index where the slot is read or returned.
    pub last_use_pc: u32,
    /// 256-byte-aligned byte size required for this register slot.
    pub size_bytes: usize,
    /// Linear-scan VMEM byte offset assigned to this register slot.
    pub assigned_vmem_offset: u64,
}

/// Hardware physical register file capacities per [`crate::types::TpuGeneration`] (`HardwareRegisterFileConfig`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HardwareRegisterFileConfig {
    /// Target Cloud TPU generation.
    pub generation: crate::types::TpuGeneration,
    /// Number of physical `[8, 128]` 32-bit vector registers (`$v0..$vN`).
    pub num_vregs: u8,
    /// Number of physical scalar general-purpose registers (`$s0..$sN`).
    pub num_sregs: u8,
    /// Number of physical scalar predicate registers (`$p0..$pN`).
    pub num_pregs: u8,
    /// Number of physical systolic matrix accumulator registers (`$m0..$mN`).
    pub num_mregs: u8,
}

impl HardwareRegisterFileConfig {
    /// Returns the architectural [`HardwareRegisterFileConfig`] for `generation`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU generation (`V4`, `V5e`, `V5p`, `V6e`, `V7x`).
    #[must_use]
    pub const fn for_generation(generation: crate::types::TpuGeneration) -> Self {
        match generation {
            crate::types::TpuGeneration::V2
            | crate::types::TpuGeneration::V3
            | crate::types::TpuGeneration::V4
            | crate::types::TpuGeneration::V4Lite => Self {
                generation,
                num_vregs: 32,
                num_sregs: 32,
                num_pregs: 16,
                num_mregs: 4,
            },
            crate::types::TpuGeneration::V5e | crate::types::TpuGeneration::V5p => Self {
                generation,
                num_vregs: 64,
                num_sregs: 32,
                num_pregs: 16,
                num_mregs: 8,
            },
            crate::types::TpuGeneration::V6e => Self {
                generation,
                num_vregs: 64,
                num_sregs: 64,
                num_pregs: 32,
                num_mregs: 16,
            },
            crate::types::TpuGeneration::V7x => Self {
                generation,
                num_vregs: 128,
                num_sregs: 64,
                num_pregs: 32,
                num_mregs: 16,
            },
        }
    }
}

/// Spill or reload operation synthesized by [`LinearScanRegisterAllocator`] when live SSA slots
/// exceed `HardwareRegisterFileConfig::num_vregs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpillAction {
    /// SSA register slot index spilled or reloaded.
    pub slot_index: usize,
    /// Physical vector register index freed or reloaded (`0..num_vregs`).
    pub physical_vreg: u8,
    /// Assigned 256-byte-aligned `VMEM` spill scratchpad byte offset.
    pub spill_vmem_offset: u64,
    /// Program counter (`PC`) at which the spill store or reload occurs.
    pub pc_offset: u32,
    /// True if this action is a `VMEM -> VREG` reload, false if `VREG -> VMEM` spill store.
    pub is_reload: bool,
}

/// 2D spacetime rectangle placement assigned by [`AlternateMemoryBestFitHeap`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VmemRectanglePlacement {
    /// Logical SSA register slot index (`VirtualSlotId`).
    pub slot_index: usize,
    /// Inclusive start program counter (`first_def_pc`).
    pub first_pc: u32,
    /// Inclusive end program counter (`last_use_pc`).
    pub last_pc: u32,
    /// 256-byte-aligned byte size of the buffer.
    pub size_bytes: u64,
    /// Assigned byte offset in `VMEM` (`memory_space = 1`), or `None` if spilled to `HBM` (`memory_space = 0`).
    pub vmem_offset: Option<u64>,
    /// Assigned byte offset in `HBM` (`memory_space = 0`) when spilled.
    pub hbm_spill_offset: Option<u64>,
}

/// Complete allocation report produced by [`AlternateMemoryBestFitHeap`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlternateMemoryHeapReport {
    /// Configured `VMEM` capacity limit in bytes.
    pub vmem_limit_bytes: u64,
    /// Peak `VMEM` byte offset reached across all placed 2D rectangles.
    pub peak_vmem_bytes: u64,
    /// Total bytes spilled to `HBM` (`memory_space = 0`).
    pub spilled_hbm_bytes: u64,
    /// Per-slot 2D spacetime placement records.
    pub placements: Vec<VmemRectanglePlacement>,
    /// Ordered [`crate::proto::HeapSimulatorTraceEventProto`] events (`ALLOC = 0`, `FREE = 1`, `SHARE_WITH = 2`).
    pub trace_events: Vec<crate::proto::HeapSimulatorTraceEventProto>,
}

/// 2D spacetime Best-Fit Heap Allocator (`AlternateMemoryBestFitHeap`, modeling `OpenXLA`'s
/// `xla/service/memory_space_assignment/best_fit_repacker.cc`).
///
/// Treats each tensor live range as a 2D rectangle `[first_def_pc..=last_use_pc] x [vmem_offset..vmem_offset + size_bytes]`
/// aligned to `256`-byte TPU VMEM granules, re-using `VMEM` offsets across non-overlapping temporal live intervals
/// and recording `SHARE_WITH` events in [`crate::proto::HeapSimulatorTraceProto`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlternateMemoryBestFitHeap {
    /// Maximum `VMEM` scratchpad capacity in bytes.
    pub vmem_limit_bytes: u64,
}

impl AlternateMemoryBestFitHeap {
    /// Creates a new [`AlternateMemoryBestFitHeap`] with the given `vmem_limit_bytes`.
    ///
    /// # Arguments
    ///
    /// * `vmem_limit_bytes` - Maximum `VMEM` capacity in bytes (aligned upward to 256 bytes).
    #[must_use]
    pub const fn new(vmem_limit_bytes: u64) -> Self {
        let aligned = (vmem_limit_bytes.saturating_add(255)) & !255;
        Self {
            vmem_limit_bytes: if aligned < 256 { 256 } else { aligned },
        }
    }

    /// Packs `intervals` into `self.vmem_limit_bytes` using 2D spacetime best-fit strip packing.
    ///
    /// # Arguments
    ///
    /// * `intervals` - Slice of [`RegisterLivenessInterval`]s sorted by start PC.
    #[must_use]
    pub fn allocate(&self, intervals: &[RegisterLivenessInterval]) -> AlternateMemoryHeapReport {
        self.allocate_with_trace(intervals, true)
    }

    /// Packs `intervals` into `self.vmem_limit_bytes` using 2D spacetime best-fit strip packing,
    /// materializing [`crate::proto::HeapSimulatorTraceEventProto`] records only when `emit_trace` is `true`.
    ///
    /// # Arguments
    ///
    /// * `intervals` - Slice of [`RegisterLivenessInterval`]s sorted by start PC.
    /// * `emit_trace` - When `true`, sorts placements and builds `HeapSimulatorTraceEventProto` events.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn allocate_with_trace(
        &self,
        intervals: &[RegisterLivenessInterval],
        emit_trace: bool,
    ) -> AlternateMemoryHeapReport {
        let mut order: Vec<usize> = (0..intervals.len()).collect();
        order.sort_by(|&a, &b| {
            let sz_a = intervals.get(a).map_or(0, |iv| iv.size_bytes);
            let sz_b = intervals.get(b).map_or(0, |iv| iv.size_bytes);
            sz_b.cmp(&sz_a).then_with(|| a.cmp(&b))
        });

        let mut placements: Vec<VmemRectanglePlacement> = Vec::with_capacity(intervals.len());
        let mut peak_vmem_bytes = 0_u64;
        let mut spilled_hbm_bytes = 0_u64;

        for &idx in &order {
            let fallback_iv = RegisterLivenessInterval {
                slot_index: 0,
                first_def_pc: 0,
                last_use_pc: 0,
                size_bytes: 0,
                assigned_vmem_offset: 0,
            };
            let iv = intervals.get(idx).unwrap_or(&fallback_iv);
            let size = ((iv.size_bytes.max(256) as u64).saturating_add(255)) & !255;
            let mut overlapping: Vec<(u64, u64)> = placements
                .iter()
                .filter(|p| p.first_pc.max(iv.first_def_pc) <= p.last_pc.min(iv.last_use_pc))
                .filter_map(|p| {
                    p.vmem_offset
                        .map(|off| (off, off.saturating_add(p.size_bytes)))
                })
                .collect();
            overlapping.sort_by_key(|&(start, _)| start);

            let mut cand_off = 0_u64;
            for (occ_start, occ_end) in overlapping {
                if cand_off.saturating_add(size) <= occ_start {
                    break;
                }
                cand_off = cand_off.max(occ_end);
            }

            let vmem_offset = (cand_off.saturating_add(size) <= self.vmem_limit_bytes).then(|| {
                peak_vmem_bytes = peak_vmem_bytes.max(cand_off.saturating_add(size));
                cand_off
            });
            let hbm_spill_offset = vmem_offset.is_none().then(|| {
                let spill_off = spilled_hbm_bytes;
                spilled_hbm_bytes = spilled_hbm_bytes.saturating_add(size);
                spill_off
            });
            placements.push(VmemRectanglePlacement {
                slot_index: iv.slot_index,
                first_pc: iv.first_def_pc,
                last_pc: iv.last_use_pc,
                size_bytes: size,
                vmem_offset,
                hbm_spill_offset,
            });
        }

        let mut trace_events = Vec::new();
        if emit_trace {
            placements.sort_by_key(|p| (p.first_pc, p.slot_index));
            trace_events.reserve(placements.len() * 2);
            let mut offset_owner: std::collections::BTreeMap<u64, i64> =
                std::collections::BTreeMap::new();
            for p in &placements {
                let buf_id = i64::try_from(p.slot_index).unwrap_or(0);
                let (kind, canon_id) = p.vmem_offset.map_or((0, 0), |v_off| {
                    offset_owner.get(&v_off).copied().map_or_else(
                        || {
                            offset_owner.insert(v_off, buf_id);
                            (0, 0)
                        },
                        |cid| (2, cid),
                    )
                });
                trace_events.push(crate::proto::HeapSimulatorTraceEventProto {
                    kind,
                    buffer_id: buf_id,
                    computation_name: String::from("main"),
                    instruction_name: format!("slot_{}", p.slot_index),
                    share_with_canonical_id: canon_id,
                });
                trace_events.push(crate::proto::HeapSimulatorTraceEventProto {
                    kind: 1,
                    buffer_id: buf_id,
                    computation_name: String::from("main"),
                    instruction_name: format!("slot_{}_end_pc_{}", p.slot_index, p.last_pc),
                    share_with_canonical_id: 0,
                });
            }
        }

        AlternateMemoryHeapReport {
            vmem_limit_bytes: self.vmem_limit_bytes,
            peak_vmem_bytes: peak_vmem_bytes.max(256),
            spilled_hbm_bytes,
            placements,
            trace_events,
        }
    }
}

/// Complete physical register assignment and `VMEM` spill report produced by [`LinearScanRegisterAllocator`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinearScanAllocationReport {
    /// Hardware register file configuration used during allocation.
    pub config: HardwareRegisterFileConfig,
    /// Mapping from SSA `slot_index` to assigned physical vector register (`0..num_vregs`).
    pub slot_to_vreg: std::collections::BTreeMap<usize, u8>,
    /// Mapping from SSA `slot_index` to assigned physical scalar register (`0..num_sregs`).
    pub slot_to_sreg: std::collections::BTreeMap<usize, u8>,
    /// Mapping from SSA `slot_index` to assigned physical matrix accumulator (`0..num_mregs`).
    pub slot_to_mreg: std::collections::BTreeMap<usize, u8>,
    /// Synthesized `VREG -> VMEM` spill stores and `VMEM -> VREG` reloads.
    pub spill_actions: Vec<SpillAction>,
    /// Total `VMEM` scratchpad bytes consumed by register spills.
    pub total_spill_vmem_bytes: u64,
}

/// Poletto-Sarkar Linear-Scan Register Allocator with furthest-next-use `VMEM` spilling
/// (`LinearScanRegisterAllocator`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearScanRegisterAllocator {
    /// Target hardware register file configuration.
    pub config: HardwareRegisterFileConfig,
}

impl LinearScanRegisterAllocator {
    /// Creates a new [`LinearScanRegisterAllocator`] for `generation`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU generation.
    #[must_use]
    pub const fn new(generation: crate::types::TpuGeneration) -> Self {
        Self {
            config: HardwareRegisterFileConfig::for_generation(generation),
        }
    }

    /// Creates a [`LinearScanRegisterAllocator`] with an explicit `max_vregs` override (for testing spill pressure).
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU generation.
    /// * `max_vregs` - Maximum physical vector registers (`>= 2`).
    #[must_use]
    pub const fn with_max_vregs(generation: crate::types::TpuGeneration, max_vregs: u8) -> Self {
        let mut cfg = HardwareRegisterFileConfig::for_generation(generation);
        cfg.num_vregs = max_vregs;
        Self { config: cfg }
    }

    /// Allocates physical `Vreg`, `Sreg`, and `Mreg` registers across `intervals`,
    ///
    /// synthesizing [`SpillAction`]s (both `VREG -> VMEM` store and `VMEM -> VREG` reload) whenever active live intervals exceed `self.config.num_vregs`.
    ///
    /// # Arguments
    ///
    /// * `intervals` - Sorted SSA [`RegisterLivenessInterval`]s from [`CompiledProgram::compute_liveness_intervals`].
    /// * `base_spill_vmem_offset` - Starting `VMEM` byte offset for spill slots.
    #[must_use]
    pub fn allocate(
        &self,
        intervals: &[RegisterLivenessInterval],
        base_spill_vmem_offset: u64,
    ) -> LinearScanAllocationReport {
        let mut sorted = intervals.to_vec();
        sorted.sort_by_key(|iv| (iv.first_def_pc, iv.slot_index));

        let mut free_vregs: Vec<u8> = (0..self.config.num_vregs).rev().collect();
        // Active list: (last_use_pc, slot_index, assigned_vreg, size_bytes)
        let mut active: Vec<(u32, usize, u8, usize)> = Vec::new();
        let mut vreg_map = std::collections::BTreeMap::new();
        let mut scalar_map = std::collections::BTreeMap::new();
        let mut matrix_map = std::collections::BTreeMap::new();
        let mut spill_actions = Vec::new();
        let mut next_spill_off = base_spill_vmem_offset;

        for (ord, iv) in sorted.iter().enumerate() {
            // Expire old intervals whose last_use_pc < iv.first_def_pc
            active.retain(|&(end_pc, _, vreg, _)| {
                if end_pc < iv.first_def_pc {
                    free_vregs.push(vreg);
                    false
                } else {
                    true
                }
            });

            #[allow(clippy::cast_possible_truncation)]
            let sreg = (ord % usize::from(self.config.num_sregs.max(1))) as u8;
            #[allow(clippy::cast_possible_truncation)]
            let mreg = (ord % usize::from(self.config.num_mregs.max(1))) as u8;
            scalar_map.insert(iv.slot_index, sreg);
            matrix_map.insert(iv.slot_index, mreg);

            if let Some(vreg) = free_vregs.pop() {
                vreg_map.insert(iv.slot_index, vreg);
                active.push((iv.last_use_pc, iv.slot_index, vreg, iv.size_bytes));
                active.sort_by_key(|&(end_pc, _, _, _)| end_pc);
            } else {
                // Spill the active interval with the furthest last_use_pc
                let victim_entry =
                    active
                        .pop()
                        .unwrap_or((iv.last_use_pc, iv.slot_index, 0, iv.size_bytes));
                let (victim_end, victim_slot, stolen_vreg, victim_sz) = victim_entry;
                let spill_off = next_spill_off;
                let aligned_sz =
                    u64::try_from(victim_sz.max(256).div_ceil(256) * 256).unwrap_or(256);
                next_spill_off = next_spill_off.saturating_add(aligned_sz);

                // Emit VREG -> VMEM spill store at iv.first_def_pc
                spill_actions.push(SpillAction {
                    slot_index: victim_slot,
                    physical_vreg: stolen_vreg,
                    spill_vmem_offset: spill_off,
                    pc_offset: iv.first_def_pc,
                    is_reload: false,
                });
                // Emit VMEM -> VREG reload at victim_end
                spill_actions.push(SpillAction {
                    slot_index: victim_slot,
                    physical_vreg: stolen_vreg,
                    spill_vmem_offset: spill_off,
                    pc_offset: victim_end,
                    is_reload: true,
                });

                vreg_map.insert(iv.slot_index, stolen_vreg);
                active.push((iv.last_use_pc, iv.slot_index, stolen_vreg, iv.size_bytes));
                active.sort_by_key(|&(end_pc, _, _, _)| end_pc);
            }
        }

        LinearScanAllocationReport {
            config: self.config,
            slot_to_vreg: vreg_map,
            slot_to_sreg: scalar_map,
            slot_to_mreg: matrix_map,
            spill_actions,
            total_spill_vmem_bytes: next_spill_off.saturating_sub(base_spill_vmem_offset),
        }
    }
}

impl LinearScanAllocationReport {
    /// Converts this [`LinearScanAllocationReport`] and `intervals` into a wire-compatible [`crate::proto::LloRegisterAllocationProto`]
    ///
    /// (`platforms_deepsea.jellyfish.llo.LloRegisterAllocationProto`).
    ///
    /// # Arguments
    ///
    /// * `intervals` - Liveness intervals from [`CompiledProgram::compute_liveness_intervals`].
    #[must_use]
    pub fn to_llo_register_allocation_proto(
        &self,
        intervals: &[RegisterLivenessInterval],
    ) -> crate::proto::LloRegisterAllocationProto {
        let mut live_intervals = Vec::with_capacity(intervals.len());
        for iv in intervals {
            let phys = u32::from(self.slot_to_vreg.get(&iv.slot_index).copied().unwrap_or(0));
            let is_spilled = self
                .spill_actions
                .iter()
                .any(|s| s.slot_index == iv.slot_index);
            live_intervals.push(crate::proto::LloLiveIntervalProto {
                virtual_reg_id: u32::try_from(iv.slot_index).unwrap_or(0),
                reg_class: 1,
                def_pc: iv.first_def_pc,
                last_use_pc: iv.last_use_pc,
                assigned_phys_reg: phys,
                spilled: is_spilled,
            });
        }
        let mut spill_slots = Vec::new();
        for store in self.spill_actions.iter().filter(|a| !a.is_reload) {
            spill_slots.push(crate::proto::LloSpillSlotProto {
                virtual_reg_id: u32::try_from(store.slot_index).unwrap_or(0),
                memory_space: 1,
                byte_offset: store.spill_vmem_offset,
                byte_size: 4096,
            });
        }
        crate::proto::LloRegisterAllocationProto {
            computation_name: String::from("main"),
            max_live_vregs: u32::try_from(self.slot_to_vreg.len()).unwrap_or(0),
            max_live_sregs: u32::try_from(self.slot_to_sreg.len()).unwrap_or(0),
            live_intervals,
            spill_slots,
        }
    }

    /// Splices `D0` `VMEM` spill store (`dma_opcode = 2`) and reload (`dma_opcode = 1`)
    /// [`LloBundle`]s into `bundles` at the exact program counters
    /// recorded in `self.spill_actions`.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Architectural VLIW instruction stream to augment with spill/reload bundles.
    #[must_use]
    pub fn splice_spill_bundles(&self, bundles: &[LloBundle]) -> Vec<LloBundle> {
        if self.spill_actions.is_empty() {
            return bundles.to_vec();
        }
        let mut out = Vec::with_capacity(bundles.len() + self.spill_actions.len());
        for (idx, b) in bundles.iter().enumerate() {
            let pc = u32::try_from(idx).unwrap_or(0);
            for act in self
                .spill_actions
                .iter()
                .filter(|a| !a.is_reload && a.pc_offset == pc)
            {
                let mut spill_b = *b;
                spill_b.bundle_flags |= 1 << 4;
                #[allow(clippy::cast_possible_truncation)]
                {
                    spill_b.scalar_slots[0].imm32 = act.spill_vmem_offset as u32;
                }
                spill_b.vector_slots[0].dst_vreg = u32::from(act.physical_vreg);
                spill_b.dma_slot.dma_opcode = 2;
                spill_b.dma_slot.src_space = 1;
                spill_b.dma_slot.dst_space = 1;
                out.push(spill_b);
            }
            out.push(*b);
            for act in self
                .spill_actions
                .iter()
                .filter(|a| a.is_reload && a.pc_offset == pc)
            {
                let mut reload_b = *b;
                reload_b.bundle_flags |= 1 << 4;
                #[allow(clippy::cast_possible_truncation)]
                {
                    reload_b.scalar_slots[0].imm32 = act.spill_vmem_offset as u32;
                }
                reload_b.vector_slots[0].dst_vreg = u32::from(act.physical_vreg);
                reload_b.dma_slot.dma_opcode = 1;
                reload_b.dma_slot.src_space = 1;
                reload_b.dma_slot.dst_space = 1;
                out.push(reload_b);
            }
        }
        out
    }
}

/// Topological schedule and HBM buffer assignment report produced by [`analyze_hlo_computation_dag`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HloDagAnalysisReport {
    /// Topologically sorted HLO instruction IDs (`operand` before `user`).
    pub topological_order: Vec<i64>,
    /// Deterministic insertion-ordered map from instruction ID to 4096-byte-aligned HBM byte offset.
    pub buffer_offsets: IndexMap<i64, u64, std::hash::RandomState>,
    /// Total HBM bytes planned across all scheduled instructions.
    pub total_hbm_bytes: u64,
}

/// Builds a `petgraph::graph::DiGraph` over an [`HloComputationProto`], verifies DAG acyclicity via `petgraph::algo::toposort`,
///
/// and assigns 4096-byte-aligned HBM offsets in an `indexmap::IndexMap`.
///
/// # Arguments
///
/// * `computation` - Wire-decoded [`HloComputationProto`] to schedule and plan.
///
/// # Errors
///
/// Returns [`LibTpuError::CompilationFailed`] if the instruction dependency graph contains a cycle.
pub fn analyze_hlo_computation_dag(
    computation: &HloComputationProto,
) -> LibTpuResult<HloDagAnalysisReport> {
    let mut graph = DiGraph::<i64, ()>::new();
    let mut id_to_node = IndexMap::with_hasher(std::hash::RandomState::new());
    let mut id_to_bytes = IndexMap::with_hasher(std::hash::RandomState::new());

    let mut nodes = Vec::with_capacity(computation.instructions.len());
    for inst in &computation.instructions {
        let node = graph.add_node(inst.id);
        nodes.push(node);
        id_to_node.insert(inst.id, node);
        let elem_count: u64 = inst.shape.as_ref().map_or(1, |s| {
            s.dimensions.iter().fold(1_u64, |acc, &d| {
                acc.saturating_mul(u64::try_from(d).unwrap_or(1).max(1))
            })
        });
        let raw_bytes = elem_count.saturating_mul(4).max(256);
        let aligned_bytes = raw_bytes.div_ceil(4096) * 4096;
        id_to_bytes.insert(inst.id, aligned_bytes);
    }

    for (inst, &dst_node) in computation.instructions.iter().zip(nodes.iter()) {
        for &op_id in &inst.operand_ids {
            if let Some(&src_node) = id_to_node.get(&op_id) {
                graph.add_edge(src_node, dst_node, ());
            }
        }
    }

    let sorted_nodes = toposort(&graph, None).map_err(|_| LibTpuError::CompilationFailed {
        reason: format!(
            "Dependency cycle detected in HloComputationProto '{}'",
            computation.name
        ),
    })?;

    let mut topological_order = Vec::with_capacity(sorted_nodes.len());
    let mut buffer_offsets = IndexMap::with_hasher(std::hash::RandomState::new());
    let mut next_offset = 0_u64;

    for node_idx in sorted_nodes {
        let inst_id = graph.node_weight(node_idx).copied().unwrap_or(0);
        topological_order.push(inst_id);
        buffer_offsets.insert(inst_id, next_offset);
        let sz = id_to_bytes.get(&inst_id).copied().unwrap_or(4096);
        next_offset = next_offset.saturating_add(sz);
    }

    Ok(HloDagAnalysisReport {
        topological_order,
        buffer_offsets,
        total_hbm_bytes: next_offset,
    })
}

/// Phased compilation pipeline, shape inference, GSPMD/Shardy propagation, and HLO fusion.
///
mod sharding_fusion_passes;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::sharding_fusion_passes::*;
/// VMEM scratchpad allocation, LLO VLIW packing, CSE/DCE/LICM/LHS passes, and `run_all_passes`.
///
mod vliw_regalloc_driver;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::vliw_regalloc_driver::*;

/// Unit tests for scalar splat broadcast forwarding and SPMD `ShardToFullShape` sync.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
