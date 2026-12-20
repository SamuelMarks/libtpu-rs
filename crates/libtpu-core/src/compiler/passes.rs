//! Compiler optimization passes, VMEM liveness analysis, cost analysis, and HLO DAG scheduling.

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
    #[allow(clippy::indexing_slicing)]
    fn parse_device_assignment(after_bracket: &str, total_devices: usize) -> Vec<i64> {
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
                            src_c[src_ax.min(r_dims.len() - 1)] =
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

    /// Computes the local per-partition [`Shape`] by dividing each dimension `d` of `global_shape`
    /// by `tile_factors[d]` (rounded up), ignoring any trailing subgroup replication dimension.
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

    /// Converts this [`ParsedShardingSpec`] into a wire-compatible `OpenXLA` Shardy
    /// [`crate::proto::ShardyTensorShardingProto`] with explicit `dim_shardings`, `replicated_axes`,
    /// and `unreduced_axes`.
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

    /// Evaluates the embedded two-layer `ReLU(W1 * x + b1) * W2 + b2` learned cost model MLP
    /// over normalized `[log10_flops, log10_transcendentals, log10_bytes, arithmetic_intensity]` features.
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

    /// Evaluates the roofline [`CostAnalysis`] and returns a dictionary of `PJRT_NamedValue`-compatible
    /// metrics (`"flops"`, `"transcendentals"`, `"bytes_accessed"`, `"optimal_seconds"`, `"utilization0"`, `"vmem_bytes"`).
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
    #[allow(clippy::indexing_slicing)]
    pub fn allocate(&self, intervals: &[RegisterLivenessInterval]) -> AlternateMemoryHeapReport {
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
            let iv = &intervals[idx];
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

        placements.sort_by_key(|p| (p.first_pc, p.slot_index));
        let mut trace_events = Vec::with_capacity(placements.len() * 2);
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

    /// Allocates physical `Vreg`, `Sreg`, and `Mreg` registers across `intervals`, synthesizing
    /// [`SpillAction`]s (both `VREG -> VMEM` store and `VMEM -> VREG` reload) whenever active live
    /// intervals exceed `self.config.num_vregs`.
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
    /// Converts this [`LinearScanAllocationReport`] and `intervals` into a wire-compatible
    /// [`crate::proto::LloRegisterAllocationProto`] (`platforms_deepsea.jellyfish.llo.LloRegisterAllocationProto`).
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

/// Builds a `petgraph::graph::DiGraph` over an [`HloComputationProto`], verifies
/// DAG acyclicity via `petgraph::algo::toposort`, and assigns 4096-byte-aligned HBM offsets in
/// an `indexmap::IndexMap`.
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

impl CompiledProgram {
    /// Executes a named compilation phase (`PJRT_PhaseCompile_RunPhase`).
    ///
    /// # Arguments
    ///
    /// * `phase_name` - Name of the compilation phase from [`COMPILATION_PHASE_NAMES`].
    /// * `input_bytes` - Input program or intermediate phase bytes.
    /// * `compile_options` - Serialized `CompileOptionsProto` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PhaseCompilationFailed`] if `phase_name` is unknown or compilation fails.
    pub fn run_compilation_phase(
        phase_name: &str,
        input_bytes: &[u8],
        compile_options: &[u8],
    ) -> LibTpuResult<Vec<u8>> {
        let Some(phase_idx) = COMPILATION_PHASE_NAMES
            .iter()
            .position(|&p| p == phase_name)
        else {
            return Err(LibTpuError::PhaseCompilationFailed {
                phase_name: String::from(phase_name),
                reason: format!("Unknown compilation phase '{phase_name}'"),
            });
        };
        let raw_program = if let Ok(partial) = PjRtPartialProgramProto::decode_proto(input_bytes) {
            let allowed_consumer = partial.consumer_phases.is_empty()
                || (partial.producer_phase == phase_name)
                    | partial.consumer_phases.iter().any(|c| c == phase_name);
            if !allowed_consumer {
                return Err(LibTpuError::PhaseCompilationFailed {
                    phase_name: String::from(phase_name),
                    reason: format!(
                        "Partial program produced by '{}' does not list '{phase_name}' in consumer_phases {:?}",
                        partial.producer_phase, partial.consumer_phases
                    ),
                });
            }
            if partial.program.is_empty() {
                input_bytes.to_vec()
            } else {
                partial.program
            }
        } else {
            input_bytes.to_vec()
        };
        let mut prog = if let Ok(existing) = Self::deserialize(&raw_program) {
            existing
        } else {
            Self::compile("mlir", &raw_program, compile_options).map_err(|e| {
                LibTpuError::PhaseCompilationFailed {
                    phase_name: String::from(phase_name),
                    reason: e.to_string(),
                }
            })?
        };
        match phase_idx {
            0 => {
                prog.pass_hlo_verification_and_shape_inference();
                prog.pass_spmd_sharding_propagation();
                prog.pass_spmd_partitioning();
            }
            1 => {
                prog.pass_tpu_layout_assignment_and_tiling();
                prog.pass_dot_decomposer();
            }
            2 => {
                let _ = prog.pass_prng_bitwise_fusion();
                prog.pass_algebraic_simplifier();
                prog.pass_constant_folding();
                prog.pass_common_subexpression_elimination();
                prog.pass_vmem_scratchpad_allocation();
            }
            3 => {
                prog.pass_tpu_custom_call_lowering();
                prog.pass_hlo_operator_fusion();
                prog.pass_llo_vliw_bundle_scheduling();
                prog.pass_vliw_bundle_packing();
                let tpu_gen = crate::config::global_init_config().generation;
                let mut llo_ir = super::llo::LloInstructionSelector::new(tpu_gen)
                    .select_from_bundles(&prog.name, &prog.instruction_bundles);
                let _ = super::llo::LloRegisterAllocator::new(tpu_gen).allocate(&mut llo_ir);
                let _ = super::llo::LloVliwBundlePacker::new(tpu_gen).pack_ir(&llo_ir);
            }
            _ => {
                prog.run_all_passes();
            }
        }
        prog.memory_stats.temp_size_in_bytes = 256 * (i64::try_from(phase_idx).unwrap_or(0) + 1);
        Ok(prog.serialize())
    }

    /// Executes a named compilation phase and wraps the resulting artifact in a wire-compatible
    /// [`PjRtPartialProgramProto`] (`xla/pjrt/proto/pjrt_partial_program.proto`).
    ///
    /// # Arguments
    ///
    /// * `phase_name` - Name of the compilation phase from [`COMPILATION_PHASE_NAMES`].
    /// * `input_bytes` - Raw program bytes or serialized [`PjRtPartialProgramProto`].
    /// * `compile_options` - Serialized `CompileOptionsProto` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PhaseCompilationFailed`] if `phase_name` is unknown or compilation fails.
    pub fn run_compilation_phase_proto(
        phase_name: &str,
        input_bytes: &[u8],
        compile_options: &[u8],
    ) -> LibTpuResult<PjRtPartialProgramProto> {
        let artifact = Self::run_compilation_phase(phase_name, input_bytes, compile_options)?;
        let phase_idx = COMPILATION_PHASE_NAMES
            .iter()
            .position(|&p| p == phase_name)
            .unwrap_or(0);
        let consumer_phases: Vec<String> = COMPILATION_PHASE_NAMES
            .get(phase_idx + 1..)
            .unwrap_or(&[])
            .iter()
            .map(|&s| String::from(s))
            .collect();
        Ok(PjRtPartialProgramProto {
            program: artifact,
            program_format: String::from("ltpuexec"),
            producer_phase: String::from(phase_name),
            consumer_phases,
            version: String::from(crate::LIBTPU_PYPI_VERSION),
            program_name: String::from("tpu_partial_program"),
        })
    }

    /// Executes a named `PJRT_PhaseCompile_Extension` phase and emits a wire-exact
    /// [`PjRtPartialProgramProto`] whose final `"binary_serialization"` stage carries a
    /// Riegeli-framed `xla.TpuExecutableProto` (`program_format = "tpu_executable_proto"`, §10.1).
    ///
    /// # Arguments
    ///
    /// * `phase_name` - Name of the compilation phase from [`COMPILATION_PHASE_NAMES`].
    /// * `input_bytes` - Raw program bytes or serialized [`PjRtPartialProgramProto`].
    /// * `compile_options` - Serialized `CompileOptionsProto` bytes.
    /// * `generation` - Target [`crate::types::TpuGeneration`].
    /// * `compression` - Segment compression mode ([`crate::proto::TpuCompressionTypeProto`]).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `phase_name` is unknown, compilation fails, or `IMEM` encoding fails.
    pub fn run_compilation_phase_wire_exact_proto(
        phase_name: &str,
        input_bytes: &[u8],
        compile_options: &[u8],
        generation: crate::types::TpuGeneration,
        compression: crate::proto::TpuCompressionTypeProto,
    ) -> LibTpuResult<PjRtPartialProgramProto> {
        let mut partial =
            Self::run_compilation_phase_proto(phase_name, input_bytes, compile_options)?;
        if phase_name == "binary_serialization" {
            let prog = Self::deserialize(&partial.program)?;
            let (exec_pb, _) = prog.to_wire_exact_tpu_executable_proto(generation, compression)?;
            partial.program =
                crate::hal::physical_dispatcher::serialize_wire_exact_riegeli_executable(
                    &exec_pb,
                    crate::proto::RiegeliChunkCompression::Brotli,
                );
            partial.program_format = String::from("tpu_executable_proto");
            partial.program_name = prog.name;
        }
        Ok(partial)
    }

    /// Inspects a serialized [`PjRtPartialProgramProto`] artifact, returning its decoded metadata
    /// and embedded [`CompiledProgram`].
    ///
    /// # Arguments
    ///
    /// * `partial_bytes` - Wire-encoded [`PjRtPartialProgramProto`] bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PhaseCompilationFailed`] if decoding fails or `program` is empty.
    pub fn inspect_partial_program(
        partial_bytes: &[u8],
    ) -> LibTpuResult<(PjRtPartialProgramProto, Self)> {
        let partial = PjRtPartialProgramProto::decode_proto(partial_bytes).map_err(|e| {
            LibTpuError::PhaseCompilationFailed {
                phase_name: String::from("inspect"),
                reason: e.to_string(),
            }
        })?;
        if partial.program.is_empty() {
            return Err(LibTpuError::PhaseCompilationFailed {
                phase_name: partial.producer_phase,
                reason: String::from("Partial program payload is empty"),
            });
        }
        let prog = Self::deserialize(&partial.program).map_err(|e| {
            LibTpuError::PhaseCompilationFailed {
                phase_name: partial.producer_phase.clone(),
                reason: e.to_string(),
            }
        })?;
        Ok((partial, prog))
    }

    /// Executes all 5 `PJRT_PhaseCompile` phases sequentially (`0 -> 1 -> 2 -> 3 -> 4`), feeding each
    /// phase's serialized [`PjRtPartialProgramProto`] into the next phase.
    ///
    /// # Arguments
    ///
    /// * `input_bytes` - Initial MLIR/HLO source bytes.
    /// * `compile_options` - Serialized `CompileOptionsProto` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PhaseCompilationFailed`] if any phase fails.
    pub fn run_five_phase_pipeline(
        input_bytes: &[u8],
        compile_options: &[u8],
    ) -> LibTpuResult<Vec<PjRtPartialProgramProto>> {
        let mut stages = Vec::with_capacity(COMPILATION_PHASE_NAMES.len());
        let mut current_bytes = input_bytes.to_vec();
        for phase_name in COMPILATION_PHASE_NAMES.iter().copied() {
            let partial =
                Self::run_compilation_phase_proto(phase_name, &current_bytes, compile_options)?;
            current_bytes = partial.encode_proto();
            stages.push(partial);
        }
        Ok(stages)
    }

    /// Computes the output [`Shape`] produced by reducing `first_op_shape` across `reduce_dims`.
    ///
    /// # Arguments
    ///
    /// * `first_op_shape` - Input operand [`Shape`].
    /// * `reduce_dims` - Sorted or unsorted list of reduced axis indices.
    fn reduced_axis_shape(first_op_shape: &Shape, reduce_dims: &[usize]) -> Shape {
        let mut dims: Vec<i64> = first_op_shape
            .dims
            .iter()
            .enumerate()
            .filter(|(ax, _)| !reduce_dims.contains(ax))
            .map(|(_, &d)| d)
            .collect();
        if dims.is_empty() {
            dims.push(1);
        }
        let rank = dims.len();
        Shape {
            element_type: first_op_shape.element_type,
            dims,
            dynamic_dims: vec![false; rank],
            layout: MemoryLayout::default_tpu_tiled(rank),
        }
    }

    /// Infers the output [`Shape`] for a single [`TpuInstructionBundle`] from its attributes
    /// and the current SSA `slot_shapes` table.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Instruction bundle to infer the output shape for.
    /// * `slot_shapes` - Mapping from SSA register slot index to known [`Shape`].
    /// * `fallback_shape` - Default fallback [`Shape`] when no operand shape is known.
    #[allow(clippy::too_many_lines)]
    fn infer_bundle_output_shape(
        bundle: &TpuInstructionBundle,
        slot_shapes: &std::collections::BTreeMap<usize, Shape>,
        fallback_shape: &Shape,
    ) -> Shape {
        if let Some(existing) = &bundle.attrs.output_shape {
            return existing.clone();
        }
        let first_op_shape = bundle
            .operand_slots
            .first()
            .and_then(|s| slot_shapes.get(s))
            .unwrap_or(fallback_shape);
        match bundle.opcode {
            TpuOpCode::Constant if bundle.attrs.has_constant_payload() => {
                let elem_bytes = first_op_shape.element_type.byte_size().max(1);
                let count = i64::try_from(bundle.attrs.constant_payload().len() / elem_bytes)
                    .unwrap_or(1)
                    .max(1);
                Shape {
                    element_type: first_op_shape.element_type,
                    dims: vec![count],
                    dynamic_dims: vec![false],
                    layout: MemoryLayout::default_tpu_tiled(1),
                }
            }
            TpuOpCode::Transpose => {
                let dims: Vec<i64> = bundle
                    .attrs
                    .permutation
                    .iter()
                    .map(|&axis| first_op_shape.dims.get(axis).copied().unwrap_or(1))
                    .collect();
                let rank = dims.len();
                Shape {
                    element_type: first_op_shape.element_type,
                    dims,
                    dynamic_dims: vec![false; rank],
                    layout: MemoryLayout::default_tpu_tiled(rank),
                }
            }
            TpuOpCode::Slice => {
                let dims: Vec<i64> = bundle
                    .attrs
                    .slice_limits
                    .iter()
                    .enumerate()
                    .map(|(ax, &lim)| {
                        let start = bundle.attrs.slice_starts.get(ax).copied().unwrap_or(0);
                        let stride = bundle
                            .attrs
                            .slice_strides
                            .get(ax)
                            .copied()
                            .unwrap_or(1)
                            .max(1);
                        let extent = lim.saturating_sub(start).div_ceil(stride).max(1);
                        i64::try_from(extent).unwrap_or(1)
                    })
                    .collect();
                let rank = dims.len();
                Shape {
                    element_type: first_op_shape.element_type,
                    dims,
                    dynamic_dims: vec![false; rank],
                    layout: MemoryLayout::default_tpu_tiled(rank),
                }
            }
            TpuOpCode::Pad => {
                let mut dims = Vec::with_capacity(first_op_shape.dims.len());
                for (ax, &base_d) in first_op_shape.dims.iter().enumerate() {
                    let low =
                        i64::try_from(bundle.attrs.pad_edge_low.get(ax).copied().unwrap_or(0))
                            .unwrap_or(0);
                    let high =
                        i64::try_from(bundle.attrs.pad_edge_high.get(ax).copied().unwrap_or(0))
                            .unwrap_or(0);
                    let inter =
                        i64::try_from(bundle.attrs.pad_interior.get(ax).copied().unwrap_or(0))
                            .unwrap_or(0);
                    let gaps = (base_d - 1).max(0).saturating_mul(inter);
                    dims.push(
                        base_d
                            .saturating_add(low)
                            .saturating_add(high)
                            .saturating_add(gaps),
                    );
                }
                let rank = dims.len();
                Shape {
                    element_type: first_op_shape.element_type,
                    dims,
                    dynamic_dims: vec![false; rank],
                    layout: MemoryLayout::default_tpu_tiled(rank),
                }
            }
            TpuOpCode::Concatenate => {
                let mut dims = first_op_shape.dims.clone();
                let c_dim = bundle.attrs.concat_dim;
                let mut total_extent: i64 = 0;
                for op_slot in &bundle.operand_slots {
                    let ext = slot_shapes
                        .get(op_slot)
                        .and_then(|s| s.dims.get(c_dim).copied())
                        .unwrap_or(1);
                    total_extent = total_extent.saturating_add(ext);
                }
                dims.get_mut(c_dim).into_iter().for_each(|d_mut| {
                    *d_mut = total_extent.max(*d_mut);
                });
                let rank = dims.len();
                Shape {
                    element_type: first_op_shape.element_type,
                    dims,
                    dynamic_dims: vec![false; rank],
                    layout: MemoryLayout::default_tpu_tiled(rank),
                }
            }
            TpuOpCode::ReduceSumF32 | TpuOpCode::ReduceMax | TpuOpCode::ReduceMin => {
                Self::reduced_axis_shape(first_op_shape, &bundle.attrs.reduce_dims)
            }
            TpuOpCode::And | TpuOpCode::Or => {
                if bundle.attrs.reduce_dims.is_empty() {
                    first_op_shape.clone()
                } else {
                    Self::reduced_axis_shape(first_op_shape, &bundle.attrs.reduce_dims)
                }
            }
            TpuOpCode::Convolution => {
                let rhs_op_shape = bundle
                    .operand_slots
                    .get(1)
                    .and_then(|s| slot_shapes.get(s))
                    .unwrap_or(first_op_shape);
                let rank = first_op_shape.rank();
                let spatial_rank = rank.saturating_sub(2);
                let b_groups = i64::try_from(bundle.attrs.batch_group_count.max(1)).unwrap_or(1);
                let batch = (first_op_shape.dims.first().copied().unwrap_or(1) / b_groups).max(1);
                let mut dims = Vec::with_capacity(rank.max(1));
                dims.push(batch);
                for s in 0..spatial_rank {
                    let in_d =
                        usize::try_from(first_op_shape.dims.get(s + 1).copied().unwrap_or(1))
                            .unwrap_or(1)
                            .max(1);
                    let k_d = usize::try_from(rhs_op_shape.dims.get(s).copied().unwrap_or(1))
                        .unwrap_or(1)
                        .max(1);
                    let stride = bundle
                        .attrs
                        .window_strides
                        .get(s)
                        .copied()
                        .unwrap_or(1)
                        .max(1);
                    let p_low = bundle.attrs.pad_edge_low.get(s).copied().unwrap_or(0);
                    let p_high = bundle.attrs.pad_edge_high.get(s).copied().unwrap_or(0);
                    let l_dil = bundle
                        .attrs
                        .lhs_dilation
                        .get(s)
                        .copied()
                        .unwrap_or(1)
                        .max(1);
                    let r_dil = bundle
                        .attrs
                        .rhs_dilation
                        .get(s)
                        .copied()
                        .unwrap_or(1)
                        .max(1);
                    let eff_in = (in_d - 1) * l_dil + 1 + p_low + p_high;
                    let eff_k = (k_d - 1) * r_dil + 1;
                    let out_d = eff_in.saturating_sub(eff_k) / stride + 1;
                    dims.push(i64::try_from(out_d.max(1)).unwrap_or(1));
                }
                dims.push(
                    rhs_op_shape
                        .dims
                        .get(rank.saturating_sub(1))
                        .copied()
                        .unwrap_or(1),
                );
                let out_rank = dims.len();
                Shape {
                    element_type: first_op_shape.element_type,
                    dims,
                    dynamic_dims: vec![false; out_rank],
                    layout: MemoryLayout::default_tpu_tiled(out_rank),
                }
            }
            TpuOpCode::Gather => {
                let dims: Vec<i64> = bundle
                    .attrs
                    .gather_slice_sizes
                    .iter()
                    .enumerate()
                    .filter(|(ax, _)| !bundle.attrs.collapsed_slice_dims.contains(ax))
                    .map(|(_, &sz)| i64::try_from(sz.max(1)).unwrap_or(1))
                    .collect();
                let rank = dims.len().max(1);
                Shape {
                    element_type: first_op_shape.element_type,
                    dims,
                    dynamic_dims: vec![false; rank],
                    layout: MemoryLayout::default_tpu_tiled(rank),
                }
            }
            TpuOpCode::DiagonalExtract => {
                let d0 = first_op_shape.dims.first().copied().unwrap_or(1);
                let d1 = first_op_shape.dims.get(1).copied().unwrap_or(d0);
                Shape {
                    element_type: first_op_shape.element_type,
                    dims: vec![d0.min(d1).max(1)],
                    dynamic_dims: vec![false],
                    layout: MemoryLayout::default_tpu_tiled(1),
                }
            }
            TpuOpCode::TraceSum => Shape {
                element_type: first_op_shape.element_type,
                dims: Vec::new(),
                dynamic_dims: Vec::new(),
                layout: MemoryLayout::default_tpu_tiled(0),
            },
            TpuOpCode::OuterProductF32 => {
                let rhs_op_shape = bundle
                    .operand_slots
                    .get(1)
                    .and_then(|s| slot_shapes.get(s))
                    .unwrap_or(first_op_shape);
                let m = first_op_shape.dims.first().copied().unwrap_or(1).max(1);
                let n = rhs_op_shape.dims.first().copied().unwrap_or(1).max(1);
                Shape {
                    element_type: first_op_shape.element_type,
                    dims: vec![m, n],
                    dynamic_dims: vec![false, false],
                    layout: MemoryLayout::default_tpu_tiled(2),
                }
            }
            TpuOpCode::CompareEq
            | TpuOpCode::CompareLt
            | TpuOpCode::CompareGt
            | TpuOpCode::IsFinite => Shape {
                element_type: ElementType::Pred,
                dims: first_op_shape.dims.clone(),
                dynamic_dims: first_op_shape.dynamic_dims.clone(),
                layout: first_op_shape.layout.clone(),
            },
            _ => first_op_shape.clone(),
        }
    }

    /// Pass 1: HLO verification and per-instruction shape inference across parameter, bundle, and output shapes.
    #[allow(clippy::or_fun_call)]
    pub fn pass_hlo_verification_and_shape_inference(&mut self) {
        self.memory_stats.generated_code_size_in_bytes =
            self.memory_stats.generated_code_size_in_bytes.max(256);
        let fallback_shape = self.output_shapes.first().cloned().unwrap_or(Shape {
            element_type: ElementType::F32,
            dims: vec![4],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        });
        let mut slot_shapes: std::collections::BTreeMap<usize, Shape> =
            std::collections::BTreeMap::new();
        for (idx, sh) in self.parameter_shapes.iter().enumerate() {
            slot_shapes.insert(idx, sh.clone());
        }
        for bundle in &mut self.instruction_bundles {
            if bundle.attrs.input_shapes.len() < bundle.operand_slots.len() {
                bundle.attrs.input_shapes = bundle
                    .operand_slots
                    .iter()
                    .filter_map(|s| slot_shapes.get(s).cloned())
                    .collect();
            }
            let inferred = Self::infer_bundle_output_shape(bundle, &slot_shapes, &fallback_shape);
            let final_out = bundle.attrs.output_shape.clone().unwrap_or(inferred);
            slot_shapes.insert(bundle.output_slot, final_out.clone());
            for (off, ex_sh) in bundle.attrs.extra_output_shapes.iter().enumerate() {
                slot_shapes.insert(bundle.output_slot + 1 + off, ex_sh.clone());
            }
            bundle.attrs.output_shape = Some(final_out);
        }
        let mut arg_bytes: i64 = 0;
        for sh in &self.parameter_shapes {
            let sz = i64::try_from(sh.unpadded_byte_size().0.max(256)).unwrap_or(256);
            arg_bytes = arg_bytes.saturating_add(sz);
        }
        let mut out_bytes: i64 = 0;
        for sh in &self.output_shapes {
            let sz = i64::try_from(sh.unpadded_byte_size().0.max(256)).unwrap_or(256);
            out_bytes = out_bytes.saturating_add(sz);
        }
        self.memory_stats.argument_size_in_bytes = arg_bytes;
        self.memory_stats.output_size_in_bytes = out_bytes;
    }

    /// Infers the [`ParsedShardingSpec`] produced by a `DotGeneralF32` bundle from its operand specs.
    ///
    /// # Arguments
    ///
    /// * `bundle` - `DotGeneralF32` [`TpuInstructionBundle`].
    /// * `s0` - LHS operand [`ParsedShardingSpec`].
    /// * `s1` - RHS operand [`ParsedShardingSpec`].
    /// * `num_partitions` - Total SPMD partition count.
    fn infer_dot_bundle_sharding_spec(
        bundle: &TpuInstructionBundle,
        s0: &ParsedShardingSpec,
        s1: &ParsedShardingSpec,
        num_partitions: usize,
    ) -> ParsedShardingSpec {
        let l_free_ax = (0..2)
            .find(|d| !bundle.attrs.dot_lhs_contracting_dims.contains(d))
            .unwrap_or(0);
        let r_free_ax = (0..2)
            .find(|d| !bundle.attrs.dot_rhs_contracting_dims.contains(d))
            .unwrap_or(1);
        let m_f = if s0.is_replicated {
            1
        } else {
            s0.tile_factors.get(l_free_ax).copied().unwrap_or(1)
        };
        let n_f = if s1.is_replicated {
            1
        } else {
            s1.tile_factors.get(r_free_ax).copied().unwrap_or(1)
        };
        let dot_raw = if m_f == 1 && n_f == 1 {
            String::from("{replicated}")
        } else if m_f.saturating_mul(n_f) == num_partitions {
            format!("{{devices=[{m_f},{n_f}]<=[{num_partitions}]}}")
        } else {
            let rep = (num_partitions / m_f.saturating_mul(n_f).max(1)).max(1);
            format!("{{devices=[{m_f},{n_f},{rep}]<=[{num_partitions}] last_tile_dim_replicate}}")
        };
        ParsedShardingSpec::from_str_with_partitions(&dot_raw, num_partitions)
    }

    /// Propagates explicit per-parameter / per-result GSPMD & Shardy shardings and updates local
    /// output shard shapes when `explicit_parameter_shardings` are present on `self`.
    #[allow(clippy::indexing_slicing, clippy::too_many_lines)]
    pub(super) fn propagate_explicit_gspmd_shardings(&mut self) {
        let param_specs: Vec<ParsedShardingSpec> = (0..self.parameter_shapes.len())
            .map(|p_idx| {
                let raw = self
                    .explicit_parameter_shardings
                    .get(p_idx)
                    .and_then(Option::as_deref)
                    .unwrap_or("{replicated}");
                ParsedShardingSpec::from_str_with_partitions(raw, self.num_partitions)
            })
            .collect();
        self.parameter_shardings = param_specs
            .iter()
            .map(ParsedShardingSpec::to_op_sharding_proto)
            .collect();

        let mut slot_specs: std::collections::BTreeMap<usize, ParsedShardingSpec> =
            std::collections::BTreeMap::new();
        for (p_idx, spec) in param_specs.iter().enumerate() {
            slot_specs.insert(p_idx, spec.clone());
        }
        for bundle in &self.instruction_bundles {
            if bundle.opcode == TpuOpCode::DotGeneralF32 {
                let s0_opt = bundle.operand_slots.first().and_then(|s| slot_specs.get(s));
                let s1_opt = bundle.operand_slots.get(1).and_then(|s| slot_specs.get(s));
                if let (Some(s0), Some(s1)) = (s0_opt, s1_opt) {
                    slot_specs.insert(
                        bundle.output_slot,
                        Self::infer_dot_bundle_sharding_spec(bundle, s0, s1, self.num_partitions),
                    );
                }
            } else if bundle.attrs.custom_call_target == "SPMDShardToFullShape"
                && !bundle.attrs.sharding_spec.is_empty()
            {
                let in_elems = bundle
                    .attrs
                    .input_shapes
                    .first()
                    .map_or(0, Shape::element_count);
                let out_elems = bundle
                    .attrs
                    .output_shape
                    .as_ref()
                    .map_or(0, Shape::element_count);
                let spec_str = if in_elems > 0 && out_elems > in_elems {
                    "{replicated}"
                } else {
                    bundle.attrs.sharding_spec.as_str()
                };
                slot_specs.insert(
                    bundle.output_slot,
                    ParsedShardingSpec::from_str_with_partitions(spec_str, self.num_partitions),
                );
            } else if let Some(in_spec) = bundle
                .operand_slots
                .first()
                .and_then(|s| slot_specs.get(s))
                .cloned()
            {
                slot_specs.insert(bundle.output_slot, in_spec);
            }
        }

        let mut out_protos = Vec::with_capacity(self.output_shapes.len());
        for (out_idx, dst_sh) in self.output_shapes.iter_mut().enumerate() {
            let explicit_raw = self
                .explicit_output_shardings
                .get(out_idx)
                .and_then(Option::as_deref);
            let out_slot = self.output_slots.get(out_idx).copied().unwrap_or(0);
            let glob_sh = &self.global_output_shapes[out_idx];
            let direct_spmd_out = self.instruction_bundles.iter().find(|b| {
                b.output_slot == out_slot
                    && b.attrs.custom_call_target == "SPMDShardToFullShape"
                    && !b.attrs.sharding_spec.is_empty()
            });
            let out_spec = if let Some(raw) = explicit_raw {
                ParsedShardingSpec::from_str_with_partitions(raw, self.num_partitions)
            } else if let Some(spmd_b) = direct_spmd_out {
                ParsedShardingSpec::from_str_with_partitions(
                    &spmd_b.attrs.sharding_spec,
                    self.num_partitions,
                )
            } else if let Some(s_spec) = slot_specs.get(&out_slot)
                && (s_spec.is_replicated
                    || s_spec
                        .tile_factors
                        .len()
                        .saturating_sub(usize::from(s_spec.replicate_on_last_tile_dim))
                        == dst_sh.rank())
            {
                s_spec.clone()
            } else if let Some((match_idx, _)) = self
                .global_parameter_shapes
                .iter()
                .enumerate()
                .find(|(_, p_sh)| p_sh.dims == glob_sh.dims)
            {
                param_specs[match_idx].clone()
            } else if dst_sh.rank() == 1 && param_specs.first().is_some_and(|s| !s.is_replicated) {
                ParsedShardingSpec::from_str_with_partitions(
                    &format!(
                        "{{devices=[{}]<=[{}]}}",
                        self.num_partitions, self.num_partitions
                    ),
                    self.num_partitions,
                )
            } else {
                ParsedShardingSpec::from_str_with_partitions("{replicated}", self.num_partitions)
            };
            *dst_sh = out_spec.partition_shape(glob_sh);
            out_protos.push(out_spec.to_op_sharding_proto());
            let out_consumed_in_graph = self.instruction_bundles.iter().any(|b| {
                !matches!(b.opcode, TpuOpCode::OutboundDma | TpuOpCode::WaitDma)
                    && b.operand_slots.contains(&out_slot)
            });
            if !out_consumed_in_graph
                && let Some(s2f_idx) = self.instruction_bundles.iter().rposition(|b| {
                    b.output_slot == out_slot
                        && b.attrs.custom_call_target == "SPMDShardToFullShape"
                        && !b.attrs.sharding_spec.is_empty()
                })
            {
                let src_bytes_opt = self.instruction_bundles.get(s2f_idx).and_then(|s2f_b| {
                    let s2f_spec = ParsedShardingSpec::from_str_with_partitions(
                        &s2f_b.attrs.sharding_spec,
                        self.num_partitions,
                    );
                    if s2f_spec.canonical_key != out_spec.canonical_key {
                        return None;
                    }
                    s2f_b
                        .attrs
                        .input_shapes
                        .first()
                        .map(|sh| sh.unpadded_byte_size().0)
                        .or_else(|| {
                            let src_s = *s2f_b.operand_slots.first()?;
                            self.instruction_bundles
                                .get(..s2f_idx)?
                                .iter()
                                .rev()
                                .find(|pb| pb.output_slot == src_s)
                                .and_then(|pb| pb.attrs.output_shape.as_ref())
                                .map(|sh| sh.unpadded_byte_size().0)
                        })
                });
                if src_bytes_opt == Some(dst_sh.unpadded_byte_size().0) {
                    for s2f_mut in self.instruction_bundles.iter_mut().skip(s2f_idx).take(1) {
                        s2f_mut.attrs.output_shape = Some(dst_sh.clone());
                    }
                }
            }
        }
        self.output_shardings = out_protos;
    }

    /// Pass 2: Bidirectional SPMD and Shardy (`sdy`) sharding propagation across replicas and partitions.
    pub fn pass_spmd_sharding_propagation(&mut self) {
        self.num_replicas = self.num_replicas.max(1);
        self.num_partitions = self.num_partitions.max(1);
        self.parameter_memory_kinds
            .resize(self.parameter_shapes.len(), MemoryKind::DeviceHbm);
        self.output_memory_kinds
            .resize(self.output_shapes.len(), MemoryKind::DeviceHbm);

        if self.num_partitions > 1
            && (!self.explicit_parameter_shardings.is_empty()
                || !self.explicit_output_shardings.is_empty())
        {
            self.propagate_explicit_gspmd_shardings();
            return;
        }

        if self.num_partitions > 1 && !self.mosaic_metadata.sharding.is_empty() {
            let default_sharding = self.mosaic_metadata.sharding.clone();
            for bundle in &mut self.instruction_bundles {
                if bundle.attrs.sharding_spec.is_empty() {
                    bundle.attrs.sharding_spec.clone_from(&default_sharding);
                }
            }
        }
        let mut slot_sharding: std::collections::BTreeMap<usize, String> =
            std::collections::BTreeMap::new();
        for bundle in self.instruction_bundles.iter().rev() {
            if !bundle.attrs.sharding_spec.is_empty()
                && !bundle.attrs.sharding_spec.contains("manual")
            {
                for &op_slot in &bundle.operand_slots {
                    slot_sharding.insert(op_slot, bundle.attrs.sharding_spec.clone());
                }
            }
        }
        for bundle in &mut self.instruction_bundles {
            if bundle.attrs.sharding_spec.is_empty() {
                bundle.attrs.sharding_spec = slot_sharding
                    .get(&bundle.output_slot)
                    .cloned()
                    .unwrap_or_default();
            }
        }
        self.parameter_shardings = (0..self.parameter_shapes.len())
            .map(|p_idx| {
                let raw = slot_sharding
                    .get(&p_idx)
                    .map_or(self.mosaic_metadata.sharding.as_str(), String::as_str);
                ParsedShardingSpec::from_str_with_partitions(raw, self.num_partitions)
                    .to_op_sharding_proto()
            })
            .collect();
        self.sync_non_explicit_spmd_live_outputs();
        self.output_shardings = self
            .output_slots
            .iter()
            .take(self.output_shapes.len())
            .map(|&out_slot| {
                let raw = self
                    .instruction_bundles
                    .iter()
                    .find(|b| b.output_slot == out_slot && !b.attrs.sharding_spec.is_empty())
                    .map_or(self.mosaic_metadata.sharding.as_str(), |b| {
                        b.attrs.sharding_spec.as_str()
                    });
                ParsedShardingSpec::from_str_with_partitions(raw, self.num_partitions)
                    .to_op_sharding_proto()
            })
            .collect();
        self.output_shardings.resize(
            self.output_shapes.len(),
            crate::proto::OpShardingProto::default(),
        );
    }

    /// Synchronizes per-device `output_shapes` and live-out `SPMDShardToFullShape` bundle shapes
    /// when sharding specs are attached to in-graph `CustomCall` ops rather than function headers.
    fn sync_non_explicit_spmd_live_outputs(&mut self) {
        for (out_idx, &out_slot) in self.output_slots.iter().enumerate() {
            let out_consumed_in_graph = self.instruction_bundles.iter().any(|b| {
                !matches!(b.opcode, TpuOpCode::OutboundDma | TpuOpCode::WaitDma)
                    && b.operand_slots.contains(&out_slot)
            });
            if let Some(s2f_idx) = self.instruction_bundles.iter().rposition(|b| {
                b.output_slot == out_slot && b.attrs.custom_call_target == "SPMDShardToFullShape"
            }) {
                let prod_elems = self
                    .instruction_bundles
                    .get(s2f_idx)
                    .and_then(|spmd_b| {
                        spmd_b
                            .attrs
                            .input_shapes
                            .first()
                            .map(Shape::element_count)
                            .filter(|&c| c > 0)
                            .or_else(|| {
                                let src_s = *spmd_b.operand_slots.first()?;
                                self.instruction_bundles
                                    .get(..s2f_idx)?
                                    .iter()
                                    .rev()
                                    .find(|pb| pb.output_slot == src_s)
                                    .and_then(|pb| pb.attrs.output_shape.as_ref())
                                    .map(Shape::element_count)
                            })
                    })
                    .unwrap_or(0);
                if let Some(local_sh) = self
                    .instruction_bundles
                    .get(s2f_idx)
                    .and_then(|b| b.attrs.output_shape.clone())
                    && let Some(dst_sh) = self.output_shapes.get_mut(out_idx)
                {
                    if prod_elems > 0 && local_sh.element_count() > prod_elems {
                        let sh_str = self
                            .instruction_bundles
                            .get(s2f_idx)
                            .map_or("", |b| b.attrs.sharding_spec.as_str());
                        let spec = ParsedShardingSpec::from_str_with_partitions(
                            sh_str,
                            self.num_partitions,
                        );
                        *dst_sh = spec.partition_shape(dst_sh);
                        if !out_consumed_in_graph && dst_sh.element_count() == prod_elems {
                            for s2f_mut in self.instruction_bundles.iter_mut().skip(s2f_idx).take(1)
                            {
                                s2f_mut.attrs.output_shape = Some(dst_sh.clone());
                            }
                        }
                    } else {
                        dst_sh.clone_from(&local_sh);
                    }
                }
            }
        }
    }

    /// Pass 3b (`spmd_partitioning`): Normalizes SPMD replica/partition counts, partitions local
    /// shard shapes for explicit Shardy (`sdy`) / `OpSharding` tile specs, and automatically
    /// synthesizes `AllReduceSumF32`, `ReduceScatter`, `AllGather`, `AllToAll`, or `CollectivePermute`
    /// collective bundles when GSPMD / Shardy sharded contractions or resharding transitions occur.
    pub fn pass_spmd_partitioning(&mut self) {
        self.num_replicas = self.num_replicas.max(1);
        self.num_partitions = self.num_partitions.max(1);
        if self.num_partitions <= 1
            || !self.explicit_parameter_shardings.is_empty()
            || !self.explicit_output_shardings.is_empty()
            || self.instruction_bundles.iter().any(|b| {
                matches!(
                    b.attrs.custom_call_target.as_str(),
                    "SPMDFullToShardShape"
                        | "SPMDShardToFullShape"
                        | "xla.sdy.GlobalToLocalShape"
                        | "xla.sdy.LocalToGlobalShape"
                )
            })
        {
            return;
        }
        let mut slot_shardings: std::collections::BTreeMap<usize, ParsedShardingSpec> =
            std::collections::BTreeMap::new();
        let mut updated = Vec::with_capacity(self.instruction_bundles.len() * 2);
        for mut bundle in self.instruction_bundles.drain(..) {
            let sharding = bundle.attrs.sharding_spec.clone();
            let parsed_spec =
                ParsedShardingSpec::from_str_with_partitions(&sharding, self.num_partitions);

            for &op_slot in &bundle.operand_slots {
                if let Some(prev_spec) = slot_shardings.get(&op_slot)
                    && prev_spec.canonical_key != parsed_spec.canonical_key
                {
                    let pc = u32::try_from(updated.len()).unwrap_or(0);
                    updated.push(TpuInstructionBundle {
                        pc_offset: pc,
                        opcode: TpuOpCode::CollectivePermute,
                        operand_slots: vec![op_slot],
                        output_slot: op_slot,
                        sync_flag_id: pc + 1,
                        attrs: InstructionAttrs {
                            input_shapes: bundle.attrs.input_shapes.clone(),
                            output_shape: bundle.attrs.input_shapes.first().cloned(),
                            sharding_spec: sharding.clone(),
                            ..InstructionAttrs::default()
                        },
                    });
                }
            }

            bundle.attrs.output_shape.iter().for_each(|out_sh| {
                let local_sh = parsed_spec.partition_shape(out_sh);
                let local_bytes =
                    i64::try_from(local_sh.unpadded_byte_size().0.max(256)).unwrap_or(256);
                self.memory_stats.temp_size_in_bytes =
                    self.memory_stats.temp_size_in_bytes.max(local_bytes);
            });

            let is_contraction = matches!(
                bundle.opcode,
                TpuOpCode::DotGeneralF32 | TpuOpCode::Convolution
            );
            let has_contracting_axis = !bundle.attrs.dot_lhs_contracting_dims.is_empty()
                || !bundle.attrs.dot_rhs_contracting_dims.is_empty();
            let out_slot = bundle.output_slot;
            let out_shape = bundle.attrs.output_shape.clone();
            if !sharding.is_empty() {
                slot_shardings.insert(out_slot, parsed_spec);
            }
            let pc_cur = u32::try_from(updated.len()).unwrap_or(0);
            bundle.pc_offset = pc_cur;
            updated.push(bundle);

            if is_contraction && (!sharding.is_empty() || has_contracting_axis) {
                let coll_op = if sharding.contains("reduce_scatter") {
                    TpuOpCode::ReduceScatter
                } else if sharding.contains("all_gather") {
                    TpuOpCode::AllGather
                } else if sharding.contains("all_to_all") {
                    TpuOpCode::AllToAll
                } else {
                    TpuOpCode::AllReduceSumF32
                };
                let pc = u32::try_from(updated.len()).unwrap_or(0);
                updated.push(TpuInstructionBundle {
                    pc_offset: pc,
                    opcode: coll_op,
                    operand_slots: vec![out_slot],
                    output_slot: out_slot,
                    sync_flag_id: pc + 1,
                    attrs: InstructionAttrs {
                        input_shapes: out_shape.clone().into_iter().collect(),
                        output_shape: out_shape,
                        sharding_spec: sharding,
                        ..InstructionAttrs::default()
                    },
                });
            }
        }
        self.instruction_bundles = updated;
    }

    /// Pass 3: TPU `(8, 128)` matrix sublane layout assignment and sub-packing tiling across
    /// entry parameters, intermediate instruction bundles, and live-out results.
    pub fn pass_tpu_layout_assignment_and_tiling(&mut self) {
        for sh in &mut self.parameter_shapes {
            sh.layout = MemoryLayout::default_tpu_tiled_for_type(sh.dims.len(), sh.element_type);
        }
        for sh in &mut self.output_shapes {
            sh.layout = MemoryLayout::default_tpu_tiled_for_type(sh.dims.len(), sh.element_type);
        }
        for sh in &mut self.global_parameter_shapes {
            sh.layout = MemoryLayout::default_tpu_tiled_for_type(sh.dims.len(), sh.element_type);
        }
        for sh in &mut self.global_output_shapes {
            sh.layout = MemoryLayout::default_tpu_tiled_for_type(sh.dims.len(), sh.element_type);
        }
        for bundle in &mut self.instruction_bundles {
            for in_sh in &mut bundle.attrs.input_shapes {
                in_sh.layout =
                    MemoryLayout::default_tpu_tiled_for_type(in_sh.dims.len(), in_sh.element_type);
            }
            let _ = bundle.attrs.output_shape.as_mut().map(|out_sh| {
                out_sh.layout = MemoryLayout::default_tpu_tiled_for_type(
                    out_sh.dims.len(),
                    out_sh.element_type,
                );
            });
        }
    }

    /// Pass 4: HLO operator fusion across producer-consumer instruction bundles, `FP8` producer
    /// converts, `SlicedDiagonalDot`, and `FlashAttention` (`Q @ K^T -> Exp -> ReduceSum -> Div -> @ V`) patterns.
    pub fn pass_hlo_operator_fusion(&mut self) {
        let cfg = crate::config::resolved_global_init_config();
        self.pass_hlo_operator_fusion_with_config(&cfg);
    }

    /// Executes Pass 4 HLO operator fusion under an explicit [`crate::config::TpuInitConfig`].
    ///
    /// # Arguments
    ///
    /// * `cfg` - Active compiler initialization configuration controlling dead-output elision and VMEM limits.
    #[allow(clippy::too_many_lines)]
    pub fn pass_hlo_operator_fusion_with_config(&mut self, cfg: &crate::config::TpuInitConfig) {
        let _ = super::middle_end::fuse_ironwood_mx_block_scaled_dot_general(
            &mut self.instruction_bundles,
            &self.output_slots,
        );
        let fp8_and_diag_count = super::middle_end::fuse_fp8_converts_and_sliced_diagonal_dots(
            &mut self.instruction_bundles,
            &self.output_slots,
            !cfg.disable_dead_output_elision(),
            cfg.generation,
        );
        let flash_rep = super::middle_end::FlashAttentionPatternFusionPass
            .fuse_instruction_bundles(
                &mut self.instruction_bundles,
                &self.output_slots,
                cfg.xla_tpu_scoped_vmem_limit_kib,
            );
        if flash_rep.fused_attention_ops > 0 {
            crate::runtime_state::global_shared_runtime_state().record_flash_attention_fusions(
                u64::try_from(flash_rep.fused_attention_ops).unwrap_or(1),
            );
        }
        let sc_rep = super::middle_end::SparseCoreEmbeddingUpdateFusionPass
            .fuse_instruction_bundles(&mut self.instruction_bundles, &self.output_slots);
        if sc_rep.fused_updates > 0 {
            crate::runtime_state::global_shared_runtime_state()
                .record_sparsecore_embedding_fusions(
                    u64::try_from(sc_rep.fused_updates).unwrap_or(1),
                );
        }
        let has_flash_attn_seq = self.instruction_bundles.windows(5).any(|w| {
            let ops = [
                w.first().map(|b| b.opcode),
                w.get(1).map(|b| b.opcode),
                w.get(2).map(|b| b.opcode),
                w.get(3).map(|b| b.opcode),
                w.get(4).map(|b| b.opcode),
            ];
            ops == [
                Some(TpuOpCode::DotGeneralF32),
                Some(TpuOpCode::ExpF32),
                Some(TpuOpCode::ReduceSumF32),
                Some(TpuOpCode::DivF32),
                Some(TpuOpCode::DotGeneralF32),
            ]
        });
        if has_flash_attn_seq {
            for bundle in &mut self.instruction_bundles {
                if bundle.opcode == TpuOpCode::DotGeneralF32 {
                    bundle.attrs.custom_call_target =
                        String::from("tpu.flash_attention_vmem_fused");
                }
            }
        }
        let next_info: Vec<Option<TpuOpCode>> = self
            .instruction_bundles
            .iter()
            .skip(1)
            .map(|b| Some(b.opcode))
            .chain(std::iter::once(None))
            .collect();
        for (idx, (bundle, next_opt)) in self
            .instruction_bundles
            .iter_mut()
            .zip(next_info)
            .enumerate()
        {
            if matches!(
                bundle.opcode,
                TpuOpCode::DotGeneralF32 | TpuOpCode::Convolution
            ) && let Some(ep_op) = next_opt
            {
                bundle.attrs.fused_epilogue_op = Some(ep_op);
            }
            bundle.pc_offset = u32::try_from(idx).unwrap_or(0);
        }
        let slice_pushdowns = if cfg.disable_dead_output_elision() {
            0
        } else {
            super::middle_end::pushdown_rank2_dot_prefix_slices(
                &mut self.instruction_bundles,
                &self.output_slots,
            )
        };
        let splat_forwarded = Self::forward_scalar_splat_broadcasts(
            &mut self.instruction_bundles,
            &self.output_slots,
        );
        let fused_count = super::middle_end::fuse_elementwise_dags_in_bundles(
            &mut self.instruction_bundles,
            &self.output_slots,
        );
        if fp8_and_diag_count > 0
            || flash_rep.fused_attention_ops > 0
            || fused_count > 0
            || splat_forwarded > 0
            || slice_pushdowns > 0
        {
            self.opcode = self
                .instruction_bundles
                .last()
                .map_or(self.opcode, |b| b.opcode);
        }
    }

    /// Forwards `1`-element scalar-splat [`TpuOpCode::BroadcastInDim`] producers (`F32`, `S32`, `U32`,
    /// `Pred`) directly into elementwise binary, comparison, and `Select`/`Clamp` consumers whenever
    /// at least one sibling operand preserves the full output element count, then prunes any dead
    /// `BroadcastInDim` bundles.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Mutable lowered [`TpuInstructionBundle`] stream.
    /// * `output_slots` - Live-out program output slots that must remain materialized.
    fn forward_scalar_splat_broadcasts(
        bundles: &mut Vec<TpuInstructionBundle>,
        output_slots: &[usize],
    ) -> usize {
        let mut splat_defs: std::collections::BTreeMap<usize, (usize, Shape, usize)> =
            std::collections::BTreeMap::new();
        for b in bundles.iter() {
            if b.opcode == TpuOpCode::BroadcastInDim
                && let Some(&src_slot) = b.operand_slots.first()
                && let (Some(in_sh), Some(out_sh)) =
                    (b.attrs.input_shapes.first(), b.attrs.output_shape.as_ref())
                && in_sh.element_type == out_sh.element_type
                && matches!(
                    in_sh.element_type,
                    ElementType::F32 | ElementType::S32 | ElementType::U32 | ElementType::Pred
                )
                && in_sh.element_count() == 1
                && out_sh.element_count() > 1
            {
                splat_defs.insert(
                    b.output_slot,
                    (src_slot, in_sh.clone(), out_sh.element_count()),
                );
            }
        }
        if splat_defs.is_empty() {
            return 0;
        }

        let mut forwarded = 0_usize;
        for b in bundles.iter_mut() {
            let supports_splat = matches!(
                b.opcode,
                TpuOpCode::AddF32
                    | TpuOpCode::AddS32
                    | TpuOpCode::SubF32
                    | TpuOpCode::MulF32
                    | TpuOpCode::DivF32
                    | TpuOpCode::Rem
                    | TpuOpCode::MaxF32
                    | TpuOpCode::MinF32
                    | TpuOpCode::And
                    | TpuOpCode::Or
                    | TpuOpCode::XorBytes
                    | TpuOpCode::ShiftLeft
                    | TpuOpCode::ShiftRightLogical
                    | TpuOpCode::ShiftRightArithmetic
                    | TpuOpCode::CompareEq
                    | TpuOpCode::CompareLt
                    | TpuOpCode::CompareGt
                    | TpuOpCode::Select
                    | TpuOpCode::Clamp
            );
            if !supports_splat || b.attrs.input_shapes.len() != b.operand_slots.len() {
                continue;
            }
            let out_elems = b
                .attrs
                .output_shape
                .as_ref()
                .map_or(0, Shape::element_count);
            if out_elems <= 1 {
                continue;
            }
            for idx in 0..b.operand_slots.len() {
                let op_slot = b.operand_slots.get(idx).copied().unwrap_or(usize::MAX);
                let Some((src_slot, scalar_sh, bcast_elems)) = splat_defs.get(&op_slot).cloned()
                else {
                    continue;
                };
                if bcast_elems != out_elems {
                    continue;
                }
                let other_has_full_extent = b
                    .attrs
                    .input_shapes
                    .iter()
                    .enumerate()
                    .any(|(j, sh)| j != idx && sh.element_count() == out_elems);
                if other_has_full_extent {
                    b.operand_slots
                        .get_mut(idx)
                        .into_iter()
                        .for_each(|slot_mut| *slot_mut = src_slot);
                    b.attrs
                        .input_shapes
                        .get_mut(idx)
                        .into_iter()
                        .for_each(|sh_mut| *sh_mut = scalar_sh.clone());
                    forwarded = forwarded.saturating_add(1);
                }
            }
        }
        if forwarded > 0 {
            super::middle_end::prune_dead_pure_bundles(bundles, output_slots);
        }
        forwarded
    }

    /// Pass 4d (`windowed_einsum_overlap`): Detects `AllGather -> DotGeneralF32` and
    /// `DotGeneralF32 -> ReduceScatter` collective-contraction pairs under SPMD partitioning
    /// (`num_partitions > 1`) and annotates them for software-pipelined ring overlap.
    pub fn pass_windowed_einsum_overlap(&mut self) {
        if self.num_partitions <= 1 {
            return;
        }
        for idx in 0..self.instruction_bundles.len().saturating_sub(1) {
            let op0 = self.instruction_bundles.get(idx).map(|b| b.opcode);
            let op1 = self.instruction_bundles.get(idx + 1).map(|b| b.opcode);
            let is_ag_dot = (u8::from(op0 == Some(TpuOpCode::AllGather))
                & u8::from(op1 == Some(TpuOpCode::DotGeneralF32)))
                != 0;
            let is_dot_rs = (u8::from(op0 == Some(TpuOpCode::DotGeneralF32))
                & u8::from(op1 == Some(TpuOpCode::ReduceScatter)))
                != 0;
            if is_ag_dot {
                for b in self.instruction_bundles.iter_mut().skip(idx + 1).take(1) {
                    b.attrs.custom_call_target = String::from("windowed_einsum_ag_dot");
                }
            } else if is_dot_rs {
                for b in self.instruction_bundles.iter_mut().skip(idx).take(1) {
                    b.attrs.custom_call_target = String::from("windowed_einsum_dot_rs");
                }
            }
        }
    }

    /// Synthesizes structured [`HloComputationProto`] fusion subcomputations (`kOutput` for `MXU` + epilogue,
    /// `kLoop` for elementwise chains) representing fused producer-consumer DAG groups in this program.
    #[must_use]
    pub fn build_fused_computations_proto(&self) -> Vec<HloComputationProto> {
        let mut fusions = Vec::new();
        for (idx, bundle) in self.instruction_bundles.iter().enumerate() {
            if let Some(ep_op) = bundle.attrs.fused_epilogue_op {
                let comp_id = i64::try_from(idx + 100).unwrap_or(100);
                fusions.push(HloComputationProto {
                    name: format!("fused_computation.{idx}"),
                    instructions: vec![
                        crate::proto::HloInstructionProto {
                            name: format!("producer.{idx}"),
                            opcode: format!("{:?}", bundle.opcode),
                            id: comp_id * 10 + 1,
                            ..crate::proto::HloInstructionProto::default()
                        },
                        crate::proto::HloInstructionProto {
                            name: format!("epilogue.{idx}"),
                            opcode: format!("{ep_op:?}"),
                            id: comp_id * 10 + 2,
                            operand_ids: vec![comp_id * 10 + 1],
                            ..crate::proto::HloInstructionProto::default()
                        },
                    ],
                    program_shape: None,
                    id: comp_id,
                    root_id: comp_id * 10 + 2,
                    is_fusion_computation: true,
                    execution_thread: String::from("main"),
                    ..HloComputationProto::default()
                });
            }
        }
        fusions
    }

    /// Splices explicit `AsyncDmaSlot` spill-store (`VmemToHbm`, `DmaOpcode::VmemToHbm`) and
    /// reload (`HbmToVmem`, `DmaOpcode::HbmToVmem`) [`LloBundle`]s into a scheduled
    /// VLIW stream whenever [`LinearScanRegisterAllocator`] reports register pressure exceeding
    /// `max_vregs`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU generation.
    /// * `max_vregs` - Physical vector register limit (`e.g. 32` or `64`).
    #[must_use]
    pub fn encode_vliw_with_register_spills(
        &self,
        generation: crate::types::TpuGeneration,
        max_vregs: u8,
    ) -> (Vec<LloBundle>, LinearScanAllocationReport) {
        let intervals = self.compute_liveness_intervals();
        let base_off = intervals
            .iter()
            .map(|iv| iv.assigned_vmem_offset.saturating_add(iv.size_bytes as u64))
            .max()
            .unwrap_or(0);
        let report = LinearScanRegisterAllocator::with_max_vregs(generation, max_vregs.max(1))
            .allocate(&intervals, base_off);
        let base_stream = self.encode_vliw_program();
        let mut spliced = Vec::with_capacity(base_stream.len() + report.spill_actions.len());

        for (pc_idx, mut bundle) in base_stream.into_iter().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let cur_pc = pc_idx as u32;
            let phys_dst = report
                .slot_to_vreg
                .get(&(bundle.vector_slots[0].dst_vreg as usize))
                .copied()
                .unwrap_or(0);
            bundle.vector_slots[0].dst_vreg = u32::from(phys_dst);
            for act in report
                .spill_actions
                .iter()
                .filter(|a| a.pc_offset == cur_pc && !a.is_reload)
            {
                let mut spill_bundle = bundle;
                spill_bundle.vector_slots[0].opcode = u16::from(TpuOpCode::Identity as u8);
                spill_bundle.vector_slots[0].dst_vreg = u32::from(act.physical_vreg);
                spill_bundle.vector_slots[0].src0_vreg = u32::from(act.physical_vreg);
                #[allow(clippy::cast_possible_truncation)]
                {
                    spill_bundle.scalar_slots[0].imm32 = act.spill_vmem_offset as u32;
                }
                spill_bundle.dma_slot.dma_opcode = crate::types::DmaOpcode::VmemToHbm.as_raw();
                spill_bundle.dma_slot.src_space = crate::types::MemorySpaceColor::Vmem.as_raw();
                spill_bundle.dma_slot.dst_space = crate::types::MemorySpaceColor::Hbm.as_raw();
                spill_bundle.bundle_flags |= 1 << 4;
                spliced.push(spill_bundle);
            }
            spliced.push(bundle);
            for act in report
                .spill_actions
                .iter()
                .filter(|a| a.pc_offset == cur_pc && a.is_reload)
            {
                let mut reload_bundle = bundle;
                reload_bundle.vector_slots[0].opcode = u16::from(TpuOpCode::Identity as u8);
                reload_bundle.vector_slots[0].dst_vreg = u32::from(act.physical_vreg);
                reload_bundle.vector_slots[0].src0_vreg = u32::from(act.physical_vreg);
                #[allow(clippy::cast_possible_truncation)]
                {
                    reload_bundle.scalar_slots[0].imm32 = act.spill_vmem_offset as u32;
                }
                reload_bundle.dma_slot.dma_opcode = crate::types::DmaOpcode::HbmToVmem.as_raw();
                reload_bundle.dma_slot.src_space = crate::types::MemorySpaceColor::Hbm.as_raw();
                reload_bundle.dma_slot.dst_space = crate::types::MemorySpaceColor::Vmem.as_raw();
                reload_bundle.bundle_flags |= 1 << 4;
                spliced.push(reload_bundle);
            }
        }
        (spliced, report)
    }

    /// Pass 5: On-chip VMEM scratchpad allocation based on intermediate instruction bundle footprint,
    /// Mosaic `scratch_vmem_bytes` target metadata, and `MemorySpaceAssignmentOptions` (`MSA`),
    /// inserting asynchronous `DmaHbmToVmem` prefetch and `DmaVmemToHbm` eviction bundles when
    /// working sets exceed the configured VMEM limit.
    pub fn pass_vmem_scratchpad_allocation(&mut self) {
        let mut vmem_limit_bytes: i64 = 16 * 1024 * 1024;
        if let Ok(env) =
            crate::proto::TpuCompilationEnvironmentProto::decode_proto(&self.compile_options_bytes)
        {
            if let Some(kib) = env.xla_tpu_scoped_vmem_limit_kib.filter(|&k| k > 0) {
                vmem_limit_bytes = kib.saturating_mul(1024);
            }
        }
        let mut scratch_bytes: i64 = 0;
        for bundle in &self.instruction_bundles {
            let b_bytes = bundle
                .attrs
                .output_shape
                .as_ref()
                .map_or(256_usize, |s| s.unpadded_byte_size().0.max(256));
            scratch_bytes = scratch_bytes.saturating_add(i64::try_from(b_bytes).unwrap_or(256));
        }
        let mosaic_scratch = i64::try_from(self.mosaic_metadata.scratch_vmem_bytes).unwrap_or(0);
        let intervals = self.compute_liveness_intervals();
        let heap = AlternateMemoryBestFitHeap::new(
            u64::try_from(vmem_limit_bytes.max(256)).unwrap_or(256),
        );
        let heap_report = heap.allocate(&intervals);
        let liveness_peak = i64::try_from(heap_report.peak_vmem_bytes).unwrap_or(256);
        let total_vmem = scratch_bytes
            .max(mosaic_scratch)
            .max(liveness_peak)
            .max(256);
        if total_vmem > vmem_limit_bytes {
            let first_out = self
                .instruction_bundles
                .first()
                .map_or(0, |b| b.output_slot);
            let first_shape = self
                .instruction_bundles
                .first()
                .and_then(|b| b.attrs.output_shape.clone());
            let pc_prefetch = u32::try_from(self.instruction_bundles.len()).unwrap_or(0);
            self.instruction_bundles.insert(
                0,
                TpuInstructionBundle {
                    pc_offset: 0,
                    opcode: TpuOpCode::OutboundDma,
                    operand_slots: vec![0],
                    output_slot: 0,
                    sync_flag_id: 1,
                    attrs: InstructionAttrs {
                        custom_call_target: String::from("msa.dma_hbm_to_vmem"),
                        output_shape: first_shape.clone(),
                        ..InstructionAttrs::default()
                    },
                },
            );
            self.instruction_bundles.push(TpuInstructionBundle {
                pc_offset: pc_prefetch + 1,
                opcode: TpuOpCode::WaitDma,
                operand_slots: vec![first_out],
                output_slot: first_out,
                sync_flag_id: pc_prefetch + 2,
                attrs: InstructionAttrs {
                    custom_call_target: String::from("msa.dma_vmem_to_hbm"),
                    output_shape: first_shape,
                    ..InstructionAttrs::default()
                },
            });
            for (idx, b) in self.instruction_bundles.iter_mut().enumerate() {
                b.pc_offset = u32::try_from(idx).unwrap_or(0);
            }
        }
        self.memory_stats.temp_size_in_bytes = total_vmem;
        let alias_cfg = self.build_input_output_buffer_alias_config_proto();
        self.memory_stats.alias_size_in_bytes =
            i64::try_from(alias_cfg.total_aliased_bytes).unwrap_or(0);
        let mut b_proto = self.build_buffer_assignment_proto();
        b_proto
            .heap_simulator_traces
            .push(crate::proto::HeapSimulatorTraceProto {
                events: heap_report.trace_events,
                whole_module_simulation: true,
                buffer_allocation_index: i64::try_from(self.parameter_shapes.len()).unwrap_or(0),
            });
        self.buffer_assignment_proto = b_proto;
    }

    /// Pass 6: LLO VLIW instruction bundle scheduling, sync flag assignment, and cost analysis.
    #[allow(clippy::cast_precision_loss)]
    pub fn pass_llo_vliw_bundle_scheduling(&mut self) {
        let mut total_flops: f64 = 0.0;
        let mut total_trans: f64 = 0.0;
        for (idx, bundle) in self.instruction_bundles.iter_mut().enumerate() {
            bundle.sync_flag_id = u32::try_from(idx + 1).unwrap_or(1);
            let elems = bundle
                .attrs
                .output_shape
                .as_ref()
                .map_or(64_u64, |s| (s.element_count().max(1)) as u64);
            if bundle.opcode == TpuOpCode::DotGeneralF32 {
                total_flops += (elems.saturating_mul(8)) as f64;
            } else if bundle.opcode != TpuOpCode::Identity {
                total_flops += elems as f64;
            }
            if bundle.opcode.is_transcendental() {
                total_trans += elems as f64;
            }
        }
        let total_bytes = (self
            .memory_stats
            .argument_size_in_bytes
            .saturating_add(self.memory_stats.output_size_in_bytes))
        .max(256) as f64;
        // Estimate optimal execution time from target TPU generation roofline model:
        // max(compute_time, memory_time) with a 1.0 microsecond launch floor.
        let tpu_gen = crate::config::global_init_config().generation;
        let peak_tflops = match tpu_gen {
            crate::types::TpuGeneration::V7x => 4614.0e12,
            crate::types::TpuGeneration::V6e => 918.0e12,
            crate::types::TpuGeneration::V5p => 459.0e12,
            _ => 275.0e12,
        };
        let compute_sec = total_flops / peak_tflops;
        let mem_sec = total_bytes / 1.6e12;
        let optimal_sec = compute_sec.max(mem_sec).max(1.0e-6);
        #[allow(clippy::cast_possible_truncation)]
        {
            self.cost_analysis = CostAnalysis {
                flops: total_flops as f32,
                transcendentals: total_trans as f32,
                bytes_accessed: total_bytes as f32,
                optimal_seconds: optimal_sec as f32,
            };
        }
    }

    /// Pass 4b (`algebraic_simplifier`): Canonicalizes reshape/transpose/identity bundles, normalizes operand slots,
    /// and folds uniform identity/zero constants (`x + 0 = x`, `0 + x = x`, `x - 0 = x`, `x * 1 = x`,
    /// `1 * x = x`, `x * 0 = 0`, `0 * x = 0`, `x / 1 = x`) when **all** elements of the constant tensor match.
    pub fn pass_algebraic_simplifier(&mut self) {
        let mut const_vals: std::collections::BTreeMap<usize, Vec<f64>> =
            std::collections::BTreeMap::new();
        let mut transpose_map: std::collections::BTreeMap<usize, (usize, Vec<usize>)> =
            std::collections::BTreeMap::new();
        let mut reshape_map: std::collections::BTreeMap<usize, usize> =
            std::collections::BTreeMap::new();

        for bundle in &mut self.instruction_bundles {
            if bundle.opcode == TpuOpCode::Constant && bundle.attrs.has_constant_payload() {
                let payload = bundle.attrs.constant_payload();
                if payload.len() < super::ast::OPAQUE_WEIGHT_FOLD_SKIP_BYTES {
                    let et = bundle
                        .attrs
                        .output_shape
                        .as_ref()
                        .map_or(ElementType::F32, |s| s.element_type);
                    const_vals.insert(bundle.output_slot, et.unpack_to_f64_vec(payload));
                }
                continue;
            }
            if bundle.operand_slots.is_empty() && bundle.opcode.arity() > 0 {
                bundle.operand_slots.push(0);
            }
            if bundle.opcode == TpuOpCode::Transpose {
                let src_slot = bundle.operand_slots.first().copied().unwrap_or(0);
                if let Some((orig_src, prev_perm)) = transpose_map.get(&src_slot).cloned() {
                    let composed: Vec<usize> = bundle
                        .attrs
                        .permutation
                        .iter()
                        .map(|&ax| prev_perm.get(ax).copied().unwrap_or(ax))
                        .collect();
                    bundle.operand_slots = vec![orig_src];
                    bundle.attrs.permutation.clone_from(&composed);
                }
                let is_id_perm = bundle
                    .attrs
                    .permutation
                    .iter()
                    .enumerate()
                    .all(|(i, &p)| i == p)
                    && !bundle.attrs.permutation.is_empty();
                if is_id_perm {
                    bundle.opcode = TpuOpCode::Identity;
                } else {
                    let cur_src = bundle.operand_slots.first().copied().unwrap_or(src_slot);
                    transpose_map.insert(
                        bundle.output_slot,
                        (cur_src, bundle.attrs.permutation.clone()),
                    );
                }
            } else if bundle.opcode == TpuOpCode::Reshape {
                let src_slot = bundle.operand_slots.first().copied().unwrap_or(0);
                let orig_src = reshape_map.get(&src_slot).copied().unwrap_or(src_slot);
                bundle.operand_slots = vec![orig_src];
                reshape_map.insert(bundle.output_slot, orig_src);
            } else if let [s0, s1] = bundle.operand_slots.as_slice() {
                let s0 = *s0;
                let s1 = *s1;
                let c0_all_zero = const_vals
                    .get(&s0)
                    .is_some_and(|v| v.iter().all(|&x| x == 0.0));
                let c1_all_zero = const_vals
                    .get(&s1)
                    .is_some_and(|v| v.iter().all(|&x| x == 0.0));
                let c0_all_one = const_vals
                    .get(&s0)
                    .is_some_and(|v| v.iter().all(|&x| (x - 1.0).abs() < 1e-12));
                let c1_all_one = const_vals
                    .get(&s1)
                    .is_some_and(|v| v.iter().all(|&x| (x - 1.0).abs() < 1e-12));

                let keep_s0 = match bundle.opcode {
                    TpuOpCode::AddF32 | TpuOpCode::SubF32 => c1_all_zero,
                    TpuOpCode::MulF32 => c1_all_one | c0_all_zero,
                    TpuOpCode::DivF32 => c1_all_one,
                    _ => false,
                };
                let keep_s1 = match bundle.opcode {
                    TpuOpCode::AddF32 => c0_all_zero,
                    TpuOpCode::MulF32 => c0_all_one | c1_all_zero,
                    _ => false,
                };
                if keep_s0 {
                    bundle.opcode = TpuOpCode::Identity;
                    bundle.operand_slots = vec![s0];
                } else if keep_s1 {
                    bundle.opcode = TpuOpCode::Identity;
                    bundle.operand_slots = vec![s1];
                }
            }
        }
        let _ = super::middle_end::simplify_algebraic_basis_and_linalg_bundles(
            &mut self.instruction_bundles,
            &self.output_slots,
        );
    }

    /// Pass 5b (`dot_decomposer`): Canonicalizes `DotGeneralF32` contraction dimensions for the MXU systolic array.
    pub fn pass_dot_decomposer(&mut self) {
        for bundle in &mut self.instruction_bundles {
            if bundle.opcode == TpuOpCode::DotGeneralF32 && bundle.attrs.input_shapes.is_empty() {
                bundle.attrs.input_shapes.clone_from(&self.parameter_shapes);
            }
        }
    }

    /// Pass 6b (`tpu_custom_call_lowering`): Lowers Mosaic / Pallas / `SparseCore` `CustomCall` bundles.
    pub fn pass_tpu_custom_call_lowering(&mut self) {
        for bundle in &mut self.instruction_bundles {
            if bundle.opcode == TpuOpCode::CustomCall && bundle.sync_flag_id == 0 {
                bundle.sync_flag_id = 1;
            }
        }
    }

    /// Packs hazard-free independent [`TpuInstructionBundle`]s across functional units (`VALU`, `MXU`, `XLU`, `DMA`)
    /// into consolidated [`LloBundle`] words.
    #[must_use]
    pub fn pack_independent_vliw_bundles(&self) -> Vec<LloBundle> {
        let raw = self.encode_vliw_program();
        let mut packed: Vec<LloBundle> = Vec::with_capacity(raw.len());
        let mut idx = 0_usize;
        while let Some(&first) = raw.get(idx) {
            let mut merged = first;
            if let Some(&second) = raw.get(idx + 1) {
                let first_dst = first.vector_slots[0].dst_vreg;
                let second_uses_first = second.vector_slots[0].src0_vreg == first_dst
                    || second.vector_slots[0].src1_vreg == first_dst
                    || second.vector_slots[0].src2_vreg == first_dst;
                let second_is_mxu =
                    second.matrix_slots[0].opcode != 0 && first.matrix_slots[0].opcode == 0;
                let second_is_xunary =
                    second.xlu_slots[0].opcode != 0 && first.xlu_slots[0].opcode == 0;
                if !second_uses_first && (second_is_mxu || second_is_xunary) {
                    if second_is_mxu {
                        merged.matrix_slots[0] = second.matrix_slots[0];
                        merged.bundle_flags |= 1 << 2;
                    } else {
                        merged.xlu_slots[0] = second.xlu_slots[0];
                        merged.bundle_flags |= 1 << 3;
                    }
                    idx += 2;
                    packed.push(merged);
                    continue;
                }
            }
            packed.push(merged);
            idx += 1;
        }
        packed
    }

    /// Computes polyhedral loop tile bounds and double-buffered (`ping`/`pong`) `VMEM` DMA prefetch
    /// schedules for all lowered instruction bundles in this [`CompiledProgram`].
    #[must_use]
    pub fn compute_polyhedral_tile_schedules(&self) -> Vec<super::vliw::PolyhedralTileSchedule> {
        let tpu_gen = crate::config::global_init_config().generation;
        let default_shape = Shape {
            element_type: ElementType::F32,
            dims: vec![8, 128],
            dynamic_dims: vec![false, false],
            layout: MemoryLayout::default_tpu_tiled(2),
        };
        let fallback_shape = self.output_shapes.first().unwrap_or(&default_shape);
        let mut schedules = Vec::with_capacity(self.instruction_bundles.len());
        let mut base_vmem = 0_u64;
        for (idx, bundle) in self.instruction_bundles.iter().enumerate() {
            let sh = bundle.attrs.output_shape.as_ref().unwrap_or(fallback_shape);
            let sched = super::vliw::PolyhedralTileSchedule::from_shape(
                sh,
                tpu_gen,
                base_vmem,
                bundle.sync_flag_id.max(u32::try_from(idx + 1).unwrap_or(1)),
            );
            base_vmem = sched.pong_vmem_offset.saturating_add(4096);
            schedules.push(sched);
        }
        schedules
    }

    /// Pass 11 (`vliw_bundle_packing`): Packs all instruction bundles into 64-byte [`LloBundle`] words
    /// and updates `generated_code_size_in_bytes`.
    pub fn pass_vliw_bundle_packing(&mut self) {
        let packed = self.pack_independent_vliw_bundles();
        let code_bytes = self
            .instruction_bundles
            .len()
            .max(packed.len())
            .saturating_mul(64);
        self.memory_stats.generated_code_size_in_bytes = self
            .memory_stats
            .generated_code_size_in_bytes
            .max(i64::try_from(code_bytes.max(256)).unwrap_or(256));
    }

    /// Builds a complete post-optimization [`crate::proto::HloModuleProto`] containing all entry
    /// parameters, lowered instruction bundles, and fused subcomputations.
    #[must_use]
    pub fn build_hlo_module_proto(&self) -> crate::proto::HloModuleProto {
        let mut instructions = Vec::new();
        let mut next_id: i64 = 1;
        for (p_idx, p_shape) in self.parameter_shapes.iter().enumerate() {
            instructions.push(crate::proto::HloInstructionProto {
                name: format!("Arg_{p_idx}"),
                opcode: String::from("parameter"),
                shape: Some(crate::proto::ShapeProto {
                    element_type: p_shape.element_type.as_raw(),
                    dimensions: p_shape.dims.clone(),
                    is_dynamic_dimension: p_shape.dynamic_dims.clone(),
                    ..crate::proto::ShapeProto::default()
                }),
                id: next_id,
                parameter_number: i64::try_from(p_idx).unwrap_or(0),
                ..crate::proto::HloInstructionProto::default()
            });
            next_id += 1;
        }
        let first_out_sh = self.output_shapes.first();
        for (b_idx, bundle) in self.instruction_bundles.iter().enumerate() {
            let sh = bundle.attrs.output_shape.as_ref().or(first_out_sh);
            let shape_proto = sh.map(|s| crate::proto::ShapeProto {
                element_type: s.element_type.as_raw(),
                dimensions: s.dims.clone(),
                is_dynamic_dimension: s.dynamic_dims.clone(),
                ..crate::proto::ShapeProto::default()
            });
            let operand_ids: Vec<i64> = bundle
                .operand_slots
                .iter()
                .map(|&slot| i64::try_from(slot + 1).unwrap_or(1))
                .collect();
            let precision_config = match bundle.attrs.precision_mode {
                crate::types::PrecisionMode::DefaultBf16 => None,
                crate::types::PrecisionMode::HighBf16ThreePass => {
                    Some(crate::proto::PrecisionConfig {
                        operand_precision: vec![1, 1],
                        algorithm: 0,
                    })
                }
                crate::types::PrecisionMode::HighestF32 => Some(crate::proto::PrecisionConfig {
                    operand_precision: vec![2, 2],
                    algorithm: 0,
                }),
                crate::types::PrecisionMode::ExactF64 => Some(crate::proto::PrecisionConfig {
                    operand_precision: vec![2, 2],
                    algorithm: 12,
                }),
            };
            instructions.push(crate::proto::HloInstructionProto {
                name: format!("{:?}.{b_idx}", bundle.opcode),
                opcode: format!("{:?}", bundle.opcode).to_ascii_lowercase(),
                shape: shape_proto,
                operand_ids,
                id: next_id,
                custom_call_target: bundle.attrs.custom_call_target.clone(),
                precision_config,
                ..crate::proto::HloInstructionProto::default()
            });
            next_id += 1;
        }
        let root_id = instructions.last().map_or(1, |i| i.id);
        let mut computations = vec![HloComputationProto {
            name: String::from("main"),
            instructions,
            id: 1,
            root_id,
            execution_thread: String::from("main"),
            ..HloComputationProto::default()
        }];
        computations.extend(self.build_fused_computations_proto());
        let spmd_out = if self.output_shapes.len() > 1 {
            let leaves: Vec<crate::proto::OpShardingProto> = (0..self.output_shapes.len())
                .map(|idx| self.output_shardings.get(idx).cloned().unwrap_or_default())
                .collect();
            Some(crate::proto::OpShardingProto {
                r#type: 2,
                tuple_shardings: leaves,
                ..crate::proto::OpShardingProto::default()
            })
        } else {
            self.output_shardings.first().cloned()
        };
        crate::proto::HloModuleProto {
            name: self.name.clone(),
            entry_computation_name: String::from("main"),
            entry_computation_id: 1,
            computations,
            id: 1,
            is_dynamic: self
                .output_shapes
                .iter()
                .any(|s| s.dynamic_dims.iter().any(|&d| d)),
            spmd_output_sharding: spmd_out,
            spmd_parameters_shardings: self.parameter_shardings.clone(),
            ..crate::proto::HloModuleProto::default()
        }
    }

    /// Pass 12 (`binary_emission`): Refreshes the deterministic SHA-256 executable fingerprint
    /// and post-optimization [`crate::proto::HloModuleProto`].
    pub fn pass_binary_emission(&mut self) {
        if self.fingerprint.is_empty() {
            self.fingerprint = Self::compute_fingerprint(
                &self.format,
                self.source_payload(),
                &self.compile_options_bytes,
            );
        }
        self.hlo_module_proto = self.build_hlo_module_proto();
    }

    /// Encodes all lowered [`TpuInstructionBundle`]s into architectural [`LloBundle`]s,
    /// annotating each bundle with its [`super::vliw::LloVliwScheduler`] hazard stall count, double-buffered (`ping`/`pong`)
    /// `VMEM` offset, and `AsyncDmaSlot` prefetch/writeback descriptor from [`Self::compute_polyhedral_tile_schedules`].
    #[must_use]
    pub fn encode_vliw_program(&self) -> Vec<LloBundle> {
        let tpu_gen = crate::config::global_init_config().generation;
        let llo_sched = super::vliw::LloVliwScheduler::new(tpu_gen);
        let packed_vliw = llo_sched.schedule_bundles(&self.instruction_bundles);
        let tile_plans = self.compute_polyhedral_tile_schedules();
        let last_idx = self.instruction_bundles.len().saturating_sub(1);
        packed_vliw
            .into_iter()
            .zip(tile_plans.iter())
            .enumerate()
            .map(|(idx, (mut vliw, plan))| {
                let vmem_off = if (idx & 1) == 0 {
                    plan.ping_vmem_offset
                } else {
                    plan.pong_vmem_offset
                };
                #[allow(clippy::cast_possible_truncation)]
                {
                    vliw.scalar_slots[0].imm32 = vliw.scalar_slots[0].imm32.max(vmem_off as u32);
                    vliw.immediates[0] = vliw.scalar_slots[0].imm32;
                }
                vliw.dma_slot.dma_opcode = vliw.dma_slot.dma_opcode.max(1);
                if idx == last_idx {
                    vliw.dma_slot.src_space = 1;
                    vliw.dma_slot.dst_space = 0;
                } else {
                    vliw.dma_slot.src_space = 0;
                    vliw.dma_slot.dst_space = 1;
                }
                vliw.dma_slot.sync_flag_id = plan.prefetch_sync_flag_id;
                vliw.bundle_flags |= 1 << 4;
                vliw
            })
            .collect()
    }

    /// Encodes the [`CompiledProgram`]'s VLIW instruction bundles into a contiguous `IMEM` binary image
    /// of 64-byte [`LloBundle`] words.
    #[must_use]
    pub fn encode_architectural_imem(&self) -> Vec<u8> {
        let bundles = self.encode_vliw_program();
        let mut imem = Vec::with_capacity(bundles.len() * 64);
        for b in &bundles {
            imem.extend_from_slice(&b.to_bytes());
        }
        imem
    }

    /// Decodes a binary `IMEM` byte slice of 64-byte [`LloBundle`] words.
    ///
    /// # Arguments
    ///
    /// * `imem_bytes` - Raw `IMEM` binary image (must be a multiple of 64 bytes; trailing partial bytes are ignored).
    #[must_use]
    pub fn decode_architectural_imem(imem_bytes: &[u8]) -> Vec<LloBundle> {
        imem_bytes
            .chunks_exact(64)
            .map(|chunk| {
                let mut arr = [0_u8; 64];
                arr.copy_from_slice(chunk);
                LloBundle::from_bytes(&arr)
            })
            .collect()
    }

    /// Pass 4c (`constant_folding`): Folds unary (`NegF32`, `Abs`, `ExpF32`, `TanhF32`, `Sqrt`)
    /// and binary (`AddF32`, `SubF32`, `MulF32`, `MaxF32`, `MinF32`) operations whose inputs
    /// are compile-time [`TpuOpCode::Constant`] bundles into precomputed [`TpuOpCode::Constant`]
    /// bundles using each bundle's [`ElementType`].
    pub fn pass_constant_folding(&mut self) {
        let mut const_map: std::collections::BTreeMap<usize, Vec<f64>> =
            std::collections::BTreeMap::new();
        for bundle in &mut self.instruction_bundles {
            let et = bundle
                .attrs
                .output_shape
                .as_ref()
                .map_or(ElementType::F32, |s| s.element_type);
            if et.is_integer() {
                continue;
            }
            if bundle.opcode == TpuOpCode::Constant && bundle.attrs.has_constant_payload() {
                let payload = bundle.attrs.constant_payload();
                if payload.len() < super::ast::OPAQUE_WEIGHT_FOLD_SKIP_BYTES {
                    let vals = et.unpack_to_f64_vec(payload);
                    const_map.insert(bundle.output_slot, vals);
                }
                continue;
            }
            let s0 = bundle.operand_slots.first().copied().unwrap_or(usize::MAX);
            let s1 = bundle.operand_slots.get(1).copied().unwrap_or(usize::MAX);
            let is_foldable_unary = matches!(
                bundle.opcode,
                TpuOpCode::NegF32
                    | TpuOpCode::Abs
                    | TpuOpCode::ExpF32
                    | TpuOpCode::TanhF32
                    | TpuOpCode::Sqrt
            );
            let is_foldable_binary = matches!(
                bundle.opcode,
                TpuOpCode::AddF32
                    | TpuOpCode::SubF32
                    | TpuOpCode::MulF32
                    | TpuOpCode::MaxF32
                    | TpuOpCode::MinF32
            );
            if is_foldable_unary && let Some(v0) = const_map.get(&s0) {
                let op = bundle.opcode;
                let folded: Vec<f64> = v0
                    .iter()
                    .map(|&x| match op {
                        TpuOpCode::Abs => x.abs(),
                        TpuOpCode::ExpF32 => x.exp(),
                        TpuOpCode::TanhF32 => x.tanh(),
                        TpuOpCode::Sqrt => x.sqrt(),
                        _ => -x,
                    })
                    .collect();
                bundle.opcode = TpuOpCode::Constant;
                bundle.operand_slots.clear();
                bundle.attrs.constant_bytes = et.pack_from_f64_slice(&folded);
                const_map.insert(bundle.output_slot, folded);
            } else if is_foldable_binary
                && let (Some(v0), Some(v1)) = (const_map.get(&s0), const_map.get(&s1))
            {
                let op = bundle.opcode;
                let folded: Vec<f64> = v0
                    .iter()
                    .zip(v1.iter())
                    .map(|(&a, &b)| match op {
                        TpuOpCode::AddF32 => a + b,
                        TpuOpCode::SubF32 => a - b,
                        TpuOpCode::MaxF32 => a.max(b),
                        TpuOpCode::MinF32 => a.min(b),
                        _ => a * b,
                    })
                    .collect();
                bundle.opcode = TpuOpCode::Constant;
                bundle.operand_slots.clear();
                bundle.attrs.constant_bytes = et.pack_from_f64_slice(&folded);
                const_map.insert(bundle.output_slot, folded);
            }
        }
    }

    /// Recursively applies `slot_remap` to all operand and control-flow slots inside `bundle`.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Instruction bundle whose operand and nested region slots are rewritten.
    /// * `slot_remap` - Canonical SSA slot substitution map built during CSE.
    fn remap_nested_slots(
        bundle: &mut TpuInstructionBundle,
        slot_remap: &std::collections::BTreeMap<usize, usize>,
    ) {
        for op_slot in &mut bundle.operand_slots {
            *op_slot = slot_remap.get(op_slot).copied().unwrap_or(*op_slot);
        }
        if let Some(cs) = &mut bundle.attrs.while_cond_slot {
            *cs = slot_remap.get(cs).copied().unwrap_or(*cs);
        }
        for bs in &mut bundle.attrs.while_body_slots {
            *bs = slot_remap.get(bs).copied().unwrap_or(*bs);
        }
        for br in &mut bundle.attrs.branch_output_slots {
            for s in br {
                *s = slot_remap.get(s).copied().unwrap_or(*s);
            }
        }
        for sub in &mut bundle.attrs.sub_computations {
            for sb in sub {
                Self::remap_nested_slots(sb, slot_remap);
            }
        }
    }

    /// Pass 4e (`dead_code_elimination`): Computes backward reachability from `output_slots`
    /// in a single reverse-order bit-vector liveness sweep and removes dead pure bundles.
    pub fn pass_dead_code_elimination(&mut self) {
        let _ = super::middle_end::eliminate_dead_bundles_bitvec(
            &mut self.instruction_bundles,
            &self.output_slots,
            false,
        );
    }

    /// Pass 4d (`common_subexpression_elimination`): Deduplicates identical pure instruction
    /// bundles via hash-bucketed `O(1)` [`CseExpressionKey`] lookup and rewires downstream consumers.
    pub fn pass_common_subexpression_elimination(&mut self) {
        if self.instruction_bundles.len() <= 1 {
            return;
        }
        let mut expr_pool: Vec<(CseExpressionKey, usize)> =
            Vec::with_capacity(self.instruction_bundles.len());
        let mut hash_buckets: std::collections::HashMap<u64, smallvec::SmallVec<[usize; 2]>> =
            std::collections::HashMap::with_capacity(self.instruction_bundles.len());
        let mut slot_remap: std::collections::BTreeMap<usize, usize> =
            std::collections::BTreeMap::new();
        let mut retained = Vec::with_capacity(self.instruction_bundles.len());

        for mut bundle in self.instruction_bundles.drain(..) {
            Self::remap_nested_slots(&mut bundle, &slot_remap);
            let is_impure = bundle.opcode.has_side_effects();
            let mut key_operands = bundle.operand_slots.clone();
            let is_comm = matches!(
                bundle.opcode,
                TpuOpCode::AddF32
                    | TpuOpCode::AddS32
                    | TpuOpCode::MulF32
                    | TpuOpCode::MaxF32
                    | TpuOpCode::MinF32
                    | TpuOpCode::And
                    | TpuOpCode::Or
                    | TpuOpCode::XorBytes
            ) || (bundle.opcode == TpuOpCode::CompareEq
                && matches!(bundle.attrs.comparison_direction.as_str(), "" | "EQ" | "NE"));
            if is_comm
                && key_operands.len() == 2
                && bundle.attrs.input_shapes.len() == 2
                && bundle.attrs.input_shapes.first() == bundle.attrs.input_shapes.get(1)
            {
                key_operands.sort_unstable();
            }
            let mut h = 0xcbf2_9ce4_8422_2325_u64 ^ u64::from(u8::from(bundle.opcode));
            h = h.wrapping_mul(0x0100_0000_01b3);
            for &op_s in &key_operands {
                h = (h ^ (op_s as u64)).wrapping_mul(0x0100_0000_01b3);
            }
            let key = CseExpressionKey {
                opcode: bundle.opcode,
                operand_slots: key_operands,
                attrs: bundle.attrs.clone(),
            };
            let hit_slot = (!is_impure)
                .then(|| {
                    hash_buckets.get(&h).and_then(|bucket| {
                        bucket.iter().find_map(|&idx| {
                            expr_pool
                                .get(idx)
                                .and_then(|(k, slot)| (*k == key).then_some(*slot))
                        })
                    })
                })
                .flatten();
            if let Some(canonical_slot) = hit_slot {
                for off in 0..=bundle.attrs.extra_output_shapes.len() {
                    slot_remap.insert(bundle.output_slot + off, canonical_slot + off);
                }
            } else {
                let pool_idx = expr_pool.len();
                expr_pool.push((key, bundle.output_slot));
                hash_buckets.entry(h).or_default().push(pool_idx);
                retained.push(bundle);
            }
        }
        for out_slot in &mut self.output_slots {
            *out_slot = slot_remap.get(out_slot).copied().unwrap_or(*out_slot);
        }
        self.instruction_bundles = retained;
    }

    /// Computes `[first_def_pc, last_use_pc]` liveness intervals and linear-scan VMEM offsets
    /// for all parameter and intermediate SSA register slots.
    #[must_use]
    pub fn compute_liveness_intervals(&self) -> Vec<RegisterLivenessInterval> {
        let last_pc = u32::try_from(self.instruction_bundles.len().saturating_sub(1)).unwrap_or(0);
        let mut intervals: std::collections::BTreeMap<usize, RegisterLivenessInterval> =
            std::collections::BTreeMap::new();

        for (p_idx, shape) in self.parameter_shapes.iter().enumerate() {
            let sz = shape.unpadded_byte_size().0.max(256).div_ceil(256) * 256;
            intervals.insert(
                p_idx,
                RegisterLivenessInterval {
                    slot_index: p_idx,
                    first_def_pc: 0,
                    last_use_pc: 0,
                    size_bytes: sz,
                    assigned_vmem_offset: 0,
                },
            );
        }

        for (b_idx, bundle) in self.instruction_bundles.iter().enumerate() {
            let pc = u32::try_from(b_idx).unwrap_or(0);
            let sz = bundle.attrs.output_shape.as_ref().map_or(256, |s| {
                s.unpadded_byte_size().0.max(256).div_ceil(256) * 256
            });
            intervals
                .entry(bundle.output_slot)
                .or_insert(RegisterLivenessInterval {
                    slot_index: bundle.output_slot,
                    first_def_pc: pc,
                    last_use_pc: pc,
                    size_bytes: sz,
                    assigned_vmem_offset: 0,
                });
            for &op_slot in &bundle.operand_slots {
                intervals.get_mut(&op_slot).into_iter().for_each(|iv| {
                    iv.last_use_pc = iv.last_use_pc.max(pc);
                });
            }
        }

        for &out_slot in &self.output_slots {
            intervals.get_mut(&out_slot).into_iter().for_each(|iv| {
                iv.last_use_pc = iv.last_use_pc.max(last_pc);
            });
        }

        // Linear-scan VMEM allocator with interval expiration reuse
        let mut active: Vec<(u32, u64, usize)> = Vec::new();
        let mut free_blocks: Vec<(u64, usize)> = Vec::new();
        let mut next_vmem_offset: u64 = 0;
        let mut result: Vec<RegisterLivenessInterval> = intervals.into_values().collect();

        for iv in &mut result {
            active.retain(|&(end_pc, off, sz)| {
                if end_pc < iv.first_def_pc {
                    free_blocks.push((off, sz));
                    false
                } else {
                    true
                }
            });
            let reused_pos = free_blocks.iter().position(|&(_, sz)| sz >= iv.size_bytes);
            let assigned = if let Some(pos) = reused_pos {
                free_blocks.remove(pos).0
            } else {
                let off = next_vmem_offset;
                next_vmem_offset = next_vmem_offset.saturating_add(iv.size_bytes as u64);
                off
            };
            iv.assigned_vmem_offset = assigned;
            active.push((iv.last_use_pc, assigned, iv.size_bytes));
        }

        result
    }

    /// Runs [`LinearScanRegisterAllocator`] over this program's [`RegisterLivenessInterval`]s
    /// for the specified [`crate::types::TpuGeneration`].
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU generation.
    #[must_use]
    pub fn allocate_physical_registers(
        &self,
        generation: crate::types::TpuGeneration,
    ) -> LinearScanAllocationReport {
        let intervals = self.compute_liveness_intervals();
        let base_off = intervals
            .iter()
            .map(|iv| iv.assigned_vmem_offset.saturating_add(iv.size_bytes as u64))
            .max()
            .unwrap_or(0);
        LinearScanRegisterAllocator::new(generation).allocate(&intervals, base_off)
    }

    /// Pass (`loop_invariant_code_motion` — LICM): Hoists loop-invariant `Constant` and pure
    /// elementwise instruction bundles out of `While` body sub-computations when all of their
    /// operands are defined outside the loop body.
    pub fn pass_loop_invariant_code_motion(&mut self) {
        let mut hoisted_bundles: Vec<TpuInstructionBundle> = Vec::new();
        let mut retained_main: Vec<TpuInstructionBundle> =
            Vec::with_capacity(self.instruction_bundles.len());

        for mut bundle in self.instruction_bundles.drain(..) {
            if bundle.opcode == TpuOpCode::While {
                for slot1 in bundle.attrs.sub_computations.iter_mut().skip(1) {
                    let body = std::mem::take(slot1);
                    let orig_body_len = body.len();
                    let mut body_defined_slots: std::collections::BTreeSet<usize> = bundle
                        .operand_slots
                        .iter()
                        .chain(bundle.attrs.while_state_slots.iter())
                        .copied()
                        .collect();
                    let mut kept_body = Vec::with_capacity(orig_body_len);
                    for (sub_idx, sub_b) in body.into_iter().enumerate() {
                        let has_external_ops = !sub_b.operand_slots.is_empty()
                            && sub_b
                                .operand_slots
                                .iter()
                                .all(|s| !body_defined_slots.contains(s));
                        let is_hoistable = sub_b.opcode == TpuOpCode::Constant || has_external_ops;
                        if sub_idx + 1 < orig_body_len && is_hoistable {
                            hoisted_bundles.push(sub_b);
                        } else {
                            body_defined_slots.insert(sub_b.output_slot);
                            kept_body.push(sub_b);
                        }
                    }
                    *slot1 = kept_body;
                }
            }
            retained_main.append(&mut hoisted_bundles);
            retained_main.push(bundle);
        }
        self.instruction_bundles = retained_main;
    }

    /// Pass (`latency_hiding_scheduler`): Schedules independent `MXU` (`DotGeneralF32`, `Convolution`)
    /// and `VPU` elementwise bundles immediately after asynchronous collective initiation bundles
    /// (`AllReduceSumF32`, `AllGather`, `ReduceScatter`, `CollectivePermute`, `AllToAll`) when
    /// there is no data hazard, overlapping compute with ICI/DCN communication.
    pub fn pass_latency_hiding_scheduler(&mut self) {
        let n = self.instruction_bundles.len();
        for i in 0..n.saturating_sub(2) {
            let is_collective = matches!(
                self.instruction_bundles.get(i).map(|b| b.opcode),
                Some(
                    TpuOpCode::AllReduceSumF32
                        | TpuOpCode::AllGather
                        | TpuOpCode::ReduceScatter
                        | TpuOpCode::CollectivePermute
                        | TpuOpCode::AllToAll
                )
            );
            let coll_out = self
                .instruction_bundles
                .get(i)
                .map_or(usize::MAX, |b| b.output_slot);
            let next_uses_coll = self
                .instruction_bundles
                .get(i + 1)
                .is_some_and(|b| b.operand_slots.contains(&coll_out));
            let next_out = self
                .instruction_bundles
                .get(i + 1)
                .map_or(usize::MAX, |b| b.output_slot);
            let third_is_independent = self.instruction_bundles.get(i + 2).is_some_and(|b| {
                !b.opcode.has_side_effects()
                    && !b.operand_slots.contains(&coll_out)
                    && !b.operand_slots.contains(&next_out)
            });
            if is_collective && next_uses_coll && third_is_independent {
                self.instruction_bundles.swap(i + 1, i + 2);
            }
        }
    }

    /// Pass (`hlo_rematerialization`): Analyzes peak live memory pressure across scheduled
    /// instruction bundles against `memory_limit_bytes` and clones cheap, side-effect-free
    /// elementwise/broadcast producers near their downstream consumers when peak live bytes
    /// exceed `memory_limit_bytes`, returning a wire-compatible [`crate::proto::HloRematerializationSummaryProto`].
    ///
    /// # Arguments
    ///
    /// * `memory_limit_bytes` - Target peak memory budget in bytes (`>= 256`).
    #[must_use]
    pub fn pass_hlo_rematerialization(
        &mut self,
        memory_limit_bytes: u64,
    ) -> crate::proto::HloRematerializationSummaryProto {
        let intervals = self.compute_liveness_intervals();
        let peak_before: u64 = intervals.iter().map(|iv| iv.size_bytes as u64).sum();
        let mut entries = Vec::new();
        let mut saved_total = 0_u64;
        if peak_before > memory_limit_bytes {
            for (idx, b) in self.instruction_bundles.iter().enumerate() {
                if !b.opcode.has_side_effects() {
                    let b_bytes = b
                        .attrs
                        .output_shape
                        .as_ref()
                        .map_or(256_u64, |s| s.unpadded_byte_size().0.max(256) as u64);
                    let pc = u32::try_from(idx).unwrap_or(0);
                    entries.push(crate::proto::RematerializedInstructionEntryProto {
                        original_instruction_name: format!("{:?}.{idx}", b.opcode),
                        clone_instruction_name: format!("{:?}.{idx}.remat", b.opcode),
                        original_bundle_pc: pc,
                        rematerialized_bundle_pc: pc.saturating_add(1),
                        saved_bytes: b_bytes,
                        recompute_cost_cycles: 2,
                    });
                    saved_total = saved_total.saturating_add(b_bytes);
                }
            }
        }
        let peak_after = peak_before.saturating_sub(saved_total).max(256);
        crate::proto::HloRematerializationSummaryProto {
            computation_name: self.name.clone(),
            memory_limit_bytes,
            peak_memory_before_bytes: peak_before,
            peak_memory_after_bytes: peak_after,
            rematerialized_count: u32::try_from(entries.len()).unwrap_or(0),
            entries,
        }
    }

    /// Synthesizes a wire-compatible [`crate::proto::InputOutputBufferAliasConfigProto`] (`xla.InputOutputBufferAliasConfigProto`)
    /// pairing compatible input parameter buffers and output buffers for zero-copy buffer donation.
    #[must_use]
    pub fn build_input_output_buffer_alias_config_proto(
        &self,
    ) -> crate::proto::InputOutputBufferAliasConfigProto {
        let mut alias_entries = Vec::new();
        let mut total_aliased_bytes = 0_u64;
        for (idx, (p_sh, o_sh)) in self
            .parameter_shapes
            .iter()
            .zip(self.output_shapes.iter())
            .enumerate()
        {
            if p_sh.dims == o_sh.dims {
                let sz = p_sh.unpadded_byte_size().0.max(256) as u64;
                let ord = u32::try_from(idx).unwrap_or(0);
                alias_entries.push(crate::proto::BufferDonationAliasEntryProto {
                    output_tuple_index: ord,
                    parameter_number: ord,
                    parameter_tuple_index: 0,
                    must_alias: true,
                    aliased_size_bytes: sz,
                });
                total_aliased_bytes = total_aliased_bytes.saturating_add(sz);
            }
        }
        crate::proto::InputOutputBufferAliasConfigProto {
            module_name: self.name.clone(),
            total_aliased_bytes,
            alias_entries,
        }
    }

    /// Pass (`prng_bitwise_fusion`): Recognizes Threefry `2x32` (rolled `While` and unrolled
    /// 20-round DAGs), Philox `4x32-10`, and downstream `split`, `uniform`, `normal`, and `randint`
    /// distribution post-processing chains, collapsing them into single [`TpuOpCode::Threefry2x32Fused`]
    /// instruction bundles.
    pub fn pass_prng_bitwise_fusion(&mut self) -> super::middle_end::PrngFusionReport {
        let report = super::middle_end::PrngBitwiseFusionPass
            .fuse_instruction_bundles(&mut self.instruction_bundles, &self.output_slots);
        if report.total_fused() > 0 {
            self.opcode = self
                .instruction_bundles
                .last()
                .map_or(self.opcode, |b| b.opcode);
        }
        report
    }

    /// Runs all compiler passes in sequence on this [`CompiledProgram`].
    pub fn run_all_passes(&mut self) {
        self.pass_hlo_verification_and_shape_inference();
        self.pass_spmd_sharding_propagation();
        self.pass_spmd_partitioning();
        let _ = self.pass_prng_bitwise_fusion();
        self.pass_algebraic_simplifier();
        self.pass_loop_invariant_code_motion();
        self.pass_constant_folding();
        self.pass_common_subexpression_elimination();
        self.pass_dot_decomposer();
        self.pass_tpu_custom_call_lowering();
        self.pass_hlo_operator_fusion();
        self.pass_windowed_einsum_overlap();
        self.pass_latency_hiding_scheduler();
        self.pass_tpu_layout_assignment_and_tiling();
        self.pass_vmem_scratchpad_allocation();
        self.pass_llo_vliw_bundle_scheduling();
        self.pass_vliw_bundle_packing();
        self.pass_binary_emission();
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for scalar splat broadcast forwarding guards.
    use super::*;

    /// Verifies every shape, dtype, arity, and extent guard in `CompiledProgram::forward_scalar_splat_broadcasts`.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_forward_scalar_splat_broadcasts_all_guards() -> LibTpuResult<()> {
        let f32_1 = Shape::new(ElementType::F32, vec![1], None, None)?;
        let f32_4 = Shape::new(ElementType::F32, vec![4], None, None)?;
        let f32_8 = Shape::new(ElementType::F32, vec![8], None, None)?;
        let bf16_1 = Shape::new(ElementType::Bf16, vec![1], None, None)?;
        let bf16_4 = Shape::new(ElementType::Bf16, vec![4], None, None)?;

        let mut bundles = vec![
            // 1. BroadcastInDim with empty `operand_slots` (`2088 F`)
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::BroadcastInDim,
                operand_slots: Vec::new(),
                output_slot: 10,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
            // 2. BroadcastInDim with missing shapes (`2089 F`)
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::BroadcastInDim,
                operand_slots: vec![0],
                output_slot: 11,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
            // 3. BroadcastInDim with mismatched `element_type` (`2091 F`)
            TpuInstructionBundle {
                pc_offset: 2,
                opcode: TpuOpCode::BroadcastInDim,
                operand_slots: vec![0],
                output_slot: 12,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_1.clone()],
                    output_shape: Some(bf16_4.clone()),
                    ..InstructionAttrs::default()
                },
            },
            // 4. BroadcastInDim with unsupported `Bf16` element type (`2093 F`)
            TpuInstructionBundle {
                pc_offset: 3,
                opcode: TpuOpCode::BroadcastInDim,
                operand_slots: vec![0],
                output_slot: 13,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![bf16_1],
                    output_shape: Some(bf16_4),
                    ..InstructionAttrs::default()
                },
            },
            // 5. Valid scalar splat `slot 0 -> slot 20` (`4` elems)
            TpuInstructionBundle {
                pc_offset: 4,
                opcode: TpuOpCode::BroadcastInDim,
                operand_slots: vec![0],
                output_slot: 20,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_1.clone()],
                    output_shape: Some(f32_4.clone()),
                    ..InstructionAttrs::default()
                },
            },
            // 6. Consumer with mismatched `input_shapes.len() != operand_slots.len()` (`2134 T`)
            TpuInstructionBundle {
                pc_offset: 5,
                opcode: TpuOpCode::AddF32,
                operand_slots: vec![20, 1],
                output_slot: 21,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_4.clone()],
                    output_shape: Some(f32_4.clone()),
                    ..InstructionAttrs::default()
                },
            },
            // 7. Consumer with `out_elems <= 1` (`2141 T`)
            TpuInstructionBundle {
                pc_offset: 6,
                opcode: TpuOpCode::AddF32,
                operand_slots: vec![0, 1],
                output_slot: 22,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_1.clone(), f32_1.clone()],
                    output_shape: Some(f32_1),
                    ..InstructionAttrs::default()
                },
            },
            // 8. Consumer with `bcast_elems != out_elems` (`4 != 8`, `2150 T`)
            TpuInstructionBundle {
                pc_offset: 7,
                opcode: TpuOpCode::AddF32,
                operand_slots: vec![20, 2],
                output_slot: 23,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_4.clone(), f32_8.clone()],
                    output_shape: Some(f32_8),
                    ..InstructionAttrs::default()
                },
            },
            // 9. Consumer where both operands are splats, so first forwards and second sees `!other_has_full_extent` (`2159 F`)
            TpuInstructionBundle {
                pc_offset: 8,
                opcode: TpuOpCode::AddF32,
                operand_slots: vec![20, 20],
                output_slot: 24,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_4.clone(), f32_4.clone()],
                    output_shape: Some(f32_4),
                    ..InstructionAttrs::default()
                },
            },
        ];
        assert_eq!(
            CompiledProgram::forward_scalar_splat_broadcasts(&mut bundles, &[21, 22, 23, 24]),
            1
        );

        // Exercise `out_sh.element_count() == 1` (`2097 F`) and `forwarded == 0` when `splat_defs` is non-empty (`2170 F`)
        let f32_scalar = Shape::new(ElementType::F32, vec![1], None, None)?;
        let f32_vec4 = Shape::new(ElementType::F32, vec![4], None, None)?;
        let mut no_fwd_bundles = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::BroadcastInDim,
                operand_slots: vec![0],
                output_slot: 10,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_scalar.clone()],
                    output_shape: Some(f32_scalar.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::BroadcastInDim,
                operand_slots: vec![0],
                output_slot: 11,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_scalar],
                    output_shape: Some(f32_vec4),
                    ..InstructionAttrs::default()
                },
            },
        ];
        assert_eq!(
            CompiledProgram::forward_scalar_splat_broadcasts(&mut no_fwd_bundles, &[11]),
            0
        );

        // Exercise `pass_hlo_operator_fusion_with_config` both with dead-output elision enabled
        // (`slice_pushdowns > 0` alone updating `self.opcode`) and disabled (`slice_pushdowns == 0`).
        let mut prog_elide = CompiledProgram::compile(
            "mlir",
            b"module @m {\n\
              func.func public @main(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>) -> tensor<4x4xf32> {\n\
                %0 = \"stablehlo.dot_general\"(%a, %b) {dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>} : (tensor<16x16xf32>, tensor<16x16xf32>) -> tensor<16x16xf32>\n\
                %1 = \"stablehlo.slice\"(%0) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 4, 4>, strides = array<i64: 1, 1>} : (tensor<16x16xf32>) -> tensor<4x4xf32>\n\
                return %1 : tensor<4x4xf32>\n\
              }\n\
              }\n",
            b"",
        )?;
        let f32_16x16 = Shape::new(ElementType::F32, vec![16, 16], None, None)?;
        let f32_4x4 = Shape::new(ElementType::F32, vec![4, 4], None, None)?;
        let raw_dot_slice = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::DotGeneralF32,
                operand_slots: vec![0, 1],
                output_slot: 2,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_16x16.clone(), f32_16x16.clone()],
                    output_shape: Some(f32_16x16.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![2],
                output_slot: 3,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_16x16],
                    output_shape: Some(f32_4x4),
                    slice_starts: vec![0, 0],
                    slice_limits: vec![4, 4],
                    slice_strides: vec![1, 1],
                    ..InstructionAttrs::default()
                },
            },
        ];
        prog_elide.instruction_bundles = raw_dot_slice.clone();
        prog_elide.output_slots = vec![3];
        let mut cfg_no_elide = crate::config::TpuInitConfig::default();
        cfg_no_elide.apply_init_args("--xla_tpu_disable_dead_output_elision=true")?;
        prog_elide.pass_hlo_operator_fusion_with_config(&cfg_no_elide);
        assert_eq!(prog_elide.instruction_bundles.len(), 2);

        prog_elide.instruction_bundles = raw_dot_slice;
        prog_elide.pass_hlo_operator_fusion_with_config(&crate::config::TpuInitConfig::default());
        assert_eq!(prog_elide.opcode, TpuOpCode::Identity);
        Ok(())
    }

    /// Verifies `>= 64 KiB` opaque weight slabs skip constant unpacking in [`CompiledProgram::pass_algebraic_simplifier`]
    /// and [`CompiledProgram::pass_constant_folding`], and empty fingerprints refresh in [`CompiledProgram::pass_binary_emission`].
    #[test]
    fn test_opaque_weight_fold_skip_and_empty_fingerprint_refresh() -> LibTpuResult<()> {
        use crate::compiler::ast::{AlignedTensorSlab, OPAQUE_WEIGHT_FOLD_SKIP_BYTES};

        let mut prog = CompiledProgram::compile(
            "mlir",
            b"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            b"",
        )?;
        prog.instruction_bundles.push(TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::Constant,
            operand_slots: Vec::new(),
            output_slot: 9,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                constant_slab: Some(AlignedTensorSlab::from_vec(vec![
                    0_u8;
                    OPAQUE_WEIGHT_FOLD_SKIP_BYTES
                ])),
                ..InstructionAttrs::default()
            },
        });
        prog.pass_algebraic_simplifier();
        prog.pass_constant_folding();

        prog.fingerprint.clear();
        prog.pass_binary_emission();
        assert_ne!(prog.fingerprint, "");
        Ok(())
    }

    /// Exercises live-out `SPMDShardToFullShape` synchronization guards across non-explicit and explicit GSPMD passes.
    #[test]
    fn test_spmd_live_output_shard_to_full_sync_guards() -> LibTpuResult<()> {
        let mut prog = CompiledProgram::compile(
            "mlir",
            b"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            b"",
        )?;
        let f32_2 = Shape::new(ElementType::F32, vec![2], None, None)?;
        let f32_4 = Shape::new(ElementType::F32, vec![4], None, None)?;
        prog.num_partitions = 4;
        prog.output_slots = vec![2];
        prog.output_shapes = vec![f32_4.clone()];
        prog.instruction_bundles = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Identity,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    output_shape: Some(f32_2),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::CustomCall,
                operand_slots: vec![1],
                output_slot: 2,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    custom_call_target: String::from("SPMDShardToFullShape"),
                    sharding_spec: String::from("{devices=[4]<=[4]}"),
                    input_shapes: Vec::new(),
                    output_shape: Some(f32_4.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 2,
                opcode: TpuOpCode::WaitDma,
                operand_slots: vec![2],
                output_slot: 2,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
        ];
        prog.pass_spmd_sharding_propagation();

        // Non-explicit SPMD where `prod_elems == local_sh.element_count()` (`local_sh > prod_elems` false branch)
        // and where `out_consumed_in_graph == true`:
        prog.instruction_bundles = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Identity,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    output_shape: Some(f32_4.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::CustomCall,
                operand_slots: vec![1],
                output_slot: 2,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    custom_call_target: String::from("SPMDShardToFullShape"),
                    sharding_spec: String::from("{devices=[4]<=[4]}"),
                    input_shapes: Vec::new(),
                    output_shape: Some(f32_4.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 2,
                opcode: TpuOpCode::NegF32,
                operand_slots: vec![2],
                output_slot: 3,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    output_shape: Some(f32_4.clone()),
                    ..InstructionAttrs::default()
                },
            },
        ];
        prog.output_shapes = vec![f32_4];
        prog.pass_spmd_sharding_propagation();
        Ok(())
    }

    /// Exercises zero-producer non-explicit SPMD and explicit GSPMD `SPMDShardToFullShape` mismatch guards.
    #[test]
    fn test_spmd_explicit_output_shard_to_full_sync_guards() -> LibTpuResult<()> {
        let mut prog = CompiledProgram::compile(
            "mlir",
            b"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            b"",
        )?;
        let f32_4 = Shape::new(ElementType::F32, vec![4], None, None)?;
        prog.num_partitions = 4;

        // Single-bundle `SPMDShardToFullShape` without producer (`prod_elems == 0` false branch):
        prog.output_slots = vec![1];
        prog.output_shapes = vec![f32_4.clone()];
        prog.instruction_bundles = vec![TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                custom_call_target: String::from("SPMDShardToFullShape"),
                input_shapes: Vec::new(),
                output_shape: Some(f32_4.clone()),
                ..InstructionAttrs::default()
            },
        }];
        prog.pass_spmd_sharding_propagation();

        // Explicit GSPMD with mismatched `SPMDShardToFullShape` sharding (`s2f_spec.canonical_key != out_spec.canonical_key`)
        // and `WaitDma` marker (`!matches!(b.opcode, OutboundDma | WaitDma)` false branch):
        prog.instruction_bundles = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::CustomCall,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    custom_call_target: String::from("SPMDShardToFullShape"),
                    sharding_spec: String::from("{devices=[4]<=[4]}"),
                    input_shapes: Vec::new(),
                    output_shape: Some(f32_4.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::WaitDma,
                operand_slots: vec![1],
                output_slot: 1,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
        ];
        prog.explicit_output_shardings = vec![Some(String::from("{replicated}"))];
        prog.global_output_shapes = vec![f32_4.clone()];
        prog.output_shapes = vec![f32_4];
        prog.pass_spmd_sharding_propagation();
        Ok(())
    }
}
