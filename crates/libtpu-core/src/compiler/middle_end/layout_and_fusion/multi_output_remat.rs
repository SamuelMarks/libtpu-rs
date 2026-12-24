//! `MultiOutputFusionPass`, `HloRematerializationPass`, and peak live-bytes analyzer.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Summary report emitted by [`MultiOutputFusionPass`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MultiOutputFusionReport {
    /// Number of sibling instruction pairs merged into multi-output `tuple` fusions.
    pub multi_output_fusions: usize,
}

/// Merges sibling pure instructions sharing common HBM operand inputs into a single multi-output
/// `tuple` `fusion` computation (`MultiOutputFusionPass`).
#[derive(Debug, Clone, Copy)]
pub struct MultiOutputFusionPass {
    /// Maximum VMEM working-set bytes allowed for a merged multi-output fusion.
    pub vmem_budget_bytes: u64,
}

impl Default for MultiOutputFusionPass {
    fn default() -> Self {
        Self {
            vmem_budget_bytes: 32 * 1024 * 1024,
        }
    }
}

impl MultiOutputFusionPass {
    /// Constructs a [`MultiOutputFusionPass`] with `vmem_budget_bytes`.
    ///
    /// # Arguments
    ///
    /// * `vmem_budget_bytes` - Maximum combined VMEM bytes for merged sibling outputs.
    #[must_use]
    pub const fn new(vmem_budget_bytes: u64) -> Self {
        Self { vmem_budget_bytes }
    }

    /// Runs sibling multi-output fusion on the entry computation of `module`.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] to transform in-place.
    #[allow(clippy::too_many_lines)]
    pub fn run(&self, module: &mut HloModuleProto) -> MultiOutputFusionReport {
        let mut report = MultiOutputFusionReport::default();
        let Some(entry_pos) = resolve_entry_computation_index(module) else {
            return report;
        };

        let mut next_comp_id = module
            .computations
            .iter()
            .map(|c| c.id)
            .max()
            .unwrap_or(0)
            .saturating_add(1);
        let mut entry = module
            .computations
            .get(entry_pos)
            .cloned()
            .unwrap_or_default();
        let mut next_inst_id = entry
            .instructions
            .iter()
            .map(|i| i.id)
            .max()
            .unwrap_or(0)
            .saturating_add(1);

        let mut paired: BTreeSet<usize> = BTreeSet::new();
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for (i, inst_a) in entry.instructions.iter().enumerate() {
            if paired.contains(&i) || !is_fusable_producer(&inst_a.opcode) {
                continue;
            }
            for (j, inst_b) in entry.instructions.iter().enumerate().skip(i + 1) {
                if paired.contains(&j) || !is_fusable_producer(&inst_b.opcode) {
                    continue;
                }
                let shares_input = inst_a
                    .operand_ids
                    .iter()
                    .any(|op| inst_b.operand_ids.contains(op));
                let depends_on_a = inst_b.operand_ids.contains(&inst_a.id)
                    || entry
                        .instructions
                        .get((i + 1)..j)
                        .unwrap_or(&[])
                        .iter()
                        .any(|mid| {
                            mid.operand_ids.contains(&inst_a.id)
                                && inst_b.operand_ids.contains(&mid.id)
                        });
                let bytes_ab = inst_a
                    .shape
                    .as_ref()
                    .map_or(256, shape_bytes_256_aligned)
                    .saturating_add(inst_b.shape.as_ref().map_or(256, shape_bytes_256_aligned));
                if shares_input && !depends_on_a && bytes_ab <= self.vmem_budget_bytes {
                    paired.insert(i);
                    paired.insert(j);
                    pairs.push((i, j));
                    break;
                }
            }
        }

        if pairs.is_empty() {
            return report;
        }

        let by_id: BTreeMap<i64, HloInstructionProto> = entry
            .instructions
            .iter()
            .map(|i| (i.id, i.clone()))
            .collect();
        let first_to_second: BTreeMap<usize, usize> = pairs.iter().copied().collect();
        let second_set: BTreeSet<usize> = pairs.iter().map(|&(_, b)| b).collect();
        let mut new_subcomps = Vec::new();
        let mut out_insts = Vec::with_capacity(entry.instructions.len() + pairs.len() * 2);
        let mut remap: BTreeMap<i64, i64> = BTreeMap::new();

        for (idx, mut inst) in entry.instructions.iter().cloned().enumerate() {
            if second_set.contains(&idx) {
                continue;
            }
            for op_mut in &mut inst.operand_ids {
                if let Some(&rep) = remap.get(op_mut) {
                    *op_mut = rep;
                }
            }
            let Some(&b_idx) = first_to_second.get(&idx) else {
                out_insts.push(inst);
                continue;
            };
            let mut inst_b = entry.instructions.get(b_idx).cloned().unwrap_or_default();
            for op_mut in &mut inst_b.operand_ids {
                if let Some(&rep) = remap.get(op_mut) {
                    *op_mut = rep;
                }
            }

            let mut union_ops: Vec<i64> = Vec::new();
            for &op in inst.operand_ids.iter().chain(inst_b.operand_ids.iter()) {
                if !union_ops.contains(&op) {
                    union_ops.push(op);
                }
            }

            let mut sub_insts = Vec::new();
            let mut param_map = BTreeMap::new();
            let mut sid = 1_i64;
            for (p_ord, &ext_op) in union_ops.iter().enumerate() {
                let pid = sid;
                sid = sid.saturating_add(1);
                sub_insts.push(HloInstructionProto {
                    id: pid,
                    name: format!("mof_param_{p_ord}"),
                    opcode: String::from("parameter"),
                    parameter_number: i64::try_from(p_ord).unwrap_or(0),
                    shape: by_id.get(&ext_op).and_then(|x| x.shape.clone()),
                    ..HloInstructionProto::default()
                });
                param_map.insert(ext_op, pid);
            }

            let a_local = sid;
            sid = sid.saturating_add(1);
            let mut sub_a = inst.clone();
            sub_a.id = a_local;
            sub_a.operand_ids = inst
                .operand_ids
                .iter()
                .map(|op| param_map.get(op).copied().unwrap_or(*op))
                .collect();
            let shape_a = inst.shape.clone().unwrap_or_default();
            sub_insts.push(sub_a);

            let b_local = sid;
            sid = sid.saturating_add(1);
            let mut sub_b = inst_b.clone();
            sub_b.id = b_local;
            sub_b.operand_ids = inst_b
                .operand_ids
                .iter()
                .map(|op| param_map.get(op).copied().unwrap_or(*op))
                .collect();
            let shape_b = inst_b.shape.clone().unwrap_or_default();
            sub_insts.push(sub_b);

            let tup_local = sid;
            let tuple_shape = ShapeProto {
                element_type: PrimitiveType::Tuple as i32,
                tuple_shapes: vec![shape_a.clone(), shape_b.clone()],
                ..ShapeProto::default()
            };
            sub_insts.push(HloInstructionProto {
                id: tup_local,
                name: String::from("mof_root_tuple"),
                opcode: String::from("tuple"),
                shape: Some(tuple_shape.clone()),
                operand_ids: vec![a_local, b_local],
                ..HloInstructionProto::default()
            });

            let sub_cid = next_comp_id;
            next_comp_id = next_comp_id.saturating_add(1);
            new_subcomps.push(HloComputationProto {
                id: sub_cid,
                name: format!("multi_output_fusion_{sub_cid}"),
                instructions: sub_insts,
                root_id: tup_local,
                is_fusion_computation: true,
                ..HloComputationProto::default()
            });

            let mof_id = next_inst_id;
            next_inst_id = next_inst_id.saturating_add(1);
            out_insts.push(HloInstructionProto {
                id: mof_id,
                name: format!("mof_fusion_{mof_id}"),
                opcode: String::from("fusion"),
                fusion_kind: String::from("kLoop"),
                shape: Some(tuple_shape),
                operand_ids: union_ops,
                called_computation_ids: vec![sub_cid],
                ..HloInstructionProto::default()
            });

            let gte0_id = next_inst_id;
            next_inst_id = next_inst_id.saturating_add(1);
            out_insts.push(HloInstructionProto {
                id: gte0_id,
                name: format!("mof_gte0_{gte0_id}"),
                opcode: String::from("get-tuple-element"),
                shape: Some(shape_a),
                operand_ids: vec![mof_id],
                tuple_index: 0,
                ..HloInstructionProto::default()
            });

            let gte1_id = next_inst_id;
            next_inst_id = next_inst_id.saturating_add(1);
            out_insts.push(HloInstructionProto {
                id: gte1_id,
                name: format!("mof_gte1_{gte1_id}"),
                opcode: String::from("get-tuple-element"),
                shape: Some(shape_b),
                operand_ids: vec![mof_id],
                tuple_index: 1,
                ..HloInstructionProto::default()
            });

            remap.insert(inst.id, gte0_id);
            remap.insert(inst_b.id, gte1_id);
            entry.root_id = remap.get(&entry.root_id).copied().unwrap_or(entry.root_id);
            report.multi_output_fusions = report.multi_output_fusions.saturating_add(1);
        }

        entry.instructions = out_insts;
        module
            .computations
            .get_mut(entry_pos)
            .into_iter()
            .for_each(|slot| *slot = entry.clone());
        module.computations.extend(new_subcomps);
        report
    }
}

/// Recomputes cheap elementwise/broadcast values before late uses when peak live bytes exceed
/// `memory_limit_bytes` (`HloRematerializationPass`).
#[derive(Debug, Clone, Copy)]
pub struct HloRematerializationPass {
    /// Target peak live memory budget in bytes.
    pub memory_limit_bytes: u64,
}

impl HloRematerializationPass {
    /// Constructs an [`HloRematerializationPass`] with `memory_limit_bytes`.
    ///
    /// # Arguments
    ///
    /// * `memory_limit_bytes` - Target maximum peak live memory in bytes.
    #[must_use]
    pub const fn new(memory_limit_bytes: u64) -> Self {
        Self { memory_limit_bytes }
    }

    /// Runs live-range analysis and cheap-instruction rematerialization on `module`.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] whose entry computation and schedule are updated.
    pub fn run(&self, module: &mut HloModuleProto) -> HloRematerializationSummaryProto {
        let Some(entry_pos) = resolve_entry_computation_index(module) else {
            return HloRematerializationSummaryProto {
                memory_limit_bytes: self.memory_limit_bytes,
                ..HloRematerializationSummaryProto::default()
            };
        };

        let mut comp = module
            .computations
            .get(entry_pos)
            .cloned()
            .unwrap_or_default();
        let peak_before = compute_peak_live_bytes(&comp);
        let entries = if peak_before > self.memory_limit_bytes {
            rematerialize_cheap_chains(&mut comp, self.memory_limit_bytes)
        } else {
            Vec::new()
        };

        let root_id = comp.root_id;
        let used_ids: BTreeSet<i64> = comp
            .instructions
            .iter()
            .flat_map(|i| i.operand_ids.iter().copied())
            .chain(std::iter::once(root_id))
            .collect();
        comp.instructions
            .retain(|i| i.opcode == "parameter" || used_ids.contains(&i.id));

        let peak_after = compute_peak_live_bytes(&comp);
        let comp_name = comp.name.clone();
        let comp_id = comp.id;
        let seq_ids: Vec<i64> = comp.instructions.iter().map(|i| i.id).collect();
        module
            .computations
            .get_mut(entry_pos)
            .into_iter()
            .for_each(|slot| *slot = comp.clone());
        let sched = module
            .schedule
            .get_or_insert_with(HloScheduleProto::default);
        sched.sequences.insert(
            comp_id,
            HloInstructionSequenceProto {
                instruction_ids: seq_ids,
            },
        );

        HloRematerializationSummaryProto {
            computation_name: comp_name,
            memory_limit_bytes: self.memory_limit_bytes,
            peak_memory_before_bytes: peak_before,
            peak_memory_after_bytes: peak_after,
            rematerialized_count: u32::try_from(entries.len()).unwrap_or(0),
            entries,
        }
    }
}

/// Clones cheap pure instructions immediately prior to late uses until peak live memory meets `limit_bytes`.
///
/// # Arguments
///
/// * `comp` - Mutable computation to transform.
/// * `limit_bytes` - Target peak live memory budget in bytes.
pub(super) fn rematerialize_cheap_chains(
    comp: &mut HloComputationProto,
    limit_bytes: u64,
) -> Vec<RematerializedInstructionEntryProto> {
    let mut entries = Vec::new();
    let mut next_id = comp
        .instructions
        .iter()
        .map(|i| i.id)
        .max()
        .unwrap_or(0)
        .saturating_add(1);

    let mut idx = 0_usize;
    while idx < comp.instructions.len() {
        if compute_peak_live_bytes(comp) <= limit_bytes {
            break;
        }
        let cand = comp.instructions.get(idx).cloned().unwrap_or_default();
        if !is_rematerializable_opcode(&cand.opcode) {
            idx = idx.saturating_add(1);
            continue;
        }
        let last_user_pos = comp
            .instructions
            .iter()
            .enumerate()
            .skip(idx + 2)
            .filter(|(_, u)| u.operand_ids.contains(&cand.id))
            .map(|(p, _)| p)
            .max();
        let Some(u_pos) = last_user_pos else {
            idx = idx.saturating_add(1);
            continue;
        };

        let clone_id = next_id;
        next_id = next_id.saturating_add(1);
        let clone_name = format!("{}.remat.{clone_id}", cand.name);
        let saved = cand.shape.as_ref().map_or(256, shape_bytes_256_aligned);
        let mut cloned = cand.clone();
        cloned.id = clone_id;
        cloned.name.clone_from(&clone_name);

        comp.instructions
            .get_mut(u_pos)
            .into_iter()
            .for_each(|user_mut| {
                for op_mut in &mut user_mut.operand_ids {
                    if *op_mut == cand.id {
                        *op_mut = clone_id;
                    }
                }
            });
        comp.instructions.insert(u_pos, cloned);

        entries.push(RematerializedInstructionEntryProto {
            original_instruction_name: cand.name,
            clone_instruction_name: clone_name,
            original_bundle_pc: u32::try_from(idx).unwrap_or(0),
            rematerialized_bundle_pc: u32::try_from(u_pos).unwrap_or(0),
            saved_bytes: saved,
            recompute_cost_cycles: 4,
        });
        idx = idx.saturating_add(1);
    }
    entries
}

/// Resolves the index of the entry computation inside `module.computations`.
///
/// # Arguments
///
/// * `module` - [`HloModuleProto`] to query.
pub(super) fn resolve_entry_computation_index(module: &HloModuleProto) -> Option<usize> {
    module
        .computations
        .iter()
        .position(|c| c.id == module.entry_computation_id)
        .or_else(|| (!module.computations.is_empty()).then_some(0))
}

/// Computes the peak simultaneously live tensor bytes across `comp.instructions`.
///
/// # Arguments
///
/// * `comp` - Computation whose sequential live memory watermark is evaluated.
#[must_use]
pub fn compute_peak_live_bytes(comp: &HloComputationProto) -> u64 {
    let n = comp.instructions.len();
    let mut last_use: BTreeMap<i64, usize> = BTreeMap::new();
    for (pos, inst) in comp.instructions.iter().enumerate() {
        last_use.insert(inst.id, pos);
        for &op_id in &inst.operand_ids {
            last_use.insert(op_id, pos);
        }
        if inst.id == comp.root_id {
            last_use.insert(inst.id, n.saturating_sub(1));
        }
    }
    let sizes: BTreeMap<i64, u64> = comp
        .instructions
        .iter()
        .map(|i| (i.id, i.shape.as_ref().map_or(256, shape_bytes_256_aligned)))
        .collect();

    let mut live_ids: BTreeSet<i64> = BTreeSet::new();
    let mut cur_bytes = 0_u64;
    let mut peak_bytes = 0_u64;

    for (pos, inst) in comp.instructions.iter().enumerate() {
        live_ids.insert(inst.id);
        cur_bytes = cur_bytes.saturating_add(sizes.get(&inst.id).copied().unwrap_or(256));
        peak_bytes = peak_bytes.max(cur_bytes);

        let expired: Vec<i64> = live_ids
            .iter()
            .copied()
            .filter(|id| last_use.get(id).copied().unwrap_or(pos) <= pos)
            .collect();
        for exp_id in expired {
            live_ids.remove(&exp_id);
            cur_bytes = cur_bytes.saturating_sub(sizes.get(&exp_id).copied().unwrap_or(256));
        }
    }

    peak_bytes
}

/// Collects the set of consumer instruction IDs (plus `i64::MIN` sentinel when an instruction
/// is the computation root) for every instruction in `comp`.
///
/// # Arguments
///
/// * `comp` - Computation to inspect.
pub(super) fn collect_instruction_users(
    comp: &HloComputationProto,
) -> BTreeMap<i64, BTreeSet<i64>> {
    let mut users: BTreeMap<i64, BTreeSet<i64>> = BTreeMap::new();
    for inst in &comp.instructions {
        for &op in &inst.operand_ids {
            users.entry(op).or_default().insert(inst.id);
        }
    }
    if comp.root_id != 0 {
        users.entry(comp.root_id).or_default().insert(i64::MIN);
    }
    users
}

/// Returns `true` if `opcode` is a pure producer eligible to be absorbed into a TPU fusion.
///
/// # Arguments
///
/// * `opcode` - HLO opcode mnemonic.
pub(super) fn is_fusable_producer(opcode: &str) -> bool {
    matches!(
        opcode,
        "add"
            | "subtract"
            | "multiply"
            | "divide"
            | "maximum"
            | "minimum"
            | "negate"
            | "abs"
            | "exponential"
            | "exponential-minus-one"
            | "log"
            | "log-plus-one"
            | "tanh"
            | "sqrt"
            | "rsqrt"
            | "cbrt"
            | "logistic"
            | "sine"
            | "cosine"
            | "tan"
            | "erf"
            | "erfc"
            | "erf-inv"
            | "sinh"
            | "cosh"
            | "asinh"
            | "acosh"
            | "atanh"
            | "asin"
            | "acos"
            | "atan"
            | "atan2"
            | "power"
            | "floor"
            | "ceil"
            | "round-nearest-even"
            | "round-nearest-afz"
            | "sign"
            | "is-finite"
            | "compare"
            | "broadcast"
            | "broadcast_in_dim"
            | "reshape"
            | "convert"
            | "bitcast-convert"
            | "clamp"
            | "select"
    )
}

/// Returns `true` if `opcode` can root a loop or output fusion computation.
///
/// # Arguments
///
/// * `opcode` - HLO opcode mnemonic.
pub(super) fn is_fusable_consumer(opcode: &str) -> bool {
    is_fusable_producer(opcode) || matches!(opcode, "dot" | "convolution" | "reduce")
}

/// Returns `true` if `opcode` is cheap and pure enough for HLO rematerialization.
///
/// # Arguments
///
/// * `opcode` - HLO opcode mnemonic.
pub(super) fn is_rematerializable_opcode(opcode: &str) -> bool {
    matches!(opcode, "constant" | "iota" | "broadcast") || is_fusable_producer(opcode)
}

/// Computes the 256-byte-aligned physical byte footprint of `shape`.
///
/// # Arguments
///
/// * `shape` - Tensor [`ShapeProto`].
pub fn shape_bytes_256_aligned(shape: &ShapeProto) -> u64 {
    if !shape.tuple_shapes.is_empty() {
        return shape.tuple_shapes.iter().map(shape_bytes_256_aligned).sum();
    }
    let bits = u64::try_from(primitive_type_bit_width(shape.element_type).max(4)).unwrap_or(32);
    let elems = shape.dimensions.iter().fold(1_u64, |acc, &d| {
        acc.saturating_mul(u64::try_from(d.max(1)).unwrap_or(1))
    });
    let raw_bytes = elems.saturating_mul(bits).div_ceil(8).max(256);
    raw_bytes.div_ceil(256) * 256
}
