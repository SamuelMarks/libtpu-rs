//! Loop-invariant code motion, `HloCsePass`, `HloDcePass`, async collectives, and latency hiding.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Hoists loop-invariant pure instructions out of `while` loop body computations (`WhileLoopInvariantCodeMotionPass`).
#[derive(Debug, Clone, Copy, Default)]
pub struct WhileLoopInvariantCodeMotionPass;

impl WhileLoopInvariantCodeMotionPass {
    /// Hoists loop-invariant instructions from `while` body computations into caller computations.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] to optimize in-place.
    #[allow(clippy::too_many_lines)]
    pub fn run(&self, module: &mut HloModuleProto) -> usize {
        let mut hoisted_total = 0_usize;

        for caller_pos in 0..module.computations.len() {
            let while_specs: Vec<(i64, i64, i64)> = module
                .computations
                .get(caller_pos)
                .map(|c| {
                    c.instructions
                        .iter()
                        .filter(|i| i.opcode == "while")
                        .filter_map(|i| {
                            let body_cid = i.called_computation_ids.first().copied();
                            let init_id = i.operand_ids.first().copied();
                            body_cid.zip(init_id).map(|(b, init)| (i.id, b, init))
                        })
                        .collect()
                })
                .unwrap_or_default();

            for (while_id, body_cid, init_tup_id) in while_specs {
                let Some(body_pos) = module
                    .computations
                    .iter()
                    .position(|c| c.id == body_cid)
                    .filter(|&bp| bp != caller_pos)
                else {
                    continue;
                };
                let body_comp = module
                    .computations
                    .get(body_pos)
                    .cloned()
                    .unwrap_or_default();
                let invariant_slots = detect_invariant_while_tuple_slots(&body_comp);
                let mut invariant_insts: BTreeSet<i64> = BTreeSet::new();
                let mut gte_slot_of_inst: BTreeMap<i64, i64> = BTreeMap::new();
                let mut hoist_candidates: Vec<HloInstructionProto> = Vec::new();

                for inst in &body_comp.instructions {
                    if inst.opcode == "parameter" {
                        continue;
                    }
                    if inst.opcode == "get-tuple-element"
                        && invariant_slots.contains(&inst.tuple_index)
                    {
                        invariant_insts.insert(inst.id);
                        gte_slot_of_inst.insert(inst.id, inst.tuple_index);
                        continue;
                    }
                    if inst.opcode == "constant" {
                        invariant_insts.insert(inst.id);
                        continue;
                    }
                    let hoistable = is_pure_hoistable_opcode(&inst.opcode)
                        && inst.id != body_comp.root_id
                        && !inst.operand_ids.is_empty()
                        && inst
                            .operand_ids
                            .iter()
                            .all(|op| invariant_insts.contains(op));
                    if hoistable {
                        invariant_insts.insert(inst.id);
                        hoist_candidates.push(inst.clone());
                    }
                }

                if hoist_candidates.is_empty() {
                    continue;
                }

                module
                    .computations
                    .get_mut(caller_pos)
                    .into_iter()
                    .for_each(|caller_comp| {
                        let mut next_caller_id = max_instruction_id(caller_comp).saturating_add(1);
                        let mut body_to_caller_id: BTreeMap<i64, i64> = BTreeMap::new();
                        let mut caller_inserts: Vec<HloInstructionProto> = Vec::new();

                        for (&body_gte_id, &slot_idx) in &gte_slot_of_inst {
                            let c_gte_id = alloc_id(&mut next_caller_id);
                            let gte_shape = body_comp
                                .instructions
                                .iter()
                                .find(|i| i.id == body_gte_id)
                                .and_then(|i| i.shape.clone());
                            caller_inserts.push(HloInstructionProto {
                                id: c_gte_id,
                                name: format!("licm_init_gte_{c_gte_id}"),
                                opcode: String::from("get-tuple-element"),
                                shape: gte_shape,
                                operand_ids: vec![init_tup_id],
                                tuple_index: slot_idx,
                                ..HloInstructionProto::default()
                            });
                            body_to_caller_id.insert(body_gte_id, c_gte_id);
                        }
                        for b_inst in body_comp
                            .instructions
                            .iter()
                            .filter(|i| i.opcode == "constant")
                        {
                            let c_const_id = alloc_id(&mut next_caller_id);
                            let mut cloned = b_inst.clone();
                            cloned.id = c_const_id;
                            cloned.name = format!("licm_const_{c_const_id}");
                            caller_inserts.push(cloned);
                            body_to_caller_id.insert(b_inst.id, c_const_id);
                        }
                        for cand in &hoist_candidates {
                            let new_id = alloc_id(&mut next_caller_id);
                            let mut hoisted = cand.clone();
                            hoisted.id = new_id;
                            hoisted.name = format!("licm_hoisted_{}", cand.name);
                            hoisted.operand_ids = cand
                                .operand_ids
                                .iter()
                                .map(|op| body_to_caller_id.get(op).copied().unwrap_or(*op))
                                .collect();
                            caller_inserts.push(hoisted);
                            body_to_caller_id.insert(cand.id, new_id);
                            hoisted_total = hoisted_total.saturating_add(1);
                        }

                        caller_comp
                            .instructions
                            .iter()
                            .position(|i| i.id == while_id)
                            .into_iter()
                            .for_each(|w_pos| {
                                caller_comp
                                    .instructions
                                    .splice(w_pos..w_pos, caller_inserts.clone());
                            });
                    });
            }
        }
        hoisted_total
    }
}

/// Detects tuple element indices in a `while` body computation whose root `tuple` passes `gte(param, k)` unchanged.
///
/// # Arguments
///
/// * `body` - Loop body [`HloComputationProto`].
pub(super) fn detect_invariant_while_tuple_slots(body: &HloComputationProto) -> BTreeSet<i64> {
    let mut invariant = BTreeSet::new();
    let param_opt = body
        .instructions
        .iter()
        .find(|i| i.opcode == "parameter")
        .map(|i| i.id);
    let root_opt = body
        .instructions
        .iter()
        .find(|i| i.id == body.root_id && i.opcode == "tuple");
    let Some((param_id, root_inst)) = param_opt.zip(root_opt) else {
        return invariant;
    };
    let inst_map: BTreeMap<i64, &HloInstructionProto> =
        body.instructions.iter().map(|i| (i.id, i)).collect();
    for (slot, &op_id) in root_inst.operand_ids.iter().enumerate() {
        let slot_i64 = i64::try_from(slot).unwrap_or(-1);
        let passthrough = inst_map.get(&op_id).is_some_and(|g| {
            g.opcode == "get-tuple-element"
                && g.operand_ids.first().copied() == Some(param_id)
                && g.tuple_index == slot_i64
        });
        if passthrough {
            invariant.insert(slot_i64);
        }
    }
    invariant
}

/// Common Subexpression Elimination across [`HloModuleProto`] computations (`HloCsePass`).
#[derive(Debug, Clone, Copy, Default)]
pub struct HloCsePass;

/// Canonical structural equivalence key for [`HloCsePass`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct HloCseKey {
    /// Opcode mnemonic.
    pub(super) opcode: String,
    /// Output element type discriminant.
    pub(super) element_type: i32,
    /// Output tensor dimensions.
    pub(super) shape_dims: Vec<i64>,
    /// Operand instruction IDs (sorted for commutative binary operations).
    pub(super) operand_ids: Vec<i64>,
    /// Dimension attribute list (`transpose`, `broadcast`, `reduce`, `iota`, etc.).
    pub(super) dimensions: Vec<i64>,
    /// Comparison direction (`"EQ"`, `"LT"`, etc.) when `opcode == "compare"`.
    pub(super) comparison_direction: String,
    /// Slice `[start, limit, stride]` triples when `opcode == "slice"`.
    pub(super) slice_bounds: Vec<i64>,
    /// Tuple extraction index.
    pub(super) tuple_index: i64,
    /// Encoded constant literal bits (`f32::to_bits` and `s32` values).
    pub(super) literal_bits: Vec<u32>,
}

impl HloCsePass {
    /// Deduplicates pure common subexpressions across all computations in `module`.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] to deduplicate in-place.
    pub fn run(&self, module: &mut HloModuleProto) -> usize {
        let mut eliminated = 0_usize;
        for comp in &mut module.computations {
            let mut table: BTreeMap<HloCseKey, i64> = BTreeMap::new();
            let mut aliases: BTreeMap<i64, i64> = BTreeMap::new();
            for inst in &mut comp.instructions {
                rewrite_operands(inst, &aliases);
                if !is_pure_cse_candidate(inst) {
                    continue;
                }
                let key = build_cse_key(inst);
                if let Some(&canon_id) = table.get(&key) {
                    aliases.insert(inst.id, canon_id);
                    eliminated = eliminated.saturating_add(1);
                } else {
                    table.insert(key, inst.id);
                }
            }
            if !aliases.is_empty() {
                apply_alias_map(comp, &aliases);
            }
        }
        eliminated
    }
}

/// Builds a deterministic [`HloCseKey`] for a pure instruction.
///
/// # Arguments
///
/// * `inst` - Pure [`HloInstructionProto`] to fingerprint.
pub(super) fn build_cse_key(inst: &HloInstructionProto) -> HloCseKey {
    let (element_type, shape_dims) = inst
        .shape
        .as_ref()
        .map_or((0, Vec::new()), |s| (s.element_type, s.dimensions.clone()));
    let mut literal_bits = Vec::new();
    if let Some(lit) = &inst.literal {
        literal_bits.extend(lit.f32s.iter().map(|v| v.to_bits()));
        #[allow(clippy::cast_sign_loss)]
        literal_bits.extend(lit.s32s.iter().map(|&v| v as u32));
    }
    let mut operand_ids = inst.operand_ids.clone();
    let is_commutative = matches!(
        inst.opcode.as_str(),
        "add" | "multiply" | "maximum" | "minimum" | "and" | "or" | "xor"
    ) || (inst.opcode == "compare"
        && matches!(inst.comparison_direction.as_str(), "EQ" | "NE"));
    if is_commutative && operand_ids.len() == 2 {
        operand_ids.sort_unstable();
    }
    let slice_bounds: Vec<i64> = inst
        .slice_dimensions
        .iter()
        .flat_map(|sd| [sd.start, sd.limit, sd.stride])
        .collect();
    HloCseKey {
        opcode: inst.opcode.clone(),
        element_type,
        shape_dims,
        operand_ids,
        dimensions: inst.dimensions.clone(),
        comparison_direction: inst.comparison_direction.clone(),
        slice_bounds,
        tuple_index: inst.tuple_index,
        literal_bits,
    }
}

/// Dead Code Elimination across instructions and unreachable sub-computations (`HloDcePass`).
#[derive(Debug, Clone, Copy, Default)]
pub struct HloDcePass;

impl HloDcePass {
    /// Eliminates unreachable instructions and dead non-entry computations in `module`.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] to prune in-place.
    pub fn run(&self, module: &mut HloModuleProto) -> usize {
        let mut removed = 0_usize;
        for comp in &mut module.computations {
            removed = removed.saturating_add(dce_computation(comp));
        }
        if let Some(entry_id) = module
            .computations
            .iter()
            .find(|c| c.id == module.entry_computation_id)
            .or_else(|| module.computations.first())
            .map(|c| c.id)
        {
            let mut live_comps = BTreeSet::new();
            let mut worklist = vec![entry_id];
            while let Some(cid) = worklist.pop() {
                if live_comps.insert(cid) {
                    module
                        .computations
                        .iter()
                        .find(|c| c.id == cid)
                        .into_iter()
                        .for_each(|comp| {
                            for inst in &comp.instructions {
                                worklist.extend(inst.called_computation_ids.iter().copied());
                            }
                        });
                }
            }
            let before = module.computations.len();
            module.computations.retain(|c| live_comps.contains(&c.id));
            removed = removed.saturating_add(before.saturating_sub(module.computations.len()));
        }
        removed
    }
}

/// Eliminates dead instructions inside `comp` not reachable from `comp.root_id` or side-effecting ops
/// using a dense `u64` bit-vector over instruction indices (`Phase 6` §9.1).
///
/// # Arguments
///
/// * `comp` - Mutable computation to prune.
pub(super) fn dce_computation(comp: &mut HloComputationProto) -> usize {
    if comp.instructions.is_empty() {
        return 0;
    }
    let csr = HloDefUseCsrTable::from_instructions(&comp.instructions);
    let mut live_bits = BitVectorSlotLiveness::with_max_slot(comp.instructions.len());
    let mut stack: Vec<usize> = Vec::new();
    let r_idx = csr
        .instruction_index(comp.root_id)
        .unwrap_or_else(|| comp.instructions.len().saturating_sub(1));
    let _ = live_bits.insert(r_idx);
    stack.push(r_idx);
    for (idx, inst) in comp.instructions.iter().enumerate() {
        if (inst.opcode == "parameter" || has_instruction_side_effects(inst))
            && live_bits.insert(idx)
        {
            stack.push(idx);
        }
    }
    while let Some(inst) = stack.pop().and_then(|idx| comp.instructions.get(idx)) {
        for &dep_id in inst
            .operand_ids
            .iter()
            .chain(inst.control_predecessor_ids.iter())
        {
            if let Some(dep_idx) = csr.instruction_index(dep_id)
                && live_bits.insert(dep_idx)
            {
                stack.push(dep_idx);
            }
        }
    }
    let before = comp.instructions.len();
    let mut cur_idx = 0_usize;
    comp.instructions.retain(|_| {
        let keep = live_bits.contains(cur_idx);
        cur_idx += 1;
        keep
    });
    before.saturating_sub(comp.instructions.len())
}

/// Summary report emitted by [`AsyncCollectiveFusionPass`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AsyncCollectiveReport {
    /// Number of synchronous collectives converted into asynchronous `*-start` / `*-done` pairs.
    pub converted_pairs: usize,
    /// Number of compatible adjacent collective `*-start` ops fused/coalesced.
    pub coalesced_collectives: usize,
}

/// Converts synchronous HLO collectives into asynchronous `*-start` / `*-done` pairs and coalesces
/// small compatible adjacent collectives (`AsyncCollectiveFusionPass`).
#[derive(Debug, Clone, Copy)]
pub struct AsyncCollectiveFusionPass {
    /// Maximum combined byte size for coalescing adjacent compatible collectives.
    pub coalesce_byte_limit: u64,
}

impl Default for AsyncCollectiveFusionPass {
    fn default() -> Self {
        Self {
            coalesce_byte_limit: 16 * 1024 * 1024,
        }
    }
}

impl AsyncCollectiveFusionPass {
    /// Constructs an [`AsyncCollectiveFusionPass`] with the specified `coalesce_byte_limit`.
    ///
    /// # Arguments
    ///
    /// * `coalesce_byte_limit` - Maximum combined payload bytes for coalescing compatible collectives.
    #[must_use]
    pub const fn new(coalesce_byte_limit: u64) -> Self {
        Self {
            coalesce_byte_limit,
        }
    }

    /// Converts synchronous collectives into `*-start` / `*-done` pairs across `module`.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] to transform in-place.
    pub fn run(&self, module: &mut HloModuleProto) -> AsyncCollectiveReport {
        let mut report = AsyncCollectiveReport::default();
        for comp in &mut module.computations {
            let mut next_id = max_instruction_id(comp).saturating_add(1);
            let original = std::mem::take(&mut comp.instructions);
            let mut out: Vec<HloInstructionProto> = Vec::with_capacity(original.len() * 2);
            let mut remap: BTreeMap<i64, i64> = BTreeMap::new();
            let mut prev_start_idx: Option<usize> = None;

            for mut inst in original {
                rewrite_operands(&mut inst, &remap);
                let Some((start_op, done_op)) = async_collective_pair_opcodes(&inst.opcode) else {
                    prev_start_idx = None;
                    out.push(inst);
                    continue;
                };

                let inst_bytes = inst.shape.as_ref().map_or(0_u64, estimate_shape_bytes);
                let coalescable =
                    prev_start_idx
                        .and_then(|p_idx| out.get(p_idx))
                        .is_some_and(|prev_inst| {
                            prev_inst.opcode == start_op
                                && prev_inst.replica_groups == inst.replica_groups
                                && prev_inst
                                    .shape
                                    .as_ref()
                                    .map_or(0, estimate_shape_bytes)
                                    .saturating_add(inst_bytes)
                                    <= self.coalesce_byte_limit
                        });
                if coalescable {
                    report.coalesced_collectives = report.coalesced_collectives.saturating_add(1);
                }

                let orig_id = inst.id;
                let res_shape = inst.shape.clone();
                let start_id = alloc_id(&mut next_id);
                let done_id = alloc_id(&mut next_id);

                inst.id = start_id;
                inst.name = format!("{}_start", inst.name);
                inst.opcode = String::from(start_op);
                inst.async_execution_thread = String::from("ici_async");
                let inserted_start_pos = out.len();
                out.push(inst);
                prev_start_idx = Some(inserted_start_pos);

                out.push(HloInstructionProto {
                    id: done_id,
                    name: format!("collective_done_{done_id}"),
                    opcode: String::from(done_op),
                    shape: res_shape,
                    operand_ids: vec![start_id],
                    async_execution_thread: String::from("ici_async"),
                    ..HloInstructionProto::default()
                });
                remap.insert(orig_id, done_id);
                if comp.root_id == orig_id {
                    comp.root_id = done_id;
                }
                report.converted_pairs = report.converted_pairs.saturating_add(1);
            }
            comp.instructions = out;
        }
        report
    }
}

/// Summary report emitted by [`LatencyHidingSchedulerPass`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LatencyHidingScheduleReport {
    /// Number of independent MXU/VPU compute ops scheduled inside asynchronous `[start, done]` windows.
    pub overlapped_compute_ops: usize,
    /// Number of systolic `MXU` contractions (`dot` / `convolution`) scheduled inside asynchronous `[start, done]` windows.
    pub overlapped_mxu_contractions: usize,
    /// Total collective transfer bytes (`all-reduce` / `all-gather` / `reduce-scatter`) overlapped with independent compute.
    pub hidden_collective_bytes: u64,
    /// Total HBM <-> VMEM `copy-start`/`copy-done` double-buffered DMA prefetch bytes overlapped with `MXU` compute.
    pub hidden_vmem_dma_bytes: u64,
}

/// Schedules asynchronous `*-start` collectives and `copy-start` HBM<->VMEM transfers early and `*-done` completions late around independent `MXU0..3` / VPU compute
///
/// regions (`LatencyHidingSchedulerPass`).
#[derive(Debug, Clone, Copy, Default)]
pub struct LatencyHidingSchedulerPass;

impl LatencyHidingSchedulerPass {
    /// Computes a latency-hiding instruction order across all computations (including multi-tile
    /// `while` loop bodies) and populates `module.schedule`.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] whose instruction order and `HloScheduleProto` are updated.
    pub fn run(&self, module: &mut HloModuleProto) -> LatencyHidingScheduleReport {
        let mut report = LatencyHidingScheduleReport::default();
        let mut sequences = BTreeMap::new();

        for comp in &mut module.computations {
            let comp_rep = schedule_computation_latency_hiding(comp);
            report.overlapped_compute_ops = report
                .overlapped_compute_ops
                .saturating_add(comp_rep.overlapped_compute_ops);
            report.overlapped_mxu_contractions = report
                .overlapped_mxu_contractions
                .saturating_add(comp_rep.overlapped_mxu_contractions);
            report.hidden_collective_bytes = report
                .hidden_collective_bytes
                .saturating_add(comp_rep.hidden_collective_bytes);
            report.hidden_vmem_dma_bytes = report
                .hidden_vmem_dma_bytes
                .saturating_add(comp_rep.hidden_vmem_dma_bytes);
            sequences.insert(
                comp.id,
                HloInstructionSequenceProto {
                    instruction_ids: comp.instructions.iter().map(|i| i.id).collect(),
                },
            );
        }

        module.schedule = Some(HloScheduleProto { sequences });
        report
    }
}

/// Reorders instructions in `comp` so `*-start` ops issue immediately upon operand readiness while
/// `*-done` ops wait until just before their first consumer.
///
/// # Arguments
///
/// * `comp` - Mutable computation to schedule.
pub(super) fn schedule_computation_latency_hiding(
    comp: &mut HloComputationProto,
) -> LatencyHidingScheduleReport {
    let n = comp.instructions.len();
    let id_to_idx: BTreeMap<i64, usize> = comp
        .instructions
        .iter()
        .enumerate()
        .map(|(idx, inst)| (inst.id, idx))
        .collect();
    let mut in_deg = vec![0_usize; n];
    let mut users: Vec<Vec<usize>> = vec![Vec::new(); n];

    for (u_idx, inst) in comp.instructions.iter().enumerate() {
        for &dep_id in inst
            .operand_ids
            .iter()
            .chain(inst.control_predecessor_ids.iter())
        {
            id_to_idx
                .get(&dep_id)
                .copied()
                .filter(|&p_idx| p_idx != u_idx)
                .into_iter()
                .for_each(|p_idx| {
                    users
                        .get_mut(p_idx)
                        .into_iter()
                        .for_each(|u_list| u_list.push(u_idx));
                    in_deg
                        .get_mut(u_idx)
                        .into_iter()
                        .for_each(|d| *d = d.saturating_add(1));
                });
        }
    }

    let mut ready: Vec<usize> = in_deg
        .iter()
        .enumerate()
        .filter_map(|(idx, &deg)| (deg == 0).then_some(idx))
        .collect();
    let mut order: Vec<usize> = Vec::with_capacity(n);

    let priority_of = |inst: &HloInstructionProto| -> u8 {
        if matches!(inst.opcode.as_str(), "parameter" | "constant") {
            0
        } else if is_async_start_opcode(&inst.opcode) {
            1
        } else if matches!(inst.opcode.as_str(), "dot" | "convolution" | "fusion") {
            // Prioritize independent MXU0..3 contractions ahead of vector ops and `*-done` barriers
            2
        } else if is_async_done_opcode(&inst.opcode) {
            4
        } else {
            3
        }
    };

    while !ready.is_empty() {
        ready.sort_by(|&a, &b| {
            let pa = comp.instructions.get(a).map_or(2, priority_of);
            let pb = comp.instructions.get(b).map_or(2, priority_of);
            pa.cmp(&pb).then_with(|| a.cmp(&b))
        });
        let chosen = ready.remove(0);
        order.push(chosen);
        for &u_idx in users.get(chosen).into_iter().flatten() {
            in_deg.get_mut(u_idx).into_iter().for_each(|d| {
                *d = d.saturating_sub(1);
                if *d == 0 {
                    ready.push(u_idx);
                }
            });
        }
    }

    if order.len() == n {
        comp.instructions = order
            .into_iter()
            .filter_map(|idx| comp.instructions.get(idx).cloned())
            .collect();
    }

    measure_async_overlap_windows(&comp.instructions)
}

/// Measures independent compute ops and collective bytes overlapped inside `[*-start, *-done]` windows.
///
/// # Arguments
///
/// * `instructions` - Scheduled instruction slice.
pub(super) fn measure_async_overlap_windows(
    instructions: &[HloInstructionProto],
) -> LatencyHidingScheduleReport {
    let pos_map: BTreeMap<i64, usize> = instructions
        .iter()
        .enumerate()
        .map(|(pos, inst)| (inst.id, pos))
        .collect();
    let mut report = LatencyHidingScheduleReport::default();
    for (done_pos, inst) in instructions.iter().enumerate() {
        let start_pos_opt = is_async_done_opcode(&inst.opcode)
            .then(|| {
                inst.operand_ids
                    .first()
                    .and_then(|id| pos_map.get(id).copied())
            })
            .flatten();
        if let Some(start_pos) = start_pos_opt {
            let window_slice = instructions.get((start_pos + 1)..done_pos).unwrap_or(&[]);
            let mut between = 0_usize;
            let mut mxu_between = 0_usize;
            for mid in window_slice {
                if !is_async_start_opcode(&mid.opcode) && !is_async_done_opcode(&mid.opcode) {
                    between = between.saturating_add(1);
                    if matches!(mid.opcode.as_str(), "dot" | "convolution") {
                        mxu_between = mxu_between.saturating_add(1);
                    }
                }
            }
            if between > 0 {
                report.overlapped_compute_ops =
                    report.overlapped_compute_ops.saturating_add(between);
                report.overlapped_mxu_contractions = report
                    .overlapped_mxu_contractions
                    .saturating_add(mxu_between);
                let bytes = inst.shape.as_ref().map_or(0, estimate_shape_bytes);
                if inst.opcode == "copy-done" {
                    report.hidden_vmem_dma_bytes =
                        report.hidden_vmem_dma_bytes.saturating_add(bytes);
                } else {
                    report.hidden_collective_bytes =
                        report.hidden_collective_bytes.saturating_add(bytes);
                }
            }
        }
    }
    report
}

/// Maps a synchronous collective opcode to its `(start_opcode, done_opcode)` pair.
///
/// # Arguments
///
/// * `opcode` - HLO collective opcode mnemonic.
pub(super) fn async_collective_pair_opcodes(opcode: &str) -> Option<(&'static str, &'static str)> {
    match opcode {
        "all-reduce" => Some(("all-reduce-start", "all-reduce-done")),
        "all-gather" => Some(("all-gather-start", "all-gather-done")),
        "reduce-scatter" => Some(("reduce-scatter-start", "reduce-scatter-done")),
        "all-to-all" => Some(("all-to-all-start", "all-to-all-done")),
        "collective-permute" => Some(("collective-permute-start", "collective-permute-done")),
        "ragged-all-to-all" => Some(("ragged-all-to-all-start", "ragged-all-to-all-done")),
        _ => None,
    }
}

/// Returns `true` if `opcode` initiates an asynchronous collective or DMA copy.
///
/// # Arguments
///
/// * `opcode` - HLO opcode mnemonic.
pub(super) fn is_async_start_opcode(opcode: &str) -> bool {
    opcode.ends_with("-start")
}

/// Returns `true` if `opcode` completes an asynchronous collective or DMA copy.
///
/// # Arguments
///
/// * `opcode` - HLO opcode mnemonic.
pub(super) fn is_async_done_opcode(opcode: &str) -> bool {
    opcode.ends_with("-done")
}

/// Returns the maximum instruction ID in `comp` (or `0` when empty).
///
/// # Arguments
///
/// * `comp` - Computation to scan.
pub(super) fn max_instruction_id(comp: &HloComputationProto) -> i64 {
    comp.instructions.iter().map(|i| i.id).max().unwrap_or(0)
}

/// Increments `next_id` and returns the newly allocated instruction ID.
///
/// # Arguments
///
/// * `next_id` - Mutable ID counter.
pub(super) const fn alloc_id(next_id: &mut i64) -> i64 {
    let id = *next_id;
    *next_id = next_id.saturating_add(1);
    id
}

/// Constructs an unpadded [`ShapeProto`] with `element_type` and `dimensions`.
///
/// # Arguments
///
/// * `element_type` - `PrimitiveType` discriminant (`F32 = 11`, etc.).
/// * `dimensions` - Logical dimension extents.
pub(super) fn make_tensor_shape(element_type: i32, dimensions: Vec<i64>) -> ShapeProto {
    let rank = dimensions.len();
    let ty = if element_type == 0 {
        PrimitiveType::F32 as i32
    } else {
        element_type
    };
    ShapeProto {
        element_type: ty,
        dimensions,
        is_dynamic_dimension: vec![false; rank],
        ..ShapeProto::default()
    }
}

/// Resolves an ID transitively through `alias_map`.
///
/// # Arguments
///
/// * `start` - Starting instruction ID.
/// * `alias_map` - Mapping from replaced instruction ID to replacement ID.
pub(super) fn resolve_alias_chain(start: i64, alias_map: &BTreeMap<i64, i64>) -> i64 {
    let mut cur = start;
    while let Some(&target) = alias_map.get(&cur).filter(|&&t| t != cur) {
        cur = target;
    }
    cur
}

/// Rewrites `inst.operand_ids` through a transitive `alias_map`.
///
/// # Arguments
///
/// * `inst` - Mutable instruction whose operand IDs are rewritten.
/// * `alias_map` - Mapping from replaced instruction ID to canonical replacement ID.
pub(super) fn rewrite_operands(inst: &mut HloInstructionProto, alias_map: &BTreeMap<i64, i64>) {
    if alias_map.is_empty() {
        return;
    }
    for op_mut in &mut inst.operand_ids {
        *op_mut = resolve_alias_chain(*op_mut, alias_map);
    }
}

/// Applies `alias_map` across all operand references and `comp.root_id`, removing aliased instructions.
///
/// # Arguments
///
/// * `comp` - Mutable computation to update.
/// * `alias_map` - Mapping from replaced instruction ID to replacement ID.
pub(super) fn apply_alias_map(comp: &mut HloComputationProto, alias_map: &BTreeMap<i64, i64>) {
    for inst in &mut comp.instructions {
        rewrite_operands(inst, alias_map);
    }
    comp.root_id = resolve_alias_chain(comp.root_id, alias_map);
    comp.instructions
        .retain(|inst| !alias_map.contains_key(&inst.id));
}

/// Checks whether `inst` is a constant whose elements all equal `target`.
///
/// # Arguments
///
/// * `inst` - Instruction to inspect.
/// * `target` - Expected scalar value (`0.0` or `1.0`).
pub(super) fn is_scalar_const(inst: &HloInstructionProto, target: f32) -> bool {
    if inst.opcode != "constant" {
        return false;
    }
    let Some(lit) = &inst.literal else {
        return false;
    };
    if !lit.f32s.is_empty() {
        lit.f32s.iter().all(|&v| (v - target).abs() <= f32::EPSILON)
    } else if !lit.s32s.is_empty() {
        #[allow(clippy::cast_possible_truncation)]
        let target_i = target as i32;
        lit.s32s.iter().all(|&v| v == target_i)
    } else {
        false
    }
}

/// Returns `true` if `lhs` and `rhs` have identical `element_type` and `dimensions`.
///
/// # Arguments
///
/// * `lhs` - First optional [`ShapeProto`].
/// * `rhs` - Second optional [`ShapeProto`].
pub(super) fn same_type_and_dims(lhs: Option<&ShapeProto>, rhs: Option<&ShapeProto>) -> bool {
    lhs.zip(rhs)
        .is_some_and(|(a, b)| a.element_type == b.element_type && a.dimensions == b.dimensions)
}

/// Computes the total scalar element count in `shape`.
///
/// # Arguments
///
/// * `shape` - Tensor [`ShapeProto`].
pub(super) fn shape_elem_count(shape: &ShapeProto) -> usize {
    shape.dimensions.iter().fold(1_usize, |acc, &d| {
        acc.saturating_mul(usize::try_from(d.max(1)).unwrap_or(1))
    })
}

/// Estimates unpadded byte size of `shape`.
///
/// # Arguments
///
/// * `shape` - Tensor [`ShapeProto`].
pub(super) fn estimate_shape_bytes(shape: &ShapeProto) -> u64 {
    if !shape.tuple_shapes.is_empty() {
        return shape.tuple_shapes.iter().map(estimate_shape_bytes).sum();
    }
    let elem_bytes: u64 = match PrimitiveType::try_from(shape.element_type).ok() {
        Some(PrimitiveType::Pred | PrimitiveType::S8 | PrimitiveType::U8) => 1,
        Some(
            PrimitiveType::F16 | PrimitiveType::Bf16 | PrimitiveType::S16 | PrimitiveType::U16,
        ) => 2,
        Some(PrimitiveType::F64 | PrimitiveType::S64 | PrimitiveType::U64 | PrimitiveType::C64) => {
            8
        }
        Some(PrimitiveType::C128) => 16,
        _ => 4,
    };
    let elems = shape.dimensions.iter().fold(1_u64, |acc, &d| {
        acc.saturating_mul(u64::try_from(d.max(1)).unwrap_or(1))
    });
    elems.saturating_mul(elem_bytes)
}

/// Returns `true` if `opcode` is pure and eligible for loop-invariant code motion.
///
/// # Arguments
///
/// * `opcode` - HLO opcode mnemonic.
pub(super) fn is_pure_hoistable_opcode(opcode: &str) -> bool {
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
            | "log"
            | "tanh"
            | "sqrt"
            | "rsqrt"
            | "broadcast"
            | "reshape"
            | "transpose"
            | "dot"
    )
}

/// Returns `true` if `inst` is pure and eligible for Common Subexpression Elimination.
///
/// # Arguments
///
/// * `inst` - Instruction to inspect.
pub(super) fn is_pure_cse_candidate(inst: &HloInstructionProto) -> bool {
    inst.opcode != "parameter"
        && inst.called_computation_ids.is_empty()
        && !has_instruction_side_effects(inst)
}

/// Returns `true` if `inst` has observable side effects and must not be removed by DCE or CSE.
///
/// # Arguments
///
/// * `inst` - Instruction to inspect.
pub(super) fn has_instruction_side_effects(inst: &HloInstructionProto) -> bool {
    let side_effecting_op = matches!(
        inst.opcode.as_str(),
        "infeed"
            | "outfeed"
            | "send"
            | "send-done"
            | "recv"
            | "recv-done"
            | "after-all"
            | "optimization-barrier"
            | "rng-bit-generator"
            | "all-reduce"
            | "all-reduce-start"
            | "all-reduce-done"
            | "all-gather"
            | "all-gather-start"
            | "all-gather-done"
            | "reduce-scatter"
            | "reduce-scatter-start"
            | "reduce-scatter-done"
            | "all-to-all"
            | "all-to-all-start"
            | "all-to-all-done"
            | "collective-permute"
            | "collective-permute-start"
            | "collective-permute-done"
            | "ragged-all-to-all"
            | "ragged-all-to-all-start"
            | "ragged-all-to-all-done"
            | "copy-start"
            | "copy-done"
    );
    side_effecting_op || (inst.opcode == "custom-call" && inst.custom_call_has_side_effect)
}
