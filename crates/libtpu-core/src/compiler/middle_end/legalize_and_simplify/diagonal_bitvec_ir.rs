//! `SlicedDiagonalDotPass`, `BitVectorSlotLiveness`, dead-bundle DCE, and `IrFunction`.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Summary report produced by [`SlicedDiagonalDotPass`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SlicedDiagonalDotReport {
    /// Number of `slice(diagonal(dot(A, B)))` contractions folded into `O(D * K)` custom-calls.
    pub folded_contractions: usize,
}

/// Middle-end `HloModuleProto` pass folding `slice(gather_diagonal(dot(A, B)))` when the full
/// `[M, N]` contraction output has no other consumers (`SlicedDiagonalDotPass`).
///
/// Active by default and disableable via `--xla_tpu_disable_dead_output_elision=true` for raw
/// full-matrix FLOP/s benchmarks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlicedDiagonalDotPass {
    /// Whether dead contraction output elision is enabled.
    pub enabled: bool,
}

impl Default for SlicedDiagonalDotPass {
    fn default() -> Self {
        Self { enabled: true }
    }
}

impl SlicedDiagonalDotPass {
    /// Constructs a [`SlicedDiagonalDotPass`] honoring [`crate::config::resolved_global_init_config`].
    #[must_use]
    pub fn from_init_config() -> Self {
        Self {
            enabled: !crate::config::resolved_global_init_config().disable_dead_output_elision(),
        }
    }

    /// Runs `slice(diagonal(dot(A, B)))` folding across all computations in `module`.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] to optimize in-place.
    pub fn run(&self, module: &mut HloModuleProto) -> SlicedDiagonalDotReport {
        if !self.enabled {
            return SlicedDiagonalDotReport::default();
        }
        let mut report = SlicedDiagonalDotReport::default();
        for comp in &mut module.computations {
            report.folded_contractions = report
                .folded_contractions
                .saturating_add(fold_sliced_diagonal_dots_in_hlo_comp(comp));
        }
        report
    }
}

/// Folds single-consumer `dot -> gather(diagonal) [-> slice]` chains in `comp` into targeted
/// `tpu.sliced_diagonal_dot` custom-call instructions.
///
/// # Arguments
///
/// * `comp` - Mutable [`HloComputationProto`] to rewrite.
pub(super) fn fold_sliced_diagonal_dots_in_hlo_comp(comp: &mut HloComputationProto) -> usize {
    let mut use_counts: BTreeMap<i64, usize> = BTreeMap::new();
    for inst in &comp.instructions {
        for &op_id in &inst.operand_ids {
            let entry = use_counts.entry(op_id).or_insert(0);
            *entry = (*entry).saturating_add(1);
        }
    }
    if comp.root_id != 0 {
        let root_entry = use_counts.entry(comp.root_id).or_insert(0);
        *root_entry = (*root_entry).saturating_add(1);
    }

    let inst_map: BTreeMap<i64, HloInstructionProto> = comp
        .instructions
        .iter()
        .map(|i| (i.id, i.clone()))
        .collect();
    let mut folded = 0_usize;
    let mut dead_ids: BTreeSet<i64> = BTreeSet::new();

    for inst in &mut comp.instructions {
        // Match `slice(gather(dot(a, b), diag_idx))` where both `gather` and `dot` have single use
        if inst.opcode == "slice"
            && inst.slice_dimensions.len() == 1
            && let [gather_id] = *inst.operand_ids.as_slice()
            && use_counts.get(&gather_id) == Some(&1)
            && let Some(gather_inst) = inst_map.get(&gather_id)
            && (gather_inst.opcode == "gather"
                || (gather_inst.opcode == "custom-call"
                    && gather_inst.custom_call_target == "DiagonalExtract"))
            && let Some(&dot_id) = gather_inst.operand_ids.first()
            && use_counts.get(&dot_id) == Some(&1)
            && let Some(dot_inst) = inst_map.get(&dot_id)
            && dot_inst.opcode == "dot"
            && dot_inst.operand_ids.len() == 2
        {
            let sl = inst.slice_dimensions.first();
            let start = sl.map_or(0, |d| d.start.max(0));
            let limit = sl.map_or(0, |d| d.limit.max(start));
            let stride = sl.map_or(1, |d| d.stride.max(1));
            inst.opcode = String::from("custom-call");
            inst.custom_call_target = String::from("tpu.sliced_diagonal_dot");
            inst.backend_config =
                format!("start={start};limit={limit};stride={stride}").into_bytes();
            inst.operand_ids.clone_from(&dot_inst.operand_ids);
            inst.slice_dimensions.clear();
            dead_ids.insert(gather_id);
            dead_ids.insert(dot_id);
            folded = folded.saturating_add(1);
        }
    }

    if !dead_ids.is_empty() {
        comp.instructions.retain(|i| !dead_ids.contains(&i.id));
    }
    folded
}

/// Dense L1-resident `u64`-word bit-vector tracking live SSA register or instruction indices
/// (`Phase 6` §9.1, `BitVectorSlotLiveness`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BitVectorSlotLiveness {
    /// Packed 64-bit liveness words (`bit (slot & 63)` of `words[slot >> 6]`).
    pub(super) words: Vec<u64>,
}

impl BitVectorSlotLiveness {
    /// Allocates a zeroed [`BitVectorSlotLiveness`] sized for slots `0..=max_slot`.
    ///
    /// # Arguments
    ///
    /// * `max_slot` - Highest expected slot index.
    #[must_use]
    pub fn with_max_slot(max_slot: usize) -> Self {
        let word_len = (max_slot >> 6).saturating_add(1);
        Self {
            words: vec![0_u64; word_len],
        }
    }

    /// Marks `slot` live and returns `true` if `slot` was newly marked (`false` if already live).
    ///
    /// # Arguments
    ///
    /// * `slot` - Slot index to mark live.
    #[inline]
    pub fn insert(&mut self, slot: usize) -> bool {
        let w_idx = slot >> 6;
        if w_idx >= self.words.len() {
            self.words.resize(w_idx.saturating_add(1), 0_u64);
        }
        let mask = 1_u64 << (slot & 63);
        self.words.get_mut(w_idx).is_some_and(|word| {
            let was_unset = (*word & mask) == 0;
            *word |= mask;
            was_unset
        })
    }

    /// Returns `true` when `slot` is marked live.
    ///
    /// # Arguments
    ///
    /// * `slot` - Slot index to test.
    #[inline]
    #[must_use]
    pub fn contains(&self, slot: usize) -> bool {
        let w_idx = slot >> 6;
        let mask = 1_u64 << (slot & 63);
        self.words.get(w_idx).is_some_and(|&w| (w & mask) != 0)
    }
}

/// Recursively marks every operand and structured control-flow read slot of `bundle` in `live`.
///
/// # Arguments
///
/// * `bundle` - [`crate::compiler::opcode::TpuInstructionBundle`] to inspect.
/// * `live` - Destination [`BitVectorSlotLiveness`] bitset.
pub(super) fn mark_bundle_reads_bitvec(
    bundle: &TpuInstructionBundle,
    live: &mut BitVectorSlotLiveness,
) {
    for &op_s in &bundle.operand_slots {
        let _ = live.insert(op_s);
    }
    if let Some(cs) = bundle.attrs.while_cond_slot {
        let _ = live.insert(cs);
    }
    for &bs in &bundle.attrs.while_body_slots {
        let _ = live.insert(bs);
    }
    for br in &bundle.attrs.branch_output_slots {
        for &s in br {
            let _ = live.insert(s);
        }
    }
    for sub in &bundle.attrs.sub_computations {
        for sb in sub {
            mark_bundle_reads_bitvec(sb, live);
        }
    }
}

/// Eliminates dead instruction bundles in a single reverse-order [`BitVectorSlotLiveness`] sweep (`O(N)` without `HashSet` or `BTreeSet` node allocations) and refreshes
///
/// `pc_offset` (`Phase 6` §9.1).
///
/// # Arguments
///
/// * `bundles` - Mutable [`crate::compiler::opcode::TpuInstructionBundle`] stream.
/// * `output_slots` - Live-out program result slots.
/// * `drop_unreferenced_while` - When `true` (post-PRNG fusion), allows dead pure `While` loops to be pruned.
pub fn eliminate_dead_bundles_bitvec(
    bundles: &mut Vec<TpuInstructionBundle>,
    output_slots: &[usize],
    drop_unreferenced_while: bool,
) -> usize {
    if output_slots.is_empty() || bundles.is_empty() {
        return 0;
    }
    let max_out = output_slots.iter().copied().max().unwrap_or(0);
    let max_b = bundles
        .iter()
        .map(|b| {
            b.output_slot
                .saturating_add(b.attrs.extra_output_shapes.len())
        })
        .max()
        .unwrap_or(0);
    let mut live_slots = BitVectorSlotLiveness::with_max_slot(max_out.max(max_b));
    for &out_s in output_slots {
        let _ = live_slots.insert(out_s);
    }
    let mut keep_bundles = BitVectorSlotLiveness::with_max_slot(bundles.len());
    for (idx, b) in bundles.iter().enumerate().rev() {
        let keep_se = b.opcode.has_side_effects()
            && (!drop_unreferenced_while || b.opcode != TpuOpCode::While);
        let out_live = (0..=b.attrs.extra_output_shapes.len())
            .any(|off| live_slots.contains(b.output_slot + off))
            || (drop_unreferenced_while
                && b.attrs
                    .while_state_slots
                    .iter()
                    .any(|&s| live_slots.contains(s)));
        if keep_se || out_live {
            let _ = keep_bundles.insert(idx);
            let _ = live_slots.insert(b.output_slot);
            for &s in b
                .attrs
                .while_state_slots
                .iter()
                .chain(b.attrs.conditional_result_slots.iter())
            {
                let _ = live_slots.insert(s);
            }
            mark_bundle_reads_bitvec(b, &mut live_slots);
        }
    }
    let before = bundles.len();
    let mut cur_idx = 0_usize;
    bundles.retain(|_| {
        let keep = keep_bundles.contains(cur_idx);
        cur_idx += 1;
        keep
    });
    for (idx, b) in bundles.iter_mut().enumerate() {
        b.pc_offset = u32::try_from(idx).unwrap_or(0);
    }
    before.saturating_sub(bundles.len())
}

/// Copy-on-write pre-lowered helper `@func` template (`Arc<IrFunction>`) eliminating repeated AST deep-cloning and attribute re-parsing across multi-call autodiff and PRNG
///
/// modules (`Phase 6` §9.1).
#[derive(Debug, Clone)]
pub struct IrFunction {
    /// Helper function symbol name (`@callee`).
    pub name: String,
    /// Number of entry parameter slots (`0..num_params`).
    pub num_params: usize,
    /// Shapes allocated for local slots (`num_params..num_params + local_slot_shapes.len()`).
    pub local_slot_shapes: Vec<Shape>,
    /// Pre-lowered body instruction bundles using canonical `0..` local slot numbering.
    pub bundles: Vec<TpuInstructionBundle>,
    /// Canonical return slots (`0..`) yielded by this function.
    pub return_slots: Vec<usize>,
    /// Primary hardware opcode observed inside the helper body.
    pub primary_op: TpuOpCode,
}

/// Remaps a single canonical [`IrFunction`] slot index into the caller's register file.
///
/// # Arguments
///
/// * `slot` - Canonical [`IrFunction`] slot (`0..num_params` for args, `>= num_params` for locals).
/// * `num_params` - Number of formal parameters in the [`IrFunction`].
/// * `caller_args` - Caller register slots bound to `0..num_params`.
/// * `base_local_slot` - Starting caller register slot allocated for this call's locals.
#[inline]
pub(super) fn remap_ir_fn_slot(
    slot: usize,
    num_params: usize,
    caller_args: &[usize],
    base_local_slot: usize,
) -> usize {
    if slot < num_params {
        caller_args.get(slot).copied().unwrap_or(0)
    } else {
        base_local_slot.saturating_add(slot - num_params)
    }
}

/// Recursively remaps all slot references inside `bundle` from canonical [`IrFunction`] numbering
/// into caller register slots.
///
/// # Arguments
///
/// * `bundle` - Mutable cloned [`crate::compiler::opcode::TpuInstructionBundle`].
/// * `num_params` - Formal parameter count of the [`IrFunction`].
/// * `caller_args` - Bound caller argument slots.
/// * `base_local_slot` - Starting caller slot for local definitions.
pub(super) fn remap_ir_fn_bundle_in_place(
    bundle: &mut TpuInstructionBundle,
    num_params: usize,
    caller_args: &[usize],
    base_local_slot: usize,
) {
    for op_s in &mut bundle.operand_slots {
        *op_s = remap_ir_fn_slot(*op_s, num_params, caller_args, base_local_slot);
    }
    bundle.output_slot =
        remap_ir_fn_slot(bundle.output_slot, num_params, caller_args, base_local_slot);
    for st_s in &mut bundle.attrs.while_state_slots {
        *st_s = remap_ir_fn_slot(*st_s, num_params, caller_args, base_local_slot);
    }
    if let Some(ref mut cs) = bundle.attrs.while_cond_slot {
        *cs = remap_ir_fn_slot(*cs, num_params, caller_args, base_local_slot);
    }
    for bs in &mut bundle.attrs.while_body_slots {
        *bs = remap_ir_fn_slot(*bs, num_params, caller_args, base_local_slot);
    }
    for br in &mut bundle.attrs.branch_output_slots {
        for s in br {
            *s = remap_ir_fn_slot(*s, num_params, caller_args, base_local_slot);
        }
    }
    for rs in &mut bundle.attrs.conditional_result_slots {
        *rs = remap_ir_fn_slot(*rs, num_params, caller_args, base_local_slot);
    }
    if let Some(ref mut dual) = bundle.attrs.dual_gemm_backward {
        dual.dw_output_slot = remap_ir_fn_slot(
            dual.dw_output_slot,
            num_params,
            caller_args,
            base_local_slot,
        );
    }
    for sub in &mut bundle.attrs.sub_computations {
        for sb in sub {
            remap_ir_fn_bundle_in_place(sb, num_params, caller_args, base_local_slot);
        }
    }
}

impl IrFunction {
    /// Instantiates this copy-on-write [`std::sync::Arc<IrFunction>`] template at a call site using
    /// `O(K)` integer slot-offset remapping without AST re-walking or string hashing.
    ///
    /// # Arguments
    ///
    /// * `shared` - Shared [`std::sync::Arc<IrFunction>`] body (`Arc::make_mut` used if uniquely owned).
    /// * `caller_arg_slots` - Caller register slots bound to the callee's formal parameters.
    /// * `slot_shapes` - Caller register shape table extended with the callee's local shapes.
    /// * `next_slot` - Caller slot allocator advanced by `self.local_slot_shapes.len()`.
    /// * `dst_bundles` - Destination instruction bundle stream receiving the remapped callee ops.
    pub fn instantiate_cow(
        mut shared: std::sync::Arc<Self>,
        caller_arg_slots: &[usize],
        slot_shapes: &mut Vec<Shape>,
        next_slot: &mut usize,
        dst_bundles: &mut Vec<TpuInstructionBundle>,
    ) -> Vec<usize> {
        let base_local = *next_slot;
        *next_slot = (*next_slot).saturating_add(shared.local_slot_shapes.len());
        slot_shapes.extend(shared.local_slot_shapes.iter().cloned());
        let num_params = shared.num_params;
        let ret_slots: Vec<usize> = shared
            .return_slots
            .iter()
            .map(|&s| remap_ir_fn_slot(s, num_params, caller_arg_slots, base_local))
            .collect();
        let body = std::sync::Arc::make_mut(&mut shared);
        dst_bundles.reserve(body.bundles.len());
        for mut b in body.bundles.drain(..) {
            remap_ir_fn_bundle_in_place(&mut b, num_params, caller_arg_slots, base_local);
            b.pc_offset = u32::try_from(dst_bundles.len()).unwrap_or(0);
            dst_bundles.push(b);
        }
        ret_slots
    }
}
