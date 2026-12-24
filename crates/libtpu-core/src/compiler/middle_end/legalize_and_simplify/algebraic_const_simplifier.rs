//! `AlgebraicSimplifierPass`, `ConstantFoldingPass`, and broadcast/reshape/transpose/tuple passes.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Algebraic identity, strength-reduction, and inverse-cancellation pass (`AlgebraicSimplifierPass`)
/// parameterized by `xla.AlgebraicSimplifierOptions`.
#[derive(Debug, Clone, Default)]
pub struct AlgebraicSimplifierPass {
    /// Upstream `xla.AlgebraicSimplifierOptions` flag struct.
    pub options: AlgebraicSimplifierOptionsProto,
}

impl AlgebraicSimplifierPass {
    /// Constructs a new [`AlgebraicSimplifierPass`] with the given options.
    ///
    /// # Arguments
    ///
    /// * `options` - Protobuf options controlling rewrite rules.
    #[must_use]
    pub const fn new(options: AlgebraicSimplifierOptionsProto) -> Self {
        Self { options }
    }

    /// Simplifies algebraic identities across all computations in `module`, returning rewrite count.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] to simplify in-place.
    pub fn run(&self, module: &mut HloModuleProto) -> usize {
        let mut total_rewrites = 0_usize;
        let max_iters = if self.options.run_to_fixed_point.unwrap_or(true) {
            6
        } else {
            1
        };
        for comp in &mut module.computations {
            for _ in 0..max_iters {
                let step = self.simplify_computation_once(comp);
                total_rewrites = total_rewrites.saturating_add(step);
                if step == 0 {
                    break;
                }
            }
        }
        total_rewrites
    }

    /// Performs a single algebraic simplification sweep over `comp`.
    ///
    /// # Arguments
    ///
    /// * `comp` - Mutable computation to rewrite.
    #[allow(clippy::too_many_lines)]
    pub(super) fn simplify_computation_once(&self, comp: &mut HloComputationProto) -> usize {
        let mut rewrites = 0_usize;
        let inst_snapshot: BTreeMap<i64, HloInstructionProto> = comp
            .instructions
            .iter()
            .map(|i| (i.id, i.clone()))
            .collect();
        let mut alias_map: BTreeMap<i64, i64> = BTreeMap::new();

        for inst in &mut comp.instructions {
            rewrite_operands(inst, &alias_map);
            let op0 = inst.operand_ids.first().copied();
            let op1 = inst.operand_ids.get(1).copied();
            let p0 = op0.and_then(|id| inst_snapshot.get(&id));
            let p1 = op1.and_then(|id| inst_snapshot.get(&id));

            let replacement_target: Option<i64> = match inst.opcode.as_str() {
                "add" => {
                    if p1.is_some_and(|p| is_scalar_const(p, 0.0)) {
                        op0
                    } else if p0.is_some_and(|p| is_scalar_const(p, 0.0)) {
                        op1
                    } else {
                        None
                    }
                }
                "subtract" => p1.filter(|p| is_scalar_const(p, 0.0)).and(op0),
                "multiply" => {
                    if p1.is_some_and(|p| is_scalar_const(p, 1.0))
                        || p0.is_some_and(|p| is_scalar_const(p, 0.0))
                    {
                        op0
                    } else if p0.is_some_and(|p| is_scalar_const(p, 1.0))
                        || p1.is_some_and(|p| is_scalar_const(p, 0.0))
                    {
                        op1
                    } else {
                        None
                    }
                }
                "divide" => p1.filter(|p| is_scalar_const(p, 1.0)).and(op0),
                "negate" => p0
                    .filter(|p| p.opcode == "negate")
                    .and_then(|p| p.operand_ids.first().copied()),
                "exponential" => p0
                    .filter(|p| p.opcode == "log")
                    .and_then(|p| p.operand_ids.first().copied()),
                "log" => p0
                    .filter(|p| p.opcode == "exponential")
                    .and_then(|p| p.operand_ids.first().copied()),
                "reshape" | "convert" | "bitcast-convert" | "slice" => p0
                    .filter(|p| same_type_and_dims(p.shape.as_ref(), inst.shape.as_ref()))
                    .and(op0),
                _ => None,
            };

            if let Some(rep_id) = replacement_target {
                alias_map.insert(inst.id, rep_id);
                rewrites = rewrites.saturating_add(1);
                continue;
            }

            if inst.opcode == "subtract" && op0.is_some() && op0 == op1 {
                let shape = inst.shape.clone().unwrap_or_default();
                let count = shape_elem_count(&shape);
                inst.opcode = String::from("constant");
                inst.operand_ids.clear();
                inst.literal = Some(LiteralProto {
                    shape: Some(shape),
                    f32s: vec![0.0; count],
                    ..LiteralProto::default()
                });
                rewrites = rewrites.saturating_add(1);
                continue;
            }

            if inst.opcode == "reshape"
                && let Some(inner_src) = p0
                    .filter(|p| p.opcode == "reshape")
                    .and_then(|p| p.operand_ids.first().copied())
            {
                inst.operand_ids = vec![inner_src];
                rewrites = rewrites.saturating_add(1);
                continue;
            }

            let dot_rewrite_enabled = self.options.enable_dot_to_multiply_rewrite.unwrap_or(true);
            let scalar_dot = inst.opcode == "dot"
                && dot_rewrite_enabled
                && p0.is_some_and(|p| p.shape.as_ref().is_some_and(|s| shape_elem_count(s) == 1))
                && p1.is_some_and(|p| p.shape.as_ref().is_some_and(|s| shape_elem_count(s) == 1));
            if scalar_dot {
                inst.opcode = String::from("multiply");
                inst.dot_dimension_numbers = None;
                rewrites = rewrites.saturating_add(1);
                continue;
            }

            if inst.opcode == "dot"
                && let (Some(lhs_id), Some(rhs_id)) = (op0, op1)
            {
                let dnums =
                    inst.dot_dimension_numbers
                        .clone()
                        .unwrap_or_else(|| DotDimensionNumbers {
                            lhs_contracting_dimensions: vec![1],
                            rhs_contracting_dimensions: vec![0],
                            lhs_batch_dimensions: Vec::new(),
                            rhs_batch_dimensions: Vec::new(),
                        });
                let batch_empty =
                    dnums.lhs_batch_dimensions.is_empty() && dnums.rhs_batch_dimensions.is_empty();
                let lhs_rank2 =
                    p0.is_some_and(|p| p.shape.as_ref().is_some_and(|s| s.dimensions.len() == 2));
                let rhs_rank2 =
                    p1.is_some_and(|p| p.shape.as_ref().is_some_and(|s| s.dimensions.len() == 2));
                if batch_empty && lhs_rank2 && rhs_rank2 {
                    if is_hlo_identity_matrix(rhs_id, &inst_snapshot) {
                        if dnums.lhs_contracting_dimensions == [1] {
                            alias_map.insert(inst.id, lhs_id);
                            rewrites = rewrites.saturating_add(1);
                            continue;
                        } else if dnums.lhs_contracting_dimensions == [0] {
                            inst.opcode = String::from("transpose");
                            inst.operand_ids = vec![lhs_id];
                            inst.dimensions = vec![1, 0];
                            inst.dot_dimension_numbers = None;
                            rewrites = rewrites.saturating_add(1);
                            continue;
                        }
                    } else if is_hlo_identity_matrix(lhs_id, &inst_snapshot) {
                        if dnums.rhs_contracting_dimensions == [0] {
                            alias_map.insert(inst.id, rhs_id);
                            rewrites = rewrites.saturating_add(1);
                            continue;
                        } else if dnums.rhs_contracting_dimensions == [1] {
                            inst.opcode = String::from("transpose");
                            inst.operand_ids = vec![rhs_id];
                            inst.dimensions = vec![1, 0];
                            inst.dot_dimension_numbers = None;
                            rewrites = rewrites.saturating_add(1);
                            continue;
                        }
                    }
                }
            }

            if inst.opcode == "gather"
                && let Some((vec_x, vec_y)) = op0
                    .filter(|_| is_hlo_diagonal_gather(inst, &inst_snapshot))
                    .and_then(|mat_id| match_hlo_outer_product(mat_id, &inst_snapshot))
            {
                inst.opcode = String::from("multiply");
                inst.operand_ids = vec![vec_x, vec_y];
                inst.gather_dimension_numbers = None;
                inst.gather_slice_sizes.clear();
                rewrites = rewrites.saturating_add(1);
            }
        }

        if !alias_map.is_empty() {
            apply_alias_map(comp, &alias_map);
        }
        rewrites
    }
}

/// Checks whether instruction `inst_id` in `snapshot` produces a rank-2 `[N, N]` identity matrix `eye(N)`,
///
/// either via a compile-time `constant` literal or via `compare(iota(dim=0), iota(dim=1), EQ)`.
///
/// # Arguments
///
/// * `inst_id` - Candidate instruction ID.
/// * `snapshot` - Instruction table of the enclosing [`HloComputationProto`].
pub(super) fn is_hlo_identity_matrix(
    inst_id: i64,
    snapshot: &BTreeMap<i64, HloInstructionProto>,
) -> bool {
    let Some(inst) = snapshot.get(&inst_id) else {
        return false;
    };
    let Some(shape) = inst.shape.as_ref() else {
        return false;
    };
    if shape.dimensions.len() != 2 || shape.dimensions.first() != shape.dimensions.get(1) {
        return false;
    }
    let n = usize::try_from(shape.dimensions.first().copied().unwrap_or(0)).unwrap_or(0);
    if n == 0 {
        return false;
    }
    match inst.opcode.as_str() {
        "constant" => inst.literal.as_ref().is_some_and(|lit| {
            if lit.f32s.len() == n * n {
                lit.f32s.iter().enumerate().all(|(idx, &v)| {
                    let expected = if idx / n == idx % n { 1.0_f32 } else { 0.0_f32 };
                    (v - expected).abs() <= 1e-6
                })
            } else if lit.s32s.len() == n * n {
                lit.s32s.iter().enumerate().all(|(idx, &v)| {
                    let expected = i32::from(idx / n == idx % n);
                    v == expected
                })
            } else {
                false
            }
        }),
        "convert" | "bitcast-convert" => inst
            .operand_ids
            .first()
            .is_some_and(|&src| is_hlo_identity_matrix(src, snapshot)),
        "slice" => {
            let full_slice = inst.slice_dimensions.is_empty()
                || (inst.slice_dimensions.len() == 2
                    && inst.slice_dimensions.iter().enumerate().all(|(ax, sd)| {
                        let dim = shape.dimensions.get(ax).copied().unwrap_or(0);
                        sd.start == 0 && sd.limit == dim && sd.stride.max(1) == 1
                    }));
            full_slice
                && inst
                    .operand_ids
                    .first()
                    .is_some_and(|&src| is_hlo_identity_matrix(src, snapshot))
        }
        "compare" if inst.comparison_direction.is_empty() || inst.comparison_direction == "EQ" => {
            let lhs_ax = inst
                .operand_ids
                .first()
                .and_then(|&id| match_hlo_iota_axis(id, snapshot));
            let rhs_ax = inst
                .operand_ids
                .get(1)
                .and_then(|&id| match_hlo_iota_axis(id, snapshot));
            matches!((lhs_ax, rhs_ax), (Some(0), Some(1)) | (Some(1), Some(0)))
        }
        _ => false,
    }
}

/// Resolves the `iota_dimension` (`0` or `1`) of an `iota` instruction (peeling `+ 0` or `convert`).
///
/// # Arguments
///
/// * `inst_id` - Candidate `iota` instruction ID.
/// * `snapshot` - Instruction table of the enclosing computation.
pub(super) fn match_hlo_iota_axis(
    inst_id: i64,
    snapshot: &BTreeMap<i64, HloInstructionProto>,
) -> Option<i64> {
    let inst = snapshot.get(&inst_id)?;
    match inst.opcode.as_str() {
        "iota" => inst.dimensions.first().copied(),
        "convert" => inst
            .operand_ids
            .first()
            .and_then(|&src| match_hlo_iota_axis(src, snapshot)),
        "add" => {
            let [op0, op1] = *inst.operand_ids.as_slice() else {
                return None;
            };
            if snapshot.get(&op1).is_some_and(is_zero_int_or_float_inst) {
                match_hlo_iota_axis(op0, snapshot)
            } else if snapshot.get(&op0).is_some_and(is_zero_int_or_float_inst) {
                match_hlo_iota_axis(op1, snapshot)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Checks whether `inst` is a zero `constant` or `broadcast` of zero.
///
/// # Arguments
///
/// * `inst` - Instruction to inspect.
pub(super) fn is_zero_int_or_float_inst(inst: &HloInstructionProto) -> bool {
    is_scalar_const(inst, 0.0)
        || (inst.opcode == "constant"
            && inst
                .literal
                .as_ref()
                .is_some_and(|l| !l.s32s.is_empty() && l.s32s.iter().all(|&x| x == 0)))
}

/// Matches a rank-2 `outer(x, y)` (`multiply(broadcast(x, [0]), broadcast(y, [1]))`) returning `(x_id, y_id)`.
///
/// # Arguments
///
/// * `inst_id` - Candidate `multiply` instruction ID.
/// * `snapshot` - Instruction table of the enclosing computation.
pub(super) fn match_hlo_outer_product(
    inst_id: i64,
    snapshot: &BTreeMap<i64, HloInstructionProto>,
) -> Option<(i64, i64)> {
    let inst = snapshot.get(&inst_id)?;
    let [op0, op1] = *inst.operand_ids.as_slice() else {
        return None;
    };
    if inst.opcode != "multiply" {
        return None;
    }
    let shape = inst.shape.as_ref()?;
    let [d0, d1] = *shape.dimensions.as_slice() else {
        return None;
    };
    if d0 != d1 {
        return None;
    }
    let b0 = match_hlo_1d_to_2d_broadcast(op0, snapshot)?;
    let b1 = match_hlo_1d_to_2d_broadcast(op1, snapshot)?;
    match (b0, b1) {
        ((x_id, 0), (y_id, 1)) | ((y_id, 1), (x_id, 0)) => Some((x_id, y_id)),
        _ => None,
    }
}

/// Peels 1-or-2-step `broadcast` from a 1D `[N]` vector to `[N, N]` along axis `0` or `1`.
///
/// # Arguments
///
/// * `inst_id` - Candidate `broadcast` instruction ID.
/// * `snapshot` - Instruction table of the enclosing computation.
pub(super) fn match_hlo_1d_to_2d_broadcast(
    inst_id: i64,
    snapshot: &BTreeMap<i64, HloInstructionProto>,
) -> Option<(i64, i64)> {
    let inst = snapshot.get(&inst_id)?;
    if inst.opcode != "broadcast" {
        return None;
    }
    let src_id = inst.operand_ids.first().copied()?;
    if let [ax] = *inst.dimensions.as_slice() {
        return Some((src_id, ax));
    }
    if inst.dimensions == [0, 1] {
        let inner = snapshot.get(&src_id)?;
        if let ("broadcast", [orig], [ax]) = (
            inner.opcode.as_str(),
            inner.operand_ids.as_slice(),
            inner.dimensions.as_slice(),
        ) {
            return Some((*orig, *ax));
        }
    }
    None
}

/// Checks whether a `gather` instruction extracts the `[0..N]` main diagonal `[i, i]` of a 2D matrix.
///
/// # Arguments
///
/// * `inst` - `gather` [`HloInstructionProto`] to inspect.
/// * `snapshot` - Instruction table of the enclosing computation.
pub(super) fn is_hlo_diagonal_gather(
    inst: &HloInstructionProto,
    snapshot: &BTreeMap<i64, HloInstructionProto>,
) -> bool {
    let [_, idx_id, ..] = *inst.operand_ids.as_slice() else {
        return false;
    };
    let slice_1x1 = inst.gather_slice_sizes.is_empty() || inst.gather_slice_sizes == [1, 1];
    if inst.opcode != "gather" || !slice_1x1 {
        return false;
    }
    let Some(idx_inst) = snapshot.get(&idx_id) else {
        return false;
    };
    idx_inst.opcode == "concatenate"
        && idx_inst.dimensions == [1]
        && idx_inst.operand_ids.len() == 2
        && idx_inst.operand_ids.first() == idx_inst.operand_ids.get(1)
}

/// Evaluates pure unary and binary operations on compile-time `constant` `LiteralProto`s (`ConstantFoldingPass`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ConstantFoldingPass;

impl ConstantFoldingPass {
    /// Folds constant expressions across all computations in `module`, returning folded op count.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] to constant-fold in-place.
    pub fn run(&self, module: &mut HloModuleProto) -> usize {
        let mut folded = 0_usize;
        for comp in &mut module.computations {
            folded = folded.saturating_add(fold_constants_in_computation(comp));
        }
        folded
    }
}

/// Evaluates constant expressions inside `comp` in topological order.
///
/// # Arguments
///
/// * `comp` - Mutable computation to constant-fold.
pub(super) fn fold_constants_in_computation(comp: &mut HloComputationProto) -> usize {
    let mut folded_count = 0_usize;
    let mut float_literals: BTreeMap<i64, Vec<f32>> = BTreeMap::new();
    let mut int_literals: BTreeMap<i64, Vec<i32>> = BTreeMap::new();

    for inst in &mut comp.instructions {
        if inst.opcode == "constant" {
            inst.literal.as_ref().into_iter().for_each(|lit| {
                if !lit.f32s.is_empty()
                    && lit.f32s.len().saturating_mul(4) < OPAQUE_WEIGHT_FOLD_SKIP_BYTES
                {
                    float_literals.insert(inst.id, lit.f32s.clone());
                } else if !lit.s32s.is_empty()
                    && lit.s32s.len().saturating_mul(4) < OPAQUE_WEIGHT_FOLD_SKIP_BYTES
                {
                    int_literals.insert(inst.id, lit.s32s.clone());
                }
            });
            continue;
        }

        if inst.operand_ids.len() == 1 {
            let unary_res = inst
                .operand_ids
                .first()
                .and_then(|op0| float_literals.get(op0))
                .and_then(|vals| eval_unary_f32(&inst.opcode, vals));
            if let Some(res) = unary_res {
                inst.opcode = String::from("constant");
                inst.operand_ids.clear();
                inst.literal = Some(LiteralProto {
                    shape: inst.shape.clone(),
                    f32s: res.clone(),
                    ..LiteralProto::default()
                });
                float_literals.insert(inst.id, res);
                folded_count = folded_count.saturating_add(1);
                continue;
            }
        }

        if inst.operand_ids.len() == 2 {
            let op0 = inst.operand_ids.first().copied().unwrap_or(0);
            let op1 = inst.operand_ids.get(1).copied().unwrap_or(0);
            let f_pair = float_literals
                .get(&op0)
                .zip(float_literals.get(&op1))
                .filter(|(a, b)| a.len() == b.len())
                .and_then(|(a, b)| eval_binary_f32(&inst.opcode, a, b));
            let i_pair = int_literals
                .get(&op0)
                .zip(int_literals.get(&op1))
                .filter(|(a, b)| a.len() == b.len())
                .and_then(|(a, b)| eval_binary_s32(&inst.opcode, a, b));

            if let Some(res) = f_pair {
                inst.opcode = String::from("constant");
                inst.operand_ids.clear();
                inst.literal = Some(LiteralProto {
                    shape: inst.shape.clone(),
                    f32s: res.clone(),
                    ..LiteralProto::default()
                });
                float_literals.insert(inst.id, res);
                folded_count = folded_count.saturating_add(1);
            } else if let Some(res) = i_pair {
                inst.opcode = String::from("constant");
                inst.operand_ids.clear();
                inst.literal = Some(LiteralProto {
                    shape: inst.shape.clone(),
                    s32s: res.clone(),
                    ..LiteralProto::default()
                });
                int_literals.insert(inst.id, res);
                folded_count = folded_count.saturating_add(1);
            }
        }
    }

    folded_count
}

/// Evaluates a supported `f32` unary opcode elementwise.
///
/// # Arguments
///
/// * `opcode` - HLO unary opcode string.
/// * `vals` - Input `f32` slice.
pub(super) fn eval_unary_f32(opcode: &str, vals: &[f32]) -> Option<Vec<f32>> {
    match opcode {
        "negate" => Some(vals.iter().map(|&v| -v).collect()),
        "abs" => Some(vals.iter().map(|&v| v.abs()).collect()),
        "exponential" => Some(vals.iter().map(|&v| v.exp()).collect()),
        "log" => Some(vals.iter().map(|&v| v.ln()).collect()),
        "tanh" => Some(vals.iter().map(|&v| v.tanh()).collect()),
        "sqrt" => Some(vals.iter().map(|&v| v.sqrt()).collect()),
        "floor" => Some(vals.iter().map(|&v| v.floor()).collect()),
        "ceil" => Some(vals.iter().map(|&v| v.ceil()).collect()),
        _ => None,
    }
}

/// Evaluates a supported `f32` binary opcode elementwise.
///
/// # Arguments
///
/// * `opcode` - HLO binary opcode string.
/// * `lhs` - Left `f32` operand values.
/// * `rhs` - Right `f32` operand values.
pub(super) fn eval_binary_f32(opcode: &str, lhs: &[f32], rhs: &[f32]) -> Option<Vec<f32>> {
    match opcode {
        "add" => Some(lhs.iter().zip(rhs).map(|(&a, &b)| a + b).collect()),
        "subtract" => Some(lhs.iter().zip(rhs).map(|(&a, &b)| a - b).collect()),
        "multiply" => Some(lhs.iter().zip(rhs).map(|(&a, &b)| a * b).collect()),
        "divide" => Some(lhs.iter().zip(rhs).map(|(&a, &b)| a / b).collect()),
        "maximum" => Some(lhs.iter().zip(rhs).map(|(&a, &b)| a.max(b)).collect()),
        "minimum" => Some(lhs.iter().zip(rhs).map(|(&a, &b)| a.min(b)).collect()),
        _ => None,
    }
}

/// Evaluates a supported `s32` binary opcode elementwise using wrapping two's-complement arithmetic.
///
/// # Arguments
///
/// * `opcode` - HLO binary opcode string.
/// * `lhs` - Left `i32` operand values.
/// * `rhs` - Right `i32` operand values.
pub(super) fn eval_binary_s32(opcode: &str, lhs: &[i32], rhs: &[i32]) -> Option<Vec<i32>> {
    match opcode {
        "add" => Some(
            lhs.iter()
                .zip(rhs)
                .map(|(&a, &b)| a.wrapping_add(b))
                .collect(),
        ),
        "subtract" => Some(
            lhs.iter()
                .zip(rhs)
                .map(|(&a, &b)| a.wrapping_sub(b))
                .collect(),
        ),
        "multiply" => Some(
            lhs.iter()
                .zip(rhs)
                .map(|(&a, &b)| a.wrapping_mul(b))
                .collect(),
        ),
        "maximum" => Some(lhs.iter().zip(rhs).map(|(&a, &b)| a.max(b)).collect()),
        "minimum" => Some(lhs.iter().zip(rhs).map(|(&a, &b)| a.min(b)).collect()),
        _ => None,
    }
}

/// Simplifies nested and identity `broadcast` instructions (`BroadcastSimplifierPass`).
#[derive(Debug, Clone, Copy, Default)]
pub struct BroadcastSimplifierPass;

impl BroadcastSimplifierPass {
    /// Simplifies `broadcast` chains across all computations in `module`, returning rewrite count.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] to simplify in-place.
    pub fn run(&self, module: &mut HloModuleProto) -> usize {
        let mut count = 0_usize;
        for comp in &mut module.computations {
            let snap: BTreeMap<i64, HloInstructionProto> = comp
                .instructions
                .iter()
                .map(|i| (i.id, i.clone()))
                .collect();
            let mut aliases = BTreeMap::new();
            for inst in &mut comp.instructions {
                rewrite_operands(inst, &aliases);
                if matches!(inst.opcode.as_str(), "slice" | "reshape")
                    && let Some(op0) = inst.operand_ids.first().copied()
                    && let Some(prod) = snap.get(&op0)
                    && prod.opcode == "broadcast"
                    && prod.dimensions.is_empty()
                    && let Some(&scalar_src) = prod.operand_ids.first()
                {
                    inst.opcode = String::from("broadcast");
                    inst.operand_ids = vec![scalar_src];
                    inst.dimensions.clear();
                    inst.slice_dimensions.clear();
                    count = count.saturating_add(1);
                    continue;
                }
                if inst.opcode != "broadcast" {
                    continue;
                }
                let Some(op0) = inst.operand_ids.first().copied() else {
                    continue;
                };
                let Some(prod) = snap.get(&op0) else {
                    continue;
                };
                let expected_ident: Vec<i64> =
                    (0..inst.shape.as_ref().map_or(0, |s| s.dimensions.len()))
                        .map(|i| i64::try_from(i).unwrap_or(0))
                        .collect();
                let ident_dims = inst.dimensions.is_empty() || inst.dimensions == expected_ident;
                if same_type_and_dims(prod.shape.as_ref(), inst.shape.as_ref()) && ident_dims {
                    aliases.insert(inst.id, op0);
                    count = count.saturating_add(1);
                    continue;
                }
                if let Some(inner_src) = prod
                    .operand_ids
                    .first()
                    .copied()
                    .filter(|_| prod.opcode == "broadcast")
                {
                    let composed: Vec<i64> = prod
                        .dimensions
                        .iter()
                        .filter_map(|&d1| {
                            usize::try_from(d1)
                                .ok()
                                .and_then(|u| inst.dimensions.get(u).copied())
                        })
                        .collect();
                    if composed.len() == prod.dimensions.len() {
                        inst.operand_ids = vec![inner_src];
                        inst.dimensions = composed;
                        count = count.saturating_add(1);
                    }
                }
            }
            if !aliases.is_empty() {
                apply_alias_map(comp, &aliases);
            }
        }
        count
    }
}

/// Moves elementwise operations across redundant `reshape` boundaries (`ReshapeMoverPass`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ReshapeMoverPass;

impl ReshapeMoverPass {
    /// Rewrites `op(reshape(a), reshape(b)) -> reshape(op(a, b))` when `a` and `b` share identical shapes.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] to transform in-place.
    pub fn run(&self, module: &mut HloModuleProto) -> usize {
        let mut moved = 0_usize;
        for comp in &mut module.computations {
            moved = moved.saturating_add(move_reshapes_in_computation(comp));
        }
        moved
    }
}

/// Sinks `reshape` past elementwise ops inside `comp`.
///
/// # Arguments
///
/// * `comp` - Mutable computation to transform.
pub(super) fn move_reshapes_in_computation(comp: &mut HloComputationProto) -> usize {
    let mut moved = 0_usize;
    let mut next_id = max_instruction_id(comp).saturating_add(1);
    let snap: BTreeMap<i64, HloInstructionProto> = comp
        .instructions
        .iter()
        .map(|i| (i.id, i.clone()))
        .collect();
    let original = std::mem::take(&mut comp.instructions);
    let mut out = Vec::with_capacity(original.len() * 2);
    let mut remap = BTreeMap::new();

    for mut inst in original {
        rewrite_operands(&mut inst, &remap);
        let is_elem = matches!(
            inst.opcode.as_str(),
            "add" | "subtract" | "multiply" | "negate" | "abs" | "tanh"
        );
        let all_reshapes = is_elem
            && !inst.operand_ids.is_empty()
            && inst.operand_ids.iter().all(|id| {
                snap.get(id)
                    .is_some_and(|p| p.opcode == "reshape" && !p.operand_ids.is_empty())
            });
        if !all_reshapes {
            out.push(inst);
            continue;
        }
        let pre_ids: Vec<i64> = inst
            .operand_ids
            .iter()
            .filter_map(|id| snap.get(id).and_then(|p| p.operand_ids.first().copied()))
            .collect();
        let pre_shape = pre_ids
            .first()
            .and_then(|id| snap.get(id))
            .and_then(|p| p.shape.clone())
            .unwrap_or_default();
        let same_pre_shapes = pre_ids.iter().all(|id| {
            snap.get(id)
                .is_some_and(|p| same_type_and_dims(p.shape.as_ref(), Some(&pre_shape)))
        });
        if !same_pre_shapes {
            out.push(inst);
            continue;
        }

        let orig_id = inst.id;
        let post_shape = inst.shape.clone();
        let elem_id = alloc_id(&mut next_id);
        inst.id = elem_id;
        inst.operand_ids = pre_ids;
        inst.shape = Some(pre_shape);
        out.push(inst);

        let rs_id = alloc_id(&mut next_id);
        out.push(HloInstructionProto {
            id: rs_id,
            name: format!("sunk_reshape_{rs_id}"),
            opcode: String::from("reshape"),
            shape: post_shape,
            operand_ids: vec![elem_id],
            ..HloInstructionProto::default()
        });
        remap.insert(orig_id, rs_id);
        if comp.root_id == orig_id {
            comp.root_id = rs_id;
        }
        moved = moved.saturating_add(1);
    }

    comp.instructions = out;
    moved
}

/// Composes consecutive transposes, removes identity transposes, and folds transposes into `dot` (`TransposeFoldingPass`).
#[derive(Debug, Clone, Copy, Default)]
pub struct TransposeFoldingPass;

impl TransposeFoldingPass {
    /// Folds `transpose` instructions across all computations in `module`, returning fold count.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] to transform in-place.
    pub fn run(&self, module: &mut HloModuleProto) -> usize {
        let mut folded = 0_usize;
        for comp in &mut module.computations {
            folded = folded.saturating_add(fold_transposes_in_computation(comp));
        }
        folded
    }
}

/// Composes and folds `transpose` instructions in `comp`.
///
/// # Arguments
///
/// * `comp` - Mutable computation to transform.
#[allow(clippy::too_many_lines)]
pub(super) fn fold_transposes_in_computation(comp: &mut HloComputationProto) -> usize {
    let mut folded = 0_usize;
    let mut aliases: BTreeMap<i64, i64> = BTreeMap::new();
    let mut seen: BTreeMap<i64, HloInstructionProto> = BTreeMap::new();

    for inst in &mut comp.instructions {
        rewrite_operands(inst, &aliases);
        if inst.opcode == "transpose" {
            if let Some(prev) = inst
                .operand_ids
                .first()
                .and_then(|op0| seen.get(op0))
                .filter(|p| p.opcode == "transpose")
                && let Some(&inner_src) = prev.operand_ids.first()
            {
                let composed: Vec<i64> = inst
                    .dimensions
                    .iter()
                    .filter_map(|&d| {
                        usize::try_from(d)
                            .ok()
                            .and_then(|u| prev.dimensions.get(u).copied())
                    })
                    .collect();
                if composed.len() == inst.dimensions.len() {
                    inst.operand_ids = vec![inner_src];
                    inst.dimensions = composed;
                    folded = folded.saturating_add(1);
                }
            }
            let is_ident = inst
                .dimensions
                .iter()
                .enumerate()
                .all(|(idx, &d)| usize::try_from(d).ok() == Some(idx));
            if is_ident && let Some(&src) = inst.operand_ids.first() {
                aliases.insert(inst.id, src);
                folded = folded.saturating_add(1);
                continue;
            }
        } else if inst.opcode == "dot" && inst.operand_ids.len() == 2 {
            let lhs_id = inst.operand_ids.first().copied().unwrap_or(0);
            let rhs_id = inst.operand_ids.get(1).copied().unwrap_or(0);
            let mut dnums =
                inst.dot_dimension_numbers
                    .clone()
                    .unwrap_or_else(|| DotDimensionNumbers {
                        lhs_contracting_dimensions: vec![1],
                        rhs_contracting_dimensions: vec![0],
                        lhs_batch_dimensions: Vec::new(),
                        rhs_batch_dimensions: Vec::new(),
                    });
            let mut dot_changed = false;
            if let Some(lhs_tr) = seen.get(&lhs_id).filter(|p| p.opcode == "transpose") {
                let raw_lhs = lhs_tr.operand_ids.first().copied().unwrap_or(lhs_id);
                dnums.lhs_contracting_dimensions = remap_dims_through_transpose(
                    &dnums.lhs_contracting_dimensions,
                    &lhs_tr.dimensions,
                );
                dnums.lhs_batch_dimensions =
                    remap_dims_through_transpose(&dnums.lhs_batch_dimensions, &lhs_tr.dimensions);
                inst.operand_ids = vec![raw_lhs, rhs_id];
                dot_changed = true;
                folded = folded.saturating_add(1);
            }
            let cur_lhs = inst.operand_ids.first().copied().unwrap_or(lhs_id);
            if let Some(rhs_tr) = seen.get(&rhs_id).filter(|p| p.opcode == "transpose") {
                let raw_rhs = rhs_tr.operand_ids.first().copied().unwrap_or(rhs_id);
                dnums.rhs_contracting_dimensions = remap_dims_through_transpose(
                    &dnums.rhs_contracting_dimensions,
                    &rhs_tr.dimensions,
                );
                dnums.rhs_batch_dimensions =
                    remap_dims_through_transpose(&dnums.rhs_batch_dimensions, &rhs_tr.dimensions);
                inst.operand_ids = vec![cur_lhs, raw_rhs];
                dot_changed = true;
                folded = folded.saturating_add(1);
            }
            if dot_changed {
                inst.dot_dimension_numbers = Some(dnums);
            }
        }
        seen.insert(inst.id, inst.clone());
    }

    if !aliases.is_empty() {
        apply_alias_map(comp, &aliases);
    }
    folded
}

/// Maps post-transpose dimension indices back through `perm` to pre-transpose operand dimensions.
///
/// # Arguments
///
/// * `dims` - Post-transpose dimension indices.
/// * `perm` - Transpose `dimensions` permutation.
pub(super) fn remap_dims_through_transpose(dims: &[i64], perm: &[i64]) -> Vec<i64> {
    dims.iter()
        .map(|&d| {
            usize::try_from(d)
                .ok()
                .and_then(|u| perm.get(u).copied())
                .unwrap_or(d)
        })
        .collect()
}

/// Simplifies `get-tuple-element(tuple(...), k)` and `tuple(gte(t, 0), ...)` patterns (`TupleSimplifierPass`).
#[derive(Debug, Clone, Copy, Default)]
pub struct TupleSimplifierPass;

impl TupleSimplifierPass {
    /// Simplifies tuple pack/unpack indirection across all computations in `module`.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] to simplify in-place.
    pub fn run(&self, module: &mut HloModuleProto) -> usize {
        let mut simplified = 0_usize;
        for comp in &mut module.computations {
            let mut seen: BTreeMap<i64, HloInstructionProto> = BTreeMap::new();
            let mut aliases: BTreeMap<i64, i64> = BTreeMap::new();
            for inst in &mut comp.instructions {
                rewrite_operands(inst, &aliases);
                if inst.opcode == "get-tuple-element" {
                    let elem_opt = inst
                        .operand_ids
                        .first()
                        .and_then(|tup_id| seen.get(tup_id))
                        .filter(|p| p.opcode == "tuple")
                        .and_then(|tup_inst| {
                            usize::try_from(inst.tuple_index)
                                .ok()
                                .and_then(|idx| tup_inst.operand_ids.get(idx).copied())
                        });
                    if let Some(elem_id) = elem_opt {
                        aliases.insert(inst.id, elem_id);
                        simplified = simplified.saturating_add(1);
                        continue;
                    }
                }
                if inst.opcode == "tuple" && !inst.operand_ids.is_empty() {
                    let repacked_src =
                        inst.operand_ids
                            .first()
                            .and_then(|id| seen.get(id))
                            .filter(|g| g.opcode == "get-tuple-element")
                            .and_then(|g0| g0.operand_ids.first().copied())
                            .filter(|&src_tup| {
                                let arity_ok = seen.get(&src_tup).is_some_and(|s_inst| {
                                    s_inst.shape.as_ref().is_some_and(|s| {
                                        s.tuple_shapes.len() == inst.operand_ids.len()
                                    })
                                });
                                arity_ok
                                    && inst.operand_ids.iter().enumerate().all(|(k, op_id)| {
                                        seen.get(op_id).is_some_and(|g| {
                                            g.opcode == "get-tuple-element"
                                                && g.operand_ids.first().copied() == Some(src_tup)
                                                && usize::try_from(g.tuple_index).ok() == Some(k)
                                        })
                                    })
                            });
                    if let Some(src_tup) = repacked_src {
                        aliases.insert(inst.id, src_tup);
                        simplified = simplified.saturating_add(1);
                        continue;
                    }
                }
                seen.insert(inst.id, inst.clone());
            }
            if !aliases.is_empty() {
                apply_alias_map(comp, &aliases);
            }
        }
        simplified
    }
}
