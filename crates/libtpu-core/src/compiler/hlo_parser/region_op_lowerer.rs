//! Type-aware MLIR function, region, and single-op lowerer into `TpuInstructionBundle`s.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Lowers a parsed [`AstModule`] (either MLIR or XLA HLO) into a [`ParsedHloModule`] with register slot assignment, multi-result/tuple tracking,
///
/// nested region reduction resolution, and shape inference.
///
/// # Arguments
///
/// * `ast` - Parsed [`AstModule`] to lower.
///
/// # Errors
///
/// Returns [`LibTpuError`] if arity verification or shape inference fails on a strict AST node.
#[allow(clippy::too_many_lines, clippy::cognitive_complexity)]
pub fn lower_ast_module_to_parsed_hlo(ast: &AstModule) -> LibTpuResult<ParsedHloModule> {
    if !ast.hlo_computations.is_empty() {
        return Ok(lower_hlo_computations(ast));
    }
    let mut parsed = lower_mlir_functions_and_ops(ast);
    if !ast.sdy_meshes.is_empty() {
        for bundle in &parsed.bundles {
            if bundle.opcode == TpuOpCode::DotGeneralF32 {
                let lhs_dims = bundle
                    .attrs
                    .input_shapes
                    .first()
                    .map_or(&[][..], |s| s.dims.as_slice());
                let rhs_dims = bundle
                    .attrs
                    .input_shapes
                    .get(1)
                    .map_or(&[][..], |s| s.dims.as_slice());
                for (&lc, &rc) in bundle
                    .attrs
                    .dot_lhs_contracting_dims
                    .iter()
                    .zip(&bundle.attrs.dot_rhs_contracting_dims)
                {
                    let ld = lhs_dims.get(lc).copied().unwrap_or(0);
                    let rd = rhs_dims.get(rc).copied().unwrap_or(0);
                    if ld != rd && ld.min(rd) > 0 {
                        return Err(LibTpuError::ShapeInferenceError {
                            op: String::from("stablehlo.dot_general"),
                            reason: format!(
                                "Shardy mesh partition/contracting axis mismatch: lhs[{lc}]={ld} != rhs[{rc}]={rd}"
                            ),
                            line: ast.span.line,
                            column: ast.span.column,
                        });
                    }
                }
            }
        }
        return Ok(parsed);
    }

    let has_dot_general_ast_op = ast
        .functions
        .iter()
        .flat_map(|f| f.body.blocks.iter())
        .flat_map(|b| b.operations.iter())
        .chain(ast.top_level_operations.iter())
        .any(|o| o.mnemonic == "dot_general");

    let is_mx_payload = |et: ElementType| {
        matches!(
            et,
            ElementType::F4E2M1Fn | ElementType::F8E4M3Fn | ElementType::F8E5M2
        )
    };

    for bundle in &mut parsed.bundles {
        if bundle.opcode != TpuOpCode::DotGeneralF32 {
            continue;
        }
        // Handle trailing `ext_operands` (`jax.lax.dot_general_ext` block-scale tensors vs sparse 1:m extensions):
        if bundle.operand_slots.len() > 2 {
            if let [l_sh, l_sc_sh, r_sh, r_sc_sh] = bundle.attrs.input_shapes.as_slice()
                && (
                    l_sc_sh.element_type,
                    r_sc_sh.element_type,
                    is_mx_payload(l_sh.element_type),
                    is_mx_payload(r_sh.element_type),
                ) == (ElementType::F8E8M0Fnu, ElementType::F8E8M0Fnu, true, true)
            {
                // Interleaved `(lhs, lhs_scale, rhs, rhs_scale)` Ironwood MX form handled by `elementwise_mx_fusion`.
                continue;
            }
            if let (&[l_s, r_s, l_sc_s, r_sc_s], [l_sh, r_sh, l_sc_sh, r_sc_sh]) = (
                bundle.operand_slots.as_slice(),
                bundle.attrs.input_shapes.as_slice(),
            ) && (
                l_sc_sh.element_type,
                r_sc_sh.element_type,
                is_mx_payload(l_sh.element_type),
                is_mx_payload(r_sh.element_type),
                l_sh.dims.len(),
                r_sh.dims.len(),
            ) == (
                ElementType::F8E8M0Fnu,
                ElementType::F8E8M0Fnu,
                true,
                true,
                2,
                2,
            ) {
                let lc = bundle
                    .attrs
                    .dot_lhs_contracting_dims
                    .first()
                    .copied()
                    .unwrap_or(1);
                let rc = bundle
                    .attrs
                    .dot_rhs_contracting_dims
                    .first()
                    .copied()
                    .unwrap_or(0);
                let m = usize::try_from(
                    l_sh.dims
                        .get(1_usize.saturating_sub(lc))
                        .copied()
                        .unwrap_or(0),
                )
                .unwrap_or(0);
                let k = usize::try_from(l_sh.dims.get(lc).copied().unwrap_or(0)).unwrap_or(0);
                let n = usize::try_from(
                    r_sh.dims
                        .get(1_usize.saturating_sub(rc))
                        .copied()
                        .unwrap_or(0),
                )
                .unwrap_or(0);
                let sc_pair = (l_sc_sh.element_count(), r_sc_sh.element_count());
                let is_b32 = (k > 0, k % 32, sc_pair) == (true, 0, (m * (k / 32), n * (k / 32)));
                let is_b64 = (k > 0, k % 64, sc_pair) == (true, 0, (m * (k / 64), n * (k / 64)));
                let block_size = if is_b32 {
                    crate::types::MxScalingBlockSize::Block32OcpMxV1
                } else if is_b64 {
                    crate::types::MxScalingBlockSize::Block64IronwoodWide
                } else {
                    return Err(LibTpuError::CompilationFailed {
                        reason: format!(
                            "Invalid dot_general_ext MX block-scale shapes: lhs={:?}, rhs={:?}, lhs_scale={:?}, rhs_scale={:?}",
                            l_sh.dims, r_sh.dims, l_sc_sh.dims, r_sc_sh.dims
                        ),
                    });
                };
                // Validate block alignment via `IronwoodMxBlockScalePort`:
                let _ = crate::types::IronwoodMxBlockScalePort::quantize_f32_to_mx_blocks(
                    &crate::types::DefaultIronwoodMxBlockScaler,
                    &vec![0.0_f32; block_size.as_usize()],
                    l_sh.element_type,
                    block_size,
                )?;
                let (l_sh_c, l_sc_sh_c, r_sh_c, r_sc_sh_c) =
                    (l_sh.clone(), l_sc_sh.clone(), r_sh.clone(), r_sc_sh.clone());
                bundle.operand_slots = vec![l_s, l_sc_s, r_s, r_sc_s];
                bundle.attrs.input_shapes =
                    vec![l_sh_c.clone(), l_sc_sh_c, r_sh_c.clone(), r_sc_sh_c];
                bundle.attrs.ironwood_mx_dot = Some(opcode::IronwoodMxBlockScaledDotAttrs {
                    lhs_payload_dtype: l_sh_c.element_type,
                    rhs_payload_dtype: r_sh_c.element_type,
                    block_size,
                    rows_m: m,
                    inner_k: k,
                    cols_n: n,
                });
                continue;
            }
            return Err(LibTpuError::CompilationFailed {
                reason: format!(
                    "Unsupported dot_general_ext trailing operands (operand_count={}): sparse 1:m extensions are not supported",
                    bundle.operand_slots.len()
                ),
            });
        }

        for (lhs_sh, rhs_sh) in bundle
            .attrs
            .input_shapes
            .first()
            .into_iter()
            .zip(bundle.attrs.input_shapes.get(1))
        {
            let has_explicit_axes = (
                bundle.attrs.dot_lhs_contracting_dims.is_empty(),
                bundle.attrs.dot_rhs_contracting_dims.is_empty(),
                bundle.attrs.dot_lhs_batch_dims.is_empty(),
                bundle.attrs.dot_rhs_batch_dims.is_empty(),
            ) != (true, true, true, true);
            let out_dims_slice: &[i64] = bundle
                .attrs
                .output_shape
                .as_ref()
                .map_or(&[][..], |s| s.dims.as_slice());
            if has_explicit_axes {
                validate_dot_general_shape_contract(
                    &lhs_sh.dims,
                    &rhs_sh.dims,
                    out_dims_slice,
                    &bundle.attrs.dot_lhs_batch_dims,
                    &bundle.attrs.dot_rhs_batch_dims,
                    &bundle.attrs.dot_lhs_contracting_dims,
                    &bundle.attrs.dot_rhs_contracting_dims,
                )?;
            } else if (has_dot_general_ast_op, out_dims_slice.is_empty()) == (true, false) {
                let is_outer_product = (out_dims_slice.len()
                    == lhs_sh.dims.len().saturating_add(rhs_sh.dims.len()))
                    && lhs_sh
                        .dims
                        .iter()
                        .chain(&rhs_sh.dims)
                        .zip(out_dims_slice)
                        .all(|(&a, &b)| (a == b, a.min(b) < 0) != (false, false));
                let l_r = lhs_sh.dims.len();
                let r_r = rhs_sh.dims.len();
                let is_legacy_shorthand_dot = (l_r >= 2)
                    && ((
                        r_r,
                        rhs_sh.dims.get(..r_r.saturating_sub(2)),
                        lhs_sh.dims.get(l_r - 1),
                        out_dims_slice.len(),
                        out_dims_slice.get(..out_dims_slice.len().saturating_sub(2)),
                        out_dims_slice.get(out_dims_slice.len().saturating_sub(2)),
                        out_dims_slice.get(out_dims_slice.len().saturating_sub(1)),
                    ) == (
                        l_r,
                        lhs_sh.dims.get(..l_r - 2),
                        rhs_sh.dims.get(r_r.saturating_sub(2)),
                        l_r,
                        lhs_sh.dims.get(..l_r - 2),
                        lhs_sh.dims.get(l_r - 2),
                        rhs_sh.dims.get(r_r.saturating_sub(1)),
                    ));
                let is_rank1_inner_dot =
                    (l_r, r_r, &lhs_sh.dims, out_dims_slice) == (1, 1, &rhs_sh.dims, &[1_i64][..]);
                if (
                    is_outer_product,
                    is_legacy_shorthand_dot,
                    is_rank1_inner_dot,
                ) == (false, false, false)
                {
                    validate_dot_general_shape_contract(
                        &lhs_sh.dims,
                        &rhs_sh.dims,
                        out_dims_slice,
                        &bundle.attrs.dot_lhs_batch_dims,
                        &bundle.attrs.dot_rhs_batch_dims,
                        &bundle.attrs.dot_lhs_contracting_dims,
                        &bundle.attrs.dot_rhs_contracting_dims,
                    )?;
                }
            }
        }
    }
    Ok(parsed)
}

/// Lowers MLIR [`AstFunction`]s and top-level [`AstOperation`]s into a [`ParsedHloModule`].
///
/// # Arguments
///
/// * `ast` - Parsed [`AstModule`] containing MLIR functions and top-level operations.
#[allow(clippy::too_many_lines, clippy::cognitive_complexity)]
pub(super) fn lower_mlir_functions_and_ops(ast: &AstModule) -> ParsedHloModule {
    let mut parameter_shapes = Vec::new();
    let mut output_shapes = Vec::new();
    let mut ssa_slots: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut tuple_slots: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut slot_shapes: Vec<Shape> = Vec::new();
    let mut next_slot = 0_usize;
    let mut bundles = Vec::new();
    let mut output_slots = Vec::new();
    let mut primary_op = TpuOpCode::Identity;

    // Pick entry function (`@main` or last function)
    let entry_func: Option<&AstFunction> = ast
        .functions
        .iter()
        .find(|f| f.name == "main")
        .or_else(|| ast.functions.last());
    let fn_map: LoweredHelperFnCache<'_> = ast
        .functions
        .iter()
        .filter(|f| Some(*f) != entry_func)
        .map(|f| (f.name.as_str(), (f, std::cell::RefCell::new(None))))
        .collect();

    let has_explicit_entry = entry_func.is_some();
    if let Some(func) = entry_func {
        for arg in &func.arguments {
            let sh = arg.ty.to_shape().unwrap_or_else(default_f32_vec4_shape);
            ssa_slots.insert(arg.ssa_name.clone(), vec![next_slot]);
            next_slot += 1;
            slot_shapes.push(sh.clone());
            parameter_shapes.push(sh);
        }
        for res in &func.results {
            output_shapes.extend(res.ty.flatten_shapes());
        }
        lower_region_operations(
            &func.body,
            &fn_map,
            &ast.sdy_meshes,
            &mut ssa_slots,
            &mut tuple_slots,
            &mut slot_shapes,
            &mut next_slot,
            &mut bundles,
            &mut output_slots,
            &mut primary_op,
        );
    }

    if !ast.top_level_operations.is_empty() {
        let synthetic_region = AstRegion {
            blocks: vec![AstBlock {
                label: None,
                arguments: Vec::new(),
                operations: ast.top_level_operations.clone(),
                span: ast.span,
            }],
            span: ast.span,
        };
        lower_region_operations(
            &synthetic_region,
            &fn_map,
            &ast.sdy_meshes,
            &mut ssa_slots,
            &mut tuple_slots,
            &mut slot_shapes,
            &mut next_slot,
            &mut bundles,
            &mut output_slots,
            &mut primary_op,
        );
    }

    finalize_lowered_module(
        has_explicit_entry,
        primary_op,
        parameter_shapes,
        output_shapes,
        &slot_shapes,
        bundles,
        output_slots,
    )
}

/// Resolves an [`crate::compiler::ast::AstOperand`] (`%name` or `%name#idx`) against `ssa_slots`.
///
/// # Arguments
///
/// * `ssa_slots` - Map from SSA variable name to allocated register slot indices.
/// * `opnd` - Operand reference to resolve.
pub(super) fn resolve_ssa_slot(
    ssa_slots: &BTreeMap<String, Vec<usize>>,
    opnd: &AstOperand,
) -> Option<usize> {
    let slots = ssa_slots.get(&opnd.name)?;
    let idx = opnd
        .result_index
        .unwrap_or(0)
        .min(slots.len().saturating_sub(1));
    slots.get(idx).copied()
}

/// Cached lowered [`super::middle_end::IrFunction`] entry table keyed by helper `@func` symbol name.
pub(super) type LoweredHelperFnCache<'a> = BTreeMap<
    &'a str,
    (
        &'a AstFunction,
        std::cell::RefCell<Option<std::sync::Arc<middle_end::IrFunction>>>,
    ),
>;

/// Recursively lowers operations inside an [`AstRegion`] (handling `func.call` inlining and structured `while`/`case`/`if` sub-computations).
///
/// # Arguments
///
/// * `region` - [`AstRegion`] to lower.
/// * `fn_map` - Private helper functions indexed by symbol name for `func.call` inlining.
/// * `sdy_meshes` - Module-level Shardy mesh table for mesh-axis collective resolution.
/// * `ssa_slots` - Map from SSA variable name to allocated register slot indices.
/// * `tuple_slots` - Map from tuple SSA variable name to member register slot indices.
/// * `slot_shapes` - Shapes indexed by register slot.
/// * `next_slot` - Next available register slot counter.
/// * `bundles` - Output instruction bundle list.
/// * `output_slots` - Collected region return slot indices.
/// * `primary_op` - Primary [`TpuOpCode`] tracker.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn lower_region_operations(
    region: &AstRegion,
    fn_map: &LoweredHelperFnCache<'_>,
    sdy_meshes: &BTreeMap<String, SdyMeshAttr>,
    ssa_slots: &mut BTreeMap<String, Vec<usize>>,
    tuple_slots: &mut BTreeMap<String, Vec<usize>>,
    slot_shapes: &mut Vec<Shape>,
    next_slot: &mut usize,
    bundles: &mut Vec<TpuInstructionBundle>,
    output_slots: &mut Vec<usize>,
    primary_op: &mut TpuOpCode,
) {
    for block in &region.blocks {
        for op in &block.operations {
            match &op.op_kind {
                AstOpKind::Return => {
                    for opnd in &op.operands {
                        if let Some(t_slots) = tuple_slots.get(&opnd.name) {
                            output_slots.extend(t_slots.iter().copied());
                        } else {
                            output_slots.extend(resolve_ssa_slot(ssa_slots, opnd));
                        }
                    }
                }
                AstOpKind::Tuple => {
                    let collected: Vec<usize> = op
                        .operands
                        .iter()
                        .filter_map(|opnd| resolve_ssa_slot(ssa_slots, opnd))
                        .collect();
                    if let Some(res) = op.results.first() {
                        tuple_slots.insert(res.name.clone(), collected.clone());
                        ssa_slots.insert(res.name.clone(), collected);
                    } else {
                        output_slots.extend(collected);
                    }
                }
                AstOpKind::GetTupleElement { index } => {
                    let resolved_slot = op
                        .operands
                        .first()
                        .and_then(|opnd| {
                            let from_tup = tuple_slots
                                .get(&opnd.name)
                                .and_then(|ts| ts.get(*index).copied());
                            from_tup.or_else(|| resolve_ssa_slot(ssa_slots, opnd))
                        })
                        .unwrap_or(0);
                    for res in &op.results {
                        ssa_slots.insert(res.name.clone(), vec![resolved_slot]);
                    }
                }
                AstOpKind::Call(callee)
                    if let Some((callee_fn, cache_cell)) = fn_map.get(callee.as_str()) =>
                {
                    let caller_arg_slots: Vec<usize> = (0..callee_fn.arguments.len())
                        .map(|arg_idx| {
                            op.operands
                                .get(arg_idx)
                                .and_then(|o| resolve_ssa_slot(ssa_slots, o))
                                .unwrap_or(0)
                        })
                        .collect();
                    let cached_opt = cache_cell.borrow().clone();
                    let ir_arc = cached_opt.unwrap_or_else(|| {
                        let num_params = callee_fn.arguments.len();
                        let mut callee_ssa = BTreeMap::new();
                        let mut callee_tuples = BTreeMap::new();
                        let mut callee_shapes = Vec::with_capacity(num_params + 16);
                        for (arg_idx, fn_arg) in callee_fn.arguments.iter().enumerate() {
                            let arg_sh = fn_arg
                                .ty
                                .to_shape()
                                .or_else(|| {
                                    caller_arg_slots
                                        .get(arg_idx)
                                        .and_then(|&s| slot_shapes.get(s).cloned())
                                })
                                .unwrap_or_else(default_f32_vec4_shape);
                            callee_shapes.push(arg_sh);
                            callee_ssa.insert(fn_arg.ssa_name.clone(), vec![arg_idx]);
                        }
                        let mut callee_next_slot = num_params;
                        let mut callee_bundles = Vec::new();
                        let mut callee_outs = Vec::new();
                        let mut callee_prim = TpuOpCode::Identity;
                        lower_region_operations(
                            &callee_fn.body,
                            fn_map,
                            sdy_meshes,
                            &mut callee_ssa,
                            &mut callee_tuples,
                            &mut callee_shapes,
                            &mut callee_next_slot,
                            &mut callee_bundles,
                            &mut callee_outs,
                            &mut callee_prim,
                        );
                        let local_slot_shapes =
                            callee_shapes.get(num_params..).unwrap_or(&[]).to_vec();
                        let built = std::sync::Arc::new(middle_end::IrFunction {
                            name: callee_fn.name.clone(),
                            num_params,
                            local_slot_shapes,
                            bundles: callee_bundles,
                            return_slots: callee_outs,
                            primary_op: callee_prim,
                        });
                        *cache_cell.borrow_mut() = Some(std::sync::Arc::clone(&built));
                        built
                    });
                    if ir_arc.primary_op != TpuOpCode::Identity {
                        *primary_op = ir_arc.primary_op;
                    }
                    let callee_outs = middle_end::IrFunction::instantiate_cow(
                        ir_arc,
                        &caller_arg_slots,
                        slot_shapes,
                        next_slot,
                        bundles,
                    );
                    let mut cursor_idx = 0_usize;
                    for res in &op.results {
                        let cnt = res.count.max(1);
                        let slice = callee_outs
                            .get(cursor_idx..cursor_idx + cnt)
                            .unwrap_or(&callee_outs)
                            .to_vec();
                        ssa_slots.insert(res.name.clone(), slice);
                        cursor_idx += cnt;
                    }
                }
                AstOpKind::While
                    if let (Some(cond_reg), Some(body_reg)) =
                        (op.regions.first(), op.regions.get(1)) =>
                {
                    *primary_op = TpuOpCode::While;
                    let init_slots: Vec<usize> = op
                        .operands
                        .iter()
                        .filter_map(|o| resolve_ssa_slot(ssa_slots, o))
                        .collect();
                    let mut state_slots = Vec::with_capacity(init_slots.len().max(1));
                    for (idx, &in_s) in init_slots.iter().enumerate() {
                        let sig_sh = op.signature.results.get(idx).and_then(MlirType::to_shape);
                        let sh = slot_shapes
                            .get(in_s)
                            .cloned()
                            .or(sig_sh)
                            .unwrap_or_else(default_f32_vec4_shape);
                        state_slots.push(*next_slot);
                        *next_slot += 1;
                        slot_shapes.push(sh);
                    }
                    let mut cond_ssa = ssa_slots.clone();
                    let mut cond_tuples = tuple_slots.clone();
                    let cond_blk_args = cond_reg
                        .blocks
                        .first()
                        .map_or(&[][..], |b| b.arguments.as_slice());
                    for (arg_idx, blk_arg) in cond_blk_args.iter().enumerate() {
                        if let Some(&st_s) = state_slots.get(arg_idx) {
                            cond_ssa.insert(blk_arg.ssa_name.clone(), vec![st_s]);
                        }
                    }
                    let mut cond_bundles = Vec::new();
                    let mut cond_outs = Vec::new();
                    let mut cond_prim = TpuOpCode::Identity;
                    lower_region_operations(
                        cond_reg,
                        fn_map,
                        sdy_meshes,
                        &mut cond_ssa,
                        &mut cond_tuples,
                        slot_shapes,
                        next_slot,
                        &mut cond_bundles,
                        &mut cond_outs,
                        &mut cond_prim,
                    );
                    let mut body_ssa = ssa_slots.clone();
                    let mut body_tuples = tuple_slots.clone();
                    let body_blk_args = body_reg
                        .blocks
                        .first()
                        .map_or(&[][..], |b| b.arguments.as_slice());
                    for (arg_idx, blk_arg) in body_blk_args.iter().enumerate() {
                        if let Some(&st_s) = state_slots.get(arg_idx) {
                            body_ssa.insert(blk_arg.ssa_name.clone(), vec![st_s]);
                        }
                    }
                    let mut body_bundles = Vec::new();
                    let mut body_outs = Vec::new();
                    let mut body_prim = TpuOpCode::Identity;
                    lower_region_operations(
                        body_reg,
                        fn_map,
                        sdy_meshes,
                        &mut body_ssa,
                        &mut body_tuples,
                        slot_shapes,
                        next_slot,
                        &mut body_bundles,
                        &mut body_outs,
                        &mut body_prim,
                    );
                    let first_state = state_slots.first().copied().unwrap_or(0);
                    let out_sh = slot_shapes
                        .get(first_state)
                        .cloned()
                        .unwrap_or_else(default_f32_vec4_shape);
                    let pc = u32::try_from(bundles.len()).unwrap_or(0);
                    bundles.push(TpuInstructionBundle {
                        pc_offset: pc,
                        opcode: TpuOpCode::While,
                        operand_slots: init_slots,
                        output_slot: first_state,
                        sync_flag_id: pc + 1,
                        attrs: InstructionAttrs {
                            output_shape: Some(out_sh),
                            sub_computations: vec![cond_bundles, body_bundles],
                            while_state_slots: state_slots.clone(),
                            while_cond_slot: cond_outs.first().copied(),
                            while_body_slots: body_outs,
                            ..InstructionAttrs::default()
                        },
                    });
                    let mut cursor_idx = 0_usize;
                    for res in &op.results {
                        let cnt = res.count.max(1);
                        let slice = state_slots
                            .get(cursor_idx..cursor_idx + cnt)
                            .unwrap_or(&state_slots)
                            .to_vec();
                        ssa_slots.insert(res.name.clone(), slice);
                        cursor_idx += cnt;
                    }
                }
                AstOpKind::Conditional if op.regions.len() >= 2 => {
                    *primary_op = TpuOpCode::Conditional;
                    let sel_slot = op
                        .operands
                        .first()
                        .and_then(|o| resolve_ssa_slot(ssa_slots, o))
                        .unwrap_or(0);
                    let sel_shape = slot_shapes
                        .get(sel_slot)
                        .cloned()
                        .unwrap_or_else(default_f32_vec4_shape);
                    let is_indexed =
                        op.mnemonic == "case" || sel_shape.element_type != ElementType::Pred;
                    let total_results = op
                        .results
                        .iter()
                        .map(|r| r.count.max(1))
                        .sum::<usize>()
                        .max(1);
                    let mut res_slots = Vec::with_capacity(total_results);
                    for r_i in 0..total_results {
                        let r_sh = op
                            .signature
                            .results
                            .get(r_i)
                            .and_then(MlirType::to_shape)
                            .unwrap_or_else(default_f32_vec4_shape);
                        res_slots.push(*next_slot);
                        *next_slot += 1;
                        slot_shapes.push(r_sh);
                    }
                    let mut all_branch_bundles = Vec::with_capacity(op.regions.len());
                    let mut all_branch_outs = Vec::with_capacity(op.regions.len());
                    for nested_reg in &op.regions {
                        let mut br_ssa = ssa_slots.clone();
                        let mut br_tuples = tuple_slots.clone();
                        let br_blk_args = nested_reg
                            .blocks
                            .first()
                            .map_or(&[][..], |b| b.arguments.as_slice());
                        for (arg_idx, blk_arg) in br_blk_args.iter().enumerate() {
                            if let Some(outer_s) = op
                                .operands
                                .get(arg_idx + 1)
                                .and_then(|o| resolve_ssa_slot(ssa_slots, o))
                            {
                                br_ssa.insert(blk_arg.ssa_name.clone(), vec![outer_s]);
                            }
                        }
                        let mut br_bundles = Vec::new();
                        let mut br_outs = Vec::new();
                        let mut br_prim = TpuOpCode::Identity;
                        lower_region_operations(
                            nested_reg,
                            fn_map,
                            sdy_meshes,
                            &mut br_ssa,
                            &mut br_tuples,
                            slot_shapes,
                            next_slot,
                            &mut br_bundles,
                            &mut br_outs,
                            &mut br_prim,
                        );
                        all_branch_bundles.push(br_bundles);
                        all_branch_outs.push(br_outs);
                    }
                    let first_res = res_slots.first().copied().unwrap_or(0);
                    let out_sh = slot_shapes
                        .get(first_res)
                        .cloned()
                        .unwrap_or_else(default_f32_vec4_shape);
                    let pc = u32::try_from(bundles.len()).unwrap_or(0);
                    bundles.push(TpuInstructionBundle {
                        pc_offset: pc,
                        opcode: TpuOpCode::Conditional,
                        operand_slots: vec![sel_slot],
                        output_slot: first_res,
                        sync_flag_id: pc + 1,
                        attrs: InstructionAttrs {
                            input_shapes: vec![sel_shape],
                            output_shape: Some(out_sh),
                            sub_computations: all_branch_bundles,
                            branch_output_slots: all_branch_outs,
                            conditional_result_slots: res_slots.clone(),
                            conditional_is_indexed: is_indexed,
                            ..InstructionAttrs::default()
                        },
                    });
                    let mut cursor_idx = 0_usize;
                    for res in &op.results {
                        let cnt = res.count.max(1);
                        let slice = res_slots
                            .get(cursor_idx..cursor_idx + cnt)
                            .unwrap_or(&res_slots)
                            .to_vec();
                        ssa_slots.insert(res.name.clone(), slice);
                        cursor_idx += cnt;
                    }
                }
                AstOpKind::SdyManualComputation
                | AstOpKind::While
                | AstOpKind::Conditional
                | AstOpKind::ScfFor => {
                    // Map nested region block arguments to the outer operands
                    for nested_reg in &op.regions {
                        for entry_blk in nested_reg.blocks.iter().take(1) {
                            for (arg_idx, blk_arg) in entry_blk.arguments.iter().enumerate() {
                                if let Some(outer_slots) = op
                                    .operands
                                    .get(arg_idx)
                                    .and_then(|o| ssa_slots.get(&o.name).cloned())
                                {
                                    ssa_slots.insert(blk_arg.ssa_name.clone(), outer_slots);
                                } else {
                                    let sh = blk_arg
                                        .ty
                                        .to_shape()
                                        .unwrap_or_else(default_f32_vec4_shape);
                                    ssa_slots.insert(blk_arg.ssa_name.clone(), vec![*next_slot]);
                                    *next_slot += 1;
                                    slot_shapes.push(sh);
                                }
                            }
                        }
                        let mut nested_outputs = Vec::new();
                        lower_region_operations(
                            nested_reg,
                            fn_map,
                            sdy_meshes,
                            ssa_slots,
                            tuple_slots,
                            slot_shapes,
                            next_slot,
                            bundles,
                            &mut nested_outputs,
                            primary_op,
                        );
                        for (res_idx, res) in op.results.iter().enumerate() {
                            let slots: Vec<usize> = if res.count > 1 {
                                nested_outputs.clone()
                            } else {
                                nested_outputs.get(res_idx).copied().into_iter().collect()
                            };
                            ssa_slots.insert(res.name.clone(), slots);
                        }
                    }
                }
                AstOpKind::SdyShardingConstraint
                | AstOpKind::SdyDataFlow
                | AstOpKind::BarrierOrToken => {
                    let in_slot = op
                        .operands
                        .first()
                        .and_then(|o| resolve_ssa_slot(ssa_slots, o))
                        .unwrap_or(0);
                    for res in &op.results {
                        ssa_slots.insert(res.name.clone(), vec![in_slot]);
                    }
                }
                _ => {
                    lower_single_mlir_operation(
                        op,
                        sdy_meshes,
                        ssa_slots,
                        slot_shapes,
                        next_slot,
                        bundles,
                        primary_op,
                    );
                }
            }
        }
    }
}

/// Lowers a single hardware-evaluable [`AstOperation`] into one or more [`TpuInstructionBundle`]s.
///
/// # Arguments
///
/// * `op` - [`AstOperation`] node to lower.
/// * `sdy_meshes` - Module-level Shardy mesh table for mesh-axis collective resolution.
/// * `ssa_slots` - Map from SSA variable name to allocated register slot indices.
/// * `slot_shapes` - Shapes indexed by register slot.
/// * `next_slot` - Next available register slot counter.
/// * `bundles` - Output instruction bundle list.
/// * `primary_op` - Primary [`TpuOpCode`] tracker.
#[allow(clippy::too_many_lines)]
pub(super) fn lower_single_mlir_operation(
    op: &AstOperation,
    sdy_meshes: &BTreeMap<String, SdyMeshAttr>,
    ssa_slots: &mut BTreeMap<String, Vec<usize>>,
    slot_shapes: &mut Vec<Shape>,
    next_slot: &mut usize,
    bundles: &mut Vec<TpuInstructionBundle>,
    primary_op: &mut TpuOpCode,
) {
    let custom_target_preview = op
        .attributes
        .get("call_target_name")
        .and_then(MlirAttribute::as_str)
        .unwrap_or("");
    let canonical_gspmd_target = match custom_target_preview {
        "Sharding" => Some("Sharding"),
        "SPMDFullToShardShape" | "xla.sdy.GlobalToLocalShape" => Some("SPMDFullToShardShape"),
        "SPMDShardToFullShape" | "xla.sdy.LocalToGlobalShape" => Some("SPMDShardToFullShape"),
        _ => None,
    };
    let is_gspmd_annotation = canonical_gspmd_target.is_some();
    let mut opcode = if is_gspmd_annotation {
        TpuOpCode::Identity
    } else {
        match &op.op_kind {
            AstOpKind::HardwareOp(hw) => *hw,
            AstOpKind::MosaicDmaStart
            | AstOpKind::MosaicDmaWait
            | AstOpKind::MosaicSemaphore(_)
            | AstOpKind::Call(_) => TpuOpCode::CustomCall,
            _ => TpuOpCode::Identity,
        }
    };
    *primary_op = opcode;

    let mut operand_slots: Vec<usize> = op
        .operands
        .iter()
        .filter_map(|opnd| resolve_ssa_slot(ssa_slots, opnd))
        .collect();
    if operand_slots.is_empty() && opcode.arity() > 0 {
        while slot_shapes.len() < opcode.arity() {
            slot_shapes.push(default_f32_vec4_shape());
        }
        *next_slot = slot_shapes.len();
        operand_slots = (0..opcode.arity()).collect();
    }

    let in_shapes: Vec<Shape> = operand_slots
        .iter()
        .filter_map(|&s| slot_shapes.get(s).cloned())
        .collect();
    let out_shape = op
        .signature
        .results
        .first()
        .and_then(MlirType::to_shape)
        .or_else(|| match op.attributes.get("value") {
            Some(MlirAttribute::DenseElements(de)) => {
                de.tensor_type.as_ref().map(RankedTensorType::to_shape)
            }
            Some(MlirAttribute::BorrowedDenseSlab { tensor_type, .. }) => {
                tensor_type.as_ref().map(RankedTensorType::to_shape)
            }
            _ => None,
        })
        .or_else(|| op.signature.inputs.last().and_then(MlirType::to_shape))
        .or_else(|| in_shapes.first().cloned())
        .unwrap_or_else(default_f32_vec4_shape);

    let mut attrs = build_instruction_attrs_from_ast(op, sdy_meshes, &in_shapes, &out_shape);
    if let Some(canon_target) = canonical_gspmd_target {
        attrs.custom_call_target = String::from(canon_target);
    }
    if opcode == TpuOpCode::ReduceMax {
        attrs.reduce_op_kind = crate::types::CollectiveReductionOp::Max;
    } else if opcode == TpuOpCode::ReduceMin {
        attrs.reduce_op_kind = crate::types::CollectiveReductionOp::Min;
    }
    if let Some(r_kind) = parser::extract_region_reduction_kind(&op.regions) {
        attrs.reduce_op_kind = r_kind;
    }
    if opcode == TpuOpCode::Scatter && !op.regions.is_empty() {
        attrs.scatter_overwrite = parser::region_is_scatter_overwrite(&op.regions);
    }
    let total_results = op
        .results
        .iter()
        .map(|r| r.count.max(1))
        .sum::<usize>()
        .max(1);
    if total_results > 1 {
        for r_idx in 1..total_results {
            let extra_sh = op
                .signature
                .results
                .get(r_idx)
                .and_then(MlirType::to_shape)
                .unwrap_or_else(|| out_shape.clone());
            attrs.extra_output_shapes.push(extra_sh);
        }
    }

    if op.mnemonic == "exp2" {
        let in_slot = operand_slots.first().copied().unwrap_or(0);
        let const_slot = *next_slot;
        *next_slot += 1;
        slot_shapes.push(out_shape.clone());
        let elem_cnt = out_shape.element_count().max(1);
        let pc_c = u32::try_from(bundles.len()).unwrap_or(0);
        bundles.push(TpuInstructionBundle {
            pc_offset: pc_c,
            opcode: TpuOpCode::Constant,
            operand_slots: Vec::new(),
            output_slot: const_slot,
            sync_flag_id: pc_c + 1,
            attrs: InstructionAttrs {
                output_shape: Some(out_shape.clone()),
                constant_bytes: out_shape
                    .element_type
                    .pack_from_f64_slice(&vec![2.0_f64; elem_cnt]),
                ..InstructionAttrs::default()
            },
        });
        opcode = TpuOpCode::Pow;
        *primary_op = TpuOpCode::Pow;
        operand_slots = vec![const_slot, in_slot];
        attrs.input_shapes = vec![out_shape.clone(), out_shape.clone()];
    } else if op.mnemonic == "log2" {
        let in_slot = operand_slots.first().copied().unwrap_or(0);
        let log_slot = *next_slot;
        *next_slot += 1;
        slot_shapes.push(out_shape.clone());
        let pc_l = u32::try_from(bundles.len()).unwrap_or(0);
        bundles.push(TpuInstructionBundle {
            pc_offset: pc_l,
            opcode: TpuOpCode::Log,
            operand_slots: vec![in_slot],
            output_slot: log_slot,
            sync_flag_id: pc_l + 1,
            attrs: InstructionAttrs {
                input_shapes: vec![out_shape.clone()],
                output_shape: Some(out_shape.clone()),
                ..InstructionAttrs::default()
            },
        });
        let const_slot = *next_slot;
        *next_slot += 1;
        slot_shapes.push(out_shape.clone());
        let elem_cnt = out_shape.element_count().max(1);
        let pc_c = u32::try_from(bundles.len()).unwrap_or(0);
        bundles.push(TpuInstructionBundle {
            pc_offset: pc_c,
            opcode: TpuOpCode::Constant,
            operand_slots: Vec::new(),
            output_slot: const_slot,
            sync_flag_id: pc_c + 1,
            attrs: InstructionAttrs {
                output_shape: Some(out_shape.clone()),
                constant_bytes: out_shape
                    .element_type
                    .pack_from_f64_slice(&vec![std::f64::consts::LOG2_E; elem_cnt]),
                ..InstructionAttrs::default()
            },
        });
        opcode = TpuOpCode::MulF32;
        *primary_op = TpuOpCode::MulF32;
        operand_slots = vec![log_slot, const_slot];
        attrs.input_shapes = vec![out_shape.clone(), out_shape.clone()];
    }

    let mut allocated_slots = Vec::with_capacity(total_results);
    if let Some(canon_target) = canonical_gspmd_target.filter(|_| total_results > 1) {
        let shared_sharding = attrs.sharding_spec;
        for r_idx in 0..total_results {
            let out_slot = *next_slot;
            *next_slot += 1;
            let r_shape = op
                .signature
                .results
                .get(r_idx)
                .and_then(MlirType::to_shape)
                .unwrap_or_else(|| out_shape.clone());
            let src_slot = operand_slots
                .get(r_idx)
                .or_else(|| operand_slots.first())
                .copied()
                .unwrap_or(0);
            let src_shape = in_shapes
                .get(r_idx)
                .cloned()
                .unwrap_or_else(|| r_shape.clone());
            let pc = u32::try_from(bundles.len()).unwrap_or(0);
            bundles.push(TpuInstructionBundle {
                pc_offset: pc,
                opcode: TpuOpCode::Identity,
                operand_slots: vec![src_slot],
                output_slot: out_slot,
                sync_flag_id: pc + 1,
                attrs: InstructionAttrs {
                    input_shapes: vec![src_shape],
                    output_shape: Some(r_shape.clone()),
                    custom_call_target: String::from(canon_target),
                    sharding_spec: shared_sharding.clone(),
                    ..InstructionAttrs::default()
                },
            });
            slot_shapes.push(r_shape);
            allocated_slots.push(out_slot);
        }
    } else {
        let first_out_slot = *next_slot;
        let pc = u32::try_from(bundles.len()).unwrap_or(0);
        bundles.push(TpuInstructionBundle {
            pc_offset: pc,
            opcode,
            operand_slots,
            output_slot: first_out_slot,
            sync_flag_id: pc + 1,
            attrs,
        });
        for r_idx in 0..total_results {
            let out_slot = *next_slot;
            *next_slot += 1;
            let r_shape = op
                .signature
                .results
                .get(r_idx)
                .and_then(MlirType::to_shape)
                .unwrap_or_else(|| out_shape.clone());
            slot_shapes.push(r_shape);
            allocated_slots.push(out_slot);
        }
    }

    let mut cursor_idx = 0_usize;
    for res in &op.results {
        let cnt = res.count.max(1);
        let slice = allocated_slots
            .get(cursor_idx..cursor_idx + cnt)
            .unwrap_or(&allocated_slots)
            .to_vec();
        ssa_slots.insert(res.name.clone(), slice);
        cursor_idx += cnt;
    }
}
