//! `InstructionAttrs` extraction, sort comparator detection, HLO lowering, and AST verifier.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Extracts a `Vec<usize>` attribute from `attrs` by `key`.
///
/// # Arguments
///
/// * `attrs` - Parsed operation attribute map.
/// * `key` - Attribute key name to look up.
#[must_use]
pub(super) fn attr_usize_vec(attrs: &BTreeMap<String, MlirAttribute>, key: &str) -> Vec<usize> {
    attrs
        .get(key)
        .map_or_else(Vec::new, MlirAttribute::as_usize_vec)
}

/// Extracts a single `usize` attribute from `attrs` by `key`.
///
/// # Arguments
///
/// * `attrs` - Parsed operation attribute map.
/// * `key` - Attribute key name to look up.
#[must_use]
pub(super) fn attr_usize(attrs: &BTreeMap<String, MlirAttribute>, key: &str) -> usize {
    attrs
        .get(key)
        .and_then(MlirAttribute::as_usize)
        .unwrap_or(0)
}

/// Recognizes canonical `stablehlo.compare` (`LT`/`LE` ascending or `GT`/`GE` descending) total-order comparator regions inside `stablehlo.sort` directly from the parsed
///
/// [`AstRegion`], avoiding nested `sub_computations` lowering and middle-end pass traversal overhead.
///
/// # Arguments
///
/// * `region` - Nested comparator [`AstRegion`] attached to a `stablehlo.sort` operation.
pub(super) fn detect_canonical_sort_comparator_kind(
    region: &AstRegion,
) -> Option<opcode::SortComparatorKind> {
    let entry_blk = region.blocks.first()?;
    let mut saw_compare = false;
    let mut descending = false;
    let mut decided = false;
    for sub_op in &entry_blk.operations {
        let is_cmp = sub_op.mnemonic == "compare"
            || matches!(
                sub_op.op_kind,
                AstOpKind::HardwareOp(
                    TpuOpCode::CompareLt | TpuOpCode::CompareGt | TpuOpCode::CompareEq
                )
            );
        if is_cmp {
            saw_compare = true;
            if !decided {
                if let Some(MlirAttribute::ComparisonDirection(dir)) =
                    sub_op.attributes.get("comparison_direction")
                {
                    if matches!(dir.as_str(), "GT" | "GE") {
                        descending = true;
                        decided = true;
                    } else if matches!(dir.as_str(), "LT" | "LE") {
                        descending = false;
                        decided = true;
                    }
                } else if matches!(sub_op.op_kind, AstOpKind::HardwareOp(TpuOpCode::CompareGt)) {
                    descending = true;
                    decided = true;
                } else if matches!(sub_op.op_kind, AstOpKind::HardwareOp(TpuOpCode::CompareLt)) {
                    descending = false;
                    decided = true;
                }
            }
        }
    }
    saw_compare.then_some(if descending {
        opcode::SortComparatorKind::DescendingTotalOrder
    } else {
        opcode::SortComparatorKind::AscendingTotalOrder
    })
}

/// Extracts [`InstructionAttrs`] from a parsed [`AstOperation`]'s strongly-typed [`MlirAttribute`]s.
///
/// # Arguments
///
/// * `op` - Source [`AstOperation`] node.
/// * `sdy_meshes` - Module-level Shardy mesh table for mesh-axis collective resolution.
/// * `in_shapes` - Resolved input operand [`Shape`]s.
/// * `out_shape` - Resolved primary output [`Shape`].
#[allow(clippy::too_many_lines)]
pub(super) fn build_instruction_attrs_from_ast(
    op: &AstOperation,
    sdy_meshes: &BTreeMap<String, SdyMeshAttr>,
    in_shapes: &[Shape],
    out_shape: &Shape,
) -> InstructionAttrs {
    let mut broadcast_dims = op
        .attributes
        .get("broadcast_dimensions")
        .or_else(|| op.attributes.get("dims"))
        .map_or_else(Vec::new, MlirAttribute::as_usize_vec);
    let in_rank = in_shapes.first().map_or(usize::MAX, Shape::rank);
    if op.mnemonic == "broadcast" && broadcast_dims.is_empty() && in_rank <= out_shape.rank() {
        let lead = out_shape.rank() - in_rank;
        broadcast_dims = (lead..out_shape.rank()).collect();
    }
    let mut attrs = InstructionAttrs {
        input_shapes: in_shapes.to_vec(),
        output_shape: Some(out_shape.clone()),
        permutation: op
            .attributes
            .get("permutation")
            .or_else(|| op.attributes.get("dims"))
            .map_or_else(Vec::new, MlirAttribute::as_usize_vec),
        broadcast_dims,
        replica_groups: op
            .attributes
            .get("replica_groups")
            .map_or_else(Vec::new, |attr| attr.to_replica_groups(sdy_meshes)),
        reduce_dims: attr_usize_vec(&op.attributes, "dimensions"),
        iota_dim: op
            .attributes
            .get("iota_dimension")
            .or_else(|| op.attributes.get("dim"))
            .and_then(MlirAttribute::as_usize)
            .unwrap_or(0),
        concat_dim: op
            .attributes
            .get("dimension")
            .or_else(|| op.attributes.get("dim"))
            .or_else(|| op.attributes.get("all_gather_dim"))
            .or_else(|| op.attributes.get("scatter_dimension"))
            .or_else(|| op.attributes.get("concat_dimension"))
            .and_then(MlirAttribute::as_usize)
            .unwrap_or(0),
        slice_starts: attr_usize_vec(&op.attributes, "start_indices"),
        slice_limits: attr_usize_vec(&op.attributes, "limit_indices"),
        slice_strides: attr_usize_vec(&op.attributes, "strides"),
        window_dims: attr_usize_vec(&op.attributes, "window_dimensions"),
        window_strides: attr_usize_vec(&op.attributes, "window_strides"),
        pad_edge_low: attr_usize_vec(&op.attributes, "edge_padding_low"),
        pad_edge_high: attr_usize_vec(&op.attributes, "edge_padding_high"),
        pad_interior: attr_usize_vec(&op.attributes, "interior_padding"),
        lhs_dilation: attr_usize_vec(&op.attributes, "lhs_dilation"),
        rhs_dilation: attr_usize_vec(&op.attributes, "rhs_dilation"),
        feature_group_count: attr_usize(&op.attributes, "feature_group_count").max(1),
        batch_group_count: attr_usize(&op.attributes, "batch_group_count").max(1),
        gather_index_vector_dim: attr_usize(&op.attributes, "index_vector_dim"),
        gather_slice_sizes: attr_usize_vec(&op.attributes, "slice_sizes"),
        collapsed_slice_dims: attr_usize_vec(&op.attributes, "collapsed_slice_dims"),
        gather_offset_dims: attr_usize_vec(&op.attributes, "offset_dims"),
        gather_start_index_map: attr_usize_vec(&op.attributes, "start_index_map"),
        gather_operand_batching_dims: attr_usize_vec(&op.attributes, "operand_batching_dims"),
        gather_start_indices_batching_dims: attr_usize_vec(
            &op.attributes,
            "start_indices_batching_dims",
        ),
        scatter_update_window_dims: attr_usize_vec(&op.attributes, "update_window_dims"),
        scatter_inserted_window_dims: attr_usize_vec(&op.attributes, "inserted_window_dims"),
        scatter_dims_to_operand_dims: attr_usize_vec(
            &op.attributes,
            "scatter_dims_to_operand_dims",
        ),
        scatter_input_batching_dims: attr_usize_vec(&op.attributes, "input_batching_dims"),
        scatter_indices_batching_dims: attr_usize_vec(
            &op.attributes,
            "scatter_indices_batching_dims",
        ),
        scatter_index_vector_dim: attr_usize(&op.attributes, "index_vector_dim"),
        custom_call_target: op
            .attributes
            .get("call_target_name")
            .and_then(MlirAttribute::as_str)
            .map_or_else(String::new, String::from),
        sharding_spec: op
            .attributes
            .get("sdy.sharding")
            .or_else(|| op.attributes.get("mhlo.sharding"))
            .map_or_else(String::new, MlirAttribute::to_mlir_string),
        comparison_direction: match op.attributes.get("comparison_direction") {
            Some(MlirAttribute::ComparisonDirection(dir)) => String::from(dir.as_str()),
            _ => String::new(),
        },
        ..InstructionAttrs::default()
    };

    let is_sort_op = matches!(op.op_kind, AstOpKind::HardwareOp(TpuOpCode::Sort));
    let empty_fn_map = BTreeMap::new();
    for nested_reg in &op.regions {
        if is_sort_op && let Some(comp_kind) = detect_canonical_sort_comparator_kind(nested_reg) {
            attrs.sort_comparator = Some(comp_kind);
            attrs.comparison_direction = String::from(if comp_kind.is_descending() {
                "GT"
            } else {
                "LT"
            });
            continue;
        }
        let mut sub_ssa = BTreeMap::new();
        let mut sub_tuples = BTreeMap::new();
        let mut sub_shapes = in_shapes.to_vec();
        let mut sub_next = sub_shapes.len();
        for entry_blk in nested_reg.blocks.iter().take(1) {
            for (arg_idx, blk_arg) in entry_blk.arguments.iter().enumerate() {
                sub_ssa.insert(blk_arg.ssa_name.clone(), vec![arg_idx]);
            }
        }
        let mut sub_bundles = Vec::new();
        let mut sub_outputs = Vec::new();
        let mut sub_prim = TpuOpCode::Identity;
        lower_region_operations(
            nested_reg,
            &empty_fn_map,
            sdy_meshes,
            &mut sub_ssa,
            &mut sub_tuples,
            &mut sub_shapes,
            &mut sub_next,
            &mut sub_bundles,
            &mut sub_outputs,
            &mut sub_prim,
        );
        attrs.sub_computations.push(sub_bundles);
    }
    let cdims = attr_usize_vec(&op.attributes, "conv_dims");
    if let [ib, inf, kif, kof, ob, of_] = cdims.as_slice() {
        attrs.conv_dim_numbers = Some([*ib, *inf, *kif, *kof, *ob, *of_]);
        attrs.conv_input_spatial_dims = attr_usize_vec(&op.attributes, "input_spatial_dims");
        attrs.conv_kernel_spatial_dims = attr_usize_vec(&op.attributes, "kernel_spatial_dims");
        attrs.conv_output_spatial_dims = attr_usize_vec(&op.attributes, "output_spatial_dims");
    }
    let mut pflat = attr_usize_vec(&op.attributes, "padding_flat");
    if pflat.is_empty() {
        pflat = attr_usize_vec(&op.attributes, "padding");
    }
    if pflat.len() >= 2 && attrs.pad_edge_low.is_empty() {
        for pair in pflat.chunks_exact(2) {
            attrs.pad_edge_low.push(pair.first().copied().unwrap_or(0));
            attrs.pad_edge_high.push(pair.get(1).copied().unwrap_or(0));
        }
    }
    if let Some(cid) = op
        .attributes
        .get("channel_id")
        .and_then(MlirAttribute::as_usize)
    {
        attrs.send_recv_channel_id = i64::try_from(cid).unwrap_or(0);
    }

    match op.attributes.get("value") {
        Some(MlirAttribute::BorrowedDenseSlab { slab, tensor_type }) => {
            let out_sh = tensor_type
                .as_ref()
                .map_or_else(|| out_shape.clone(), RankedTensorType::to_shape);
            attrs.output_shape = Some(out_sh.clone());
            if out_sh.element_count() == 0 {
                attrs.constant_bytes = Vec::new();
            } else {
                attrs.constant_slab = Some(slab.clone());
            }
        }
        Some(MlirAttribute::DenseElements(de)) => {
            let out_sh = de
                .tensor_type
                .as_ref()
                .map_or_else(|| out_shape.clone(), RankedTensorType::to_shape);
            let elem_type = out_sh.element_type;
            attrs.output_shape = Some(out_sh.clone());
            if out_sh.element_count() == 0 {
                attrs.constant_bytes = Vec::new();
            } else if let Some(raw) = &de.raw_bytes {
                if raw.len() >= ZERO_COPY_DENSE_SLAB_MIN_BYTES {
                    attrs.constant_slab = Some(AlignedTensorSlab::from_slice(raw));
                } else {
                    attrs.constant_bytes.clone_from(raw);
                }
            } else {
                let count = out_sh.element_count().max(de.values_f64.len());
                let expanded = if de.values_f64.len() == 1 && count > 1 {
                    vec![de.values_f64.first().copied().unwrap_or(0.0); count]
                } else {
                    de.values_f64.clone()
                };
                let packed = elem_type.pack_from_f64_slice(&expanded);
                if packed.len() >= ZERO_COPY_DENSE_SLAB_MIN_BYTES {
                    attrs.constant_slab = Some(AlignedTensorSlab::from_vec(packed));
                } else {
                    attrs.constant_bytes = packed;
                }
            }
        }
        _ => {}
    }
    if let Some(MlirAttribute::DotDimensionNumbers(dot)) =
        op.attributes.get("dot_dimension_numbers")
    {
        attrs
            .dot_lhs_contracting_dims
            .clone_from(&dot.lhs_contracting_dimensions);
        attrs
            .dot_rhs_contracting_dims
            .clone_from(&dot.rhs_contracting_dimensions);
        attrs
            .dot_lhs_batch_dims
            .clone_from(&dot.lhs_batching_dimensions);
        attrs
            .dot_rhs_batch_dims
            .clone_from(&dot.rhs_batching_dimensions);
    }
    if attrs.dot_lhs_contracting_dims.is_empty() {
        attrs.dot_lhs_contracting_dims = op
            .attributes
            .get("lhs_contracting_dims")
            .or_else(|| op.attributes.get("lhs_contracting_dimensions"))
            .map_or_else(Vec::new, MlirAttribute::as_usize_vec);
    }
    if attrs.dot_rhs_contracting_dims.is_empty() {
        attrs.dot_rhs_contracting_dims = op
            .attributes
            .get("rhs_contracting_dims")
            .or_else(|| op.attributes.get("rhs_contracting_dimensions"))
            .map_or_else(Vec::new, MlirAttribute::as_usize_vec);
    }
    if attrs.dot_lhs_batch_dims.is_empty() {
        attrs.dot_lhs_batch_dims = op
            .attributes
            .get("lhs_batching_dims")
            .or_else(|| op.attributes.get("lhs_batching_dimensions"))
            .map_or_else(Vec::new, MlirAttribute::as_usize_vec);
    }
    if attrs.dot_rhs_batch_dims.is_empty() {
        attrs.dot_rhs_batch_dims = op
            .attributes
            .get("rhs_batching_dims")
            .or_else(|| op.attributes.get("rhs_batching_dimensions"))
            .map_or_else(Vec::new, MlirAttribute::as_usize_vec);
    }
    for attr_val in op.attributes.values() {
        match attr_val {
            MlirAttribute::GatherDimensionNumbers(gdn) => {
                attrs.gather_offset_dims.clone_from(&gdn.offset_dims);
                attrs
                    .collapsed_slice_dims
                    .clone_from(&gdn.collapsed_slice_dims);
                attrs
                    .gather_operand_batching_dims
                    .clone_from(&gdn.operand_batching_dims);
                attrs
                    .gather_start_indices_batching_dims
                    .clone_from(&gdn.start_indices_batching_dims);
                attrs
                    .gather_start_index_map
                    .clone_from(&gdn.start_index_map);
                attrs.gather_index_vector_dim = gdn.index_vector_dim;
            }
            MlirAttribute::ScatterDimensionNumbers(sdn) => {
                attrs
                    .scatter_update_window_dims
                    .clone_from(&sdn.update_window_dims);
                attrs
                    .scatter_inserted_window_dims
                    .clone_from(&sdn.inserted_window_dims);
                attrs
                    .scatter_input_batching_dims
                    .clone_from(&sdn.input_batching_dims);
                attrs
                    .scatter_indices_batching_dims
                    .clone_from(&sdn.scatter_indices_batching_dims);
                attrs
                    .scatter_dims_to_operand_dims
                    .clone_from(&sdn.scatter_dims_to_operand_dims);
                attrs.scatter_index_vector_dim = sdn.index_vector_dim;
            }
            _ => {}
        }
    }
    let in_elem_type = in_shapes
        .first()
        .map_or(out_shape.element_type, |s| s.element_type);
    let prec_levels = op
        .attributes
        .get("precision_config")
        .or_else(|| op.attributes.get("precision"))
        .map_or_else(Vec::new, MlirAttribute::as_precision_levels);
    attrs.precision_mode = PrecisionLevel::to_precision_mode(&prec_levels, in_elem_type);
    attrs
}

/// Lowers a secondary [`HloComputationAst`] (such as a `while` body/condition, `conditional` branch,
/// or `fusion`/`call` target) into a sequence of [`TpuInstructionBundle`]s.
///
/// # Arguments
///
/// * `sub_comp` - Secondary [`HloComputationAst`] to lower.
/// * `caller_op_slots` - Register slot indices passed as arguments by the caller instruction.
/// * `slot_shapes` - Mutable register slot [`Shape`] table.
/// * `next_slot` - Mutable register slot counter.
#[must_use]
pub(super) fn lower_hlo_subcomputation_bundles(
    sub_comp: &HloComputationAst,
    caller_op_slots: &[usize],
    slot_shapes: &mut Vec<Shape>,
    next_slot: &mut usize,
) -> (Vec<TpuInstructionBundle>, usize) {
    let mut local_slots: BTreeMap<String, usize> = BTreeMap::new();
    let mut sub_bundles = Vec::new();
    let mut last_out_slot = caller_op_slots.first().copied().unwrap_or(0);
    for sub_inst in &sub_comp.instructions {
        if let AstOpKind::Parameter { index } = sub_inst.op_kind {
            let p_idx = sub_inst.parameter_index.unwrap_or(index);
            let mapped_slot = caller_op_slots.get(p_idx).copied().unwrap_or(last_out_slot);
            local_slots.insert(sub_inst.name.clone(), mapped_slot);
            last_out_slot = mapped_slot;
        }
        if let AstOpKind::HardwareOp(sub_op) = sub_inst.op_kind {
            let sub_opnds: Vec<usize> = sub_inst
                .operands
                .iter()
                .filter_map(|n| local_slots.get(n).copied())
                .collect();
            let in_sh: Vec<Shape> = sub_opnds
                .iter()
                .filter_map(|&s| slot_shapes.get(s).cloned())
                .collect();
            let out_sh = sub_inst
                .result_type
                .to_shape()
                .unwrap_or_else(default_f32_vec4_shape);
            let sub_in_elem = in_sh
                .first()
                .map_or(out_sh.element_type, |s| s.element_type);
            let sub_prec = sub_inst
                .extra_attrs
                .get("precision_config")
                .or_else(|| sub_inst.extra_attrs.get("precision"))
                .map_or_else(Vec::new, MlirAttribute::as_precision_levels);
            let sub_attrs = InstructionAttrs {
                input_shapes: in_sh,
                output_shape: Some(out_sh.clone()),
                reduce_dims: sub_inst.dimensions.clone(),
                permutation: sub_inst.dimensions.clone(),
                broadcast_dims: sub_inst.dimensions.clone(),
                dot_lhs_contracting_dims: sub_inst.dot_dims.lhs_contracting_dimensions.clone(),
                dot_rhs_contracting_dims: sub_inst.dot_dims.rhs_contracting_dimensions.clone(),
                dot_lhs_batch_dims: sub_inst.dot_dims.lhs_batching_dimensions.clone(),
                dot_rhs_batch_dims: sub_inst.dot_dims.rhs_batching_dimensions.clone(),
                precision_mode: PrecisionLevel::to_precision_mode(&sub_prec, sub_in_elem),
                ..InstructionAttrs::default()
            };
            let out_slot = *next_slot;
            *next_slot += 1;
            slot_shapes.push(out_sh);
            local_slots.insert(sub_inst.name.clone(), out_slot);
            last_out_slot = out_slot;
            let pc = u32::try_from(sub_bundles.len()).unwrap_or(0);
            sub_bundles.push(TpuInstructionBundle {
                pc_offset: pc,
                opcode: sub_op,
                operand_slots: sub_opnds,
                output_slot: out_slot,
                sync_flag_id: pc + 1,
                attrs: sub_attrs,
            });
        }
    }
    (sub_bundles, last_out_slot)
}

/// Lowers parsed textual XLA HLO [`HloComputationAst`]s into a [`ParsedHloModule`].
///
/// # Arguments
///
/// * `ast` - Parsed [`AstModule`] containing XLA HLO computations.
#[allow(clippy::too_many_lines)]
pub(super) fn lower_hlo_computations(ast: &AstModule) -> ParsedHloModule {
    let comp_map: BTreeMap<&str, &HloComputationAst> = ast
        .hlo_computations
        .iter()
        .map(|c| (c.name.as_str(), c))
        .collect();

    let mut parameter_shapes = Vec::new();
    let mut output_shapes = Vec::new();
    let mut inst_slots: BTreeMap<String, usize> = BTreeMap::new();
    let mut tuple_slots: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut slot_shapes: Vec<Shape> = Vec::new();
    let mut next_slot = 0_usize;
    let mut bundles = Vec::new();
    let mut output_slots = Vec::new();
    let mut primary_op = TpuOpCode::Identity;

    for comp in ast.hlo_computations.iter().filter(|c| c.is_entry) {
        for inst in &comp.instructions {
            match &inst.op_kind {
                AstOpKind::Parameter { .. } => {
                    let sh = inst
                        .result_type
                        .to_shape()
                        .unwrap_or_else(default_f32_vec4_shape);
                    inst_slots.insert(inst.name.clone(), next_slot);
                    next_slot += 1;
                    slot_shapes.push(sh.clone());
                    parameter_shapes.push(sh);
                }
                AstOpKind::Tuple => {
                    let members: Vec<usize> = inst
                        .operands
                        .iter()
                        .filter_map(|op_name| inst_slots.get(op_name).copied())
                        .collect();
                    tuple_slots.insert(inst.name.clone(), members.clone());
                    for &first_slot in members.iter().take(1) {
                        inst_slots.insert(inst.name.clone(), first_slot);
                    }
                    if inst.is_root {
                        output_slots.extend(members.iter().copied());
                        output_shapes
                            .extend(members.iter().filter_map(|&s| slot_shapes.get(s).cloned()));
                    }
                }
                AstOpKind::GetTupleElement { index } => {
                    let idx = inst.tuple_index.unwrap_or(*index);
                    let tuple_member = inst
                        .operands
                        .first()
                        .and_then(|op_name| tuple_slots.get(op_name))
                        .and_then(|members| members.get(idx).copied());
                    let direct_slot = inst
                        .operands
                        .first()
                        .and_then(|op_name| inst_slots.get(op_name).copied());
                    let resolved = tuple_member.or(direct_slot).unwrap_or(0);
                    inst_slots.insert(inst.name.clone(), resolved);
                    if inst.is_root {
                        output_slots.push(resolved);
                        output_shapes.extend(slot_shapes.get(resolved).cloned());
                    }
                }
                _ => {
                    let mut opcode = match &inst.op_kind {
                        AstOpKind::HardwareOp(hw) => *hw,
                        AstOpKind::While => TpuOpCode::While,
                        _ => TpuOpCode::Conditional,
                    };
                    let mut op_slots: Vec<usize> = inst
                        .operands
                        .iter()
                        .filter_map(|op_name| inst_slots.get(op_name).copied())
                        .collect();
                    if op_slots.is_empty() && opcode.arity() > 0 {
                        op_slots = (0..opcode.arity()).collect();
                    }

                    // Resolve sub-computation `to_apply=%reducer`, `calls=%sub`, or `body`/`condition`
                    let mut reduce_op_kind = crate::types::CollectiveReductionOp::Sum;
                    let mut sub_computations = Vec::new();
                    for sub_comp in inst
                        .called_computations
                        .values()
                        .filter_map(|sub_name| comp_map.get(sub_name.as_str()))
                    {
                        for sub_inst in &sub_comp.instructions {
                            match sub_inst.opcode.as_str() {
                                "maximum" | "max" => {
                                    reduce_op_kind = crate::types::CollectiveReductionOp::Max;
                                    opcode = TpuOpCode::ReduceMax;
                                }
                                "minimum" | "min" => {
                                    reduce_op_kind = crate::types::CollectiveReductionOp::Min;
                                    opcode = TpuOpCode::ReduceMin;
                                }
                                "multiply" | "mul" => {
                                    reduce_op_kind = crate::types::CollectiveReductionOp::Product;
                                }
                                "and" => {
                                    opcode = TpuOpCode::And;
                                }
                                "or" => {
                                    opcode = TpuOpCode::Or;
                                }
                                "xor" => {
                                    opcode = TpuOpCode::XorBytes;
                                }
                                _ => {}
                            }
                        }
                        let (sb, _) = lower_hlo_subcomputation_bundles(
                            sub_comp,
                            &op_slots,
                            &mut slot_shapes,
                            &mut next_slot,
                        );
                        sub_computations.push(sb);
                    }
                    primary_op = opcode;

                    let in_shapes: Vec<Shape> = op_slots
                        .iter()
                        .filter_map(|&s| slot_shapes.get(s).cloned())
                        .collect();
                    let out_shape = inst
                        .result_type
                        .to_shape()
                        .unwrap_or_else(default_f32_vec4_shape);

                    let in_elem_type = in_shapes
                        .first()
                        .map_or(out_shape.element_type, |s| s.element_type);
                    let hlo_prec = inst
                        .extra_attrs
                        .get("precision_config")
                        .or_else(|| inst.extra_attrs.get("precision"))
                        .map_or_else(Vec::new, MlirAttribute::as_precision_levels);
                    let mut attrs = InstructionAttrs {
                        input_shapes: in_shapes,
                        output_shape: Some(out_shape.clone()),
                        reduce_dims: inst.dimensions.clone(),
                        permutation: inst.dimensions.clone(),
                        broadcast_dims: inst.dimensions.clone(),
                        dot_lhs_contracting_dims: inst.dot_dims.lhs_contracting_dimensions.clone(),
                        dot_rhs_contracting_dims: inst.dot_dims.rhs_contracting_dimensions.clone(),
                        dot_lhs_batch_dims: inst.dot_dims.lhs_batching_dimensions.clone(),
                        dot_rhs_batch_dims: inst.dot_dims.rhs_batching_dimensions.clone(),
                        custom_call_target: inst.custom_call_target.clone().unwrap_or_default(),
                        sharding_spec: inst.sharding.clone().unwrap_or_default(),
                        replica_groups: inst.replica_groups.clone(),
                        reduce_op_kind,
                        sub_computations,
                        precision_mode: PrecisionLevel::to_precision_mode(&hlo_prec, in_elem_type),
                        ..InstructionAttrs::default()
                    };
                    if let Some(win) = &inst.window {
                        attrs.window_dims.clone_from(&win.size);
                        attrs.window_strides.clone_from(&win.stride);
                    }
                    if !inst.slice_bounds.is_empty() {
                        attrs.slice_starts = inst.slice_bounds.iter().map(|&(s, _, _)| s).collect();
                        attrs.slice_limits = inst.slice_bounds.iter().map(|&(_, l, _)| l).collect();
                        attrs.slice_strides =
                            inst.slice_bounds.iter().map(|&(_, _, st)| st).collect();
                    }
                    if !inst.padding_config.is_empty() {
                        attrs.pad_edge_low =
                            inst.padding_config.iter().map(|&(l, _, _)| l).collect();
                        attrs.pad_edge_high =
                            inst.padding_config.iter().map(|&(_, h, _)| h).collect();
                        attrs.pad_interior =
                            inst.padding_config.iter().map(|&(_, _, i)| i).collect();
                    }
                    if let Some(MlirAttribute::DenseElements(de)) =
                        inst.extra_attrs.get("constant_values")
                    {
                        let slice = de
                            .values_f64
                            .get(..out_shape.element_count())
                            .unwrap_or(&de.values_f64);
                        attrs.constant_bytes = out_shape.element_type.pack_from_f64_slice(slice);
                    }

                    let out_slot = next_slot;
                    inst_slots.insert(inst.name.clone(), out_slot);
                    next_slot += 1;
                    slot_shapes.push(out_shape.clone());
                    let pc = u32::try_from(bundles.len()).unwrap_or(0);
                    bundles.push(TpuInstructionBundle {
                        pc_offset: pc,
                        opcode,
                        operand_slots: op_slots,
                        output_slot: out_slot,
                        sync_flag_id: pc + 1,
                        attrs,
                    });

                    if inst.is_root {
                        output_slots.push(out_slot);
                        output_shapes.push(out_shape);
                    }
                }
            }
        }
    }

    let has_explicit_entry = ast.hlo_computations.iter().any(|c| c.is_entry);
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

/// Populates fallback parameter/output shapes and bundles when lowering single-mnemonic or bare snippets.
///
/// # Arguments
///
/// * `has_explicit_entry` - Whether an explicit `func.func` or `ENTRY` computation was lowered.
/// * `primary_op` - Primary [`TpuOpCode`] resolved for the module.
/// * `parameter_shapes` - Input parameter [`Shape`] list.
/// * `output_shapes` - Output result [`Shape`] list.
/// * `slot_shapes` - Register slot [`Shape`] table.
/// * `bundles` - Lowered [`TpuInstructionBundle`] sequence.
/// * `output_slots` - Output register slot indices.
pub(super) fn finalize_lowered_module(
    has_explicit_entry: bool,
    primary_op: TpuOpCode,
    mut parameter_shapes: Vec<Shape>,
    mut output_shapes: Vec<Shape>,
    slot_shapes: &[Shape],
    mut bundles: Vec<TpuInstructionBundle>,
    mut output_slots: Vec<usize>,
) -> ParsedHloModule {
    if !has_explicit_entry {
        let default_shape = default_f32_vec4_shape();
        for _ in 0..primary_op.arity().max(1) {
            parameter_shapes.push(default_shape.clone());
        }
    }

    if output_shapes.is_empty() {
        for &slot in &output_slots {
            output_shapes.extend(slot_shapes.get(slot).cloned());
        }
        if output_shapes.is_empty() {
            output_shapes.push(
                parameter_shapes
                    .first()
                    .cloned()
                    .unwrap_or_else(default_f32_vec4_shape),
            );
        }
    }

    if bundles.is_empty() {
        let operand_slots: Vec<usize> = (0..parameter_shapes.len()).collect();
        let out_slot = parameter_shapes.len();
        bundles.push(TpuInstructionBundle {
            pc_offset: 0,
            opcode: primary_op,
            operand_slots,
            output_slot: out_slot,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                input_shapes: parameter_shapes.clone(),
                output_shape: output_shapes.first().cloned(),
                ..InstructionAttrs::default()
            },
        });
    }

    if output_slots.is_empty() {
        let last_slot = bundles
            .last()
            .map_or(parameter_shapes.len(), |b| b.output_slot);
        output_slots.push(last_slot);
    }

    ParsedHloModule {
        primary_op,
        parameter_shapes,
        output_shapes,
        bundles,
        output_slots,
    }
}

/// Strictly validates operand counts (`arity`) and operand element types for every operation in `ast`,
///
/// returning [`LibTpuError::ShapeInferenceError`] or [`LibTpuError::DialectVerificationError`] on mismatch.
///
/// # Arguments
///
/// * `ast` - Parsed [`AstModule`] to verify.
///
/// # Errors
///
/// Returns [`LibTpuError::ShapeInferenceError`] if an operation's operand count or input types violate its signature,
/// or [`LibTpuError::UndefinedSsaValue`] if an operand references an undefined SSA value.
pub fn verify_ast_module_semantics(ast: &AstModule) -> LibTpuResult<()> {
    for func in &ast.functions {
        let mut defined_ssa: std::collections::BTreeSet<String> =
            func.arguments.iter().map(|a| a.ssa_name.clone()).collect();
        verify_region_semantics(&func.body, &mut defined_ssa)?;
    }
    Ok(())
}

/// Recursively verifies SSA definitions, dialect constraints, and shape/arity rules inside an [`AstRegion`].
///
/// # Arguments
///
/// * `region` - [`AstRegion`] to verify.
/// * `defined_ssa` - Set of SSA variable names defined in the enclosing scope.
pub(super) fn verify_region_semantics(
    region: &AstRegion,
    defined_ssa: &mut std::collections::BTreeSet<String>,
) -> LibTpuResult<()> {
    for block in &region.blocks {
        for arg in &block.arguments {
            defined_ssa.insert(arg.ssa_name.clone());
        }
        for op in &block.operations {
            for opnd in &op.operands {
                if !defined_ssa.contains(&opnd.name) {
                    return Err(LibTpuError::UndefinedSsaValue {
                        name: opnd.name.clone(),
                        line: opnd.span.line,
                        column: opnd.span.column,
                    });
                }
            }
            if op.dialect == DialectKind::Sdy
                && op.mnemonic == "manual_computation"
                && op.regions.is_empty()
            {
                return Err(LibTpuError::DialectVerificationError {
                    dialect: String::from("sdy"),
                    op: String::from("manual_computation"),
                    reason: String::from("sdy.manual_computation requires a body region"),
                    line: op.span.line,
                    column: op.span.column,
                });
            }
            verify_operation_static_and_dynamic_types(op)?;
            for res in &op.results {
                defined_ssa.insert(res.name.clone());
            }
            for nested in &op.regions {
                let mut child_scope = defined_ssa.clone();
                verify_region_semantics(nested, &mut child_scope)?;
            }
        }
    }
    Ok(())
}

/// Parses a textual XLA HLO or MLIR source string into a unified [`AstModule`], binding any
/// zero-copy `borrowed_slabs` handles without copying payload bytes.
///
/// # Arguments
///
/// * `text` - Source text (MLIR or XLA HLO).
/// * `borrowed_slabs` - Zero-copy ref-counted [`crate::compiler::ast::AlignedTensorSlab`] table.
///
/// # Errors
///
/// Returns [`LibTpuError`] if lexing, recursive-descent parsing, or resource validation fails.
pub fn parse_unified_ast_module_with_slabs(
    text: &str,
    borrowed_slabs: &BTreeMap<String, AlignedTensorSlab>,
) -> LibTpuResult<AstModule> {
    HloLexer::validate_syntax(text)?;
    let spanned = HloLexer::tokenize_spanned(text);
    let is_hlo = spanned.iter().any(|st| {
        matches!(
            &st.token,
            HloToken::Ident(id) if id == "HloModule" || id == "ENTRY"
        )
    });
    if is_hlo {
        let mut hlo_parser = HloTextParser::new(&spanned);
        hlo_parser.parse_hlo_module()
    } else {
        parser::parse_mlir_ast_from_spanned_with_slabs(&spanned, borrowed_slabs)
    }
}

/// Parses a textual XLA HLO or MLIR source string into a unified [`AstModule`].
///
/// # Arguments
///
/// * `text` - Source text (MLIR or XLA HLO).
///
/// # Errors
///
/// Returns [`LibTpuError`] if lexing or recursive-descent parsing fails.
pub fn parse_unified_ast_module(text: &str) -> LibTpuResult<AstModule> {
    parse_unified_ast_module_with_slabs(text, &BTreeMap::new())
}
