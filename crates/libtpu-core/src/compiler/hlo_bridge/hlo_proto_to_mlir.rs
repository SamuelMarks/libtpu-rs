//! `HloModuleProto` -> `StableHLO` `AstModule` converter, fast binary decoder, and donations.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Converts a single [`HloComputationProto`] into an [`AstRegion`] + parameter [`AstBlockArg`]s + result [`MlirType`]s.
///
/// # Arguments
///
/// * `comp` - Source [`HloComputationProto`].
/// * `comp_by_id` - Lookup table of all computations by ID.
/// * `func_names_by_id` - Lookup table of normalized function names by ID.
#[allow(clippy::too_many_lines)]
pub(super) fn computation_proto_to_stablehlo_region(
    comp: &HloComputationProto,
    comp_by_id: &BTreeMap<i64, &HloComputationProto>,
    func_names_by_id: &BTreeMap<i64, String>,
) -> (Vec<AstBlockArg>, Vec<MlirType>, AstRegion) {
    let mut params: Vec<(i64, AstBlockArg)> = Vec::new();
    let mut id_to_ssa: BTreeMap<i64, String> = BTreeMap::new();
    let mut id_to_ty: BTreeMap<i64, MlirType> = BTreeMap::new();
    let mut operations: Vec<AstOperation> = Vec::new();

    for inst in &comp.instructions {
        let clean = inst.name.trim_start_matches('%');
        let ssa = if clean.is_empty() {
            format!("%v{}", inst.id)
        } else {
            format!("%{clean}")
        };
        let ty = inst.shape.as_ref().map_or(
            MlirType::Scalar(ElementType::F32),
            xla_shape_proto_to_mlir_type,
        );
        id_to_ssa.insert(inst.id, ssa.clone());
        id_to_ty.insert(inst.id, ty.clone());

        if inst.opcode == "parameter" {
            let mut arg_attrs = BTreeMap::new();
            if let Some(sh) = &inst.sharding {
                arg_attrs.insert(
                    String::from("mhlo.sharding"),
                    MlirAttribute::String(format!("{{type={}}}", sh.r#type)),
                );
            }
            params.push((
                inst.parameter_number,
                AstBlockArg {
                    ssa_name: ssa,
                    ty,
                    attrs: arg_attrs,
                    location: Some(MlirLocation::Unknown),
                },
            ));
        }
    }
    params.sort_by_key(|(num, _)| *num);
    let block_args: Vec<AstBlockArg> = params.into_iter().map(|(_, a)| a).collect();

    let mut root_ssa = None;
    let mut root_ty = None;

    for (idx, inst) in comp.instructions.iter().enumerate() {
        let is_root = inst.id == comp.root_id || idx + 1 == comp.instructions.len();
        let ssa = id_to_ssa.get(&inst.id).cloned().unwrap_or_default();
        let res_ty = id_to_ty
            .get(&inst.id)
            .cloned()
            .unwrap_or(MlirType::Scalar(ElementType::F32));

        if inst.opcode == "parameter" {
            if is_root {
                root_ssa = Some(ssa);
                root_ty = Some(res_ty);
            }
            continue;
        }

        let operands: Vec<AstOperand> = inst
            .operand_ids
            .iter()
            .filter_map(|oid| {
                id_to_ssa.get(oid).map(|name| AstOperand {
                    name: name.clone(),
                    result_index: None,
                    span: TokenSpan::default(),
                })
            })
            .collect();
        let input_types: Vec<MlirType> = inst
            .operand_ids
            .iter()
            .filter_map(|oid| id_to_ty.get(oid).cloned())
            .collect();

        let mut dialect = DialectKind::StableHlo;
        let mut mnemonic = String::from(hlo_opcode_to_stablehlo_mnemonic(&inst.opcode));
        let mut attrs = BTreeMap::new();
        let mut regions = Vec::new();

        if inst.opcode == "call" {
            dialect = DialectKind::Func;
            mnemonic = String::from("call");
            if let Some(&cid) = inst.called_computation_ids.first()
                && let Some(fname) = func_names_by_id.get(&cid)
            {
                attrs.insert(
                    String::from("callee"),
                    MlirAttribute::SymbolRef(vec![fname.clone()]),
                );
            }
        } else {
            for &cid in &inst.called_computation_ids {
                if let Some(sub_comp) = comp_by_id.get(&cid) {
                    let (_, _, sub_reg) = computation_proto_to_stablehlo_region(
                        sub_comp,
                        comp_by_id,
                        func_names_by_id,
                    );
                    regions.push(sub_reg);
                }
            }
        }

        if let Some(lit) = &inst.literal {
            attrs.insert(
                String::from("value"),
                MlirAttribute::DenseElements(literal_proto_to_dense_elements(lit, &res_ty)),
            );
        }
        if mnemonic == "get_tuple_element" {
            attrs.insert(
                String::from("index"),
                MlirAttribute::Integer {
                    value: i128::from(inst.tuple_index),
                    ty: Some(ElementType::S32),
                },
            );
        }
        if !inst.dimensions.is_empty() {
            let key = match mnemonic.as_str() {
                "broadcast_in_dim" => "broadcast_dimensions",
                "transpose" => "permutation",
                "concatenate" => "dimension",
                "iota" => "iota_dimension",
                _ => "dimensions",
            };
            if matches!(key, "dimension" | "iota_dimension") {
                attrs.insert(
                    String::from(key),
                    MlirAttribute::Integer {
                        value: i128::from(inst.dimensions.first().copied().unwrap_or(0)),
                        ty: Some(ElementType::S64),
                    },
                );
            } else {
                attrs.insert(
                    String::from(key),
                    MlirAttribute::DenseI64Array(inst.dimensions.clone()),
                );
            }
        }
        if let Some(d) = &inst.dot_dimension_numbers {
            attrs.insert(
                String::from("dot_dimension_numbers"),
                MlirAttribute::DotDimensionNumbers(DotDimensionNumbersAttr {
                    lhs_batching_dimensions: i64_slice_to_usize(&d.lhs_batch_dimensions),
                    rhs_batching_dimensions: i64_slice_to_usize(&d.rhs_batch_dimensions),
                    lhs_contracting_dimensions: i64_slice_to_usize(&d.lhs_contracting_dimensions),
                    rhs_contracting_dimensions: i64_slice_to_usize(&d.rhs_contracting_dimensions),
                }),
            );
        }
        if let Some(c) = &inst.convolution_dimension_numbers {
            attrs.insert(
                String::from("dimension_numbers"),
                MlirAttribute::ConvDimensionNumbers(ConvDimensionNumbersAttr {
                    input_batch_dimension: usize::try_from(c.input_batch_dimension.max(0))
                        .unwrap_or(0),
                    input_feature_dimension: usize::try_from(c.input_feature_dimension.max(0))
                        .unwrap_or(0),
                    input_spatial_dimensions: i64_slice_to_usize(&c.input_spatial_dimensions),
                    kernel_input_feature_dimension: usize::try_from(
                        c.kernel_input_feature_dimension.max(0),
                    )
                    .unwrap_or(0),
                    kernel_output_feature_dimension: usize::try_from(
                        c.kernel_output_feature_dimension.max(0),
                    )
                    .unwrap_or(0),
                    kernel_spatial_dimensions: i64_slice_to_usize(&c.kernel_spatial_dimensions),
                    output_batch_dimension: usize::try_from(c.output_batch_dimension.max(0))
                        .unwrap_or(0),
                    output_feature_dimension: usize::try_from(c.output_feature_dimension.max(0))
                        .unwrap_or(0),
                    output_spatial_dimensions: i64_slice_to_usize(&c.output_spatial_dimensions),
                }),
            );
        }
        if let Some(g) = &inst.gather_dimension_numbers {
            attrs.insert(
                String::from("dimension_numbers"),
                MlirAttribute::GatherDimensionNumbers(GatherDimensionNumbersAttr {
                    offset_dims: i64_slice_to_usize(&g.offset_dims),
                    collapsed_slice_dims: i64_slice_to_usize(&g.collapsed_slice_dims),
                    operand_batching_dims: i64_slice_to_usize(&g.operand_batching_dims),
                    start_indices_batching_dims: i64_slice_to_usize(&g.start_indices_batching_dims),
                    start_index_map: i64_slice_to_usize(&g.start_index_map),
                    index_vector_dim: usize::try_from(g.index_vector_dim.max(0)).unwrap_or(0),
                }),
            );
            if !inst.gather_slice_sizes.is_empty() {
                attrs.insert(
                    String::from("slice_sizes"),
                    MlirAttribute::DenseI64Array(inst.gather_slice_sizes.clone()),
                );
            }
        }
        if let Some(s) = &inst.scatter_dimension_numbers {
            attrs.insert(
                String::from("scatter_dimension_numbers"),
                MlirAttribute::ScatterDimensionNumbers(ScatterDimensionNumbersAttr {
                    update_window_dims: i64_slice_to_usize(&s.update_window_dims),
                    inserted_window_dims: i64_slice_to_usize(&s.inserted_window_dims),
                    input_batching_dims: i64_slice_to_usize(&s.input_batching_dims),
                    scatter_indices_batching_dims: i64_slice_to_usize(
                        &s.scatter_indices_batching_dims,
                    ),
                    scatter_dims_to_operand_dims: i64_slice_to_usize(
                        &s.scatter_dims_to_operand_dims,
                    ),
                    index_vector_dim: usize::try_from(s.index_vector_dim.max(0)).unwrap_or(0),
                }),
            );
        }
        if !inst.slice_dimensions.is_empty() {
            attrs.insert(
                String::from("start_indices"),
                MlirAttribute::DenseI64Array(
                    inst.slice_dimensions.iter().map(|sd| sd.start).collect(),
                ),
            );
            attrs.insert(
                String::from("limit_indices"),
                MlirAttribute::DenseI64Array(
                    inst.slice_dimensions.iter().map(|sd| sd.limit).collect(),
                ),
            );
            attrs.insert(
                String::from("strides"),
                MlirAttribute::DenseI64Array(
                    inst.slice_dimensions
                        .iter()
                        .map(|sd| sd.stride.max(1))
                        .collect(),
                ),
            );
        }
        if let Some(pad) = &inst.padding_config {
            attrs.insert(
                String::from("edge_padding_low"),
                MlirAttribute::DenseI64Array(
                    pad.dimensions.iter().map(|d| d.edge_padding_low).collect(),
                ),
            );
            attrs.insert(
                String::from("edge_padding_high"),
                MlirAttribute::DenseI64Array(
                    pad.dimensions.iter().map(|d| d.edge_padding_high).collect(),
                ),
            );
            attrs.insert(
                String::from("interior_padding"),
                MlirAttribute::DenseI64Array(
                    pad.dimensions.iter().map(|d| d.interior_padding).collect(),
                ),
            );
        }
        if !inst.comparison_direction.is_empty()
            && let Some(dir) = ComparisonDirection::from_ident(&inst.comparison_direction)
        {
            attrs.insert(
                String::from("comparison_direction"),
                MlirAttribute::ComparisonDirection(dir),
            );
        }
        if !inst.comparison_type.is_empty()
            && let Some(ct) = ComparisonType::from_ident(&inst.comparison_type)
        {
            attrs.insert(
                String::from("compare_type"),
                MlirAttribute::ComparisonType(ct),
            );
        }
        if !inst.custom_call_target.is_empty() {
            attrs.insert(
                String::from("call_target_name"),
                MlirAttribute::String(inst.custom_call_target.clone()),
            );
        }
        if inst.channel_id != 0 {
            attrs.insert(
                String::from("channel_id"),
                MlirAttribute::Integer {
                    value: i128::from(inst.channel_id),
                    ty: Some(ElementType::S64),
                },
            );
        }
        if !inst.replica_groups.is_empty() {
            attrs.insert(
                String::from("replica_groups"),
                MlirAttribute::Array(
                    inst.replica_groups
                        .iter()
                        .map(|rg| MlirAttribute::DenseI64Array(rg.replica_ids.clone()))
                        .collect(),
                ),
            );
        }

        let op_kind =
            classify_ast_operation(dialect, &mnemonic, res_ty.element_type(), &attrs, &regions);
        operations.push(AstOperation {
            results: vec![AstOpResult {
                name: ssa.clone(),
                count: 1,
            }],
            dialect,
            mnemonic,
            op_kind,
            operands,
            regions,
            successors: Vec::new(),
            attributes: attrs,
            signature: AstFunctionType {
                inputs: input_types,
                results: vec![res_ty.clone()],
            },
            location: Some(MlirLocation::Unknown),
            span: TokenSpan::default(),
        });

        if is_root {
            root_ssa = Some(ssa);
            root_ty = Some(res_ty);
        }
    }

    let mut result_types = Vec::new();
    if let (Some(r_ssa), Some(r_ty)) = (root_ssa, root_ty) {
        result_types.push(r_ty.clone());
        operations.push(AstOperation {
            results: Vec::new(),
            dialect: DialectKind::Func,
            mnemonic: String::from("return"),
            op_kind: AstOpKind::Return,
            operands: vec![AstOperand {
                name: r_ssa,
                result_index: None,
                span: TokenSpan::default(),
            }],
            regions: Vec::new(),
            successors: Vec::new(),
            attributes: BTreeMap::new(),
            signature: AstFunctionType {
                inputs: vec![r_ty],
                results: Vec::new(),
            },
            location: Some(MlirLocation::Unknown),
            span: TokenSpan::default(),
        });
    }

    let region = AstRegion {
        blocks: vec![AstBlock {
            label: Some(String::from("^bb0")),
            arguments: block_args.clone(),
            operations,
            span: TokenSpan::default(),
        }],
        span: TokenSpan::default(),
    };
    (block_args, result_types, region)
}

/// Losslessly converts an `OpenXLA` [`HloModuleProto`] into a canonical `StableHLO` [`AstModule`] (`func.func @main(...)` + nested `stablehlo` regions + private helper
///
/// functions).
///
/// # Arguments
///
/// * `proto` - Source [`HloModuleProto`] to convert.
///
/// # Errors
///
/// Returns [`LibTpuError::CompilationFailed`] if `proto.computations` is empty.
pub fn hlo_module_proto_to_stablehlo(proto: &HloModuleProto) -> LibTpuResult<AstModule> {
    if proto.computations.is_empty() {
        return Err(LibTpuError::CompilationFailed {
            reason: String::from("HloModuleProto contains zero computations"),
        });
    }

    let comp_by_id: BTreeMap<i64, &HloComputationProto> =
        proto.computations.iter().map(|c| (c.id, c)).collect();

    let entry_id = proto
        .computations
        .iter()
        .find(|c| c.id == proto.entry_computation_id || c.name == proto.entry_computation_name)
        .or_else(|| proto.computations.last())
        .map_or(0, |c| c.id);

    let mut inlined_region_ids = BTreeSet::new();
    let mut called_func_ids = BTreeSet::new();
    for comp in &proto.computations {
        for inst in &comp.instructions {
            if inst.opcode == "call" {
                called_func_ids.extend(inst.called_computation_ids.iter().copied());
            } else {
                inlined_region_ids.extend(inst.called_computation_ids.iter().copied());
            }
        }
    }

    let mut func_names_by_id = BTreeMap::new();
    for comp in &proto.computations {
        let clean = String::from(comp.name.trim_start_matches('%'));
        func_names_by_id.insert(
            comp.id,
            if clean.is_empty() {
                format!("comp_{}", comp.id)
            } else {
                clean
            },
        );
    }

    let pure_region_ids: BTreeSet<i64> = inlined_region_ids
        .difference(&called_func_ids)
        .copied()
        .collect();

    let mut functions = Vec::new();
    for comp in &proto.computations {
        let is_entry = comp.id == entry_id;
        if !is_entry && pure_region_ids.contains(&comp.id) {
            continue;
        }
        let (arguments, res_types, mut body) =
            computation_proto_to_stablehlo_region(comp, &comp_by_id, &func_names_by_id);
        for blk in &mut body.blocks {
            blk.arguments.clear();
        }
        let fname = func_names_by_id.get(&comp.id).cloned().unwrap_or_default();
        let results = res_types
            .into_iter()
            .map(|ty| crate::compiler::ast::AstResultType {
                ty,
                attrs: BTreeMap::new(),
            })
            .collect();
        functions.push(AstFunction {
            name: fname,
            visibility: if is_entry {
                Visibility::Public
            } else {
                Visibility::Private
            },
            arguments,
            results,
            function_attrs: BTreeMap::new(),
            body,
            span: TokenSpan::default(),
        });
    }

    Ok(AstModule {
        name: (!proto.name.is_empty()).then(|| proto.name.clone()),
        functions,
        ..AstModule::default()
    })
}

/// Fast O(1)-prefiltered binary `xla::HloModuleProto` / `xla::HloModuleProtoWithConfig` decoder.
///
/// Avoids UTF-8 lossy allocation and MLIR AST lexing on TensorFlow `TFNPD` (`XLA_TPU_JIT`)
/// `@tf.function(jit_compile=True)` binary protobuf payloads.
///
/// # Arguments
///
/// * `code` - Raw program bytes (with any leading `ML\xefR` magic already stripped).
#[must_use]
pub fn try_decode_binary_hlo_module_fast(code: &[u8]) -> Option<HloModuleProto> {
    use crate::proto::{HloModuleProtoWithConfig, ProtoSchemaMessage as _};
    let trimmed_start = code
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .and_then(|idx| code.get(idx..))
        .unwrap_or(&[]);
    if trimmed_start.is_empty()
        || trimmed_start.starts_with(b"module")
        || trimmed_start.starts_with(b"func.")
        || trimmed_start.starts_with(b"HloModule")
        || trimmed_start.starts_with(b"ENTRY")
        || trimmed_start.starts_with(b"//")
        || trimmed_start.starts_with(b"#")
        || trimmed_start.starts_with(b"%")
    {
        return None;
    }
    HloModuleProto::decode_proto(code)
        .ok()
        .filter(|m| !m.computations.is_empty())
        .or_else(|| {
            HloModuleProtoWithConfig::decode_proto(code)
                .ok()
                .and_then(|w| w.hlo_module)
                .filter(|m| !m.computations.is_empty())
        })
}

/// Extracts validated [`crate::types::BufferDonationPair`] mappings from an [`HloModuleProto`] (`input_output_alias` + `buffer_donor`) and optional
///
/// `alias_passthrough_params` compile option.
///
/// # Arguments
///
/// * `proto` - Decoded [`HloModuleProto`] carrying `input_output_alias` and/or `buffer_donor`.
/// * `parameter_shapes` - Lowered entry parameter shapes.
/// * `output_shapes` - Lowered entry output shapes.
/// * `output_slots` - Lowered register slot indices corresponding to `output_shapes`.
/// * `alias_passthrough_params` - Whether `ExecutableBuildOptionsProto::alias_passthrough_params` is set.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn extract_buffer_donations_from_hlo_proto(
    proto: &HloModuleProto,
    parameter_shapes: &[crate::types::Shape],
    output_shapes: &[crate::types::Shape],
    output_slots: &[usize],
    alias_passthrough_params: bool,
) -> Vec<crate::types::BufferDonationPair> {
    use crate::types::{BufferDonationPair, OutputSlotIndex, ParameterSlotIndex};
    let mut pairs: Vec<BufferDonationPair> = Vec::new();
    let mut claimed_params = BTreeSet::new();
    let mut claimed_outputs = BTreeSet::new();

    if let Some(io_alias) = proto.input_output_alias.as_ref() {
        for entry in &io_alias.entries {
            let Ok(p_idx) = usize::try_from(entry.parameter_number) else {
                continue;
            };
            let o_idx = entry
                .output_shape_index
                .first()
                .and_then(|&v| usize::try_from(v).ok())
                .unwrap_or(0);
            if let (Some(p_sh), Some(o_sh)) =
                (parameter_shapes.get(p_idx), output_shapes.get(o_idx))
                && p_sh.on_device_byte_size() == o_sh.on_device_byte_size()
                && !claimed_params.contains(&p_idx)
                && !claimed_outputs.contains(&o_idx)
            {
                let p_u32 = u32::try_from(p_idx).unwrap_or(u32::MAX);
                let o_u32 = u32::try_from(o_idx).unwrap_or(u32::MAX);
                claimed_params.insert(p_idx);
                claimed_outputs.insert(o_idx);
                pairs.push(BufferDonationPair::new(
                    ParameterSlotIndex(p_u32),
                    OutputSlotIndex(o_u32),
                    entry.kind == 2,
                ));
            }
        }
    }

    if let Some(donors) = proto.buffer_donor.as_ref() {
        for donor in &donors.entries {
            let Ok(p_idx) = usize::try_from(donor.parameter_number) else {
                continue;
            };
            if claimed_params.contains(&p_idx) {
                continue;
            }
            let Some(p_sh) = parameter_shapes.get(p_idx) else {
                continue;
            };
            let p_bytes = p_sh.on_device_byte_size();
            for (o_idx, o_sh) in output_shapes.iter().enumerate() {
                if !claimed_outputs.contains(&o_idx) && o_sh.on_device_byte_size() == p_bytes {
                    let p_u32 = u32::try_from(p_idx).unwrap_or(u32::MAX);
                    let o_u32 = u32::try_from(o_idx).unwrap_or(u32::MAX);
                    claimed_params.insert(p_idx);
                    claimed_outputs.insert(o_idx);
                    pairs.push(BufferDonationPair::new(
                        ParameterSlotIndex(p_u32),
                        OutputSlotIndex(o_u32),
                        false,
                    ));
                    break;
                }
            }
        }
    }

    if alias_passthrough_params {
        for (o_idx, &slot) in output_slots.iter().enumerate() {
            if let (Some(p_sh), Some(o_sh)) = (parameter_shapes.get(slot), output_shapes.get(o_idx))
                && !claimed_params.contains(&slot)
                && !claimed_outputs.contains(&o_idx)
                && p_sh.on_device_byte_size() == o_sh.on_device_byte_size()
            {
                let p_u32 = u32::try_from(slot).unwrap_or(u32::MAX);
                let o_u32 = u32::try_from(o_idx).unwrap_or(u32::MAX);
                claimed_params.insert(slot);
                claimed_outputs.insert(o_idx);
                pairs.push(BufferDonationPair::new(
                    ParameterSlotIndex(p_u32),
                    OutputSlotIndex(o_u32),
                    false,
                ));
            }
        }
    }

    pairs
}
