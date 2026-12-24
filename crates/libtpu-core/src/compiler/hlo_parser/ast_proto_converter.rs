//! Bidirectional `AstModule` <-> `HloModuleProto` textual HLO AST conversion.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Returns a default 1-D `f32[4]` [`Shape`] for fallback slot allocation.
#[must_use]
pub(super) fn default_f32_vec4_shape() -> Shape {
    Shape {
        element_type: ElementType::F32,
        dims: vec![4],
        dynamic_dims: vec![false],
        layout: MemoryLayout::default_tpu_tiled(1),
    }
}

/// Converts a parsed textual XLA HLO [`AstModule`] into a wire-compatible [`HloModuleProto`].
///
/// # Arguments
///
/// * `ast` - Parsed [`AstModule`] containing [`HloComputationAst`]s.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn hlo_ast_to_proto(ast: &AstModule) -> HloModuleProto {
    if ast.hlo_computations.is_empty()
        && let Ok(proto) = stablehlo_to_hlo_module_proto(ast)
    {
        return proto;
    }
    let mut computations = Vec::new();
    let mut next_inst_id = 1_i64;
    let mut entry_comp_name = String::new();
    let mut entry_comp_id = 0_i64;

    let comp_name_to_id: BTreeMap<&str, i64> = ast
        .hlo_computations
        .iter()
        .enumerate()
        .map(|(idx, c)| (c.name.as_str(), i64::try_from(idx + 1).unwrap_or(1)))
        .collect();

    for (comp_idx, comp) in ast.hlo_computations.iter().enumerate() {
        let comp_id = i64::try_from(comp_idx + 1).unwrap_or(1);
        if comp.is_entry {
            entry_comp_name.clone_from(&comp.name);
            entry_comp_id = comp_id;
        }
        let mut name_to_id = BTreeMap::new();
        let mut instructions = Vec::new();
        let mut root_id = 0_i64;

        for inst in &comp.instructions {
            let id = next_inst_id;
            next_inst_id += 1;
            name_to_id.insert(inst.name.clone(), id);
            if inst.is_root {
                root_id = id;
            }
            let operand_ids: Vec<i64> = inst
                .operands
                .iter()
                .filter_map(|op_name| name_to_id.get(op_name).copied())
                .collect();

            let mut called_computation_ids: Vec<i64> = inst
                .called_computations
                .values()
                .filter_map(|target_name| comp_name_to_id.get(target_name.as_str()).copied())
                .collect();
            called_computation_ids.dedup();

            let dimensions: Vec<i64> = inst
                .dimensions
                .iter()
                .filter_map(|&d| i64::try_from(d).ok())
                .collect();

            let window = inst.window.as_ref().map(|w| {
                let rank = w
                    .size
                    .len()
                    .max(w.stride.len())
                    .max(w.pad_low.len())
                    .max(w.pad_high.len());
                let mut dims = Vec::with_capacity(rank);
                for idx in 0..rank {
                    dims.push(WindowDimension {
                        size: i64::try_from(w.size.get(idx).copied().unwrap_or(1)).unwrap_or(1),
                        stride: i64::try_from(w.stride.get(idx).copied().unwrap_or(1)).unwrap_or(1),
                        padding_low: i64::try_from(w.pad_low.get(idx).copied().unwrap_or(0))
                            .unwrap_or(0),
                        padding_high: i64::try_from(w.pad_high.get(idx).copied().unwrap_or(0))
                            .unwrap_or(0),
                        window_dilation: i64::try_from(w.rhs_dilate.get(idx).copied().unwrap_or(1))
                            .unwrap_or(1),
                        base_dilation: i64::try_from(w.lhs_dilate.get(idx).copied().unwrap_or(1))
                            .unwrap_or(1),
                        window_reversal: false,
                    });
                }
                Window { dimensions: dims }
            });

            let convolution_dimension_numbers =
                inst.conv_dim_labels
                    .as_ref()
                    .map(|c| ConvolutionDimensionNumbers {
                        input_batch_dimension: i64::try_from(c.input_batch_dimension).unwrap_or(0),
                        input_feature_dimension: i64::try_from(c.input_feature_dimension)
                            .unwrap_or(0),
                        input_spatial_dimensions: c
                            .input_spatial_dimensions
                            .iter()
                            .filter_map(|&d| i64::try_from(d).ok())
                            .collect(),
                        kernel_input_feature_dimension: i64::try_from(
                            c.kernel_input_feature_dimension,
                        )
                        .unwrap_or(0),
                        kernel_output_feature_dimension: i64::try_from(
                            c.kernel_output_feature_dimension,
                        )
                        .unwrap_or(0),
                        kernel_spatial_dimensions: c
                            .kernel_spatial_dimensions
                            .iter()
                            .filter_map(|&d| i64::try_from(d).ok())
                            .collect(),
                        output_batch_dimension: i64::try_from(c.output_batch_dimension)
                            .unwrap_or(0),
                        output_feature_dimension: i64::try_from(c.output_feature_dimension)
                            .unwrap_or(0),
                        output_spatial_dimensions: c
                            .output_spatial_dimensions
                            .iter()
                            .filter_map(|&d| i64::try_from(d).ok())
                            .collect(),
                    });

            let dot_dims_count = inst.dot_dims.lhs_contracting_dimensions.len()
                + inst.dot_dims.rhs_contracting_dimensions.len()
                + inst.dot_dims.lhs_batching_dimensions.len()
                + inst.dot_dims.rhs_batching_dimensions.len();
            let dot_dimension_numbers = (dot_dims_count > 0).then(|| DotDimensionNumbers {
                lhs_contracting_dimensions: inst
                    .dot_dims
                    .lhs_contracting_dimensions
                    .iter()
                    .filter_map(|&d| i64::try_from(d).ok())
                    .collect(),
                rhs_contracting_dimensions: inst
                    .dot_dims
                    .rhs_contracting_dimensions
                    .iter()
                    .filter_map(|&d| i64::try_from(d).ok())
                    .collect(),
                lhs_batch_dimensions: inst
                    .dot_dims
                    .lhs_batching_dimensions
                    .iter()
                    .filter_map(|&d| i64::try_from(d).ok())
                    .collect(),
                rhs_batch_dimensions: inst
                    .dot_dims
                    .rhs_batching_dimensions
                    .iter()
                    .filter_map(|&d| i64::try_from(d).ok())
                    .collect(),
            });

            let padding_config = (!inst.padding_config.is_empty()).then(|| PaddingConfig {
                dimensions: inst
                    .padding_config
                    .iter()
                    .map(|&(lo, hi, interior)| PaddingConfigDimension {
                        edge_padding_low: i64::try_from(lo).unwrap_or(0),
                        edge_padding_high: i64::try_from(hi).unwrap_or(0),
                        interior_padding: i64::try_from(interior).unwrap_or(0),
                    })
                    .collect(),
            });

            let replica_groups: Vec<ReplicaGroup> = inst
                .replica_groups
                .iter()
                .map(|rg| ReplicaGroup {
                    replica_ids: rg.iter().filter_map(|&r| i64::try_from(r).ok()).collect(),
                })
                .collect();

            let slice_dimensions: Vec<crate::proto::HloSliceDimensionsProto> = inst
                .slice_bounds
                .iter()
                .map(
                    |&(start, limit, stride)| crate::proto::HloSliceDimensionsProto {
                        start: i64::try_from(start).unwrap_or(0),
                        limit: i64::try_from(limit).unwrap_or(0),
                        stride: i64::try_from(stride.max(1)).unwrap_or(1),
                    },
                )
                .collect();

            let control_predecessor_ids: Vec<i64> = inst
                .control_predecessors
                .iter()
                .filter_map(|pred_name| name_to_id.get(pred_name).copied())
                .collect();

            let sharding = inst.sharding.as_deref().map(|sh_text| {
                let mut op_sh =
                    ParsedShardingSpec::from_str_with_partitions(sh_text, 1).to_op_sharding_proto();
                if sh_text.contains("last_tile_dim_replicate") {
                    op_sh.replicate_on_last_tile_dim = true;
                }
                op_sh
            });

            let comparison_direction = match inst.extra_attrs.get("comparison_direction") {
                Some(MlirAttribute::String(s)) => s.clone(),
                _ => String::new(),
            };
            let prec_levels = inst
                .extra_attrs
                .get("precision_config")
                .or_else(|| inst.extra_attrs.get("precision"))
                .map_or_else(Vec::new, MlirAttribute::as_precision_levels);
            let precision_config =
                (!prec_levels.is_empty()).then(|| crate::proto::PrecisionConfig {
                    operand_precision: prec_levels.iter().map(|l| l.to_xla_proto_i32()).collect(),
                    algorithm: 0,
                });

            instructions.push(HloInstructionProto {
                name: inst.name.clone(),
                opcode: inst.opcode.clone(),
                shape: Some(mlir_type_to_shape_proto(&inst.result_type)),
                operand_ids,
                control_predecessor_ids,
                called_computation_ids,
                dimensions,
                window,
                convolution_dimension_numbers,
                slice_dimensions,
                dot_dimension_numbers,
                padding_config,
                precision_config,
                sharding,
                replica_groups,
                comparison_direction,
                channel_id: inst.channel_id.unwrap_or(0),
                backend_config: inst
                    .backend_config
                    .as_deref()
                    .unwrap_or_default()
                    .as_bytes()
                    .to_vec(),
                id,
                parameter_number: inst
                    .parameter_index
                    .or(inst.tuple_index)
                    .and_then(|i| i64::try_from(i).ok())
                    .unwrap_or(0),
                tuple_index: inst
                    .tuple_index
                    .and_then(|i| i64::try_from(i).ok())
                    .unwrap_or(0),
                custom_call_target: inst.custom_call_target.clone().unwrap_or_default(),
                ..HloInstructionProto::default()
            });
        }

        if root_id == 0 {
            root_id = instructions.last().map_or(1, |i| i.id);
        }

        computations.push(HloComputationProto {
            name: comp.name.clone(),
            instructions,
            id: comp_id,
            root_id,
            ..HloComputationProto::default()
        });
    }

    HloModuleProto {
        name: String::from(ast.name.as_deref().unwrap_or("hlo_module")),
        entry_computation_name: entry_comp_name,
        entry_computation_id: entry_comp_id,
        computations,
        ..HloModuleProto::default()
    }
}

/// Converts a wire [`HloModuleProto`] into a structured [`AstModule`] containing [`HloComputationAst`]s.
///
/// # Arguments
///
/// * `proto` - Decoded [`HloModuleProto`].
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn hlo_proto_to_ast(proto: &HloModuleProto) -> AstModule {
    let default_shape_proto = ShapeProto {
        element_type: i32::from(ElementType::F32),
        dimensions: vec![4],
        ..ShapeProto::default()
    };
    let comp_id_to_name: BTreeMap<i64, String> = proto
        .computations
        .iter()
        .map(|c| (c.id, c.name.clone()))
        .collect();

    let mut hlo_computations = Vec::new();
    for (idx, comp) in proto.computations.iter().enumerate() {
        let is_entry = comp.id == proto.entry_computation_id
            || comp.name == proto.entry_computation_name
            || idx + 1 == proto.computations.len();

        let mut id_to_name = BTreeMap::new();
        for inst in &comp.instructions {
            id_to_name.insert(inst.id, inst.name.clone());
        }

        let mut instructions = Vec::new();
        for (i_idx, inst) in comp.instructions.iter().enumerate() {
            let is_root = inst.id == comp.root_id || i_idx + 1 == comp.instructions.len();
            let result_type =
                shape_proto_to_mlir_type(inst.shape.as_ref().unwrap_or(&default_shape_proto));
            let operands: Vec<String> = inst
                .operand_ids
                .iter()
                .filter_map(|id| id_to_name.get(id).cloned())
                .collect();
            let param_num = usize::try_from(inst.parameter_number.max(0)).unwrap_or(0);
            let parameter_index = (inst.opcode == "parameter").then_some(param_num);
            let tuple_index = matches!(
                inst.opcode.as_str(),
                "get-tuple-element" | "get_tuple_element"
            )
            .then_some(usize::try_from(inst.tuple_index.max(0)).unwrap_or(param_num));
            let mut extra_attrs = BTreeMap::new();
            if let Some(p_idx) = parameter_index {
                extra_attrs.insert(
                    String::from("parameter_number"),
                    MlirAttribute::Integer {
                        value: i128::try_from(p_idx).unwrap_or(0),
                        ty: None,
                    },
                );
            }
            if let Some(t_idx) = tuple_index {
                extra_attrs.insert(
                    String::from("index"),
                    MlirAttribute::Integer {
                        value: i128::try_from(t_idx).unwrap_or(0),
                        ty: None,
                    },
                );
            }
            let mut called_computations = BTreeMap::new();
            let resolved_comp_names: Vec<String> = inst
                .called_computation_ids
                .iter()
                .filter_map(|cid| comp_id_to_name.get(cid).cloned())
                .collect();
            if let Some(first_comp) = resolved_comp_names.first() {
                called_computations.insert(String::from("to_apply"), first_comp.clone());
                called_computations.insert(String::from("calls"), first_comp.clone());
                called_computations.insert(String::from("condition"), first_comp.clone());
                called_computations.insert(String::from("true_computation"), first_comp.clone());
                let second_comp = resolved_comp_names.get(1).unwrap_or(first_comp);
                called_computations.insert(String::from("body"), second_comp.clone());
                called_computations.insert(String::from("false_computation"), second_comp.clone());
            }
            let dimensions: Vec<usize> = inst
                .dimensions
                .iter()
                .filter_map(|&d| usize::try_from(d).ok())
                .collect();
            let op_kind = classify_ast_operation(
                DialectKind::XlaHlo,
                &inst.opcode,
                result_type.element_type(),
                &extra_attrs,
                &[],
            );
            let window = inst.window.as_ref().map(|w| HloWindowSpec {
                size: w
                    .dimensions
                    .iter()
                    .map(|d| usize::try_from(d.size.max(1)).unwrap_or(1))
                    .collect(),
                stride: w
                    .dimensions
                    .iter()
                    .map(|d| usize::try_from(d.stride.max(1)).unwrap_or(1))
                    .collect(),
                pad_low: w
                    .dimensions
                    .iter()
                    .map(|d| usize::try_from(d.padding_low.max(0)).unwrap_or(0))
                    .collect(),
                pad_high: w
                    .dimensions
                    .iter()
                    .map(|d| usize::try_from(d.padding_high.max(0)).unwrap_or(0))
                    .collect(),
                lhs_dilate: w
                    .dimensions
                    .iter()
                    .map(|d| usize::try_from(d.base_dilation.max(1)).unwrap_or(1))
                    .collect(),
                rhs_dilate: w
                    .dimensions
                    .iter()
                    .map(|d| usize::try_from(d.window_dilation.max(1)).unwrap_or(1))
                    .collect(),
            });
            let conv_dim_labels =
                inst.convolution_dimension_numbers
                    .as_ref()
                    .map(|c| ConvDimensionNumbersAttr {
                        input_batch_dimension: usize::try_from(c.input_batch_dimension.max(0))
                            .unwrap_or(0),
                        input_feature_dimension: usize::try_from(c.input_feature_dimension.max(0))
                            .unwrap_or(0),
                        input_spatial_dimensions: c
                            .input_spatial_dimensions
                            .iter()
                            .filter_map(|&d| usize::try_from(d).ok())
                            .collect(),
                        kernel_input_feature_dimension: usize::try_from(
                            c.kernel_input_feature_dimension.max(0),
                        )
                        .unwrap_or(0),
                        kernel_output_feature_dimension: usize::try_from(
                            c.kernel_output_feature_dimension.max(0),
                        )
                        .unwrap_or(0),
                        kernel_spatial_dimensions: c
                            .kernel_spatial_dimensions
                            .iter()
                            .filter_map(|&d| usize::try_from(d).ok())
                            .collect(),
                        output_batch_dimension: usize::try_from(c.output_batch_dimension.max(0))
                            .unwrap_or(0),
                        output_feature_dimension: usize::try_from(
                            c.output_feature_dimension.max(0),
                        )
                        .unwrap_or(0),
                        output_spatial_dimensions: c
                            .output_spatial_dimensions
                            .iter()
                            .filter_map(|&d| usize::try_from(d).ok())
                            .collect(),
                    });
            let dot_dims = inst.dot_dimension_numbers.as_ref().map_or_else(
                DotDimensionNumbersAttr::default,
                |d| DotDimensionNumbersAttr {
                    lhs_batching_dimensions: d
                        .lhs_batch_dimensions
                        .iter()
                        .filter_map(|&x| usize::try_from(x).ok())
                        .collect(),
                    rhs_batching_dimensions: d
                        .rhs_batch_dimensions
                        .iter()
                        .filter_map(|&x| usize::try_from(x).ok())
                        .collect(),
                    lhs_contracting_dimensions: d
                        .lhs_contracting_dimensions
                        .iter()
                        .filter_map(|&x| usize::try_from(x).ok())
                        .collect(),
                    rhs_contracting_dimensions: d
                        .rhs_contracting_dimensions
                        .iter()
                        .filter_map(|&x| usize::try_from(x).ok())
                        .collect(),
                },
            );
            let padding_config = inst.padding_config.as_ref().map_or_else(Vec::new, |p| {
                p.dimensions
                    .iter()
                    .map(|d| {
                        (
                            usize::try_from(d.edge_padding_low.max(0)).unwrap_or(0),
                            usize::try_from(d.edge_padding_high.max(0)).unwrap_or(0),
                            usize::try_from(d.interior_padding.max(0)).unwrap_or(0),
                        )
                    })
                    .collect()
            });
            let replica_groups: Vec<Vec<usize>> = inst
                .replica_groups
                .iter()
                .map(|rg| {
                    rg.replica_ids
                        .iter()
                        .filter_map(|&r| usize::try_from(r).ok())
                        .collect()
                })
                .collect();
            let backend_config = (!inst.backend_config.is_empty())
                .then(|| String::from_utf8_lossy(&inst.backend_config).into_owned());
            let channel_id = (inst.channel_id > 0).then_some(inst.channel_id);
            let slice_bounds: Vec<(usize, usize, usize)> = inst
                .slice_dimensions
                .iter()
                .map(|sd| {
                    (
                        usize::try_from(sd.start.max(0)).unwrap_or(0),
                        usize::try_from(sd.limit.max(0)).unwrap_or(0),
                        usize::try_from(sd.stride.max(1)).unwrap_or(1),
                    )
                })
                .collect();
            let control_predecessors: Vec<String> = inst
                .control_predecessor_ids
                .iter()
                .filter_map(|cid| id_to_name.get(cid).cloned())
                .collect();
            let sharding = inst.sharding.as_ref().map(|sh| {
                if sh.tile_assignment_dimensions.is_empty() {
                    String::from("{replicated}")
                } else {
                    let dims_str = sh
                        .tile_assignment_dimensions
                        .iter()
                        .map(i64::to_string)
                        .collect::<Vec<_>>()
                        .join(",");
                    let devs_str = sh
                        .tile_assignment_devices
                        .iter()
                        .map(i64::to_string)
                        .collect::<Vec<_>>()
                        .join(",");
                    let suffix = if sh.replicate_on_last_tile_dim {
                        " last_tile_dim_replicate"
                    } else {
                        ""
                    };
                    format!("{{devices=[{dims_str}]{devs_str}{suffix}}}")
                }
            });
            if !inst.comparison_direction.is_empty() {
                extra_attrs.insert(
                    String::from("comparison_direction"),
                    MlirAttribute::String(inst.comparison_direction.clone()),
                );
            }
            if let Some(pc) = &inst.precision_config
                && (!pc.operand_precision.is_empty() || pc.algorithm != 0)
            {
                let resolved = crate::types::PrecisionMode::from_xla_precision_config(
                    &pc.operand_precision,
                    pc.algorithm,
                    result_type.element_type(),
                );
                let lvl = match resolved {
                    crate::types::PrecisionMode::DefaultBf16 => PrecisionLevel::Default,
                    crate::types::PrecisionMode::HighBf16ThreePass => PrecisionLevel::High,
                    crate::types::PrecisionMode::HighestF32
                    | crate::types::PrecisionMode::ExactF64 => PrecisionLevel::Highest,
                };
                extra_attrs.insert(
                    String::from("precision_config"),
                    MlirAttribute::PrecisionConfig(vec![lvl, lvl]),
                );
            }
            instructions.push(HloInstructionAst {
                name: inst.name.clone(),
                is_root,
                result_type,
                opcode: inst.opcode.clone(),
                op_kind,
                operands,
                parameter_index,
                tuple_index,
                called_computations,
                window,
                conv_dim_labels,
                dot_dims,
                dimensions,
                slice_bounds,
                padding_config,
                sharding,
                custom_call_target: (!inst.custom_call_target.is_empty())
                    .then(|| inst.custom_call_target.clone()),
                backend_config,
                channel_id,
                replica_groups,
                control_predecessors,
                extra_attrs,
                span: TokenSpan::default(),
            });
        }

        hlo_computations.push(HloComputationAst {
            name: comp.name.clone(),
            is_entry,
            header_params: Vec::new(),
            header_return_type: None,
            instructions,
            span: TokenSpan::default(),
        });
    }

    AstModule {
        name: (!proto.name.is_empty()).then(|| proto.name.clone()),
        hlo_computations,
        ..AstModule::default()
    }
}

/// Converts an [`MlirType`] into a protobuf [`ShapeProto`].
///
/// # Arguments
///
/// * `ty` - Source [`MlirType`] to convert.
#[must_use]
pub(super) fn mlir_type_to_shape_proto(ty: &MlirType) -> ShapeProto {
    match ty {
        MlirType::Tuple(elems) => ShapeProto {
            element_type: i32::from(ElementType::Tuple),
            tuple_shapes: elems.iter().map(mlir_type_to_shape_proto).collect(),
            ..ShapeProto::default()
        },
        MlirType::Token => ShapeProto {
            element_type: i32::from(ElementType::Token),
            ..ShapeProto::default()
        },
        MlirType::RankedTensor(rt) => ShapeProto {
            element_type: i32::from(rt.element_type),
            dimensions: rt
                .dims
                .iter()
                .map(|d| match d {
                    DimensionSize::Static(v) | DimensionSize::Bounded(v) => *v,
                    DimensionSize::Dynamic => -1,
                })
                .collect(),
            is_dynamic_dimension: rt.dims.iter().map(|d| d.is_dynamic()).collect(),
            layout: rt.layout.as_ref().map(|l| match l {
                MemoryLayout::Tiled { minor_to_major, .. }
                | MemoryLayout::Strides {
                    byte_strides: minor_to_major,
                    ..
                } => Box::new(LayoutProto {
                    minor_to_major: minor_to_major.clone(),
                    ..LayoutProto::default()
                }),
            }),
            ..ShapeProto::default()
        },
        other => {
            let sh = other.to_shape().unwrap_or_else(default_f32_vec4_shape);
            ShapeProto {
                element_type: i32::from(sh.element_type),
                dimensions: sh.dims,
                is_dynamic_dimension: sh.dynamic_dims,
                ..ShapeProto::default()
            }
        }
    }
}

/// Converts a protobuf [`ShapeProto`] into an [`MlirType`].
///
/// # Arguments
///
/// * `sp` - Source [`ShapeProto`] to convert.
#[must_use]
pub(super) fn shape_proto_to_mlir_type(sp: &ShapeProto) -> MlirType {
    if !sp.tuple_shapes.is_empty() {
        return MlirType::Tuple(
            sp.tuple_shapes
                .iter()
                .map(shape_proto_to_mlir_type)
                .collect(),
        );
    }
    let elem = ElementType::from_raw(sp.element_type).unwrap_or(ElementType::F32);
    if elem == ElementType::Token {
        return MlirType::Token;
    }
    let dims = sp
        .dimensions
        .iter()
        .enumerate()
        .map(|(idx, &d)| {
            if sp.is_dynamic_dimension.get(idx).copied().unwrap_or(false) {
                if d > 0 {
                    DimensionSize::Bounded(d)
                } else {
                    DimensionSize::Dynamic
                }
            } else {
                DimensionSize::Static(d.max(1))
            }
        })
        .collect();
    MlirType::RankedTensor(RankedTensorType {
        dims,
        element_type: elem,
        encoding: None,
        layout: None,
    })
}
