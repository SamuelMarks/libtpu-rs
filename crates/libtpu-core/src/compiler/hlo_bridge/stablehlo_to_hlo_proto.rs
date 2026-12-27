//! Mnemonic mapping table, `StableHloToProtoBuilder`, and `stablehlo_to_hlo_module_proto`.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Bidirectional `(stablehlo_mnemonic, hlo_opcode)` canonical mapping table.
pub(super) const STABLEHLO_HLO_OPCODE_PAIRS: &[(&str, &str)] = &[
    ("dot_general", "dot"),
    ("dot", "dot"),
    ("broadcast_in_dim", "broadcast"),
    ("broadcast", "broadcast"),
    ("get_tuple_element", "get-tuple-element"),
    ("get-tuple-element", "get-tuple-element"),
    ("bitcast_convert", "bitcast-convert"),
    ("all_reduce", "all-reduce"),
    ("all_gather", "all-gather"),
    ("all_to_all", "all-to-all"),
    ("reduce_scatter", "reduce-scatter"),
    ("collective_permute", "collective-permute"),
    ("dynamic_slice", "dynamic-slice"),
    ("dynamic_update_slice", "dynamic-update-slice"),
    ("reduce_window", "reduce-window"),
    ("rng_bit_generator", "rng-bit-generator"),
    ("shift_left", "shift-left"),
    ("shift_right_arithmetic", "shift-right-arithmetic"),
    ("shift_right_logical", "shift-right-logical"),
    ("exponential_minus_one", "expm1"),
    ("log_plus_one", "log1p"),
    ("if", "conditional"),
    ("case", "conditional"),
    ("abs", "abs"),
    ("add", "add"),
    ("subtract", "subtract"),
    ("multiply", "multiply"),
    ("divide", "divide"),
    ("remainder", "remainder"),
    ("maximum", "maximum"),
    ("minimum", "minimum"),
    ("power", "power"),
    ("atan2", "atan2"),
    ("negate", "negate"),
    ("exponential", "exponential"),
    ("log", "log"),
    ("logistic", "logistic"),
    ("tanh", "tanh"),
    ("sine", "sine"),
    ("cosine", "cosine"),
    ("tan", "tan"),
    ("sqrt", "sqrt"),
    ("rsqrt", "rsqrt"),
    ("cbrt", "cbrt"),
    ("ceil", "ceil"),
    ("floor", "floor"),
    ("sign", "sign"),
    ("and", "and"),
    ("or", "or"),
    ("xor", "xor"),
    ("not", "not"),
    ("compare", "compare"),
    ("select", "select"),
    ("clamp", "clamp"),
    ("convert", "convert"),
    ("reshape", "reshape"),
    ("transpose", "transpose"),
    ("slice", "slice"),
    ("pad", "pad"),
    ("concatenate", "concatenate"),
    ("reverse", "reverse"),
    ("iota", "iota"),
    ("gather", "gather"),
    ("scatter", "scatter"),
    ("convolution", "convolution"),
    ("reduce", "reduce"),
    ("sort", "sort"),
    ("while", "while"),
    ("tuple", "tuple"),
    ("constant", "constant"),
    ("call", "call"),
];

/// Maps a `StableHLO` mnemonic to its canonical XLA HLO `HloInstructionProto.opcode`.
///
/// # Arguments
///
/// * `mnemonic` - Source `StableHLO` mnemonic.
#[must_use]
pub(super) fn stablehlo_mnemonic_to_hlo_opcode(mnemonic: &str) -> &'static str {
    STABLEHLO_HLO_OPCODE_PAIRS
        .iter()
        .find(|&&(shlo, _)| shlo == mnemonic)
        .map_or("custom-call", |&(_, hlo)| hlo)
}

/// Maps an XLA HLO `opcode` back to its canonical `StableHLO` mnemonic.
///
/// # Arguments
///
/// * `opcode` - Source `HloInstructionProto.opcode`.
#[must_use]
pub(super) fn hlo_opcode_to_stablehlo_mnemonic(opcode: &str) -> &'static str {
    STABLEHLO_HLO_OPCODE_PAIRS
        .iter()
        .find(|&&(_, hlo)| hlo == opcode)
        .map_or("custom_call", |&(shlo, _)| shlo)
}

/// Converts a `&[usize]` axis list into `Vec<i64>`.
///
/// # Arguments
///
/// * `items` - Slice of `usize` axis indices.
#[must_use]
pub(super) fn usize_slice_to_i64(items: &[usize]) -> Vec<i64> {
    items
        .iter()
        .map(|&x| i64::try_from(x).unwrap_or(0))
        .collect()
}

/// Converts a `&[i64]` axis list into `Vec<usize>`.
///
/// # Arguments
///
/// * `items` - Slice of signed `i64` axis indices.
#[must_use]
pub(super) fn i64_slice_to_usize(items: &[i64]) -> Vec<usize> {
    items
        .iter()
        .filter_map(|&x| usize::try_from(x).ok())
        .collect()
}

/// Stateful builder lowering [`AstFunction`]s and nested [`AstRegion`]s into [`HloComputationProto`]s.
pub(super) struct StableHloToProtoBuilder {
    /// Next unique `HloInstructionProto.id`.
    pub(super) next_inst_id: i64,
    /// Next unique `HloComputationProto.id`.
    pub(super) next_comp_id: i64,
    /// Accumulated `HloComputationProto` list (sub-computations precede callers).
    pub(super) computations: Vec<HloComputationProto>,
    /// Pre-assigned IDs for top-level named functions (`@callee` -> `comp_id`).
    pub(super) func_ids: BTreeMap<String, i64>,
    /// Module-level Shardy mesh definitions for `#stablehlo.replica_group_mesh_axes` expansion.
    pub(super) sdy_meshes: BTreeMap<String, crate::compiler::ast::SdyMeshAttr>,
}

impl StableHloToProtoBuilder {
    /// Allocates a fresh instruction ID.
    pub(super) const fn alloc_inst_id(&mut self) -> i64 {
        let id = self.next_inst_id;
        self.next_inst_id += 1;
        id
    }

    /// Allocates a fresh computation ID.
    pub(super) const fn alloc_comp_id(&mut self) -> i64 {
        let id = self.next_comp_id;
        self.next_comp_id += 1;
        id
    }

    /// Resolves an [`AstOperand`] against `ssa_to_id`.
    ///
    /// # Arguments
    ///
    /// * `opnd` - Source [`AstOperand`].
    /// * `ssa_to_id` - Mapping from SSA value names to instruction IDs.
    pub(super) fn resolve_operand_id(
        opnd: &AstOperand,
        ssa_to_id: &BTreeMap<String, i64>,
    ) -> Option<i64> {
        opnd.result_index.map_or_else(
            || ssa_to_id.get(&opnd.name).copied(),
            |sub_idx| {
                let key = format!("{}#{sub_idx}", opnd.name);
                ssa_to_id
                    .get(&key)
                    .or_else(|| ssa_to_id.get(&opnd.name))
                    .copied()
            },
        )
    }

    /// Lowers a block's arguments and operations into an [`HloComputationProto`].
    ///
    /// # Arguments
    ///
    /// * `comp_name` - Computation symbol name.
    /// * `comp_id` - Numeric computation ID.
    /// * `args` - Block/function parameter specifications.
    /// * `ops` - Sequence of operations inside the block.
    /// * `declared_results` - Declared function result types.
    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_block_to_computation(
        &mut self,
        comp_name: &str,
        comp_id: i64,
        args: &[AstBlockArg],
        ops: &[AstOperation],
        declared_results: &[MlirType],
    ) -> HloComputationProto {
        let mut ssa_to_id: BTreeMap<String, i64> = BTreeMap::new();
        let mut ssa_to_type: BTreeMap<String, MlirType> = BTreeMap::new();
        let mut instructions = Vec::new();
        let mut param_shapes = Vec::new();
        let mut param_names = Vec::new();

        for (p_idx, arg) in args.iter().enumerate() {
            let id = self.alloc_inst_id();
            let sp = mlir_type_to_xla_shape_proto(&arg.ty);
            let sharding = arg
                .attrs
                .get("sdy.sharding")
                .or_else(|| arg.attrs.get("mhlo.sharding"))
                .map(|a| {
                    crate::compiler::passes::ParsedShardingSpec::from_str_with_partitions(
                        &a.to_mlir_string(),
                        1,
                    )
                    .to_op_sharding_proto()
                });
            let clean_name = String::from(arg.ssa_name.trim_start_matches('%'));
            param_shapes.push(sp.clone());
            param_names.push(clean_name.clone());
            ssa_to_id.insert(arg.ssa_name.clone(), id);
            ssa_to_type.insert(arg.ssa_name.clone(), arg.ty.clone());
            instructions.push(HloInstructionProto {
                name: clean_name,
                opcode: String::from("parameter"),
                shape: Some(sp),
                id,
                parameter_number: i64::try_from(p_idx).unwrap_or(0),
                sharding,
                ..HloInstructionProto::default()
            });
        }

        let mut root_id = 0_i64;
        for op in ops {
            if op.op_kind == AstOpKind::Return {
                let ret_ids: Vec<i64> = op
                    .operands
                    .iter()
                    .filter_map(|opnd| Self::resolve_operand_id(opnd, &ssa_to_id))
                    .collect();
                if ret_ids.len() == 1 {
                    root_id = ret_ids.first().copied().unwrap_or(0);
                } else if ret_ids.len() > 1 {
                    let tup_id = self.alloc_inst_id();
                    let tup_elem_types: Vec<MlirType> = if declared_results.len() == ret_ids.len() {
                        declared_results.to_vec()
                    } else {
                        op.operands
                            .iter()
                            .map(|o| {
                                ssa_to_type
                                    .get(&o.name)
                                    .cloned()
                                    .unwrap_or(MlirType::Scalar(ElementType::F32))
                            })
                            .collect()
                    };
                    let tup_ty = MlirType::Tuple(tup_elem_types);
                    instructions.push(HloInstructionProto {
                        name: format!("{comp_name}_return_tuple"),
                        opcode: String::from("tuple"),
                        shape: Some(mlir_type_to_xla_shape_proto(&tup_ty)),
                        operand_ids: ret_ids,
                        id: tup_id,
                        ..HloInstructionProto::default()
                    });
                    root_id = tup_id;
                }
                continue;
            }

            let mut called_computation_ids = Vec::new();
            for (r_idx, reg) in op.regions.iter().enumerate() {
                if let Some(blk) = reg.blocks.first() {
                    let sub_id = self.alloc_comp_id();
                    let sub_name = format!("{comp_name}_{}_region_{r_idx}_{sub_id}", op.mnemonic);
                    let sub_comp = self.lower_block_to_computation(
                        &sub_name,
                        sub_id,
                        &blk.arguments,
                        &blk.operations,
                        &[],
                    );
                    self.computations.push(sub_comp);
                    called_computation_ids.push(sub_id);
                }
            }
            if let Some(callee) = op.attributes.get("callee").and_then(MlirAttribute::as_str)
                && let Some(&cid) = self.func_ids.get(callee.trim_start_matches('@'))
            {
                called_computation_ids.push(cid);
            }

            let operand_ids: Vec<i64> = op
                .operands
                .iter()
                .filter_map(|opnd| Self::resolve_operand_id(opnd, &ssa_to_id))
                .collect();

            let res_ty = if op.signature.results.len() > 1 {
                MlirType::Tuple(op.signature.results.clone())
            } else {
                op.signature
                    .results
                    .first()
                    .cloned()
                    .or_else(|| match op.attributes.get("value") {
                        Some(MlirAttribute::DenseElements(de)) => {
                            de.tensor_type.clone().map(MlirType::RankedTensor)
                        }
                        Some(MlirAttribute::BorrowedDenseSlab { tensor_type, .. }) => {
                            tensor_type.clone().map(MlirType::RankedTensor)
                        }
                        _ => None,
                    })
                    .or_else(|| {
                        op.operands
                            .first()
                            .and_then(|o| ssa_to_type.get(&o.name).cloned())
                    })
                    .unwrap_or(MlirType::Scalar(ElementType::F32))
            };
            let shape_proto = mlir_type_to_xla_shape_proto(&res_ty);

            let mut opcode = if matches!(op.dialect, DialectKind::Sdy)
                && matches!(op.mnemonic.as_str(), "sharding_constraint" | "reshard")
            {
                "reshape"
            } else {
                stablehlo_mnemonic_to_hlo_opcode(&op.mnemonic)
            };

            let mut eff_operand_ids = operand_ids;
            let shape_elem_count: usize = shape_proto.dimensions.iter().fold(1_usize, |acc, &d| {
                acc.saturating_mul(usize::try_from(d.max(1)).unwrap_or(1))
            });
            let splat_scalar_de = if opcode == "constant" && shape_elem_count >= 256 {
                match op.attributes.get("value") {
                    Some(MlirAttribute::DenseElements(de)) => {
                        let elem_ty = ElementType::from_raw(shape_proto.element_type)
                            .unwrap_or(ElementType::F32);
                        let single_val = de
                            .raw_bytes
                            .as_ref()
                            .map_or(de.values_f64.len() == 1, |raw| {
                                raw.len() == elem_ty.byte_size().max(1)
                            });
                        single_val.then_some((de, elem_ty))
                    }
                    _ => None,
                }
            } else {
                None
            };

            let literal = if let Some((de, elem_ty)) = splat_scalar_de {
                let scalar_shape =
                    mlir_type_to_xla_shape_proto(&MlirType::RankedTensor(RankedTensorType {
                        dims: Vec::new(),
                        element_type: elem_ty,
                        encoding: None,
                        layout: None,
                    }));
                let scalar_id = self.alloc_inst_id();
                instructions.push(HloInstructionProto {
                    name: format!("splat_scalar_{scalar_id}"),
                    opcode: String::from("constant"),
                    shape: Some(scalar_shape.clone()),
                    literal: Some(dense_elements_to_literal_proto(de, &scalar_shape)),
                    id: scalar_id,
                    ..HloInstructionProto::default()
                });
                opcode = "broadcast";
                eff_operand_ids = vec![scalar_id];
                None
            } else if opcode == "constant" {
                op.attributes.get("value").and_then(|a| match a {
                    MlirAttribute::DenseElements(de) => {
                        Some(dense_elements_to_literal_proto(de, &shape_proto))
                    }
                    MlirAttribute::BorrowedDenseSlab { slab, .. } => {
                        Some(borrowed_slab_to_literal_proto(slab, &shape_proto))
                    }
                    _ => None,
                })
            } else {
                None
            };

            let dimensions: Vec<i64> = op
                .attributes
                .get("dimensions")
                .or_else(|| op.attributes.get("broadcast_dimensions"))
                .or_else(|| op.attributes.get("permutation"))
                .map(|a| {
                    a.as_usize_vec()
                        .into_iter()
                        .map(|u| i64::try_from(u).unwrap_or(0))
                        .collect()
                })
                .or_else(|| {
                    op.attributes
                        .get("dimension")
                        .or_else(|| op.attributes.get("iota_dimension"))
                        .and_then(MlirAttribute::as_i64)
                        .map(|d| vec![d])
                })
                .unwrap_or_default();

            let dot_dimension_numbers = op
                .attributes
                .get("dot_dimension_numbers")
                .and_then(|a| match a {
                    MlirAttribute::DotDimensionNumbers(d) => Some(DotDimensionNumbers {
                        lhs_contracting_dimensions: usize_slice_to_i64(
                            &d.lhs_contracting_dimensions,
                        ),
                        rhs_contracting_dimensions: usize_slice_to_i64(
                            &d.rhs_contracting_dimensions,
                        ),
                        lhs_batch_dimensions: usize_slice_to_i64(&d.lhs_batching_dimensions),
                        rhs_batch_dimensions: usize_slice_to_i64(&d.rhs_batching_dimensions),
                    }),
                    _ => None,
                })
                .or_else(|| {
                    (op.mnemonic == "dot").then(|| DotDimensionNumbers {
                        lhs_contracting_dimensions: vec![1],
                        rhs_contracting_dimensions: vec![0],
                        lhs_batch_dimensions: Vec::new(),
                        rhs_batch_dimensions: Vec::new(),
                    })
                });

            let convolution_dimension_numbers =
                op.attributes
                    .get("dimension_numbers")
                    .and_then(|a| match a {
                        MlirAttribute::ConvDimensionNumbers(c) => {
                            Some(ConvolutionDimensionNumbers {
                                input_batch_dimension: i64::try_from(c.input_batch_dimension)
                                    .unwrap_or(0),
                                input_feature_dimension: i64::try_from(c.input_feature_dimension)
                                    .unwrap_or(0),
                                input_spatial_dimensions: usize_slice_to_i64(
                                    &c.input_spatial_dimensions,
                                ),
                                kernel_input_feature_dimension: i64::try_from(
                                    c.kernel_input_feature_dimension,
                                )
                                .unwrap_or(0),
                                kernel_output_feature_dimension: i64::try_from(
                                    c.kernel_output_feature_dimension,
                                )
                                .unwrap_or(0),
                                kernel_spatial_dimensions: usize_slice_to_i64(
                                    &c.kernel_spatial_dimensions,
                                ),
                                output_batch_dimension: i64::try_from(c.output_batch_dimension)
                                    .unwrap_or(0),
                                output_feature_dimension: i64::try_from(c.output_feature_dimension)
                                    .unwrap_or(0),
                                output_spatial_dimensions: usize_slice_to_i64(
                                    &c.output_spatial_dimensions,
                                ),
                            })
                        }
                        _ => None,
                    });

            let gather_dimension_numbers = op.attributes.values().find_map(|a| match a {
                MlirAttribute::GatherDimensionNumbers(g) => Some(GatherDimensionNumbers {
                    offset_dims: usize_slice_to_i64(&g.offset_dims),
                    collapsed_slice_dims: usize_slice_to_i64(&g.collapsed_slice_dims),
                    start_index_map: usize_slice_to_i64(&g.start_index_map),
                    index_vector_dim: i64::try_from(g.index_vector_dim).unwrap_or(0),
                    operand_batching_dims: usize_slice_to_i64(&g.operand_batching_dims),
                    start_indices_batching_dims: usize_slice_to_i64(&g.start_indices_batching_dims),
                }),
                _ => None,
            });

            let scatter_dimension_numbers = op.attributes.values().find_map(|a| match a {
                MlirAttribute::ScatterDimensionNumbers(s) => Some(ScatterDimensionNumbers {
                    update_window_dims: usize_slice_to_i64(&s.update_window_dims),
                    inserted_window_dims: usize_slice_to_i64(&s.inserted_window_dims),
                    scatter_dims_to_operand_dims: usize_slice_to_i64(
                        &s.scatter_dims_to_operand_dims,
                    ),
                    index_vector_dim: i64::try_from(s.index_vector_dim).unwrap_or(0),
                    input_batching_dims: usize_slice_to_i64(&s.input_batching_dims),
                    scatter_indices_batching_dims: usize_slice_to_i64(
                        &s.scatter_indices_batching_dims,
                    ),
                }),
                _ => None,
            });

            let slice_dimensions: Vec<HloSliceDimensionsProto> = if opcode == "slice" {
                let starts = op
                    .attributes
                    .get("start_indices")
                    .map(MlirAttribute::as_usize_vec)
                    .unwrap_or_default();
                let limits = op
                    .attributes
                    .get("limit_indices")
                    .map(MlirAttribute::as_usize_vec)
                    .unwrap_or_default();
                let strides = op
                    .attributes
                    .get("strides")
                    .map(MlirAttribute::as_usize_vec)
                    .unwrap_or_default();
                starts
                    .iter()
                    .zip(&limits)
                    .enumerate()
                    .map(|(i, (&s, &l))| HloSliceDimensionsProto {
                        start: i64::try_from(s).unwrap_or(0),
                        limit: i64::try_from(l).unwrap_or(0),
                        stride: i64::try_from(strides.get(i).copied().unwrap_or(1).max(1))
                            .unwrap_or(1),
                    })
                    .collect()
            } else {
                Vec::new()
            };

            let padding_config = if opcode == "pad" {
                let lo = op
                    .attributes
                    .get("edge_padding_low")
                    .map(MlirAttribute::as_usize_vec)
                    .unwrap_or_default();
                let hi = op
                    .attributes
                    .get("edge_padding_high")
                    .map(MlirAttribute::as_usize_vec)
                    .unwrap_or_default();
                let intr = op
                    .attributes
                    .get("interior_padding")
                    .map(MlirAttribute::as_usize_vec)
                    .unwrap_or_default();
                let rank = lo.len().max(hi.len()).max(intr.len());
                (rank > 0).then(|| PaddingConfig {
                    dimensions: (0..rank)
                        .map(|i| PaddingConfigDimension {
                            edge_padding_low: i64::try_from(lo.get(i).copied().unwrap_or(0))
                                .unwrap_or(0),
                            edge_padding_high: i64::try_from(hi.get(i).copied().unwrap_or(0))
                                .unwrap_or(0),
                            interior_padding: i64::try_from(intr.get(i).copied().unwrap_or(0))
                                .unwrap_or(0),
                        })
                        .collect(),
                })
            } else {
                None
            };

            let comparison_direction = match op.attributes.get("comparison_direction") {
                Some(MlirAttribute::ComparisonDirection(dir)) => String::from(dir.as_str()),
                Some(MlirAttribute::String(s)) => s.clone(),
                _ => String::new(),
            };
            let comparison_type = match op
                .attributes
                .get("compare_type")
                .or_else(|| op.attributes.get("comparison_type"))
            {
                Some(MlirAttribute::ComparisonType(ct)) => String::from(match ct {
                    ComparisonType::Float => "FLOAT",
                    ComparisonType::TotalOrder => "TOTALORDER",
                    ComparisonType::Signed => "SIGNED",
                    ComparisonType::Unsigned => "UNSIGNED",
                }),
                _ => String::new(),
            };

            let tuple_index = match op.op_kind {
                AstOpKind::GetTupleElement { index } => i64::try_from(index).unwrap_or(0),
                _ => op
                    .attributes
                    .get("index")
                    .and_then(MlirAttribute::as_i64)
                    .unwrap_or(0),
            };

            let replica_groups =
                op.attributes
                    .get("replica_groups")
                    .map_or_else(Vec::new, |attr| {
                        attr.to_replica_groups(&self.sdy_meshes)
                            .into_iter()
                            .map(|grp| ReplicaGroup {
                                replica_ids: grp
                                    .into_iter()
                                    .map(|r| i64::try_from(r).unwrap_or(0))
                                    .collect(),
                            })
                            .collect()
                    });

            let sharding = op
                .attributes
                .get("sdy.sharding")
                .or_else(|| op.attributes.get("mhlo.sharding"))
                .map(|a| {
                    crate::compiler::passes::ParsedShardingSpec::from_str_with_partitions(
                        &a.to_mlir_string(),
                        1,
                    )
                    .to_op_sharding_proto()
                });

            let custom_call_target = op
                .attributes
                .get("call_target_name")
                .and_then(MlirAttribute::as_str)
                .map_or_else(
                    || {
                        if opcode == "custom-call" && op.mnemonic != "custom_call" {
                            format!("{}.{}", op.dialect.as_str(), op.mnemonic)
                        } else {
                            String::new()
                        }
                    },
                    String::from,
                );

            let inst_id = self.alloc_inst_id();
            let inst_name = op.results.first().map_or_else(
                || format!("{opcode}_{inst_id}"),
                |r| String::from(r.name.trim_start_matches('%')),
            );

            let prec_levels = op
                .attributes
                .get("precision_config")
                .or_else(|| op.attributes.get("precision"))
                .map_or_else(Vec::new, MlirAttribute::as_precision_levels);
            let precision_config =
                (!prec_levels.is_empty()).then(|| crate::proto::PrecisionConfig {
                    operand_precision: prec_levels.iter().map(|l| l.to_xla_proto_i32()).collect(),
                    algorithm: 0,
                });

            instructions.push(HloInstructionProto {
                name: inst_name,
                opcode: String::from(opcode),
                shape: Some(shape_proto),
                literal,
                tuple_index,
                dimensions,
                convolution_dimension_numbers,
                slice_dimensions,
                padding_config,
                dot_dimension_numbers,
                precision_config,
                gather_dimension_numbers,
                scatter_dimension_numbers,
                gather_slice_sizes: op
                    .attributes
                    .get("slice_sizes")
                    .map(|a| {
                        a.as_usize_vec()
                            .into_iter()
                            .map(|u| i64::try_from(u).unwrap_or(0))
                            .collect()
                    })
                    .unwrap_or_default(),
                comparison_direction,
                comparison_type,
                replica_groups,
                channel_id: op
                    .attributes
                    .get("channel_id")
                    .and_then(MlirAttribute::as_i64)
                    .unwrap_or(0),
                custom_call_target,
                sharding,
                id: inst_id,
                operand_ids: eff_operand_ids,
                called_computation_ids,
                ..HloInstructionProto::default()
            });

            if op.results.len() == 1 && op.results.first().is_some_and(|r| r.count > 1) {
                let base_name = op
                    .results
                    .first()
                    .map_or_else(String::new, |r| r.name.clone());
                ssa_to_id.insert(base_name.clone(), inst_id);
                let count = op.results.first().map_or(0, |r| r.count);
                for sub_i in 0..count {
                    let gte_id = self.alloc_inst_id();
                    let elem_ty = op
                        .signature
                        .results
                        .get(sub_i)
                        .cloned()
                        .unwrap_or(MlirType::Scalar(ElementType::F32));
                    instructions.push(HloInstructionProto {
                        name: format!("{}_{sub_i}", base_name.trim_start_matches('%')),
                        opcode: String::from("get-tuple-element"),
                        shape: Some(mlir_type_to_xla_shape_proto(&elem_ty)),
                        tuple_index: i64::try_from(sub_i).unwrap_or(0),
                        id: gte_id,
                        operand_ids: vec![inst_id],
                        ..HloInstructionProto::default()
                    });
                    ssa_to_id.insert(format!("{base_name}#{sub_i}"), gte_id);
                    ssa_to_type.insert(format!("{base_name}#{sub_i}"), elem_ty);
                }
            } else if op.results.len() > 1 {
                ssa_to_id.insert(
                    op.results
                        .first()
                        .map_or_else(String::new, |r| r.name.clone()),
                    inst_id,
                );
                for (sub_i, res_item) in op.results.iter().enumerate() {
                    let gte_id = self.alloc_inst_id();
                    let elem_ty = op
                        .signature
                        .results
                        .get(sub_i)
                        .cloned()
                        .unwrap_or(MlirType::Scalar(ElementType::F32));
                    instructions.push(HloInstructionProto {
                        name: format!("{}_gte", res_item.name.trim_start_matches('%')),
                        opcode: String::from("get-tuple-element"),
                        shape: Some(mlir_type_to_xla_shape_proto(&elem_ty)),
                        tuple_index: i64::try_from(sub_i).unwrap_or(0),
                        id: gte_id,
                        operand_ids: vec![inst_id],
                        ..HloInstructionProto::default()
                    });
                    ssa_to_id.insert(res_item.name.clone(), gte_id);
                    ssa_to_type.insert(res_item.name.clone(), elem_ty);
                }
            } else if let Some(first_res) = op.results.first() {
                ssa_to_id.insert(first_res.name.clone(), inst_id);
                ssa_to_type.insert(first_res.name.clone(), res_ty);
            }
            root_id = inst_id;
        }

        if root_id == 0 {
            root_id = instructions.last().map_or(0, |i| i.id);
        }
        let result_shape = instructions
            .iter()
            .find(|i| i.id == root_id)
            .and_then(|i| i.shape.clone());

        HloComputationProto {
            name: String::from(comp_name),
            instructions,
            program_shape: Some(ProgramShapeProto {
                parameters: param_shapes,
                result: result_shape,
                parameter_names: param_names,
            }),
            id: comp_id,
            root_id,
            ..HloComputationProto::default()
        }
    }
}

/// Losslessly converts a `StableHLO` [`AstModule`] (`func.func` + `stablehlo.*`) into an `OpenXLA` [`HloModuleProto`].
///
/// If `ast` contains textual XLA HLO computations (`ast.hlo_computations`), delegates to [`crate::compiler::hlo_parser::hlo_ast_to_proto`].
///
/// # Arguments
///
/// * `ast` - Verified [`AstModule`] to convert.
///
/// # Errors
///
/// Returns [`LibTpuError::CompilationFailed`] if `ast` contains neither MLIR functions/operations nor HLO computations.
pub fn stablehlo_to_hlo_module_proto(ast: &AstModule) -> LibTpuResult<HloModuleProto> {
    if !ast.hlo_computations.is_empty() && ast.functions.is_empty() {
        return Ok(crate::compiler::hlo_parser::hlo_ast_to_proto(ast));
    }
    if ast.functions.is_empty() && ast.top_level_operations.is_empty() {
        return Err(LibTpuError::CompilationFailed {
            reason: String::from("Cannot convert empty StableHLO AstModule to HloModuleProto"),
        });
    }

    let mut working = ast.clone();
    crate::compiler::parser::legalize_chlo_in_ast_module(&mut working);

    let mut builder = StableHloToProtoBuilder {
        next_inst_id: 1,
        next_comp_id: 1,
        computations: Vec::new(),
        func_ids: BTreeMap::new(),
        sdy_meshes: working.sdy_meshes.clone(),
    };

    if working.functions.is_empty() {
        let cid = builder.alloc_comp_id();
        let entry_comp = builder.lower_block_to_computation(
            "main",
            cid,
            &[],
            &working.top_level_operations,
            &[],
        );
        let host_shape = entry_comp.program_shape.clone();
        builder.computations.push(entry_comp);
        return Ok(HloModuleProto {
            name: working
                .name
                .unwrap_or_else(|| String::from("stablehlo_module")),
            entry_computation_name: String::from("main"),
            entry_computation_id: cid,
            computations: builder.computations,
            host_program_shape: host_shape,
            ..HloModuleProto::default()
        });
    }

    for func in &working.functions {
        let cid = builder.alloc_comp_id();
        builder.func_ids.insert(func.name.clone(), cid);
    }

    let entry_idx = working
        .functions
        .iter()
        .position(|f| f.name == "main" || f.visibility == Visibility::Public)
        .unwrap_or_else(|| working.functions.len().saturating_sub(1));

    let mut entry_comp_name = String::from("main");
    let mut entry_comp_id = 1_i64;
    let mut host_program_shape = None;

    for (idx, func) in working.functions.iter().enumerate() {
        let cid = builder.func_ids.get(&func.name).copied().unwrap_or(1);
        let ops: Vec<AstOperation> = func
            .body
            .blocks
            .iter()
            .flat_map(|b| b.operations.iter().cloned())
            .collect();
        let result_types: Vec<MlirType> = func.results.iter().map(|r| r.ty.clone()).collect();
        let comp = builder.lower_block_to_computation(
            &func.name,
            cid,
            &func.arguments,
            &ops,
            &result_types,
        );
        if idx == entry_idx {
            entry_comp_name.clone_from(&func.name);
            entry_comp_id = cid;
            host_program_shape.clone_from(&comp.program_shape);
        }
        builder.computations.push(comp);
    }

    Ok(HloModuleProto {
        name: working
            .name
            .unwrap_or_else(|| String::from("stablehlo_module")),
        entry_computation_name: entry_comp_name,
        entry_computation_id: entry_comp_id,
        computations: builder.computations,
        host_program_shape,
        ..HloModuleProto::default()
    })
}
