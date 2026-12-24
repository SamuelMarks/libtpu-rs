//! Unit tests for Shardy propagation, GSPMD 6-collective synthesis, and dot/conv legalizers.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::ProtoSchemaMessage as _;

#[test]
#[allow(clippy::too_many_lines)]
fn test_shardy_propagation_priorities_subaxes_closed_and_unreduced() -> LibTpuResult<()> {
    let mesh = ShardyMeshProto {
        name: String::from("mesh2d"),
        axes: vec![
            ShardyMeshAxisProto {
                name: String::from("data"),
                size: 4,
            },
            ShardyMeshAxisProto {
                name: String::from("model"),
                size: 2,
            },
        ],
        device_ids: (0..8).collect(),
    };

    // Sub-axis [pre_size=1, size=2] on "data", priority 0, plus closed dim on rhs
    let lhs_sdy = ShardyTensorShardingProto {
        mesh_name: String::from("mesh2d"),
        dim_shardings: vec![
            ShardyDimensionShardingProto {
                axes: vec![ShardyAxisRefProto {
                    name: String::from("data"),
                    sub_axis_info: Some(ShardySubAxisInfoProto {
                        pre_size: 1,
                        size: 2,
                    }),
                }],
                is_closed: false,
                priority: 0,
            },
            ShardyDimensionShardingProto {
                axes: vec![ShardyAxisRefProto {
                    name: String::from("model"),
                    sub_axis_info: None,
                }],
                is_closed: true,
                priority: 1,
            },
        ],
        replicated_axes: Vec::new(),
        unreduced_axes: Vec::new(),
    };

    let rhs_sdy = ShardyTensorShardingProto {
        mesh_name: String::from("mesh2d"),
        dim_shardings: vec![
            ShardyDimensionShardingProto {
                axes: vec![ShardyAxisRefProto {
                    name: String::from("model"),
                    sub_axis_info: None,
                }],
                is_closed: true,
                priority: 0,
            },
            ShardyDimensionShardingProto {
                axes: vec![ShardyAxisRefProto {
                    name: String::from("data"),
                    sub_axis_info: Some(ShardySubAxisInfoProto {
                        pre_size: 2,
                        size: 2,
                    }),
                }],
                is_closed: false,
                priority: 2,
            },
        ],
        replicated_axes: Vec::new(),
        unreduced_axes: Vec::new(),
    };

    let comp = HloComputationProto {
        id: 1,
        name: String::from("main"),
        root_id: 5,
        instructions: vec![
            HloInstructionProto {
                id: 1,
                name: String::from("p0"),
                opcode: String::from("parameter"),
                parameter_number: 0,
                shape: Some(f32_shape(&[16, 8])),
                frontend_attributes: Some(sdy_front_attrs(&lhs_sdy)),
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 2,
                name: String::from("p1"),
                opcode: String::from("parameter"),
                parameter_number: 1,
                shape: Some(f32_shape(&[8, 16])),
                frontend_attributes: Some(sdy_front_attrs(&rhs_sdy)),
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 3,
                name: String::from("dot0"),
                opcode: String::from("dot"),
                shape: Some(f32_shape(&[16, 16])),
                operand_ids: vec![1, 2],
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 4,
                name: String::from("tr0"),
                opcode: String::from("transpose"),
                shape: Some(f32_shape(&[16, 16])),
                operand_ids: vec![3],
                dimensions: vec![1, 0],
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 5,
                name: String::from("act0"),
                opcode: String::from("tanh"),
                shape: Some(f32_shape(&[16, 16])),
                operand_ids: vec![4],
                ..HloInstructionProto::default()
            },
        ],
        ..HloComputationProto::default()
    };

    let mut module = HloModuleProto {
        id: 1,
        name: String::from("sdy_mod"),
        entry_computation_id: 1,
        computations: vec![comp],
        ..HloModuleProto::default()
    };

    let report = ShardyPropagationPass::new(mesh).run(&mut module)?;
    assert!(report.priority_tiers_evaluated >= 2);
    assert!(report.propagated_edges >= 2);
    assert!(report.unreduced_instructions >= 1);
    assert_eq!(module.spmd_parameters_shardings.len(), 2);
    assert!(module.spmd_output_sharding.is_some());

    // Also test backward propagation from consumer onto open parameter + OpSharding fallback
    let out_sdy = ShardyTensorShardingProto {
        mesh_name: String::from("mesh"),
        dim_shardings: vec![
            ShardyDimensionShardingProto {
                axes: vec![ShardyAxisRefProto {
                    name: String::from("data"),
                    sub_axis_info: None,
                }],
                is_closed: false,
                priority: 0,
            },
            ShardyDimensionShardingProto {
                axes: Vec::new(),
                is_closed: true,
                priority: 0,
            },
        ],
        replicated_axes: Vec::new(),
        unreduced_axes: Vec::new(),
    };
    let mut back_mod = HloModuleProto {
        id: 2,
        entry_computation_id: 10,
        computations: vec![HloComputationProto {
            id: 10,
            root_id: 13,
            instructions: vec![
                HloInstructionProto {
                    id: 11,
                    name: String::from("in0"),
                    opcode: String::from("parameter"),
                    parameter_number: 0,
                    shape: Some(f32_shape(&[8, 8])),
                    sharding: Some(OpShardingProto {
                        r#type: 3,
                        tile_assignment_dimensions: vec![1, 4],
                        tile_assignment_devices: vec![0, 1, 2, 3],
                        ..OpShardingProto::default()
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 12,
                    name: String::from("tr_back"),
                    opcode: String::from("transpose"),
                    shape: Some(f32_shape(&[8, 8])),
                    operand_ids: vec![11],
                    dimensions: vec![1, 0],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 13,
                    name: String::from("neg_out"),
                    opcode: String::from("negate"),
                    shape: Some(f32_shape(&[8, 8])),
                    operand_ids: vec![12],
                    frontend_attributes: Some(sdy_front_attrs(&out_sdy)),
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let lin_rep = ShardyPropagationPass::with_linear_mesh(4).run(&mut back_mod)?;
    assert!(lin_rep.iterations >= 1);

    // Error paths: invalid mesh axis, unknown axis, invalid sub-axis, malformed JSON
    let bad_mesh = ShardyMeshProto {
        name: String::from("bad"),
        axes: vec![ShardyMeshAxisProto {
            name: String::new(),
            size: 0,
        }],
        device_ids: Vec::new(),
    };
    assert!(
        ShardyPropagationPass::new(bad_mesh)
            .run(&mut back_mod)
            .is_err()
    );

    let unknown_ax = ShardyTensorShardingProto {
        mesh_name: String::from("mesh"),
        dim_shardings: vec![ShardyDimensionShardingProto {
            axes: vec![ShardyAxisRefProto {
                name: String::from("missing_axis"),
                sub_axis_info: None,
            }],
            is_closed: false,
            priority: 0,
        }],
        replicated_axes: Vec::new(),
        unreduced_axes: Vec::new(),
    };
    let mut err_mod = HloModuleProto {
        computations: vec![HloComputationProto {
            id: 1,
            instructions: vec![HloInstructionProto {
                id: 1,
                name: String::from("bad_op"),
                opcode: String::from("parameter"),
                shape: Some(f32_shape(&[4, 4])),
                frontend_attributes: Some(sdy_front_attrs(&unknown_ax)),
                ..HloInstructionProto::default()
            }],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert!(
        ShardyPropagationPass::with_linear_mesh(4)
            .run(&mut err_mod)
            .is_err()
    );

    let bad_sub = ShardyTensorShardingProto {
        mesh_name: String::from("mesh"),
        dim_shardings: vec![
            ShardyDimensionShardingProto {
                axes: vec![ShardyAxisRefProto {
                    name: String::from("data"),
                    sub_axis_info: Some(ShardySubAxisInfoProto {
                        pre_size: 4,
                        size: 4,
                    }),
                }],
                is_closed: false,
                priority: 0,
            },
            ShardyDimensionShardingProto::default(),
            ShardyDimensionShardingProto::default(),
        ],
        replicated_axes: Vec::new(),
        unreduced_axes: Vec::new(),
    };
    if let Some(c) = err_mod.computations.first_mut()
        && let Some(i) = c.instructions.first_mut()
    {
        i.frontend_attributes = Some(sdy_front_attrs(&bad_sub));
    }
    assert!(
        ShardyPropagationPass::with_linear_mesh(4)
            .run(&mut err_mod)
            .is_err()
    );

    if let Some(c) = err_mod.computations.first_mut()
        && let Some(i) = c.instructions.first_mut()
    {
        let mut bad_fa = FrontendAttributes::default();
        bad_fa.map.insert(
            String::from(SDY_SHARDING_ATTR_KEY),
            String::from("{not_json"),
        );
        i.frontend_attributes = Some(bad_fa);
    }
    assert!(
        ShardyPropagationPass::with_linear_mesh(4)
            .run(&mut err_mod)
            .is_err()
    );

    // Empty axes mesh validation bypass
    let empty_mesh = ShardyMeshProto::default();
    let mut empty_mod = HloModuleProto::default();
    assert!(
        ShardyPropagationPass::new(empty_mesh)
            .run(&mut empty_mod)
            .is_ok()
    );

    Ok(())
}

#[test]
fn test_gspmd_partitioner_synthesizes_all_six_collectives() -> LibTpuResult<()> {
    let mesh = ShardyMeshProto {
        name: String::from("mesh"),
        axes: vec![
            ShardyMeshAxisProto {
                name: String::from("data"),
                size: 2,
            },
            ShardyMeshAxisProto {
                name: String::from("model"),
                size: 2,
            },
        ],
        device_ids: vec![0, 1, 2, 3],
    };

    let shard_dim0 = ShardyTensorShardingProto {
        mesh_name: String::from("mesh"),
        dim_shardings: vec![
            ShardyDimensionShardingProto {
                axes: vec![ShardyAxisRefProto {
                    name: String::from("data"),
                    sub_axis_info: None,
                }],
                is_closed: true,
                priority: 0,
            },
            ShardyDimensionShardingProto::default(),
        ],
        replicated_axes: Vec::new(),
        unreduced_axes: Vec::new(),
    };
    let shard_dim1 = ShardyTensorShardingProto {
        mesh_name: String::from("mesh"),
        dim_shardings: vec![
            ShardyDimensionShardingProto::default(),
            ShardyDimensionShardingProto {
                axes: vec![ShardyAxisRefProto {
                    name: String::from("data"),
                    sub_axis_info: None,
                }],
                is_closed: true,
                priority: 0,
            },
        ],
        replicated_axes: Vec::new(),
        unreduced_axes: Vec::new(),
    };
    let replicated_sdy = ShardyTensorShardingProto {
        mesh_name: String::from("mesh"),
        dim_shardings: vec![
            ShardyDimensionShardingProto::default(),
            ShardyDimensionShardingProto::default(),
        ],
        replicated_axes: Vec::new(),
        unreduced_axes: Vec::new(),
    };
    let unreduced_all_reduce = ShardyTensorShardingProto {
        mesh_name: String::from("mesh"),
        dim_shardings: vec![
            ShardyDimensionShardingProto::default(),
            ShardyDimensionShardingProto::default(),
        ],
        replicated_axes: Vec::new(),
        unreduced_axes: vec![ShardyAxisRefProto {
            name: String::from("model"),
            sub_axis_info: None,
        }],
    };
    let unreduced_reduce_scatter = ShardyTensorShardingProto {
        mesh_name: String::from("mesh"),
        dim_shardings: vec![
            ShardyDimensionShardingProto {
                axes: vec![ShardyAxisRefProto {
                    name: String::from("model"),
                    sub_axis_info: None,
                }],
                is_closed: true,
                priority: 0,
            },
            ShardyDimensionShardingProto::default(),
        ],
        replicated_axes: Vec::new(),
        unreduced_axes: vec![ShardyAxisRefProto {
            name: String::from("model"),
            sub_axis_info: None,
        }],
    };

    let mut halo_fa = sdy_front_attrs(&shard_dim0);
    halo_fa
        .map
        .insert(String::from(SPMD_HALO_SHIFT_ATTR_KEY), String::from("1"));

    let mut module = HloModuleProto {
        id: 1,
        name: String::from("gspmd_all6"),
        entry_computation_id: 1,
        host_program_shape: Some(ProgramShapeProto {
            parameters: vec![f32_shape(&[8, 8]), f32_shape(&[8, 8])],
            result: Some(f32_shape(&[8, 8])),
            parameter_names: vec![String::from("p0"), String::from("p1")],
        }),
        computations: vec![HloComputationProto {
            id: 1,
            name: String::from("main"),
            root_id: 6,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    name: String::from("p0"),
                    opcode: String::from("parameter"),
                    parameter_number: 0,
                    shape: Some(f32_shape(&[8, 8])),
                    frontend_attributes: Some(halo_fa),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    name: String::from("p1"),
                    opcode: String::from("parameter"),
                    parameter_number: 1,
                    shape: Some(f32_shape(&[8, 8])),
                    frontend_attributes: Some(sdy_front_attrs(&shard_dim0)),
                    ..HloInstructionProto::default()
                },
                // Consumer sharded on dim1 -> triggers AllToAll from p1 (dim0 -> dim1)
                HloInstructionProto {
                    id: 3,
                    name: String::from("reshard_a2a"),
                    opcode: String::from("abs"),
                    shape: Some(f32_shape(&[8, 8])),
                    operand_ids: vec![2],
                    frontend_attributes: Some(sdy_front_attrs(&shard_dim1)),
                    ..HloInstructionProto::default()
                },
                // Consumer replicated -> triggers AllGather from reshard_a2a (dim1 -> replicated)
                HloInstructionProto {
                    id: 4,
                    name: String::from("gather_ag"),
                    opcode: String::from("negate"),
                    shape: Some(f32_shape(&[8, 8])),
                    operand_ids: vec![3],
                    frontend_attributes: Some(sdy_front_attrs(&replicated_sdy)),
                    ..HloInstructionProto::default()
                },
                // Unreduced + sharded on model -> triggers ReduceScatter
                HloInstructionProto {
                    id: 5,
                    name: String::from("dot_rs"),
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[8, 8])),
                    operand_ids: vec![1, 4],
                    frontend_attributes: Some(sdy_front_attrs(&unreduced_reduce_scatter)),
                    ..HloInstructionProto::default()
                },
                // Unreduced + replicated + ragged -> triggers AllReduce + RaggedAllToAll
                HloInstructionProto {
                    id: 6,
                    name: String::from("dot_ar_ragged"),
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[8, 8])),
                    operand_ids: vec![5, 4],
                    frontend_attributes: Some({
                        let mut fa = sdy_front_attrs(&unreduced_all_reduce);
                        fa.map.insert(
                            String::from(SPMD_RAGGED_RESHARD_ATTR_KEY),
                            String::from("true"),
                        );
                        fa
                    }),
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };

    let rep = GspmdPartitionerPass::new(mesh, 4).run(&mut module)?;
    assert_eq!(rep.all_reduce_count, 1);
    assert_eq!(rep.reduce_scatter_count, 1);
    assert_eq!(rep.all_gather_count, 1);
    assert_eq!(rep.all_to_all_count, 1);
    assert_eq!(rep.collective_permute_count, 1);
    assert_eq!(rep.ragged_all_to_all_count, 1);

    // Check replica group builder when device_ids length differs or axis missing
    let fallback_groups = build_replica_groups_for_axis(
        &ShardyMeshProto {
            name: String::from("m"),
            axes: vec![ShardyMeshAxisProto {
                name: String::from("x"),
                size: 2,
            }],
            device_ids: Vec::new(),
        },
        "x",
        2,
    );
    assert_eq!(fallback_groups.len(), 1);

    Ok(())
}

#[test]
fn test_dot_decomposer_and_convolution_legalizer_passes() -> LibTpuResult<()> {
    // 4D batched dot_general + canonical 2D dot + rank-3 batched canonical dot
    let mut dot_mod = HloModuleProto {
        id: 1,
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 5,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    name: String::from("lhs4d"),
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[2, 3, 4, 5])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    name: String::from("rhs4d"),
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[2, 5, 6, 4])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    name: String::from("dot4d"),
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[2, 3, 6])),
                    operand_ids: vec![1, 2],
                    dot_dimension_numbers: Some(DotDimensionNumbers {
                        lhs_batch_dimensions: vec![0],
                        rhs_batch_dimensions: vec![0],
                        lhs_contracting_dimensions: vec![2, 3],
                        rhs_contracting_dimensions: vec![3, 1],
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    name: String::from("w2d"),
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[18, 7])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 5,
                    name: String::from("dot_unbatched"),
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[2, 7])),
                    operand_ids: vec![3, 4],
                    dot_dimension_numbers: Some(DotDimensionNumbers {
                        lhs_batch_dimensions: Vec::new(),
                        rhs_batch_dimensions: Vec::new(),
                        lhs_contracting_dimensions: vec![1, 2],
                        rhs_contracting_dimensions: vec![0],
                    }),
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };

    let dot_rep = DotDecomposerPass.run(&mut dot_mod)?;
    assert_eq!(dot_rep.decomposed_dots, 2);
    assert!(dot_rep.inserted_wrappers >= 4);

    // Running DotDecomposerPass a second time sees already canonicalized dots!
    let second_rep = DotDecomposerPass.run(&mut dot_mod)?;
    assert_eq!(second_rep.decomposed_dots, 0);

    // Invalid DotDimensionNumbers error path
    let mut bad_dot_mod = HloModuleProto {
        computations: vec![HloComputationProto {
            id: 1,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[4, 4])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[4, 4])),
                    operand_ids: vec![1, 1],
                    dot_dimension_numbers: Some(DotDimensionNumbers {
                        lhs_contracting_dimensions: vec![9],
                        rhs_contracting_dimensions: vec![0],
                        lhs_batch_dimensions: Vec::new(),
                        rhs_batch_dimensions: Vec::new(),
                    }),
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert!(DotDecomposerPass.run(&mut bad_dot_mod).is_err());

    // ConvolutionLegalizerPass with padding, dilation, and spatial sharding halo exchange
    let mut conv_mod = HloModuleProto {
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 3,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    name: String::from("img"),
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[2, 8, 8, 4])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    name: String::from("kern"),
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[3, 3, 4, 16])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    name: String::from("conv0"),
                    opcode: String::from("convolution"),
                    shape: Some(f32_shape(&[2, 8, 8, 16])),
                    operand_ids: vec![1, 2],
                    convolution_dimension_numbers: Some(ConvolutionDimensionNumbers {
                        input_batch_dimension: 0,
                        input_feature_dimension: 3,
                        input_spatial_dimensions: vec![1, 2],
                        kernel_input_feature_dimension: 2,
                        kernel_output_feature_dimension: 3,
                        kernel_spatial_dimensions: vec![0, 1],
                        output_batch_dimension: 0,
                        output_feature_dimension: 3,
                        output_spatial_dimensions: vec![1, 2],
                    }),
                    window: Some(Window {
                        dimensions: vec![
                            WindowDimension {
                                size: 3,
                                stride: 1,
                                padding_low: 1,
                                padding_high: 1,
                                window_dilation: 1,
                                base_dilation: 2,
                                window_reversal: false,
                            },
                            WindowDimension {
                                size: 3,
                                stride: 1,
                                padding_low: 1,
                                padding_high: 1,
                                window_dilation: 1,
                                base_dilation: 1,
                                window_reversal: false,
                            },
                        ],
                    }),
                    sharding: Some(OpShardingProto {
                        r#type: 3,
                        tile_assignment_dimensions: vec![1, 2, 1, 1],
                        tile_assignment_devices: vec![0, 1],
                        ..OpShardingProto::default()
                    }),
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };

    let conv_rep = ConvolutionLegalizerPass::new(2).run(&mut conv_mod)?;
    assert_eq!(conv_rep.legalized_convolutions, 1);
    assert_eq!(conv_rep.inserted_pads, 1);
    assert_eq!(conv_rep.inserted_halo_exchanges, 1);

    // Error path: convolution with <2 operands
    let mut bad_conv = HloModuleProto {
        computations: vec![HloComputationProto {
            id: 1,
            instructions: vec![HloInstructionProto {
                id: 1,
                name: String::from("bad_conv"),
                opcode: String::from("convolution"),
                operand_ids: vec![1],
                ..HloInstructionProto::default()
            }],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert!(ConvolutionLegalizerPass::new(1).run(&mut bad_conv).is_err());

    Ok(())
}
