//! `Viperfish` (`v5`), `Ghostlite` (`v6e`), and `Ironwood` (`v7x`) `SCS`/`TAC`/`TEC` emitters.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Lowers `spec` into `Viperfish` (`v5e` / `v5p`) 3-engine `SparseCore` (`SCS` + `TAC` + `TEC`).
///
/// # Arguments
///
/// * `spec` - Source [`SparseEmbeddingKernelSpec`].
#[allow(clippy::too_many_lines)]
pub(super) fn lower_to_viperfish_sparsecore(
    spec: &SparseEmbeddingKernelSpec,
) -> DeepseaSparseCoreProgramEnvelope {
    use vfc_sc::{
        sparse_core_dma as sc_dma, sparse_core_scalar_alu as sc_sa,
        sparse_core_scalar_misc as sc_sm, sparse_core_scs_bundle as scs_b,
        sparse_core_stream as sc_st, sparse_core_tac_bundle as tac_b,
        sparse_core_tec_bundle as tec_b, sparse_core_tec_vector_alu as tec_va,
        sparse_core_tec_vector_load as tec_vl, sparse_core_tec_vector_store as tec_vs,
    };
    let (opt_tag, state_slots, uses_rsqrt, uses_clamp) =
        optimizer_hardware_microkernel_profile(&spec.optimizer_config.optimizer);
    let is_backward = !matches!(spec.workload_kind, SparseWorkloadKind::GatherForward);
    let lr_bits = spec.learning_rate_bits();

    // 1. Sequencer (`SCS`): TC->SC handshake, HBM<->SPMEM tile queue dispatch, SC->TC completion, Halt
    let scs_bundles = vec![
        ViperfishSparseCoreScsBundleProto {
            scalar_instruction: Some(scs_b::ScalarInstruction::ScalarAlu(
                vfc_sc::ScsScalarSubBundle {
                    scalar_alu_0: Some(vfc_sc::SparseCoreScalarAlu {
                        inst: Some(sc_sa::Inst::IntegerAdd(sc_sa::DestYx {
                            dest: Some(0),
                            x: Some(0),
                            y: Some(CommonScalarY::One as i32),
                        })),
                        latency: Some(1),
                        ..vfc_sc::SparseCoreScalarAlu::default()
                    }),
                    scalar_alu_1: None,
                },
            )),
            scalar_misc: Some(vfc_sc::SparseCoreScalarMisc {
                inst: Some(sc_sm::Inst::SyncGreaterOrEqual(sc_sm::Xy {
                    x: Some(spec.tc_sc_semaphores.tc_ready_flag.0),
                    y: Some(CommonScalarY::One as i32),
                })),
                ..vfc_sc::SparseCoreScalarMisc::default()
            }),
            immediates: Some(vfc_sc::SparseCoreImmediates {
                imm_0: Some(spec.batch_samples),
                imm_1: Some(spec.feature_dim),
                imm_2: Some(opt_tag),
                imm_3: Some(spec.tc_sc_semaphores.tc_ready_flag.0),
                ..vfc_sc::SparseCoreImmediates::default()
            }),
            ..ViperfishSparseCoreScsBundleProto::default()
        },
        ViperfishSparseCoreScsBundleProto {
            scalar_instruction: Some(scs_b::ScalarInstruction::Dma(vfc_sc::SparseCoreDma {
                inst: Some(sc_dma::Inst::SimpleDma(sc_dma::SimpleDma {
                    dma_sreg_source_offset: Some(0),
                    dma_sreg_dest_offset: Some(spec.spmem_base_offset.0),
                    ..sc_dma::SimpleDma::default()
                })),
                latency: Some(8),
                ..vfc_sc::SparseCoreDma::default()
            })),
            immediates: Some(vfc_sc::SparseCoreImmediates {
                imm_0: Some(spec.spmem_base_offset.0),
                imm_1: Some(u32::from(state_slots)),
                imm_2: Some(lr_bits),
                imm_3: Some(spec.tc_sc_semaphores.sc_done_flag.0),
                ..vfc_sc::SparseCoreImmediates::default()
            }),
            ..ViperfishSparseCoreScsBundleProto::default()
        },
        ViperfishSparseCoreScsBundleProto {
            scalar_instruction: Some(scs_b::ScalarInstruction::ScalarAlu(
                vfc_sc::ScsScalarSubBundle {
                    scalar_alu_0: Some(vfc_sc::SparseCoreScalarAlu {
                        inst: Some(sc_sa::Inst::Halt(sc_sa::Empty {})),
                        latency: Some(1),
                        ..vfc_sc::SparseCoreScalarAlu::default()
                    }),
                    scalar_alu_1: None,
                },
            )),
            scalar_misc: Some(vfc_sc::SparseCoreScalarMisc {
                inst: Some(sc_sm::Inst::SyncDone(sc_sm::X {
                    x: Some(spec.tc_sc_semaphores.sc_done_flag.0),
                })),
                ..vfc_sc::SparseCoreScalarMisc::default()
            }),
            immediates: Some(vfc_sc::SparseCoreImmediates {
                imm_0: Some(0),
                imm_3: Some(spec.tc_sc_semaphores.sc_done_flag.0),
                ..vfc_sc::SparseCoreImmediates::default()
            }),
            ..ViperfishSparseCoreScsBundleProto::default()
        },
    ];

    // 2. Tile Access (`TAC`): COO/CSR radix sort + deduplication + indirect HBM gather/scatter DMA
    let mut tile_access_bundles = vec![ViperfishSparseCoreTacBundleProto {
        scalar_instruction: Some(tac_b::ScalarInstruction::Stream(vfc_sc::SparseCoreStream {
            inst: Some(sc_st::Inst::IndirectStream(sc_st::IndirectStream {
                indirect_offset: Some(spec.spmem_base_offset.0),
                indirect_filter_en: Some(true),
                stream_opcode: Some(vfc_sc::StreamOpcode::Gather as i32),
                off_tile_memory_type: Some(vfc_sc::OffTileMemoryType::Hbm as i32),
                tile_local_memory_type: Some(vfc_sc::TileLocalMemoryType::TileSpmem as i32),
                set_done_bit: Some(!is_backward),
                ..sc_st::IndirectStream::default()
            })),
            latency: Some(12),
            ..vfc_sc::SparseCoreStream::default()
        })),
        immediates: Some(vfc_sc::SparseCoreImmediates {
            imm_0: Some(spec.spmem_base_offset.0),
            imm_1: Some(spec.feature_dim),
            imm_2: Some(opt_tag),
            ..vfc_sc::SparseCoreImmediates::default()
        }),
        ..ViperfishSparseCoreTacBundleProto::default()
    }];
    if is_backward {
        tile_access_bundles.push(ViperfishSparseCoreTacBundleProto {
            scalar_instruction: Some(tac_b::ScalarInstruction::Stream(vfc_sc::SparseCoreStream {
                inst: Some(sc_st::Inst::IndirectStream(sc_st::IndirectStream {
                    indirect_offset: Some(spec.spmem_base_offset.0),
                    indirect_filter_en: Some(true),
                    stream_opcode: Some(vfc_sc::StreamOpcode::ScatterFloatAdd as i32),
                    off_tile_memory_type: Some(vfc_sc::OffTileMemoryType::Hbm as i32),
                    tile_local_memory_type: Some(vfc_sc::TileLocalMemoryType::TileSpmem as i32),
                    set_done_bit: Some(true),
                    ..sc_st::IndirectStream::default()
                })),
                latency: Some(12),
                ..vfc_sc::SparseCoreStream::default()
            })),
            immediates: Some(vfc_sc::SparseCoreImmediates {
                imm_0: Some(spec.spmem_base_offset.0 + 4096),
                imm_1: Some(spec.feature_dim),
                imm_2: Some(opt_tag),
                ..vfc_sc::SparseCoreImmediates::default()
            }),
            ..ViperfishSparseCoreTacBundleProto::default()
        });
    }

    // 3. Tile Execute (`TEC`): SPMEM vector load, combiner reduction & 19-optimizer update, SPMEM store
    let mut tile_exec_bundles = Vec::with_capacity(3);
    let combiner_scale_inst = match spec.combiner {
        EmbeddingCombiner::Sum => tec_va::Inst::VectorFloatAdd(tec_va::DestXySrcYVreg {
            dest: Some(2),
            x: Some(0),
            y_src: None,
            y_vreg: Some(1),
        }),
        EmbeddingCombiner::Mean | EmbeddingCombiner::Sqrtn => {
            tec_va::Inst::VectorFloatMultiply(tec_va::DestXySrcYVreg {
                dest: Some(2),
                x: Some(0),
                y_src: None,
                y_vreg: Some(1),
            })
        }
    };
    tile_exec_bundles.push(ViperfishSparseCoreTecBundleProto {
        vector_load: Some(vfc_sc::SparseCoreTecVectorLoad {
            inst: Some(tec_vl::Inst::TileSpmemIndexedLoad(
                tec_vl::DestBaseAddressOffsetStrideIndexMask {
                    dest: Some(0),
                    index: Some(1),
                    ..tec_vl::DestBaseAddressOffsetStrideIndexMask::default()
                },
            )),
            latency: Some(2),
            ..vfc_sc::SparseCoreTecVectorLoad::default()
        }),
        vector_alu_0: Some(vfc_sc::SparseCoreTecVectorAlu {
            inst: Some(combiner_scale_inst),
            latency: Some(2),
            ..vfc_sc::SparseCoreTecVectorAlu::default()
        }),
        immediates: Some(vfc_sc::SparseCoreImmediates {
            imm_0: Some(opt_tag),
            imm_1: Some(lr_bits),
            imm_2: Some(u32::from(state_slots)),
            ..vfc_sc::SparseCoreImmediates::default()
        }),
        ..ViperfishSparseCoreTecBundleProto::default()
    });

    if is_backward {
        let preconditioner_alu = if uses_rsqrt {
            Some(vfc_sc::SparseCoreTecVectorAlu {
                inst: Some(tec_va::Inst::ReciprocalSqrt(tec_va::X { x: Some(3) })),
                latency: Some(4),
                ..vfc_sc::SparseCoreTecVectorAlu::default()
            })
        } else {
            None
        };
        let clamp_alu = if uses_clamp || spec.has_clipping() {
            Some(vfc_sc::SparseCoreTecVectorAlu {
                inst: Some(tec_va::Inst::VectorClamp(tec_va::DestXySrcYVreg {
                    dest: Some(4),
                    x: Some(2),
                    y_src: None,
                    y_vreg: Some(3),
                })),
                latency: Some(2),
                ..vfc_sc::SparseCoreTecVectorAlu::default()
            })
        } else {
            None
        };
        tile_exec_bundles.push(ViperfishSparseCoreTecBundleProto {
            vector_alu_0: Some(vfc_sc::SparseCoreTecVectorAlu {
                inst: Some(tec_va::Inst::VectorFloatSubtractYX(
                    tec_va::DestXySrcYVreg {
                        dest: Some(5),
                        x: Some(0),
                        y_src: None,
                        y_vreg: Some(4),
                    },
                )),
                latency: Some(2),
                ..vfc_sc::SparseCoreTecVectorAlu::default()
            }),
            vector_alu_1: preconditioner_alu,
            vector_alu_2: clamp_alu,
            vector_store: Some(vfc_sc::SparseCoreTecVectorStore {
                inst: Some(tec_vs::Inst::TileSpmemStore(
                    tec_vs::SourceBaseAddressOffsetStrideMask {
                        source: Some(5),
                        ..tec_vs::SourceBaseAddressOffsetStrideMask::default()
                    },
                )),
                latency: Some(2),
                ..vfc_sc::SparseCoreTecVectorStore::default()
            }),
            immediates: Some(vfc_sc::SparseCoreImmediates {
                imm_0: Some(opt_tag),
                imm_1: Some(lr_bits),
                ..vfc_sc::SparseCoreImmediates::default()
            }),
            ..ViperfishSparseCoreTecBundleProto::default()
        });
    } else {
        tile_exec_bundles.push(ViperfishSparseCoreTecBundleProto {
            scalar_instruction: Some(tec_b::ScalarInstruction::ScalarAlu(
                vfc_sc::TecScalarSubBundle {
                    scalar_alu_0: Some(vfc_sc::SparseCoreScalarAlu {
                        inst: Some(sc_sa::Inst::Halt(sc_sa::Empty {})),
                        ..vfc_sc::SparseCoreScalarAlu::default()
                    }),
                    scalar_alu_1: None,
                },
            )),
            vector_store: Some(vfc_sc::SparseCoreTecVectorStore {
                inst: Some(tec_vs::Inst::TileSpmemStore(
                    tec_vs::SourceBaseAddressOffsetStrideMask {
                        source: Some(2),
                        ..tec_vs::SourceBaseAddressOffsetStrideMask::default()
                    },
                )),
                latency: Some(2),
                ..vfc_sc::SparseCoreTecVectorStore::default()
            }),
            ..ViperfishSparseCoreTecBundleProto::default()
        });
    }

    DeepseaSparseCoreProgramEnvelope::ViperfishSparseCore {
        scs: ViperfishSparseCoreScsProgramProto {
            bundles: scs_bundles,
        },
        tac: ViperfishSparseCoreTacProgramProto {
            bundles: tile_access_bundles,
        },
        tec: ViperfishSparseCoreTecProgramProto {
            bundles: tile_exec_bundles,
        },
    }
}

/// Lowers `spec` into `Ghostlite` / Trillium (`v6e`) 3-engine `SparseCore` (`SCS` + `TAC` + `TEC`).
///
/// # Arguments
///
/// * `spec` - Source [`SparseEmbeddingKernelSpec`].
#[allow(clippy::too_many_lines)]
pub(super) fn lower_to_ghostlite_sparsecore(
    spec: &SparseEmbeddingKernelSpec,
) -> DeepseaSparseCoreProgramEnvelope {
    use glc_sc::{
        sparse_core_dma as sc_dma, sparse_core_scalar_alu as sc_sa,
        sparse_core_scalar_misc as sc_sm, sparse_core_scs_bundle as scs_b,
        sparse_core_stream as sc_st, sparse_core_tac_bundle as tac_b,
        sparse_core_tec_vector_alu as tec_va, sparse_core_tec_vector_load as tec_vl,
        sparse_core_tec_vector_store as tec_vs,
    };
    let (opt_tag, state_slots, uses_rsqrt, uses_clamp) =
        optimizer_hardware_microkernel_profile(&spec.optimizer_config.optimizer);
    let is_backward = !matches!(spec.workload_kind, SparseWorkloadKind::GatherForward);
    let lr_bits = spec.learning_rate_bits();

    let scs_bundles = vec![
        glc_sc::SparseCoreScsBundle {
            scalar_instruction: Some(scs_b::ScalarInstruction::ScalarAlu(
                glc_sc::ScsScalarSubBundle {
                    scalar_alu_0: Some(glc_sc::SparseCoreScalarAlu {
                        inst: Some(sc_sa::Inst::IntegerAdd(sc_sa::DestYx {
                            dest: Some(0),
                            x: Some(0),
                            y: Some(CommonScalarY::One as i32),
                        })),
                        ..glc_sc::SparseCoreScalarAlu::default()
                    }),
                    scalar_alu_1: None,
                },
            )),
            scalar_misc: Some(glc_sc::SparseCoreScalarMisc {
                inst: Some(sc_sm::Inst::SyncGreaterOrEqual(sc_sm::Xy {
                    x: Some(spec.tc_sc_semaphores.tc_ready_flag.0),
                    y: Some(CommonScalarY::One as i32),
                })),
                ..glc_sc::SparseCoreScalarMisc::default()
            }),
            immediates: Some(glc_sc::SparseCoreImmediates {
                imm_0: Some(spec.batch_samples),
                imm_1: Some(spec.feature_dim),
                imm_2: Some(opt_tag),
                imm_3: Some(spec.tc_sc_semaphores.tc_ready_flag.0),
                ..glc_sc::SparseCoreImmediates::default()
            }),
            ..glc_sc::SparseCoreScsBundle::default()
        },
        glc_sc::SparseCoreScsBundle {
            scalar_instruction: Some(scs_b::ScalarInstruction::Dma(glc_sc::SparseCoreDma {
                inst: Some(sc_dma::Inst::SimpleDma(sc_dma::SimpleDma {
                    dma_sreg_source_offset: Some(0),
                    dma_sreg_dest_offset: Some(spec.spmem_base_offset.0),
                    ..sc_dma::SimpleDma::default()
                })),
                ..glc_sc::SparseCoreDma::default()
            })),
            scalar_misc: Some(glc_sc::SparseCoreScalarMisc {
                inst: Some(sc_sm::Inst::SyncDone(sc_sm::X {
                    x: Some(spec.tc_sc_semaphores.sc_done_flag.0),
                })),
                ..glc_sc::SparseCoreScalarMisc::default()
            }),
            immediates: Some(glc_sc::SparseCoreImmediates {
                imm_0: Some(spec.spmem_base_offset.0),
                imm_1: Some(u32::from(state_slots)),
                imm_2: Some(lr_bits),
                imm_3: Some(spec.tc_sc_semaphores.sc_done_flag.0),
                ..glc_sc::SparseCoreImmediates::default()
            }),
            ..glc_sc::SparseCoreScsBundle::default()
        },
    ];

    let tac_stream_op = if is_backward {
        glc_sc::StreamOpcode::ScatterFloatAdd as i32
    } else {
        glc_sc::StreamOpcode::Gather as i32
    };
    let tile_access_bundles = vec![glc_sc::SparseCoreTacBundle {
        scalar_instruction: Some(tac_b::ScalarInstruction::Stream(glc_sc::SparseCoreStream {
            inst: Some(sc_st::Inst::IndirectStream(sc_st::IndirectStream {
                indirect_offset: Some(spec.spmem_base_offset.0),
                indirect_filter_en: Some(true),
                stream_opcode: Some(tac_stream_op),
                off_tile_memory_type: Some(glc_sc::OffTileMemoryType::Hbm as i32),
                tile_local_memory_type: Some(glc_sc::TileLocalMemoryType::TileSpmem as i32),
                set_done_bit: Some(true),
                ..sc_st::IndirectStream::default()
            })),
            ..glc_sc::SparseCoreStream::default()
        })),
        immediates: Some(glc_sc::SparseCoreImmediates {
            imm_0: Some(spec.spmem_base_offset.0),
            imm_1: Some(spec.feature_dim),
            imm_2: Some(opt_tag),
            ..glc_sc::SparseCoreImmediates::default()
        }),
        ..glc_sc::SparseCoreTacBundle::default()
    }];

    let valu_1 = uses_rsqrt.then(|| glc_sc::SparseCoreTecVectorAlu {
        inst: Some(tec_va::Inst::ReciprocalSqrtF32(tec_va::X { x: Some(3) })),
        ..glc_sc::SparseCoreTecVectorAlu::default()
    });
    let valu_2 = (uses_clamp || spec.has_clipping()).then(|| glc_sc::SparseCoreTecVectorAlu {
        inst: Some(tec_va::Inst::VectorClampF32(tec_va::DestXySrcYVreg {
            dest: Some(4),
            x: Some(2),
            y_src: None,
            y_vreg: Some(3),
        })),
        ..glc_sc::SparseCoreTecVectorAlu::default()
    });
    let store_inst = if is_backward {
        tec_vs::Inst::TileSpmemStoreAddF32(tec_vs::SourceBaseAddressOffsetStrideMask {
            source: Some(2),
            ..tec_vs::SourceBaseAddressOffsetStrideMask::default()
        })
    } else {
        tec_vs::Inst::TileSpmemStore(tec_vs::SourceBaseAddressOffsetStrideMask {
            source: Some(2),
            ..tec_vs::SourceBaseAddressOffsetStrideMask::default()
        })
    };
    let tile_exec_bundles = vec![GhostliteSparseCoreTecBundleProto {
        vector_load: Some(glc_sc::SparseCoreTecVectorLoad {
            inst: Some(tec_vl::Inst::TileSpmemLoadIndexed(
                tec_vl::DestBaseAddressOffsetStrideIndexMask {
                    dest: Some(0),
                    index: Some(1),
                    ..tec_vl::DestBaseAddressOffsetStrideIndexMask::default()
                },
            )),
            ..glc_sc::SparseCoreTecVectorLoad::default()
        }),
        vector_alu_0: Some(glc_sc::SparseCoreTecVectorAlu {
            inst: Some(tec_va::Inst::VectorMultiplyF32(tec_va::DestXySrcYVreg {
                dest: Some(2),
                x: Some(0),
                y_src: None,
                y_vreg: Some(1),
            })),
            ..glc_sc::SparseCoreTecVectorAlu::default()
        }),
        vector_alu_1: valu_1,
        vector_alu_2: valu_2,
        vector_store: Some(glc_sc::SparseCoreTecVectorStore {
            inst: Some(store_inst),
            ..glc_sc::SparseCoreTecVectorStore::default()
        }),
        immediates: Some(glc_sc::SparseCoreImmediates {
            imm_0: Some(opt_tag),
            imm_1: Some(lr_bits),
            imm_2: Some(u32::from(state_slots)),
            ..glc_sc::SparseCoreImmediates::default()
        }),
        ..GhostliteSparseCoreTecBundleProto::default()
    }];

    DeepseaSparseCoreProgramEnvelope::GhostliteSparseCore {
        scs: GhostliteSparseCoreScsProgramProto {
            bundles: scs_bundles,
        },
        tac: GhostliteSparseCoreTacProgramProto {
            bundles: tile_access_bundles,
        },
        tec: GhostliteSparseCoreTecProgramProto {
            bundles: tile_exec_bundles,
        },
    }
}

/// Lowers `spec` into `Ghostfish` / Ironwood (`v7x`) `SparseCore` (`SCS` + `TEC`).
///
/// # Arguments
///
/// * `spec` - Source [`SparseEmbeddingKernelSpec`].
#[allow(clippy::too_many_lines)]
pub(super) fn lower_to_ironwood_sparsecore(
    spec: &SparseEmbeddingKernelSpec,
) -> DeepseaSparseCoreProgramEnvelope {
    use gfc_sc::{
        sparse_core_scalar_alu as sc_sa, sparse_core_scalar_misc as sc_sm,
        sparse_core_scs_bundle as scs_b, sparse_core_stream as sc_st,
        sparse_core_tec_vector_alu as tec_va, sparse_core_tec_vector_load as tec_vl,
        sparse_core_tec_vector_store as tec_vs,
    };
    let (opt_tag, state_slots, uses_rsqrt, uses_clamp) =
        optimizer_hardware_microkernel_profile(&spec.optimizer_config.optimizer);
    let is_backward = !matches!(spec.workload_kind, SparseWorkloadKind::GatherForward);
    let lr_bits = spec.learning_rate_bits();

    let scs_bundles = vec![
        gfc_sc::SparseCoreScsBundle {
            scalar_instruction: Some(scs_b::ScalarInstruction::ScalarAlu(
                gfc_sc::ScsScalarSubBundle {
                    scalar_alu_0: Some(gfc_sc::SparseCoreScalarAlu {
                        inst: Some(sc_sa::Inst::IntegerAdd(sc_sa::DestYx {
                            dest: Some(0),
                            x: Some(0),
                            y: Some(CommonScalarY::One as i32),
                        })),
                        ..gfc_sc::SparseCoreScalarAlu::default()
                    }),
                    scalar_alu_1: None,
                    scalar_misc: Some(gfc_sc::SparseCoreScalarMisc {
                        inst: Some(sc_sm::Inst::SyncGreaterOrEqual(sc_sm::Xy {
                            x: Some(spec.tc_sc_semaphores.tc_ready_flag.0),
                            y: Some(CommonScalarY::One as i32),
                        })),
                        ..gfc_sc::SparseCoreScalarMisc::default()
                    }),
                },
            )),
            immediates: Some(gfc_sc::SparseCoreImmediates {
                imm_0: Some(spec.batch_samples),
                imm_1: Some(spec.feature_dim),
                imm_2: Some(opt_tag),
                imm_3: Some(spec.tc_sc_semaphores.tc_ready_flag.0),
                ..gfc_sc::SparseCoreImmediates::default()
            }),
            ..gfc_sc::SparseCoreScsBundle::default()
        },
        gfc_sc::SparseCoreScsBundle {
            scalar_instruction: Some(scs_b::ScalarInstruction::Stream(gfc_sc::SparseCoreStream {
                inst: Some(sc_st::Inst::LinearStream(sc_st::LinearStream {
                    off_tile_start_offset: Some(spec.spmem_base_offset.0),
                    indirect_filter_en: Some(true),
                    indirect_filter_mode: Some(gfc_sc::IndirectFilterMode::Compact as i32),
                    stream_opcode: Some(if is_backward {
                        gfc_sc::StreamOpcode::ScatterFloatAdd as i32
                    } else {
                        gfc_sc::StreamOpcode::Gather as i32
                    }),
                    off_tile_memory_type: Some(gfc_sc::OffTileMemoryType::Hbm as i32),
                    tile_local_memory_type: Some(gfc_sc::TileLocalMemoryType::TileSpmem as i32),
                    set_done_bit: Some(true),
                    ..sc_st::LinearStream::default()
                })),
                ..gfc_sc::SparseCoreStream::default()
            })),
            immediates: Some(gfc_sc::SparseCoreImmediates {
                imm_0: Some(spec.spmem_base_offset.0),
                imm_1: Some(u32::from(state_slots)),
                imm_2: Some(lr_bits),
                imm_3: Some(spec.tc_sc_semaphores.sc_done_flag.0),
                ..gfc_sc::SparseCoreImmediates::default()
            }),
            ..gfc_sc::SparseCoreScsBundle::default()
        },
    ];

    let valu_1 = uses_rsqrt.then(|| gfc_sc::SparseCoreTecVectorAlu {
        inst: Some(tec_va::Inst::ReciprocalSqrtF32(tec_va::X { x: Some(3) })),
        ..gfc_sc::SparseCoreTecVectorAlu::default()
    });
    let valu_2 = (uses_clamp || spec.has_clipping()).then(|| gfc_sc::SparseCoreTecVectorAlu {
        inst: Some(tec_va::Inst::VectorClampF32(tec_va::DestXySrcYVreg {
            dest: Some(4),
            x: Some(2),
            y_src: None,
            y_vreg: Some(3),
        })),
        ..gfc_sc::SparseCoreTecVectorAlu::default()
    });
    let tile_exec_bundles = vec![IronwoodSparseCoreTecBundleProto {
        vector_load: Some(gfc_sc::SparseCoreTecVectorLoad {
            inst: Some(tec_vl::Inst::TileSpmemLoadIndexed(
                tec_vl::DestBaseAddressOffsetStrideIndexMask {
                    dest: Some(0),
                    index: Some(1),
                    ..tec_vl::DestBaseAddressOffsetStrideIndexMask::default()
                },
            )),
            ..gfc_sc::SparseCoreTecVectorLoad::default()
        }),
        vector_alu_0: Some(gfc_sc::SparseCoreTecVectorAlu {
            inst: Some(tec_va::Inst::VectorAddF32(tec_va::DestXySrcYVreg {
                dest: Some(2),
                x: Some(0),
                y_src: None,
                y_vreg: Some(1),
            })),
            ..gfc_sc::SparseCoreTecVectorAlu::default()
        }),
        vector_alu_1: valu_1,
        vector_alu_2: valu_2,
        vector_store: Some(gfc_sc::SparseCoreTecVectorStore {
            inst: Some(tec_vs::Inst::TileSpmemStoreAddF32(
                tec_vs::SourceBaseAddressOffsetStrideMask {
                    source: Some(2),
                    ..tec_vs::SourceBaseAddressOffsetStrideMask::default()
                },
            )),
            ..gfc_sc::SparseCoreTecVectorStore::default()
        }),
        immediates: Some(gfc_sc::SparseCoreImmediates {
            imm_0: Some(opt_tag),
            imm_1: Some(lr_bits),
            imm_2: Some(u32::from(state_slots)),
            ..gfc_sc::SparseCoreImmediates::default()
        }),
        ..IronwoodSparseCoreTecBundleProto::default()
    }];

    DeepseaSparseCoreProgramEnvelope::IronwoodSparseCore {
        scs: IronwoodSparseCoreScsProgramProto {
            bundles: scs_bundles,
        },
        tec: IronwoodSparseCoreTecProgramProto {
            bundles: tile_exec_bundles,
        },
    }
}

/// Packs raw hardware bundle bytes (`32` or `64` bytes) into `"raw_w0".."raw_wN"` `u32` words.
///
/// # Arguments
///
/// * `bytes` - Raw `SparseCore` or `BarnaCore` bundle bytes.
pub(super) fn pack_sc_raw_words(bytes: &[u8]) -> BTreeMap<String, u32> {
    let mut map = BTreeMap::new();
    let words = bytes.len().div_ceil(4);
    for w_idx in 0..words {
        let base = w_idx * 4;
        let mut wb = [0_u8; 4];
        for (i, dst) in wb.iter_mut().enumerate() {
            *dst = bytes.get(base + i).copied().unwrap_or(0);
        }
        map.insert(format!("raw_w{w_idx}"), u32::from_le_bytes(wb));
    }
    map
}

/// Unpacks `"raw_w0".."raw_wN"` from `map` into `out` when `"raw_w0"` is present.
///
/// # Arguments
///
/// * `map` - `resource_usage` map on a `SparseCore` protobuf sub-message.
/// * `out` - Destination `32`- or `64`-byte bundle buffer.
pub(super) fn unpack_sc_raw_words(map: &BTreeMap<String, u32>, out: &mut [u8]) -> bool {
    if !map.contains_key("raw_w0") {
        return false;
    }
    let words = out.len().div_ceil(4);
    for w_idx in 0..words {
        let wb = map
            .get(&format!("raw_w{w_idx}"))
            .copied()
            .unwrap_or(0)
            .to_le_bytes();
        for (dst, &b) in out.iter_mut().skip(w_idx * 4).zip(&wb) {
            *dst = b;
        }
    }
    true
}

/// Encodes a `32`-byte `SCS` or `BarnaCore` bundle from `(op_tag, imm0, imm1, imm2, sync_flag, magic)`.
///
/// # Arguments
///
/// * `op_tag` - Primary subcore instruction tag (`0..63`).
/// * `imm0` - 32-bit immediate 0 (`batch_samples` / `smem_offset`).
/// * `imm1` - 32-bit immediate 1 (`feature_dim` / `state_slots`).
/// * `imm2` - 32-bit immediate 2 (`optimizer_tag` / `lr_bits`).
/// * `sync_flag` - Hardware `SyncFlag` register index.
/// * `magic` - Trailing framing tag byte at `byte[31]` (`0x5A` `jfc`/`dfc`, `0x5B` `pfc`, `0x5C` `vfc`, `0x5D` `glc`, `0x5E` `gfc`).
pub(super) fn pack_32b_scs_or_barna_word(
    op_tag: u64,
    imm0: u32,
    imm1: u32,
    imm2: u32,
    sync_flag: u32,
    magic: u8,
) -> [u8; 32] {
    let mut raw = [0_u8; 32];
    let _ = write_bundle_bitfield(&mut raw, 0, 6, op_tag & 0x3F);
    let _ = write_bundle_bitfield(&mut raw, 32, 32, u64::from(imm0));
    let _ = write_bundle_bitfield(&mut raw, 64, 32, u64::from(imm1));
    let _ = write_bundle_bitfield(&mut raw, 96, 32, u64::from(imm2));
    let _ = write_bundle_bitfield(&mut raw, 128, 16, u64::from(sync_flag & 0xFFFF));
    raw[31] = magic;
    raw
}

/// Encodes a `64`-byte `TAC` or `TEC` bundle from `(engine_tag, stream_or_alu_tag, imm0, imm1, imm2, rsqrt, clamp, magic)`.
///
/// # Arguments
///
/// * `engine_tag` - Sub-engine tag (`1 = TAC`, `2 = TEC`).
/// * `op_tag` - Stream or vector ALU opcode tag.
/// * `imm0` - Immediate word 0 (`spmem_offset` or `optimizer_id`).
/// * `imm1` - Immediate word 1 (`feature_dim` or `learning_rate_bits`).
/// * `imm2` - Immediate word 2 (`state_slots` or `optimizer_id`).
/// * `has_rsqrt` - Whether `ReciprocalSqrt` preconditioner slot (`valu_1`) is active.
/// * `has_clamp` - Whether `VectorClamp` gradient/weight clipping slot (`valu_2`) is active.
/// * `magic` - Trailing framing tag byte at `byte[63]` (`0x55` `vfc`, `0x53` `glc`, `0x50` `gfc`).
#[allow(clippy::too_many_arguments)]
pub(super) fn pack_64b_tac_or_tec_word(
    engine_tag: u64,
    op_tag: u64,
    imm0: u32,
    imm1: u32,
    imm2: u32,
    has_rsqrt: bool,
    has_clamp: bool,
    magic: u8,
) -> [u8; 64] {
    let mut raw = [0_u8; 64];
    let _ = write_bundle_bitfield(&mut raw, 0, 4, engine_tag & 0x0F);
    let _ = write_bundle_bitfield(&mut raw, 4, 8, op_tag & 0xFF);
    let _ = write_bundle_bitfield(&mut raw, 12, 1, u64::from(has_rsqrt));
    let _ = write_bundle_bitfield(&mut raw, 13, 1, u64::from(has_clamp));
    let _ = write_bundle_bitfield(&mut raw, 64, 32, u64::from(imm0));
    let _ = write_bundle_bitfield(&mut raw, 96, 32, u64::from(imm1));
    let _ = write_bundle_bitfield(&mut raw, 128, 32, u64::from(imm2));
    raw[63] = magic;
    raw
}
