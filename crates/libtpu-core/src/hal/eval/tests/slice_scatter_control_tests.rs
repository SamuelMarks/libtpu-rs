//! Parallel `ThreeFry`, fused DAG, `SelectAndScatter`, `Gather`, `Scatter`, and `SparseCore` tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Exercises parallel PRNG kernels, parallel fused DAGs, typed 2D & N-D gather/scatter,
/// `SparseCore` probed embedding updates, Jacobi/LU linalg calls, and fast `BroadcastInDim`.
#[test]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn test_eval_remaining_parallel_and_typed_fast_paths() {
    use crate::compiler::opcode::{
        FlashAttentionFusionAttr, FusedElementwiseDag, FusedExternalInputStride,
        FusedMicroInstruction, FusedOperandSource, SlicedDiagonalDotAttr,
        SparseCoreEmbeddingUpdateAttr,
    };
    use crate::types::{AccumulationTreeOrder, AttentionMaskKind, GqaHeadRatio};

    let mk_sh = |et: ElementType, dims: Vec<i64>| Shape {
        element_type: et,
        dynamic_dims: vec![false; dims.len()],
        layout: MemoryLayout::default_tpu_tiled_for_type(dims.len(), et),
        dims,
    };
    let mk_b = |opcode: TpuOpCode, attrs: InstructionAttrs| TpuInstructionBundle {
        pc_offset: 0,
        opcode,
        sync_flag_id: 0,
        operand_slots: vec![0, 1, 2, 3],
        output_slot: 4,
        attrs,
    };

    // 1. Sequential and parallel Threefry 2x32 kernels across all tail/clamped_out branches
    let key = [0x1234_5678_u32, 0x9ABC_DEF0_u32];
    for n in [15_usize, 32_770_usize] {
        let c0 = vec![1_u32; n];
        let c1 = vec![2_u32; n];
        let mut y0 = vec![0_u32; n];
        let mut y1 = vec![0_u32; n];
        SimulatedTpuHal::eval_threefry2x32_lanes_u32(key, &c0, &c1, &mut y0, &mut y1);
        assert_eq!(y0.len(), n);
    }
    for (half_lanes, out_elems) in [
        (65_546_usize, 65_540_usize),
        (32_778_usize, 65_540_usize),
        (18_usize, 10_usize),
        (10_usize, 19_usize),
    ] {
        let mut u_out = vec![0_u32; out_elems];
        SimulatedTpuHal::eval_threefry2x32_iota_planar_u32(key, half_lanes, out_elems, &mut u_out);
        let mut f_out = vec![0.0_f32; out_elems];
        SimulatedTpuHal::eval_threefry2x32_uniform_f32(
            key, half_lanes, out_elems, 9, -1.0, 2.0, &mut f_out,
        );
        SimulatedTpuHal::eval_threefry2x32_normal_f32(key, half_lanes, out_elems, &mut f_out);
        let mut i_out = vec![0_i32; out_elems];
        SimulatedTpuHal::eval_threefry2x32_randint_i32(
            key, half_lanes, out_elems, -5, 12, &mut i_out,
        );
    }
    let mut deg_i = vec![0_i32; 4];
    SimulatedTpuHal::eval_threefry2x32_randint_i32(key, 4, 4, 5, 5, &mut deg_i);

    // 2. FusedElementwiseDag: empty, scalar `PredBytes` (`0` and `1`), scalar `F32`, missing ext input,
    //    short contiguous `F32`, `Clamp`, all math ops, and `>= 262_144` parallel execution
    let mut scratch = Vec::new();
    let empty_dag = FusedElementwiseDag {
        kind: crate::types::FusionKind::LoopElementwise,
        region_id: crate::types::FusionRegionId(0),
        ops: Vec::new(),
        output_reg: 0,
        num_local_regs: 1,
        output_elems: 0,
        external_strides: Vec::new(),
    };
    let mut empty_out = Vec::new();
    SimulatedTpuHal::eval_fused_elementwise_dag_f32(&empty_dag, &[], &mut scratch, &mut empty_out);
    assert_eq!(
        SimulatedTpuHal::eval_fused_elementwise_dag_f32_to_bytes(&empty_dag, &[]).len(),
        0
    );

    let scalar_stride = FusedExternalInputStride {
        repeat_inner: 1,
        mod_len: 1,
    };
    let contig8 = FusedExternalInputStride::contiguous(8);
    let dag_small = FusedElementwiseDag {
        kind: crate::types::FusionKind::LoopElementwise,
        region_id: crate::types::FusionRegionId(1),
        ops: vec![
            FusedMicroInstruction {
                opcode: TpuOpCode::Select,
                dst_reg: 0,
                src0: FusedOperandSource::ExternalInput(0),
                src1: FusedOperandSource::ExternalInput(1),
                src2: FusedOperandSource::ExternalInput(2),
                cmp_dir: 0,
            },
            FusedMicroInstruction {
                opcode: TpuOpCode::Clamp,
                dst_reg: 1,
                src0: FusedOperandSource::ExternalInput(9), // missing ext input -> 0.0 fill
                src1: FusedOperandSource::LocalReg(0),
                src2: FusedOperandSource::InlineConstF32(3.0_f32.to_bits()),
                cmp_dir: 0,
            },
            FusedMicroInstruction {
                opcode: TpuOpCode::Sign,
                dst_reg: 0,
                src0: FusedOperandSource::ExternalInput(3),
                src1: FusedOperandSource::LocalReg(1),
                src2: FusedOperandSource::LocalReg(1),
                cmp_dir: 0,
            },
            FusedMicroInstruction {
                opcode: TpuOpCode::Identity,
                dst_reg: 1,
                src0: FusedOperandSource::LocalReg(0),
                src1: FusedOperandSource::LocalReg(1),
                src2: FusedOperandSource::LocalReg(1),
                cmp_dir: 0,
            },
        ],
        output_reg: 1,
        num_local_regs: 2,
        output_elems: 8,
        external_strides: vec![scalar_stride, scalar_stride, scalar_stride, contig8],
    };
    let sign_inputs = [f32::NAN, 2.0, -2.0, 0.0];
    for pred_byte in [0_u8, 1_u8] {
        let pb = [pred_byte];
        let f_one = [2.5_f32];
        let views = [
            FusedExtInputView::PredBytes(&pb),
            FusedExtInputView::F32(&f_one),
            FusedExtInputView::PredBytes(&[1_u8]),
            FusedExtInputView::F32(&sign_inputs), // shorter than 8 -> hits strided fallback `2271`
        ];
        let mut out8 = vec![0.0_f32; 8];
        SimulatedTpuHal::eval_fused_elementwise_dag_f32(
            &dag_small,
            &views,
            &mut scratch,
            &mut out8,
        );
        assert_eq!(out8.len(), 8);
    }

    let par_n = 262_144_usize;
    let par_dag = FusedElementwiseDag {
        kind: crate::types::FusionKind::LoopElementwise,
        region_id: crate::types::FusionRegionId(2),
        ops: vec![FusedMicroInstruction {
            opcode: TpuOpCode::AddF32,
            dst_reg: 0,
            src0: FusedOperandSource::ExternalInput(0),
            src1: FusedOperandSource::InlineConstF32(1.0_f32.to_bits()),
            src2: FusedOperandSource::LocalReg(0),
            cmp_dir: 0,
        }],
        output_reg: 0,
        num_local_regs: 1,
        output_elems: par_n,
        external_strides: vec![FusedExternalInputStride::contiguous(par_n)],
    };
    let par_in = vec![0.5_f32; par_n];
    let par_views = [FusedExtInputView::F32(&par_in)];
    let mut par_out = vec![0.0_f32; par_n];
    SimulatedTpuHal::eval_fused_elementwise_dag_f32(
        &par_dag,
        &par_views,
        &mut scratch,
        &mut par_out,
    );
    assert_eq!(
        SimulatedTpuHal::eval_fused_elementwise_dag_f32_to_bytes(&par_dag, &par_views).len(),
        par_n * 4
    );

    // 3. `eval_select_and_scatter_nd` across `Min`, `Max`, `Product`, `Sum` & `C64` binary op
    let sas_op = ElementType::F32.pack_from_f64_slice(&[1.0, 4.0, 2.0, 3.0]);
    let sas_src = ElementType::F32.pack_from_f64_slice(&[5.0, 6.0]);
    let sas_init = ElementType::F32.pack_from_f64_slice(&[1.0]);
    for rkind in [
        CollectiveReductionOp::Min,
        CollectiveReductionOp::Max,
        CollectiveReductionOp::Product,
        CollectiveReductionOp::Sum,
    ] {
        let bytes = SimulatedTpuHal::eval_select_and_scatter_nd(
            ElementType::F32,
            &[&sas_op, &sas_src, &sas_init],
            &InstructionAttrs {
                reduce_op_kind: rkind,
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(bytes.len(), 16);
    }
    let c64_bytes = vec![0_u8; 16];
    assert_eq!(
        SimulatedTpuHal::eval_binary_op(
            TpuOpCode::AddF32,
            ElementType::C64,
            &c64_bytes,
            &c64_bytes
        )
        .len(),
        16
    );

    // 4. `try_decode_32bit_sort_order_keys` & `Sort` across `F32`, `Bf16`, `S32`, `U32`, `F64`, and `S4`
    for (et, raw_vals) in [
        (
            ElementType::F32,
            ElementType::F32.pack_from_f64_slice(&[-2.0, 3.0, -0.0, 1.0]),
        ),
        (
            ElementType::Bf16,
            ElementType::Bf16.pack_from_f64_slice(&[-2.0, 3.0, 0.0, 1.0]),
        ),
        (
            ElementType::S32,
            ElementType::S32.pack_from_i128_slice(&[-5, 7, 0, -1]),
        ),
        (
            ElementType::U32,
            ElementType::U32.pack_from_i128_slice(&[9, 2, 0, 4]),
        ),
        (
            ElementType::F64,
            ElementType::F64.pack_from_f64_slice(&[3.0, -1.0, 2.0, 0.0]),
        ),
    ] {
        for dir in ["LT", "GT"] {
            let sb = mk_b(
                TpuOpCode::Sort,
                InstructionAttrs {
                    input_shapes: vec![mk_sh(et, vec![2, 2])],
                    output_shape: Some(mk_sh(et, vec![2, 2])),
                    reduce_dims: vec![0],
                    comparison_direction: String::from(dir),
                    ..InstructionAttrs::default()
                },
            );
            let res = SimulatedTpuHal::eval_multi_output_bundle_with_attrs(&sb, et, &[&raw_vals]);
            assert_eq!(res.len(), 1);
        }
    }
    let s4_sort = mk_b(
        TpuOpCode::Sort,
        InstructionAttrs {
            output_shape: Some(mk_sh(ElementType::S4, vec![4])),
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(
        SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
            &s4_sort,
            ElementType::S4,
            &[&[0x12_u8, 0x34_u8]],
        )
        .len(),
        1
    );

    // 5. `eval_gather_nd`: parallel >= 1 MiB 2D row gather (`S32` and `U32`), small `U32` 2D row gather,
    //    batched N-D `has_dnums` with `(idx_sh, out_sh)`, and N-D `has_dnums` without `output_shape`
    let big_tbl = vec![1_u8; 256 * 4096 * 4];
    let idx64_s32: Vec<u8> = (0..64_i32).flat_map(i32::to_le_bytes).collect();
    let idx64_u32: Vec<u8> = (0..64_u32).flat_map(u32::to_le_bytes).collect();
    for (idx_et, idx_b) in [
        (ElementType::S32, &idx64_s32),
        (ElementType::U32, &idx64_u32),
    ] {
        let g_par = SimulatedTpuHal::eval_gather_nd(
            ElementType::F32,
            ElementType::F32,
            &[&big_tbl, idx_b],
            &InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![256, 4096]),
                    mk_sh(idx_et, vec![64, 1]),
                ],
                collapsed_slice_dims: vec![0],
                gather_start_index_map: vec![0],
                gather_slice_sizes: vec![1, 4096],
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(g_par.len(), 64 * 4096 * 4);
    }
    let small_u32_idx = 1_u32.to_le_bytes();
    assert_eq!(
        SimulatedTpuHal::eval_gather_nd(
            ElementType::F32,
            ElementType::F32,
            &[&[0_u8; 32], &small_u32_idx],
            &InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![2, 4]),
                    mk_sh(ElementType::U32, vec![1, 1]),
                ],
                collapsed_slice_dims: vec![0],
                gather_start_index_map: vec![0],
                ..InstructionAttrs::default()
            },
        )
        .len(),
        16
    );
    // 3D batched `has_dnums` with `(idx_sh, out_sh)` & without `output_shape`
    let tbl_3d = ElementType::F32.pack_from_f64_slice(&[1.0; 12]);
    let idx_2d = ElementType::S32.pack_from_i128_slice(&[0, 1]);
    assert_eq!(
        SimulatedTpuHal::eval_gather_nd(
            ElementType::F32,
            ElementType::F32,
            &[&tbl_3d, &idx_2d],
            &InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![2, 3, 2]),
                    mk_sh(ElementType::S32, vec![2, 1]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, vec![2, 2])),
                gather_operand_batching_dims: vec![0],
                gather_start_indices_batching_dims: vec![0],
                collapsed_slice_dims: vec![1],
                gather_start_index_map: vec![1],
                gather_offset_dims: vec![1],
                gather_index_vector_dim: 1,
                gather_slice_sizes: vec![1, 1, 2],
                ..InstructionAttrs::default()
            },
        )
        .len(),
        16
    );
    assert_ne!(
        SimulatedTpuHal::eval_gather_nd(
            ElementType::F32,
            ElementType::F32,
            &[&tbl_3d, &idx_2d],
            &InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, vec![2, 3, 2])],
                collapsed_slice_dims: vec![0],
                gather_start_index_map: vec![0],
                gather_slice_sizes: vec![1, 3, 2],
                ..InstructionAttrs::default()
            },
        )
        .len(),
        0
    );

    // 6. `decode_signed_index_vec` across all integer/float dtypes + `eval_scatter_nd` (typed 2D, parallel 2D, and 3D general)
    for (iet, raw_i) in [
        (ElementType::S32, (-2_i32).to_le_bytes().to_vec()),
        (ElementType::U32, 3_u32.to_le_bytes().to_vec()),
        (ElementType::S64, (-4_i64).to_le_bytes().to_vec()),
        (ElementType::U64, 5_u64.to_le_bytes().to_vec()),
        (ElementType::S16, (-6_i16).to_le_bytes().to_vec()),
        (ElementType::U16, 7_u16.to_le_bytes().to_vec()),
        (ElementType::S8, vec![(-8_i8).to_le_bytes()[0]]),
        (ElementType::U8, vec![9_u8]),
        (ElementType::F32, 2.0_f32.to_le_bytes().to_vec()),
    ] {
        assert_eq!(
            SimulatedTpuHal::decode_signed_index_vec(iet, &raw_i).len(),
            1
        );
    }
    let sc_idx = 0_i32.to_le_bytes();
    for et in [ElementType::F32, ElementType::Bf16, ElementType::S32] {
        let t_b = vec![0_u8; 4 * (et.bit_size() / 8)];
        let u_b = vec![1_u8; 2 * (et.bit_size() / 8)];
        for (ovw, rkind) in [
            (true, CollectiveReductionOp::Sum),
            (false, CollectiveReductionOp::Sum),
            (false, CollectiveReductionOp::Max),
            (false, CollectiveReductionOp::Min),
            (false, CollectiveReductionOp::Product),
        ] {
            let out = SimulatedTpuHal::eval_scatter_nd(
                et,
                et,
                &[&t_b, &sc_idx, &u_b],
                &InstructionAttrs {
                    input_shapes: vec![
                        mk_sh(et, vec![2, 2]),
                        mk_sh(ElementType::S32, vec![1, 1]),
                        mk_sh(et, vec![1, 2]),
                    ],
                    scatter_dims_to_operand_dims: vec![0],
                    scatter_inserted_window_dims: vec![0],
                    scatter_update_window_dims: vec![1],
                    scatter_overwrite: ovw,
                    reduce_op_kind: rkind,
                    ..InstructionAttrs::default()
                },
            );
            assert_eq!(out.len(), t_b.len());
        }
    }
    // Parallel 2D row scatter (`rows >= 16_384` and `indices.len() >= 1_024`)
    let par_sc_tbl = vec![0_u8; 16_384 * 2 * 4];
    let par_sc_ids: Vec<u8> = (0..1_024_i32)
        .flat_map(|i| (i * 15).to_le_bytes())
        .collect();
    let par_sc_upd = vec![0_u8; 1_024 * 2 * 4];
    assert_eq!(
        SimulatedTpuHal::eval_scatter_nd(
            ElementType::F32,
            ElementType::F32,
            &[&par_sc_tbl, &par_sc_ids, &par_sc_upd],
            &InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![16_384, 2]),
                    mk_sh(ElementType::S32, vec![1_024, 1]),
                    mk_sh(ElementType::F32, vec![1_024, 2]),
                ],
                scatter_dims_to_operand_dims: vec![0],
                scatter_update_window_dims: vec![1],
                ..InstructionAttrs::default()
            },
        )
        .len(),
        par_sc_tbl.len()
    );
    // 3D general scatter fallback (with & without `scatter_dims_to_operand_dims`, all combiners)
    let sc3_tbl = ElementType::F32.pack_from_f64_slice(&[1.0; 8]);
    let sc3_upd = ElementType::F32.pack_from_f64_slice(&[2.0; 4]);
    for (ovw, s_map, u_win, rkind) in [
        (true, vec![0_usize], Vec::new(), CollectiveReductionOp::Sum),
        (false, vec![0], vec![1_usize], CollectiveReductionOp::Max),
        (false, vec![0], vec![1], CollectiveReductionOp::Min),
        (false, vec![0], vec![1], CollectiveReductionOp::Product),
        (false, vec![0], vec![1], CollectiveReductionOp::Sum),
        (false, Vec::new(), Vec::new(), CollectiveReductionOp::Sum),
        (false, Vec::new(), vec![1], CollectiveReductionOp::Max),
        (false, Vec::new(), vec![1], CollectiveReductionOp::Min),
        (false, Vec::new(), vec![1], CollectiveReductionOp::Product),
        (false, Vec::new(), vec![1], CollectiveReductionOp::Sum),
    ] {
        let out3 = SimulatedTpuHal::eval_scatter_nd(
            ElementType::F32,
            ElementType::F32,
            &[&sc3_tbl, &sc_idx, &sc3_upd],
            &InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![2, 2, 2]),
                    mk_sh(ElementType::S32, vec![1, 1]),
                    mk_sh(ElementType::F32, vec![1, 2, 2]),
                ],
                scatter_dims_to_operand_dims: s_map,
                scatter_inserted_window_dims: vec![0],
                scatter_update_window_dims: u_win,
                scatter_overwrite: ovw,
                reduce_op_kind: rkind,
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(out3.len(), 32);
    }

    // 7. `eval_sparsecore_embedding_update_checked` & `eval_probed_sparsecore_embedding_update`
    let base_sc_attr = SparseCoreEmbeddingUpdateAttr {
        table_rows: 4,
        feature_width: 4,
        scatter_overwrite: false,
        has_probe_gather: true,
        probe_col_start: 1,
        probe_col_limit: 3,
        probe_col_stride: 1,
    };
    let oob_id = 9_i32.to_le_bytes();
    let ok_id = 1_i32.to_le_bytes();
    let tbl_4x4_f32 = ElementType::F32.pack_from_f64_slice(&[1.0; 16]);
    let upd_1x4_f32 = ElementType::F32.pack_from_f64_slice(&[2.0; 4]);
    assert!(
        SimulatedTpuHal::eval_sparsecore_embedding_update_checked(
            &base_sc_attr,
            ElementType::F32,
            ElementType::S32,
            ElementType::S32,
            &[&tbl_4x4_f32, &oob_id, &upd_1x4_f32, &ok_id],
            CollectiveReductionOp::Sum,
        )
        .is_err()
    );
    assert!(
        SimulatedTpuHal::eval_sparsecore_embedding_update_checked(
            &base_sc_attr,
            ElementType::F32,
            ElementType::S32,
            ElementType::S32,
            &[&tbl_4x4_f32, &ok_id, &upd_1x4_f32, &oob_id],
            CollectiveReductionOp::Sum,
        )
        .is_err()
    );
    for (ovw, rkind) in [
        (true, CollectiveReductionOp::Sum),
        (false, CollectiveReductionOp::Max),
        (false, CollectiveReductionOp::Min),
        (false, CollectiveReductionOp::Product),
        (false, CollectiveReductionOp::Sum),
    ] {
        let mut pa = base_sc_attr.clone();
        pa.scatter_overwrite = ovw;
        assert_eq!(
            SimulatedTpuHal::eval_sparsecore_embedding_update_checked(
                &pa,
                ElementType::F32,
                ElementType::S32,
                ElementType::S32,
                &[&tbl_4x4_f32, &ok_id, &upd_1x4_f32, &ok_id],
                rkind,
            )
            .map_or(0, |v| v.len()),
            8
        );
        pa.has_probe_gather = false;
        let tbl_f64 = ElementType::F64.pack_from_f64_slice(&[1.0; 16]);
        let upd_f64 = ElementType::F64.pack_from_f64_slice(&[2.0; 4]);
        assert_eq!(
            SimulatedTpuHal::eval_sparsecore_embedding_update_checked(
                &pa,
                ElementType::F64,
                ElementType::S32,
                ElementType::S32,
                &[&tbl_f64, &ok_id, &upd_f64],
                rkind,
            )
            .map_or(0, |v| v.len()),
            128
        );
    }
    // Short `table_bytes` & `step_bytes` fallback in `eval_probed_sparsecore_embedding_update`
    assert!(
        SimulatedTpuHal::eval_sparsecore_embedding_update_checked(
            &base_sc_attr,
            ElementType::F32,
            ElementType::S32,
            ElementType::S32,
            &[&[], &ok_id, &[], &ok_id],
            CollectiveReductionOp::Sum,
        )
        .is_ok()
    );

    // 8. `eval_linalg_custom_call` (`Eigh` with Jacobi rotations on 3x3 symmetric matrix + `Lu` on 3x3)
    let sym3 =
        ElementType::F32.pack_from_f64_slice(&[4.0, 2.0, -1.0, 2.0, 1.0, 3.0, -1.0, 3.0, 5.0]);
    for target in ["Eigh", "Lu", "Qr"] {
        let lb = mk_b(
            TpuOpCode::CustomCall,
            InstructionAttrs {
                custom_call_target: String::from(target),
                output_shape: Some(mk_sh(ElementType::F32, vec![3, 3])),
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(&lb, ElementType::F32, &[&sym3]).len(),
            36
        );
    }

    // 9. `eval_bundle_with_attrs`: `FlashAttentionFused`, `SlicedDiagonalDot`, `SparseCoreEmbeddingUpdateFused`,
    //    unaligned `FusedElementwise`, `BroadcastInDim` (multi-axis odometer, `S4`, and `F32->Bf16`), and `Conditional`
    let fa_attr = FlashAttentionFusionAttr {
        batch_size: 1,
        num_q_heads: 1,
        num_kv_heads: 1,
        gqa_ratio: GqaHeadRatio(1),
        q_seq_len: 2,
        kv_seq_len: 2,
        head_dim: 2,
        scale_bits: 0.5_f32.to_bits(),
        mask_kind: AttentionMaskKind::ExplicitBooleanMask,
        quantize_probs_bf16: false,
    };
    let qkv = ElementType::F32.pack_from_f64_slice(&[1.0, 0.5, 0.25, 0.75]);
    let mbytes = [1_u8, 0, 1, 1];
    let fa_some = mk_b(
        TpuOpCode::FlashAttentionFused,
        InstructionAttrs {
            flash_attention: Some(fa_attr),
            input_shapes: vec![
                mk_sh(ElementType::F32, vec![1, 1, 2, 2]),
                mk_sh(ElementType::F32, vec![1, 1, 2, 2]),
                mk_sh(ElementType::F32, vec![1, 1, 2, 2]),
                mk_sh(ElementType::Pred, vec![2, 2]),
            ],
            output_shape: Some(mk_sh(ElementType::F32, vec![1, 1, 2, 2])),
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &fa_some,
            ElementType::F32,
            &[&qkv, &qkv, &qkv, &mbytes],
        )
        .len(),
        16
    );
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_b(TpuOpCode::FlashAttentionFused, InstructionAttrs::default()),
            ElementType::F32,
            &[&qkv],
        ),
        qkv
    );

    let sd_some = mk_b(
        TpuOpCode::SlicedDiagonalDot,
        InstructionAttrs {
            sliced_diagonal_dot: Some(SlicedDiagonalDotAttr {
                rows_m: 2,
                inner_k: 2,
                cols_n: 2,
                diag_start: 0,
                diag_count: 2,
                diag_stride: 1,
                lhs_quantize_fp8_e4m3: false,
                rhs_quantize_fp8_e4m3: false,
                tree_order: AccumulationTreeOrder::SystolicTile128,
            }),
            input_shapes: vec![
                mk_sh(ElementType::F32, vec![2, 2]),
                mk_sh(ElementType::F32, vec![2, 2]),
            ],
            output_shape: Some(mk_sh(ElementType::F32, vec![2])),
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(&sd_some, ElementType::F32, &[&qkv, &qkv]).len(),
        8
    );
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_b(TpuOpCode::SlicedDiagonalDot, InstructionAttrs::default()),
            ElementType::F32,
            &[&qkv],
        ),
        qkv
    );

    let sc_some = mk_b(
        TpuOpCode::SparseCoreEmbeddingUpdateFused,
        InstructionAttrs {
            sparsecore_embedding_update: Some(Box::new(SparseCoreEmbeddingUpdateAttr {
                has_probe_gather: false,
                ..base_sc_attr
            })),
            input_shapes: vec![
                mk_sh(ElementType::F32, vec![4, 4]),
                mk_sh(ElementType::S32, vec![1, 1]),
                mk_sh(ElementType::F32, vec![1, 4]),
            ],
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &sc_some,
            ElementType::F32,
            &[&tbl_4x4_f32, &ok_id, &upd_1x4_f32],
        )
        .len(),
        64
    );
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_b(
                TpuOpCode::SparseCoreEmbeddingUpdateFused,
                InstructionAttrs::default(),
            ),
            ElementType::F32,
            &[&qkv],
        ),
        qkv
    );

    // Unaligned `&[u8]` operand in `FusedElementwise` + `None` dag fallback
    let unaligned_backing = [0_u8, 0, 0, 0x80, 0x3F, 0, 0, 0, 0x40];
    let unaligned_f32 = unaligned_backing.get(1..9).unwrap_or(&[]);
    let fe_unaligned = mk_b(
        TpuOpCode::FusedElementwise,
        InstructionAttrs {
            fused_dag: Some(FusedElementwiseDag {
                kind: crate::types::FusionKind::LoopElementwise,
                region_id: crate::types::FusionRegionId(3),
                ops: vec![FusedMicroInstruction {
                    opcode: TpuOpCode::NegF32,
                    dst_reg: 0,
                    src0: FusedOperandSource::ExternalInput(0),
                    src1: FusedOperandSource::LocalReg(0),
                    src2: FusedOperandSource::LocalReg(0),
                    cmp_dir: 0,
                }],
                output_reg: 0,
                num_local_regs: 1,
                output_elems: 2,
                external_strides: vec![FusedExternalInputStride::contiguous(2)],
            }),
            input_shapes: vec![mk_sh(ElementType::F32, vec![2])],
            output_shape: Some(mk_sh(ElementType::F32, vec![2])),
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(&fe_unaligned, ElementType::F32, &[unaligned_f32],)
            .len(),
        8
    );
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_b(TpuOpCode::FusedElementwise, InstructionAttrs::default()),
            ElementType::F32,
            &[&qkv],
        ),
        qkv
    );

    // `BroadcastInDim`: 3D fast odometer (`[2, 1, 2] -> [2, 2, 2]`), `S4` integer fallback, and `F32 -> Bf16` float fallback
    let bcast_3d = mk_b(
        TpuOpCode::BroadcastInDim,
        InstructionAttrs {
            input_shapes: vec![mk_sh(ElementType::F32, vec![2, 1, 2])],
            output_shape: Some(mk_sh(ElementType::F32, vec![2, 2, 2])),
            broadcast_dims: vec![0, 1, 2],
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(&bcast_3d, ElementType::F32, &[&qkv]).len(),
        32
    );
    let bcast_s4 = mk_b(
        TpuOpCode::BroadcastInDim,
        InstructionAttrs {
            input_shapes: vec![mk_sh(ElementType::S4, vec![2])],
            output_shape: Some(mk_sh(ElementType::S4, vec![2, 2])),
            broadcast_dims: vec![1],
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(&bcast_s4, ElementType::S4, &[&[1_u8, 2_u8]]).len(),
        4
    );
    let bcast_f32_bf16 = mk_b(
        TpuOpCode::BroadcastInDim,
        InstructionAttrs {
            input_shapes: vec![mk_sh(ElementType::F32, vec![2])],
            output_shape: Some(mk_sh(ElementType::Bf16, vec![2, 2])),
            broadcast_dims: vec![9], // `dst_ax >= out_rank` -> `standard_bcast = false`
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(&bcast_f32_bf16, ElementType::Bf16, &[&qkv]).len(),
        8
    );

    // `Conditional` with populated `sub_computations`
    let cond_b = mk_b(
        TpuOpCode::Conditional,
        InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::Pred, vec![]),
                mk_sh(ElementType::F32, vec![4]),
            ],
            output_shape: Some(mk_sh(ElementType::F32, vec![4])),
            sub_computations: vec![vec![mk_b(TpuOpCode::NegF32, InstructionAttrs::default())]],
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(&cond_b, ElementType::F32, &[&[1_u8], &qkv],).len(),
        16
    );
}
